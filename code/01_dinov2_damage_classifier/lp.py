"""Frozen-backbone arms (Stage 1 LP baseline, Stage 2 screening): building-pooled [before, after, after - before]
DINOv2 tokens (+ optional per-building layer summaries at insertion point L) -> multinomial logistic regression.
Leave-one-area-out over Boone / LCSO / TFD; the regularisation strength is picked inside each training fold
(inner leave-one-area-out on the two training areas), so the held-out area never picks anything. DIRT is not scored.

    /Users/justin/School/.venv/bin/python lp.py                 # LP baseline (RGB only)
    /Users/justin/School/.venv/bin/python lp.py --extra B,C,R   # + layer summaries at the head (L)
    /Users/justin/School/.venv/bin/python lp.py --pool C        # cloud-free tokens weigh more in pooling (P)
      -> out/<name>/oof.npy (out-of-fold probabilities, 6 classes), out/<name>/report.json
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from common import CLASSES, D, DIM, FOLDS, TAG, TOKENS, patch_weights, report, table

OUT = Path(__file__).resolve().parent / "out"
CS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]


def summaries(rows, which):
    cols, names = [], []
    cl = {int(r["idx"]): r for r in csv.DictReader(open(D / "cloud.csv"))}
    if "B" in which:   # B1: building size and how built-up the crop is (true outlines)
        ma = np.load(D / "mask_all.npy", mmap_mode="r")
        cols += [np.log([float(r["area_m2"]) for r in rows]), ma.reshape(len(rows), -1).mean(1)]
        names += ["log_area_m2", "built_share"]
    if "C" in which:   # cloud on the building and in the crop, both dates
        for k in ("cloud_bldg_before", "cloud_crop_before", "cloud_bldg_after", "cloud_crop_after"):
            cols.append(np.array([float(cl[i][k]) for i in range(len(rows))]))
            names.append(k)
    if "R" in which:   # roads
        for k in ("road_m", "main_road_m"):
            cols.append(np.log1p([float(r[k]) for r in rows]))
            names.append("log1p_" + k)
    if "S" in which:   # Sentinel-1 backscatter change and level (Addendum 6, sar.py)
        sar = {int(r["idx"]): r for r in csv.DictReader(open(D / "sar.csv"))}
        for k in ("sar_dvv_48", "sar_dvh_48", "sar_dvv_121", "sar_dvh_121", "sar_vv_pre", "sar_vh_pre"):
            cols.append(np.array([float(sar[i][k]) for i in range(len(rows))]))
            names.append(k)
    if "K" in which:   # own OPERA-CSLC coherence (Addendum 12, coherence.py)
        ck = {int(r["idx"]): r for r in csv.DictReader(open(D / "coh.csv"))}
        for k in ("coh_pre_48", "coh_co_48", "dcoh_48", "coh_pre_121", "coh_co_121", "dcoh_121"):
            cols.append(np.array([float(ck[i][k]) for i in range(len(rows))]))
            names.append(k)
    if "D" in which:   # NASA ARIA damage proxy map (Addendum 8, dpm.py)
        dp = {int(r["idx"]): r for r in csv.DictReader(open(D / "dpm.csv"))}
        for k in ("dpm_mean", "dpm_max", "dpm_frac"):
            cols.append(np.array([float(dp[i][k]) for i in range(len(rows))]))
            names.append(k)
    if "S2" in which or "SG" in which:   # stacked SAR change (Addendum 7, sar_explore.py)
        st = {int(r["idx"]): r for r in csv.DictReader(open(OUT / "sar" / "stacked.csv"))}
        s2 = np.array([[float(st[i]["dvh"]), float(st[i]["dvv"])] for i in range(len(rows))])
        if "S2" in which:
            cols += [s2[:, 0], s2[:, 1]]
            names += ["sar2_dvh", "sar2_dvv"]
        else:
            g = np.array([float(float(r["valid_before"]) < 0.5 or float(cl[i]["cloud_bldg_before"]) > 0.5)
                          for i, r in enumerate(rows)])
            cols += [s2[:, 0] * g, s2[:, 1] * g, g]
            names += ["sar2_dvh_gated", "sar2_dvv_gated", "optical_before_missing"]
    return (np.stack(cols, 1) if cols else np.zeros((len(rows), 0))), names


def pooled(pool):
    tok = np.load(TOKENS, mmap_mode="r")
    w = patch_weights(np.load(D / "mask_target.npy"))               # [N, 256]
    w = np.stack([w, w], 1)                                          # (before, after)
    if "C" in pool:                                                  # cloudy patches count less
        for j, d in enumerate(("before", "after")):
            c = patch_weights(np.load(D / f"cloud_{d}.npy").astype(np.float32))
            w[:, j] *= 1 - c
    if "B" in pool:                                                  # also the neighbouring buildings (B1)
        wa = patch_weights(np.load(D / "mask_all.npy"))
        w = 0.5 * w + 0.5 * np.stack([wa, wa], 1)
    w = w + 1e-6
    f = np.empty((len(tok), 2, DIM), np.float32)
    for i in range(0, len(tok), 64):
        t = tok[i:i + 64].astype(np.float32)
        f[i:i + 64] = (t * w[i:i + 64, :, :, None]).sum(2) / w[i:i + 64].sum(2)[..., None]
    return np.concatenate([f[:, 0], f[:, 1], f[:, 1] - f[:, 0]], 1)


K = {"extra": 0}   # number of summary columns at the end of X (set in main)


def group_scale(Z):
    """Summary columns x sqrt(3072 / k): the summary group gets the same total variance as the token group."""
    k = K["extra"]
    if k:
        Z = Z.copy()
        Z[:, -k:] *= np.sqrt((Z.shape[1] - k) / k)
    return Z


def fit(X, y, C):
    return make_pipeline(StandardScaler(), FunctionTransformer(group_scale),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=3000)).fit(X, y)


def proba(m, X):
    p = np.zeros((len(X), len(CLASSES)))
    p[:, m[-1].classes_] = m.predict_proba(X)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", default="")
    ap.add_argument("--pool", default="")
    ap.add_argument("--name")
    ap.add_argument("--no-scale", action="store_true", help="no group scaling of the summaries (Addendum 7)")
    ap.add_argument("--no-tokens", action="store_true", help="summaries only, no DINO features (Addendum 6)")
    a = ap.parse_args()
    name = a.name or "lp" + (f"_L{a.extra.replace(',', '')}" if a.extra else "") + (f"_P{a.pool.replace(',', '')}"
                                                                                       if a.pool else "") + TAG
    rows, y, area = table()
    S, snames = summaries(rows, a.extra.split(","))
    if a.no_tokens:
        X, K["extra"] = S, 0
    else:
        X = np.concatenate([pooled(a.pool.split(",")), S], 1)
        K["extra"] = 0 if a.no_scale else S.shape[1]
    oof = np.full((len(y), len(CLASSES)), np.nan)
    chosen = {}
    for held in FOLDS:
        tr = np.isin(area, FOLDS) & (area != held)
        inner = [f for f in FOLDS if f != held]
        score = {}
        for C in CS:                                                 # inner leave-one-area-out on the training areas
            pp = np.zeros((len(y), len(CLASSES)))
            for f in inner:
                itr, iva = tr & (area != f), area == f
                pp[iva] = proba(fit(X[itr], y[itr], C), X[iva])
            m = tr & (y < 4)
            score[C] = f1_score(y[m], pp[m, :4].argmax(1), labels=[0, 1, 2, 3], average="macro", zero_division=0)
        C = max(CS, key=score.get)
        chosen[held] = dict(C=C, inner=score)
        te = area == held
        oof[te] = proba(fit(X[tr], y[tr], C), X[te])
        print(held, "C", C, {k: round(v, 3) for k, v in score.items()}, flush=True)
    dev = np.isin(area, FOLDS)
    rep = dict(name=name, extra=snames, pool=a.pool, chosen=chosen, pooled=report(y, oof, dev),
               per_area={f: report(y, oof, area == f) for f in FOLDS})
    (OUT / name).mkdir(parents=True, exist_ok=True)
    np.save(OUT / name / "oof.npy", oof)
    json.dump(rep, open(OUT / name / "report.json", "w"), indent=1)
    p = rep["pooled"]
    print(f"{name}: 4-class macro-F1 {p['macroF1_4']:.3f} (acc {p['acc_4']:.3f}), 6-class {p['macroF1_6']:.3f}, "
          f"3-class {p['macroF1_3']:.3f}, any-damage F1 {p['F1_any_damage']:.3f}, "
          f"major/destroyed F1 {p['F1_major_or_destroyed']:.3f}; per-class F1 {np.round(p['f1_4'], 3).tolist()}")


if __name__ == "__main__":
    main()
