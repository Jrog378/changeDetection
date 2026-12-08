"""The co-scientist's tools (PLAN.md "Tools"). Every function returns plain JSON-able data (or images for view) and
refuses DIRT: only Boone / LCSO / TFD buildings exist here. The DINO models are instruments: their saved
out-of-fold predictions, pooled embeddings and change maps; nothing is trained on the GPU.

Base model (whose errors the agent studies and against which every screen is compared): BASE (default lp_LB, the
best frozen DINOv2 model; set IAN_AGENT_BASE to another lp.py-style run, e.g. lp_LB_v3, when it is better).
"""
import base64
import csv
import io
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

LAYERS = Path("/Users/justin/School/experiments/ian_dino_layers")
CHANGE = Path("/Users/justin/School/experiments/ian_change")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(LAYERS))
import lp  # noqa: E402
from common import CLASSES, D, FOLDS, report, table  # noqa: E402

BASE = os.environ.get("IAN_AGENT_BASE", "lp_LB")
DAMAGE = CLASSES[:4]
SHORT = {"no damage": "none", "minor damage": "minor", "major damage": "major", "destroyed": "destroyed"}


class SealedError(Exception):
    pass


@lru_cache(None)
def _core():
    rows, y, area = table()
    dev = np.isin(area, FOLDS)
    oof = np.load(LAYERS / f"out/{BASE}/oof.npy")
    pred = np.where(dev, np.nan_to_num(oof)[:, :4].argmax(1), -1)
    return rows, y, area, dev, oof, pred


@lru_cache(None)
def _vars():
    """Per-building variables the agent may use: building numbers, cloud, roads, data-API values, change score."""
    rows, y, area, dev, _, _ = _core()
    n = len(rows)
    V = {}
    S, names = lp.summaries(rows, ["B", "C", "R", "S"])
    for j, k in enumerate(names):
        V[k] = S[:, j]
    V["area_m2"] = np.array([float(r["area_m2"]) for r in rows])
    api = HERE / "cache/api_vars.csv"
    if api.exists():
        for r in csv.DictReader(open(api)):
            i = int(r["idx"])
            for k, v in r.items():
                if k in ("idx", "lon", "lat", "flood_zone"):
                    continue
                V.setdefault(k, np.full(n, np.nan))[i] = float(v) if v not in ("", "None") else np.nan
            fz = r["flood_zone"]
            for z in ("VE", "AE", "X"):
                V.setdefault(f"zone_{z}", np.full(n, np.nan))[i] = float(fz == z)
    ch = CHANGE / "out/change_scores.csv"
    if ch.exists():
        for r in csv.DictReader(open(ch)):
            for k in r:
                if k in ("idx", "area", "label"):
                    continue
                V.setdefault(f"change_{k}", np.full(n, np.nan))[int(r["idx"])] = float(r[k]) if r[k] else np.nan
    for k in V:                                               # DIRT values never exist here
        V[k] = np.where(dev, V[k], np.nan)
    return V


def _check_ids(ids):
    rows, _, area, dev, _, _ = _core()
    ids = [int(i) for i in ids]
    for i in ids:
        if i < 0 or i >= len(rows) or not dev[i]:
            raise SealedError(f"building {i} is not a development building (DIRT is sealed)")
    return ids


def _bldg(i):
    rows, y, area, _, oof, pred = _core()
    return dict(id=int(i), area=str(area[i]), true=SHORT.get(CLASSES[y[i]], CLASSES[y[i]]),
                pred=SHORT[DAMAGE[pred[i]]], p={SHORT[c]: round(float(oof[i, k]), 3) for k, c in enumerate(DAMAGE)})


# ---------------------------------------------------------------- tools
def variables():
    """Names of the per-building variables available to describe / screen, with how many buildings have a value."""
    V = _vars()
    return {k: int(np.isfinite(v).sum()) for k, v in V.items()}


def summary():
    """The base model's development scores (out-of-fold, leave-one-area-out) and its 4-class confusion matrix."""
    rows, y, area, dev, oof, pred = _core()
    r = report(y, oof, dev)
    return dict(base=BASE, macroF1_4=round(r["macroF1_4"], 3), f1_4={SHORT[c]: round(v, 3)
                                                                       for c, v in zip(DAMAGE, r["f1_4"])},
                confusion_rows_true_cols_pred=dict(order=[SHORT[c] for c in DAMAGE], matrix=r["cm_4"]),
                n_damage_labelled=int((dev & (y < 4)).sum()))


def errors(true=None, pred=None, limit=15):
    """Misclassified development buildings (true != predicted), optionally filtered by true / predicted class
    ('none', 'minor', 'major', 'destroyed'). Returns the count and up to `limit` buildings with probabilities."""
    rows, y, area, dev, oof, pr = _core()
    inv = {v: DAMAGE.index(k) for k, v in SHORT.items()}
    m = dev & (y < 4) & (pr != y)
    if true:
        m &= y == inv[true]
    if pred:
        m &= pr == inv[pred]
    idx = np.where(m)[0]
    return dict(count=int(len(idx)), buildings=[_bldg(i) for i in idx[:limit]])


@lru_cache(None)
def _emb():
    X = lp.pooled([""])
    rows, y, area, dev, _, _ = _core()
    Xd = X[dev]
    mu, sd = Xd.mean(0), Xd.std(0) + 1e-6
    Z = (X - mu) / sd
    from sklearn.decomposition import PCA
    P = np.zeros((len(X), 50))
    P[dev] = PCA(50, random_state=662).fit_transform(Z[dev])
    return P


def clusters(k=6, true=None):
    """k-means (k clusters) of the misclassified buildings in DINOv2 embedding space (PCA-50 of the pooled
    [before, after, after - before] tokens). For each cluster: size, true/predicted mix, mean building variables,
    and 5 example ids. Optional filter by true class."""
    from sklearn.cluster import KMeans
    rows, y, area, dev, oof, pr = _core()
    e = errors(true=true, limit=10**6)
    ids = np.array([b["id"] for b in e["buildings"]])
    if len(ids) < k:
        return dict(error=f"only {len(ids)} errors")
    lab = KMeans(k, n_init=10, random_state=662).fit_predict(_emb()[ids])
    V = _vars()
    out = []
    for c in range(k):
        g = ids[lab == c]
        mix = {}
        for i in g:
            b = _bldg(i)
            key = f"{b['true']}->{b['pred']}"
            mix[key] = mix.get(key, 0) + 1
        means = {v: (round(float(np.nanmean(V[v][g])), 3) if np.isfinite(V[v][g]).any() else None)
                 for v in ("log_area_m2", "built_share", "cloud_bldg_before", "log1p_road_m", "elev_m", "coast_m",
                           "water_m", "change_v2") if v in V}
        out.append(dict(cluster=c, size=int(len(g)), true_to_pred=mix, areas={a: int((area[g] == a).sum())
                                                                               for a in FOLDS},
                        mean_vars=means, examples=[int(i) for i in g[:5]]))
    return dict(clusters=out)


def neighbours(id, n=8):
    """The n development buildings nearest to building `id` in DINO embedding space, with labels and predictions."""
    i = _check_ids([id])[0]
    _, _, _, dev, _, _ = _core()
    P = _emb()
    d = np.linalg.norm(P - P[i], axis=1)
    d[~dev] = np.inf
    d[i] = np.inf
    return dict(of=_bldg(i), neighbours=[dict(**_bldg(j), dist=round(float(d[j]), 2)) for j in np.argsort(d)[:n]])


def describe(var):
    """Distribution of one variable (see variables()) by true class, and for correct vs misclassified buildings
    within each true class: n, median, quartiles."""
    V = _vars()
    if var not in V:
        return dict(error=f"unknown variable {var}", available=sorted(V))
    rows, y, area, dev, oof, pr = _core()
    v = V[var]

    def st(m):
        x = v[m & np.isfinite(v)]
        return None if len(x) == 0 else dict(n=int(len(x)), median=round(float(np.median(x)), 3),
                                              q25=round(float(np.percentile(x, 25)), 3),
                                              q75=round(float(np.percentile(x, 75)), 3))
    out = {}
    for k, c in enumerate(DAMAGE):
        m = dev & (y == k)
        out[SHORT[c]] = dict(all=st(m), correct=st(m & (pr == k)), wrong=st(m & (pr != k)))
    return dict(var=var, by_true_class=out)


def view(ids):
    """Before / after crops (224 px = 112 m, 0.5 m) of up to 4 buildings, building outline in yellow. Returns
    base64 PNGs (one per building, before | after side by side) for the vision model, plus their records."""
    ids = _check_ids(ids)[:4]
    cb, ca = (np.load(D / f"ctx_{d}.npy", mmap_mode="r") for d in ("before", "after"))
    mt = np.load(D / "mask_target.npy", mmap_mode="r")
    imgs = []
    for i in ids:
        tiles = []
        cnt, _ = cv2.findContours(np.ascontiguousarray(mt[i]), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in (cb, ca):
            t = np.ascontiguousarray(c[i][112:336, 112:336])
            t = cv2.resize(t, (448, 448), interpolation=cv2.INTER_CUBIC)
            cv2.drawContours(t, [x * 2 for x in cnt], -1, (255, 220, 0), 2)
            tiles.append(t)
        im = np.concatenate([tiles[0], np.full((448, 8, 3), 255, np.uint8), tiles[1]], 1)
        ok, buf = cv2.imencode(".png", cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
        imgs.append(base64.b64encode(buf.tobytes()).decode())
    return dict(buildings=[_bldg(i) for i in ids], images=imgs,
                note="each image: left = before (2022-01-21), right = after (2022-09-30); outline = the building")


@lru_cache(None)
def _pooled():
    return lp.pooled([""])


def screen(variables, name=None):
    """Pre-registered test: the base frozen model (DINOv2 tokens + building numbers B at the head) plus the given
    per-building variables, refitted exactly as lp.py (leave-one-area-out, inner area CV for C, group scaling).
    Missing values -> training-area median + a missing flag. Returns 4-class macro-F1 and per-class F1 vs the base,
    with paired bootstrap 95% CIs (2000 resamples of buildings)."""
    from sklearn.metrics import f1_score
    V = _vars()
    bad = [v for v in variables if v not in V]
    if bad:
        return dict(error=f"unknown variables {bad}")
    rows, y, area, dev, base_oof, _ = _core()
    S, _ = lp.summaries(rows, ["B"])
    extra = [S]
    for v in variables:
        x = V[v].copy()
        miss = ~np.isfinite(x)
        x[miss] = np.nanmedian(x[dev])
        extra.append(x[:, None])
        if miss[dev].any():
            extra.append(miss[:, None].astype(float))
    E = np.concatenate(extra, 1)
    X = np.concatenate([_pooled(), E], 1)
    lp.K["extra"] = E.shape[1]
    oof = np.full((len(y), len(CLASSES)), np.nan)
    for held in FOLDS:
        tr = dev & (area != held)
        inner = [f for f in FOLDS if f != held]
        score = {}
        for C in lp.CS:
            pp = np.zeros((len(y), len(CLASSES)))
            for f in inner:
                itr, iva = tr & (area != f), area == f
                pp[iva] = lp.proba(lp.fit(X[itr], y[itr], C), X[iva])
            m = tr & (y < 4)
            score[C] = f1_score(y[m], pp[m, :4].argmax(1), labels=[0, 1, 2, 3], average="macro", zero_division=0)
        C = max(lp.CS, key=score.get)
        te = area == held
        oof[te] = lp.proba(lp.fit(X[tr], y[tr], C), X[te])
    idx = np.where(dev & (y < 4))[0]
    rng = np.random.default_rng(662)

    def f1s(p, ii):
        return f1_score(y[ii], p[ii, :4].argmax(1), labels=[0, 1, 2, 3], average=None, zero_division=0)
    new, old = f1s(oof, idx), f1s(base_oof, idx)
    boot = []
    for _ in range(2000):
        s = rng.choice(idx, len(idx))
        a, b = f1s(oof, s), f1s(base_oof, s)
        boot.append(np.append(a - b, a.mean() - b.mean()))
    boot = np.array(boot)
    ci = lambda j: [round(float(np.percentile(boot[:, j], 2.5)), 3), round(float(np.percentile(boot[:, j], 97.5)), 3)]
    res = dict(variables=list(variables), base=BASE, macroF1_4=dict(base=round(float(old.mean()), 3),
                                                                     new=round(float(new.mean()), 3),
                                                                     diff=round(float(new.mean() - old.mean()), 3),
                                                                     ci95=ci(4)),
               f1_by_class={SHORT[c]: dict(base=round(float(old[k]), 3), new=round(float(new[k]), 3),
                                           diff=round(float(new[k] - old[k]), 3), ci95=ci(k))
                            for k, c in enumerate(DAMAGE)})
    if name:
        out = HERE / "out" / name
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "oof.npy", oof)
        json.dump(res, open(out / "result.json", "w"), indent=1)
    return res


TOOLS = dict(summary=summary, variables=variables, errors=errors, clusters=clusters, neighbours=neighbours,
             describe=describe, view=view)
