"""Stage 5: the single DIRT test read (PLAN Addendum 10). Two steps, so no label is read while anything is fitted.

    /Users/justin/School/.venv/bin/python test_dirt.py predict    # refit every arm on all development, write DIRT probs
    /Users/justin/School/.venv/bin/python test_dirt.py score      # once: read DIRT labels, score, write the lock file
      -> out/dirt/<arm>.npy, out/dirt/report.json, out/DIRT_TEST_READ.json
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "dirt"
LOCK = HERE / "out" / "DIRT_TEST_READ.json"
CHANGE = Path("/Users/justin/School/experiments/ian_change")
LP_ARMS = {"lp": "", "lp_LB": "B"}
FT_ARMS = ["ft", "ft_S4", "ft_S4_noEB", "ft_S4_noLC", "ft_S4_noXC", "ft_ES"]
VLM_B = Path("/Users/justin/School/Fall2026/changeDetection/out/vlmB_s1b/all_dev/probs.json")
FAMILY = [("lp_LB", "lp"), ("ft_S4", "ft"), ("ft_S4_noEB", "ft"), ("ft_S4_noLC", "ft"), ("ft_S4_noXC", "ft")]


def predict():
    assert not LOCK.exists(), "DIRT was already read"
    from common import FOLDS, table
    import lp
    rows, y, area = table()
    dev = np.isin(area, FOLDS)
    dirt = np.where(area == "DIRT")[0]
    OUT.mkdir(parents=True, exist_ok=True)
    # LP arms (4-class)
    for name, extra in LP_ARMS.items():
        if (OUT / f"{name}.npy").exists():
            continue
        S, _ = lp.summaries(rows, extra.split(",")) if extra else (np.zeros((len(y), 0)), [])
        X = np.concatenate([lp.pooled([""]), S], 1)
        lp.K["extra"] = S.shape[1]
        score = {}
        for C in lp.CS:                                     # inner leave-one-area-out over the 3 development areas
            pp = np.zeros((len(y), 6))
            for f in FOLDS:
                itr, iva = dev & (area != f), area == f
                pp[iva] = lp.proba(lp.fit(X[itr], y[itr], C), X[iva])
            m = dev & (y < 4)
            score[C] = lp.f1_score(y[m], pp[m, :4].argmax(1), labels=[0, 1, 2, 3], average="macro", zero_division=0)
        C = max(lp.CS, key=score.get)
        np.save(OUT / f"{name}.npy", lp.proba(lp.fit(X[dev], y[dev], C), X[dirt]))
        json.dump(dict(C=C, inner=score), open(OUT / f"{name}.json", "w"))
        print(name, "C", C, flush=True)
    # FT arms (4-class), same config as the CV twin
    import ft
    import torch
    for name in FT_ARMS:
        if (OUT / f"{name}.npy").exists():
            continue
        cfg = json.load(open(HERE / "out" / name / "report.json"))["config"]
        argv = ["--name", f"dirt_{name}"]
        for k in ("channels", "token", "late", "aux"):
            if cfg.get(k):
                argv += [f"--{k}", cfg[k]]
        a = ft.parser().parse_args(argv)
        for k, v in cfg.items():                          # every other setting exactly as in CV
            if k not in ("name", "folds", "save") and hasattr(a, k):
                setattr(a, k, v)
        data = ft.Data(a.channels.split(","), a.token, a.late, a.aux)
        log = []
        t0 = datetime.now()
        _, p = ft.run_fold("DIRT", a, data, y, area, log, tr=np.where(dev)[0], te=dirt)
        np.save(OUT / f"{name}.npy", p)
        json.dump(dict(config=vars(a), log=log), open(OUT / f"{name}.json", "w"), indent=1, default=str)
        print(name, "done", datetime.now() - t0, flush=True)
        torch.mps.empty_cache()
    # binary (secondary): damaged (major / destroyed) vs intact, refit on all development buildings
    sys.path.insert(0, str(CHANGE))
    import binary as B
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import accuracy_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    _, yb, _, block, fold = B.task()
    trb = np.where(yb >= 0)[0]
    if not (OUT / "bin_lp.npy").exists():
        X = lp.pooled([""])
        score = {}
        for C in B.CS:
            pp = np.zeros(len(yb))
            for itr, iva in GroupKFold(5).split(trb, yb[trb], block[trb]):
                m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
                pp[trb[iva]] = m.fit(X[trb[itr]], yb[trb[itr]]).predict_proba(X[trb[iva]])[:, 1]
            score[C] = accuracy_score(yb[trb], pp[trb] >= 0.5)
        C = max(B.CS, key=score.get)
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X[trb], yb[trb])
        np.save(OUT / "bin_lp.npy", m.predict_proba(X[dirt])[:, 1])
        print("bin_lp C", C, flush=True)
    if not (OUT / "bin_ft.npy").exists():
        a = ft.parser().parse_args(["--name", "dirt_bin_ft"])
        data = ft.Data([""])
        _, p = ft.run_fold("DIRT", a, data, np.maximum(yb, 0), area, [], tr=trb, te=dirt, n_out=2, weighted=False,
                           drop_path=0.1)
        np.save(OUT / "bin_ft.npy", p[:, 1])
        print("bin_ft done", flush=True)
    print("PREDICT DONE: no DIRT label has been read.")


def score():
    assert not LOCK.exists(), "DIRT was already read"
    from scipy.stats import binomtest
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
    from common import FOLDS, table
    rows, y, area = table()
    dirt = np.where(area == "DIRT")[0]
    yd = y[dirt]
    m4 = yd < 4                                           # damage-labelled DIRT buildings
    rng = np.random.default_rng(662)
    P = {k: np.load(OUT / f"{k}.npy") for k in list(LP_ARMS) + FT_ARMS}
    pred = {k: v[:, :4].argmax(1) for k, v in P.items()}
    f4 = lambda yy, pp: f1_score(yy, pp, labels=[0, 1, 2, 3], average="macro", zero_division=0)
    idx = np.where(m4)[0]
    boots = [rng.choice(idx, len(idx)) for _ in range(2000)]
    rep = dict(n=int(m4.sum()), class_counts=np.bincount(yd[m4], minlength=4).tolist(), arms={}, family=[], secondary={})
    for k, p in pred.items():
        ci = np.percentile([f4(yd[s], p[s]) for s in boots], [2.5, 97.5])
        rep["arms"][k] = dict(macroF1_4=round(f4(yd[idx], p[idx]), 4), ci95=ci.round(4).tolist(),
                              f1_by_class=f1_score(yd[idx], p[idx], labels=[0, 1, 2, 3], average=None,
                                                   zero_division=0).round(4).tolist(),
                              macroF1_3=round(f1_score(np.minimum(yd[idx], 2), np.minimum(p[idx], 2), labels=[0, 1, 2],
                                                       average="macro", zero_division=0), 4),
                              confusion=confusion_matrix(yd[idx], p[idx], labels=[0, 1, 2, 3]).tolist())
    raw = []
    for a, b in FAMILY:
        d = [f4(yd[s], pred[a][s]) - f4(yd[s], pred[b][s]) for s in boots]
        ok_a, ok_b = pred[a][idx] == yd[idx], pred[b][idx] == yd[idx]
        n01, n10 = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
        pm = float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0
        raw.append(dict(arm=a, baseline=b, diff=round(f4(yd[idx], pred[a][idx]) - f4(yd[idx], pred[b][idx]), 4),
                        ci95=np.percentile(d, [2.5, 97.5]).round(4).tolist(),
                        p_boot=float(2 * min(np.mean(np.array(d) <= 0), np.mean(np.array(d) >= 0))), mcnemar_p=round(pm, 4)))
    order = np.argsort([r["p_boot"] for r in raw])            # Holm on the bootstrap p-values
    for rank, i in enumerate(order):
        raw[i]["p_holm"] = round(min(1.0, max(raw[j]["p_boot"] * (len(raw) - r_) for r_, j in enumerate(order[:rank + 1]))), 4)
    rep["family"] = raw
    d = [f4(yd[s], pred["ft_ES"][s]) - f4(yd[s], pred["ft"][s]) for s in boots]
    rep["secondary"]["ft_ES_vs_ft"] = dict(diff=round(f4(yd[idx], pred["ft_ES"][idx]) - f4(yd[idx], pred["ft"][idx]), 4),
                                          ci95=np.percentile(d, [2.5, 97.5]).round(4).tolist())
    # HOT on DIRT: default rule and cut-offs refit on all development areas (Addendum 3 procedure)
    H = np.load(CHANGE / "out/hot/pred.npz")
    from itertools import combinations
    devm = np.isin(area, FOLDS) & (y < 4) & (H["cls"] >= 0)
    q = np.unique(np.quantile(H["severity"][devm], np.linspace(0.02, 0.98, 49)))
    best = max(combinations(q, 3), key=lambda c: f4(y[devm], np.digitize(H["severity"][devm], c)))
    hd = H["cls"][dirt]
    ht = np.digitize(H["severity"][dirt], best)
    okh = hd[idx] >= 0
    rep["secondary"]["HOT"] = dict(n_scored=int(okh.sum()), cuts=[round(float(c), 4) for c in best],
                                   macroF1_default=round(f4(yd[idx][okh], hd[idx][okh]), 4),
                                   macroF1_tuned=round(f4(yd[idx][okh], ht[idx][okh]), 4))
    for k in ("lp_LB", "ft_S4_noXC", "ft_ES"):
        dd = [f4(yd[t], pred[k][t]) - f4(yd[t], ht[t]) for t in (s[hd[s] >= 0] for s in boots)]
        rep["secondary"]["HOT"][f"{k}_minus_HOT_tuned"] = dict(
            diff=round(f4(yd[idx][okh], pred[k][idx][okh]) - f4(yd[idx][okh], ht[idx][okh]), 4),
            ci95=np.percentile(dd, [2.5, 97.5]).round(4).tolist())
    # binary on DIRT
    lab = np.array([r["label"] for r in rows])[dirt]
    yb = np.full(len(dirt), -1)
    yb[lab == "no damage"] = 0
    yb[np.isin(lab, ["major damage", "destroyed"])] = 1
    ib = np.where((yb >= 0) & (hd >= 0))[0]
    dev_b = np.isin(area, FOLDS) & (H["cls"] >= 0)
    ydev = np.isin(np.array([r["label"] for r in rows]), ["major damage", "destroyed"]).astype(int)
    mdev = dev_b & np.isin(np.array([r["label"] for r in rows]), ["no damage", "major damage", "destroyed"])
    thr = max(np.unique(H["p_damage"][mdev]), key=lambda t: accuracy_score(ydev[mdev], H["p_damage"][mdev] >= t))
    rep["secondary"]["binary"] = dict(n=int(len(ib)), damaged=int(yb[ib].sum()))
    for k, p in (("bin_lp", np.load(OUT / "bin_lp.npy")), ("bin_ft", np.load(OUT / "bin_ft.npy")),
                 ("HOT_default", (hd >= 2).astype(float)), ("HOT_p_damage", H["p_damage"][dirt])):
        h = (p >= (thr if k == "HOT_p_damage" else 0.5)).astype(int)
        rep["secondary"]["binary"][k] = dict(accuracy=round(accuracy_score(yb[ib], h[ib]), 4),
                                             AUC=round(roc_auc_score(yb[ib], p[ib]), 4) if k != "HOT_default" else None,
                                             recall=round(float(h[ib][yb[ib] == 1].mean()), 4),
                                             precision=round(float(yb[ib][h[ib] == 1].mean()), 4) if h[ib].sum() else None)
    rep["secondary"]["binary"]["HOT_threshold_from_dev"] = round(float(thr), 4)
    # VLM arm (GGS 662, changeDetection PLAN Amendment 16): SECONDARY, outside the Holm family
    vp = json.load(open(VLM_B))
    assert len(vp) == len(dirt) and all(str(i) in vp for i in dirt), "Version B DIRT predictions incomplete"
    PV = np.array([vp[str(i)] for i in dirt])
    np.save(OUT / "vlmB_s1b.npy", PV)
    pv = PV.argmax(1)
    dv = [f4(yd[s], pv[s]) - f4(yd[s], pred["lp_LB"][s]) for s in boots]
    ik = idx[np.isin(yd[idx], [0, 2, 3])]                      # same definition as changeDetection/src/report.py
    dmg = np.isin(yd[ik], [2, 3]).astype(int)
    sc = lambda p: p[:, 2:4].sum(1) / p[:, [0, 2, 3]].sum(1)
    rep["secondary"]["vlmB_s1b"] = dict(
        macroF1_4=round(f4(yd[idx], pv[idx]), 4), ci95=np.percentile([f4(yd[s], pv[s]) for s in boots], [2.5, 97.5]).round(4).tolist(),
        f1_by_class=f1_score(yd[idx], pv[idx], labels=[0, 1, 2, 3], average=None, zero_division=0).round(4).tolist(),
        confusion=confusion_matrix(yd[idx], pv[idx], labels=[0, 1, 2, 3]).tolist(),
        minus_lp_LB=dict(diff=round(f4(yd[idx], pv[idx]) - f4(yd[idx], pred["lp_LB"][idx]), 4), ci95=np.percentile(dv, [2.5, 97.5]).round(4).tolist()),
        AUC_damaged_vs_intact=round(roc_auc_score(dmg, sc(PV[ik])), 4),
        AUC_damaged_vs_intact_lp_LB=round(roc_auc_score(dmg, sc(P["lp_LB"][ik])), 4))
    json.dump(rep, open(OUT / "report.json", "w"), indent=1)
    json.dump(dict(read_at=datetime.now().isoformat(timespec="seconds"), by="Justin's go (items 1-10), 2026-11-30",
                   protocol="PLAN Addendum 10", arms=list(P)), open(LOCK, "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    {"predict": predict, "score": score}[sys.argv[1]]()
