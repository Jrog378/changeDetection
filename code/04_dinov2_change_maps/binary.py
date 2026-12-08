"""Part A of PLAN.md: the GGS 662 binary model (damaged = major / destroyed vs intact = no damage), 5-fold
cross-validation by 225 m block over Boone, LCSO and TFD. DIRT is never used.

    cd /Users/justin/School/experiments/ian_change
    /Users/justin/School/.venv/bin/python binary.py lp     # frozen DINOv2 + logistic regression (CPU, minutes)
    /Users/justin/School/.venv/bin/python binary.py ft     # LP-FT, ft.py settings, 2 classes, drop path 0.1 (GPU)
      -> out/bin_<arm>/oof.npy (P(damaged), NaN = not in the task), report.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LAYERS = Path("/Users/justin/School/experiments/ian_dino_layers")
sys.path.insert(0, str(LAYERS))
from common import FOLDS, TAG, table  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
BLOCK = 225.0
CS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]


def task():
    """-> rows, y (1 damaged, 0 intact, -1 not in the task), block id, fold (0-4, -1 not in the task)"""
    rows, _, area = table()
    lab = np.array([r["label"] for r in rows])
    y = np.full(len(rows), -1)
    y[lab == "no damage"] = 0
    y[np.isin(lab, ["major damage", "destroyed"])] = 1
    y[~np.isin(area, FOLDS)] = -1                                       # DIRT stays sealed
    cx, cy = (np.array([float(r[k]) for r in rows]) for k in ("cx", "cy"))
    block = np.array([f"{int(x // BLOCK)}_{int(v // BLOCK)}" for x, v in zip(cx, cy)])
    fold = np.full(len(rows), -1)
    m = np.where(y >= 0)[0]
    for k, (_, te) in enumerate(GroupKFold(5).split(m, y[m], block[m])):
        fold[m[te]] = k
    return rows, y, area, block, fold


def scores(y, p, idx):
    y, p = y[idx], p[idx]
    h = (p >= 0.5).astype(int)
    return dict(n=int(len(y)), damaged=int(y.sum()), accuracy=accuracy_score(y, h), recall=recall_score(y, h),
                precision=precision_score(y, h, zero_division=0), F1=f1_score(y, h), AUC=roc_auc_score(y, p),
                TP=int(((h == 1) & (y == 1)).sum()), FN=int(((h == 0) & (y == 1)).sum()),
                FP=int(((h == 1) & (y == 0)).sum()), TN=int(((h == 0) & (y == 0)).sum()))


def fold_auc(y, p, fold, idx=None):
    """AUC inside each block fold, then the mean (pooled out-of-fold AUC is biased by fold-specific intercepts;
    ian_change/PLAN.md correction 2026-11-30). Folds with one class only are skipped."""
    idx = np.where(fold >= 0)[0] if idx is None else idx
    per = [roc_auc_score(y[idx][fold[idx] == k], p[idx][fold[idx] == k]) for k in range(5)
           if len(set(y[idx][fold[idx] == k])) == 2]
    return float(np.mean(per)), [round(v, 4) for v in per]


def block_ci(y, p, idx, block, n=2000, seed=662, fold=None):
    """95% CI of accuracy and AUC, resampling whole 225 m blocks."""
    rng = np.random.default_rng(seed)
    bl = np.unique(block[idx])
    members = {b: idx[block[idx] == b] for b in bl}
    acc, auc, fauc = [], [], []
    for _ in range(n):
        s = np.concatenate([members[b] for b in rng.choice(bl, len(bl))])
        if y[s].min() == y[s].max():
            continue
        acc.append(accuracy_score(y[s], p[s] >= 0.5))
        auc.append(roc_auc_score(y[s], p[s]))
        if fold is not None:
            fauc.append(fold_auc(y[s], p[s], fold[s], np.arange(len(s)))[0])
    out = dict(accuracy=np.percentile(acc, [2.5, 97.5]).tolist(), AUC_pooled=np.percentile(auc, [2.5, 97.5]).tolist())
    if fauc:
        out["AUC_fold_mean"] = np.percentile(fauc, [2.5, 97.5]).tolist()
    return out


def run_lp(y, fold, block, arm="lp"):
    """arm lp: DINO only; sar: the 6 SAR values only; lpS: DINO + SAR group-scaled (Addendum 6 of the layers PLAN)."""
    import lp
    rows = table()[0]
    layer = {"dpm": "D", "lpD": "D", "coh": "K", "lpK": "K"}.get(arm, "S2" if arm.endswith("2") else "S")
    S = lp.summaries(rows, [layer])[0] if arm.startswith(("sar", "lpS", "dpm", "lpD", "coh", "lpK")) else None
    X = S if arm.startswith(("sar", "dpm", "coh")) else lp.pooled([""])
    lp.K["extra"] = 0
    if arm.startswith(("lpS", "lpD", "lpK")):                                   # same group scaling as lp.py (after StandardScaler)
        X = np.concatenate([X, S], 1)
        lp.K["extra"] = S.shape[1]
    from sklearn.preprocessing import FunctionTransformer
    model = lambda C: make_pipeline(StandardScaler(), FunctionTransformer(lp.group_scale),
                                    LogisticRegression(C=C, max_iter=3000))
    p = np.full(len(y), np.nan)
    chosen = {}
    for k in range(5):
        tr, te = np.where((fold >= 0) & (fold != k))[0], np.where(fold == k)[0]
        inner = GroupKFold(4)
        score = {}
        for C in CS:
            pp = np.zeros(len(y))
            for itr, iva in inner.split(tr, y[tr], block[tr]):
                m = model(C)
                pp[tr[iva]] = m.fit(X[tr[itr]], y[tr[itr]]).predict_proba(X[tr[iva]])[:, 1]
            score[C] = accuracy_score(y[tr], pp[tr] >= 0.5)
        C = max(CS, key=score.get)
        chosen[k] = dict(C=C, inner={str(c): round(v, 4) for c, v in score.items()})
        m = model(C).fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
        print("fold", k, "C", C, flush=True)
    return p, dict(chosen=chosen)


def run_ft(y, fold, area, out):
    import torch
    import ft
    a = ft.parser().parse_args(["--name", f"bin_ft{TAG}"])
    data = ft.Data([""])
    p = np.full(len(y), np.nan)
    if (out / "oof.npy").exists():                                      # folds finished before a crash are kept
        p = np.load(out / "oof.npy")
    log = []
    for k in range(5):
        tr, te = np.where((fold >= 0) & (fold != k))[0], np.where(fold == k)[0]
        if not np.isnan(p[te]).any():
            print("fold", k, "done before, skipped")
            continue
        te, prob = ft.run_fold(f"fold{k}", a, data, np.maximum(y, 0), area, log, tr=tr, te=te, n_out=2,
                               weighted=False, drop_path=0.1)
        p[te] = prob[:, 1]
        np.save(out / "oof.npy", p)
        json.dump(log, open(out / "log.json", "w"), indent=1)
        torch.mps.empty_cache()
    return p, dict(config=vars(a), drop_path=0.1, weighted=False)


def report_of(y, p, area, block, fold, arm, extra):
    idx = np.where(y >= 0)[0]
    pooled = scores(y, p, idx)
    pooled["AUC_pooled"] = pooled.pop("AUC")
    pooled["AUC_fold_mean"], pooled["AUC_per_fold"] = fold_auc(y, p, fold)
    return dict(arm=arm, pooled=pooled, ci=block_ci(y, p, idx, block, fold=fold),
                per_area={f: scores(y, p, idx[area[idx] == f]) for f in FOLDS}, **extra)


def rescore(name):
    """Rewrite out/<name>/report.json from its saved oof.npy with the per-fold AUC (no refit)."""
    rows, y, area, block, fold = task()
    out = OUT / name
    old = json.load(open(out / "report.json"))
    extra = {k: v for k, v in old.items() if k not in ("arm", "pooled", "ci", "per_area")}
    rep = report_of(y, np.load(out / "oof.npy"), area, block, fold, old.get("arm", name), extra)
    json.dump(rep, open(out / "report.json", "w"), indent=1)
    s = rep["pooled"]
    print(f"{name}: accuracy {s['accuracy']:.3f}, AUC per-fold mean {s['AUC_fold_mean']:.3f} "
          f"(95% CI {rep['ci']['AUC_fold_mean'][0]:.3f}-{rep['ci']['AUC_fold_mean'][1]:.3f}), pooled {s['AUC_pooled']:.3f}")


def main():
    arm = sys.argv[1]
    if arm == "rescore":
        for name in sys.argv[2:]:
            rescore(name)
        return
    rows, y, area, block, fold = task()
    out = OUT / f"bin_{arm}{TAG}"
    out.mkdir(parents=True, exist_ok=True)
    print({f: (int((y[area == f] == 0).sum()), int((y[area == f] == 1).sum())) for f in FOLDS},
          "fold sizes", np.bincount(fold[fold >= 0]).tolist(), flush=True)
    p, extra = run_lp(y, fold, block, arm) if arm in ("lp", "sar", "lpS", "sar2", "lpS2", "dpm", "lpD", "coh", "lpK") else run_ft(y, fold, area, out)
    rep = report_of(y, p, area, block, fold, arm, extra)
    np.save(out / "oof.npy", p)
    json.dump(rep, open(out / "report.json", "w"), indent=1)
    s = rep["pooled"]
    print(f"bin_{arm}{TAG}: accuracy {s['accuracy']:.3f} (95% CI {rep['ci']['accuracy'][0]:.3f}-{rep['ci']['accuracy'][1]:.3f}),"
          f" recall {s['recall']:.3f}, precision {s['precision']:.3f}, F1 {s['F1']:.3f}, AUC per-fold mean {s['AUC_fold_mean']:.3f} (pooled {s['AUC_pooled']:.3f});"
          f" TP {s['TP']} FN {s['FN']} FP {s['FP']} TN {s['TN']}")


if __name__ == "__main__":
    main()
