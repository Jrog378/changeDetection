"""Amendment 12: version B s1b combined with the DINOv2 probe (lp_LB). Run after all three folds are scored.
    /Users/justin/School/.venv/bin/python src/combine.py   -> out/combine.json
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

HERE = Path(__file__).resolve().parents[1]
L = Path("/Users/justin/School/experiments/ian_dino_layers")
sys.path.insert(0, str(L))
from common import table, FOLDS  # noqa: E402

rows, y, area = table(); y = np.asarray(y); area = np.asarray(area)
P = np.full((len(rows), 4), np.nan)
for a in FOLDS:
    for k, v in json.load(open(HERE / f"out/vlmB_s1b/fold_{a}/probs.json")).items():
        P[int(k)] = v
ids = np.where(np.isin(area, FOLDS) & (y < 4))[0]
assert not np.isnan(P[ids]).any(), "a fold is missing"
yy, ar, B = y[ids], area[ids], P[ids]
A = np.nan_to_num(np.load(L / "out/lp_LB/oof.npy"))[ids, :4]
A = A / A.sum(1, keepdims=True); B = B / B.sum(1, keepdims=True)
lg = lambda p: np.log(np.clip(p, 1e-6, 1))
X = np.hstack([lg(A), lg(B)])
S = np.zeros_like(A)
for a in FOLDS:
    tr, te = ar != a, ar == a
    m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(X[tr], yy[tr])
    S[np.ix_(te, m.classes_)] = m.predict_proba(X[te])
arms = {"lp_LB": A, "vlmB_s1b": B, "AVG": (A + B) / 2, "STACK": S}
f4 = lambda t, p: f1_score(t, p.argmax(1), labels=[0, 1, 2, 3], average="macro", zero_division=0)
AUCS = {"damaged vs intact": ([0, 2, 3], [2, 3], lambda p: p[:, 2:].sum(1) / p[:, [0, 2, 3]].sum(1)),
        "any damage vs none": ([0, 1, 2, 3], [1, 2, 3], lambda p: 1 - p[:, 0]),
        "major vs minor": ([1, 2], [2], lambda p: p[:, 2] / (p[:, 1] + p[:, 2] + 1e-12)),
        "major+destroyed vs minor": ([1, 2, 3], [2, 3], lambda p: p[:, 2:].sum(1) / (p[:, 1:].sum(1) + 1e-12)),
        "destroyed vs major": ([2, 3], [3], lambda p: p[:, 3] / (p[:, 2:].sum(1) + 1e-12))}


def auc(k, t, p):
    keep, pos, s = AUCS[k]; m = np.isin(t, keep); u = np.isin(t[m], pos)
    return float("nan") if u.all() or not u.any() else roc_auc_score(u, s(p[m]))


M = {"macroF1": f4, **{k: (lambda t, p, k=k: auc(k, t, p)) for k in AUCS}}
rng = np.random.default_rng(662)
boots = [rng.choice(len(ids), len(ids)) for _ in range(2000)]
rep = {n: {k: round(float(fn(yy, p)), 4) for k, fn in M.items()} for n, p in arms.items()}
for n in arms:
    rep[n]["macroF1_by_area"] = {a: round(float(f4(yy[ar == a], arms[n][ar == a])), 4) for a in FOLDS}
for n in ("vlmB_s1b", "AVG", "STACK"):
    rep[n]["minus_lp_LB"] = {}
    for k, fn in M.items():
        d = [fn(yy[s], arms[n][s]) - fn(yy[s], A[s]) for s in boots]
        rep[n]["minus_lp_LB"][k] = dict(diff=round(float(fn(yy, arms[n]) - fn(yy, A)), 4),
                                        ci95=np.nanpercentile(d, [2.5, 97.5]).round(4).tolist())
json.dump(rep, open(HERE / "out/combine.json", "w"), indent=1)
print(f"{'':26s}" + "".join(f"{n:>10s}" for n in arms))
for k in M:
    print(f"{k:26s}" + "".join(f"{rep[n][k]:10.3f}" for n in arms))
for a in FOLDS:
    print(f"{'macroF1 ' + a:26s}" + "".join(f"{rep[n]['macroF1_by_area'][a]:10.3f}" for n in arms))
for n in ("vlmB_s1b", "AVG", "STACK"):
    print(f"\n{n} minus lp_LB")
    for k, v in rep[n]["minus_lp_LB"].items():
        print(f"  {k:26s} {v['diff']:+.3f}  {v['ci95']}")
