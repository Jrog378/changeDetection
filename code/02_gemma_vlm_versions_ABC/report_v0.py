"""Collect out-of-fold VLM probabilities and compare with the DINO models (PLAN.md 'Evaluation').
    /Users/justin/School/.venv/bin/python src/report.py   -> out/report.json, printed table
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score, confusion_matrix

HERE = Path(__file__).resolve().parents[1]
L = Path("/Users/justin/School/experiments/ian_dino_layers")
sys.path.insert(0, str(L))
from common import table, FOLDS  # noqa: E402

rows, y, area = table()
y = np.asarray(y)
dev = np.array([i for i in range(len(rows)) if area[i] in FOLDS and y[i] < 4])
f4 = lambda a, b: f1_score(a, b, labels=[0, 1, 2, 3], average="macro", zero_division=0)
rng = np.random.default_rng(662)
boots = [rng.choice(len(dev), len(dev)) for _ in range(2000)]


def arm(name):
    P = np.full((len(rows), 4), np.nan)
    for a in FOLDS:
        f = HERE / f"out/{name}/fold_{a}/probs.json"
        if not f.exists():
            return None
        for k, v in json.load(open(f)).items():
            P[int(k)] = v
    return P[dev] if not np.isnan(P[dev]).any() else None


arms = {k: arm(k) for k in ("vlm0", "vlmA", "vlmB")}
arms = {k: v for k, v in arms.items() if v is not None}
for k in ("lp_LB", "ft_ES"):
    arms[k] = np.nan_to_num(np.load(L / f"out/{k}/oof.npy"))[dev, :4]
yy = y[dev]
rep = {}
for k, p in arms.items():
    pr = p.argmax(1)
    b = np.isin(yy, [0, 2, 3])
    rep[k] = dict(macroF1_4=round(f4(yy, pr), 4),
                  ci95=np.percentile([f4(yy[s], pr[s]) for s in boots], [2.5, 97.5]).round(4).tolist(),
                  acc=round(accuracy_score(yy, pr), 4),
                  f1_by_class=f1_score(yy, pr, labels=[0, 1, 2, 3], average=None, zero_division=0).round(3).tolist(),
                  auc_damaged=round(roc_auc_score((yy[b] >= 2), p[b, 2:].sum(1) / p[b].sum(1)), 4),
                  confusion=confusion_matrix(yy, pr, labels=[0, 1, 2, 3]).tolist())
for k in [a for a in arms if a.startswith("vlm")]:
    pk = arms[k].argmax(1)
    for ref in ("lp_LB", "ft_ES"):
        pr = arms[ref].argmax(1)
        d = [f4(yy[s], pk[s]) - f4(yy[s], pr[s]) for s in boots]
        rep[k][f"minus_{ref}"] = dict(diff=round(f4(yy, pk) - f4(yy, pr), 4),
                                      ci95=np.percentile(d, [2.5, 97.5]).round(4).tolist())
json.dump(rep, open(HERE / "out/report.json", "w"), indent=1)
print(f"{'arm':8s} {'macroF1':>8s} {'95% CI':>18s} {'acc':>6s} {'AUC dmg':>8s}  F1 none/minor/major/destroyed")
for k, r in rep.items():
    print(f"{k:8s} {r['macroF1_4']:8.3f} {str(r['ci95']):>18s} {r['acc']:6.3f} {r['auc_damaged']:8.3f}  {r['f1_by_class']}")
for k in [a for a in rep if a.startswith("vlm")]:
    print(k, {x: rep[k][x] for x in rep[k] if x.startswith("minus")})
