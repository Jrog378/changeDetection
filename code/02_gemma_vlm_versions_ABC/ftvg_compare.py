"""Fine-tuned ViT-g against its ViT-L twins and lp_LB (PLAN Amendment 23). Paired bootstrap over the development houses."""
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
L = Path("/Users/justin/School/experiments/ian_dino_layers"); sys.path.insert(0, str(L))
from common import table, FOLDS
rows, y, area = table(); y = np.asarray(y); area = np.asarray(area)
dev = np.where(np.isin(area, FOLDS) & (y < 4))[0]; yy = y[dev]
f4 = lambda a, b: f1_score(a, b, labels=[0, 1, 2, 3], average="macro", zero_division=0)
rng = np.random.default_rng(662); B = [rng.choice(len(dev), len(dev)) for _ in range(2000)]
prob = lambda n: np.nan_to_num(np.load(L / f"out/{n}/oof.npy"))[dev, :4]
keep = (yy == 0) | (yy >= 2)                                   # damaged (major + destroyed) vs intact; minor left out
def auc(p, s=None):
    idx = np.arange(len(dev)) if s is None else s
    k = keep[idx]; t = (yy[idx][k] >= 2); q = p[idx][k]; sc = (q[:, 2] + q[:, 3]) / q.sum(1)
    return roc_auc_score(t, sc)
print("n", len(dev))
for g, l in (("ft_vg", "ft"), ("ft_ES_vg", "ft_ES"), ("ft_vg", "lp_LB"), ("ft_ES_vg", "lp_LB")):
    if not (L / f"out/{g}/oof.npy").exists():
        print(g, "missing"); continue
    pa, pb = prob(g), prob(l); a, b = pa.argmax(1), pb.argmax(1)
    d = [f4(yy[s], a[s]) - f4(yy[s], b[s]) for s in B]
    da = [auc(pa, s) - auc(pb, s) for s in B]
    print(f"{g} {f4(yy, a):.3f}  {l} {f4(yy, b):.3f}  diff {f4(yy, a) - f4(yy, b):+.3f} {np.percentile(d, [2.5, 97.5]).round(3).tolist()}"
          f"  | AUC {auc(pa):.3f} vs {auc(pb):.3f} diff {auc(pa) - auc(pb):+.3f} {np.percentile(da, [2.5, 97.5]).round(3).tolist()}")
    for n, p in ((g, a), (l, b)):
        print(f"   {n:9s} F1 none/minor/major/destroyed {f1_score(yy, p, labels=[0, 1, 2, 3], average=None, zero_division=0).round(3).tolist()}"
              f"  per area {[round(f4(yy[area[dev] == f], p[area[dev] == f]), 3) for f in FOLDS]}")
