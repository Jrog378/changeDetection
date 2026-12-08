"""DINOv3 ViT-L probes against DINOv2 ViT-L and ViT-g (PLAN Amendment 22). Paired bootstrap over the development houses."""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
L = Path("/Users/justin/School/experiments/ian_dino_layers"); sys.path.insert(0, str(L))
from common import table, FOLDS
rows, y, area = table(); y = np.asarray(y)
dev = np.where(np.isin(area, FOLDS) & (y < 4))[0]; yy = y[dev]
f4 = lambda a, b: f1_score(a, b, labels=[0, 1, 2, 3], average="macro", zero_division=0)
rng = np.random.default_rng(662); B = [rng.choice(len(dev), len(dev)) for _ in range(2000)]
P = lambda n: np.nan_to_num(np.load(L / f"out/{n}/oof.npy"))[dev, :4].argmax(1)
print("n", len(dev))
for g, l in (("lp_v3", "lp"), ("lp_LB_v3", "lp_LB"), ("lp_vg", "lp_v3"), ("lp_LB_vg", "lp_LB_v3")):
    a, b = P(g), P(l); d = [f4(yy[s], a[s]) - f4(yy[s], b[s]) for s in B]
    print(f"{g} {f4(yy, a):.3f}  {l} {f4(yy, b):.3f}  diff {f4(yy, a) - f4(yy, b):+.3f} {np.percentile(d, [2.5, 97.5]).round(3).tolist()}")
    for n, p in ((g, a), (l, b)):
        print(f"   {n:9s} F1 none/minor/major/destroyed {f1_score(yy, p, labels=[0, 1, 2, 3], average=None, zero_division=0).round(3).tolist()}"
              f"  per area {[round(f4(yy[area[dev] == f], p[area[dev] == f]), 3) for f in FOLDS]}")
    print("   chosen C", {k: v["C"] for k, v in json.load(open(L / f"out/{g}/report.json"))["chosen"].items()})
