"""Joint table of the single HRC test read (PLAN Addendum 6): DINOv2 arms (out/test_results.json) + YOLO models
(Fall2026/runs/segment/yolo_cloud_test.json), pooled scores, bootstrap IoU CIs and paired IoU differences.
    /Users/justin/School/.venv/bin/python joint_test.py   -> out/joint_test.json
"""
import json
from pathlib import Path

import numpy as np

from hrc_dino import MSCFF, OUT, boot, pooled

d = json.load(open(OUT / "test_results.json"))
y = json.load(open("/Users/justin/School/Fall2026/runs/segment/yolo_cloud_test.json"))
te = d["test_images"]
C = {a: [d[a]["counts"][n] for n in te] for a in ("ft", "lp", "lpft", "lpft_lowlr", "dec_ft") if a in d}
C.update({k: [v["counts"][n] for n in te] for k, v in y.items()})
names = list(C)
res = {k: pooled(v) for k, v in C.items()}
covers = [n.split("_")[0] for n in te]
iou = {k: [] for k in names}
diff = {f"{a}_minus_{b}": [] for i, a in enumerate(names) for b in names[i + 1:]}
for s in boot(te, covers):
    v = {k: pooled([C[k][j] for j in s])["IoU"] for k in names}
    for k in names:
        iou[k].append(v[k])
    for k in diff:
        a, b = k.split("_minus_")
        diff[k].append(v[a] - v[b])
out = dict(pooled=res, MSCFF=MSCFF, iou_ci95={k: np.percentile(v, [2.5, 97.5]).round(4).tolist() for k, v in iou.items()},
           paired_iou_diff_ci95={k: dict(diff=round(res[k.split('_minus_')[0]]["IoU"] - res[k.split('_minus_')[1]]["IoU"], 4),
                                         ci95=np.percentile(v, [2.5, 97.5]).round(4).tolist()) for k, v in diff.items()},
           per_cover={k: {c: pooled([C[k][j] for j, cc in enumerate(covers) if cc == c])["IoU"] for c in sorted(set(covers))}
                      for k in names})
json.dump(out, open(OUT / "joint_test.json", "w"), indent=1)
print(f"{'model':22}{'OA':>8}{'recall':>8}{'prec':>8}{'IoU':>8}{'F1':>8}   IoU 95% CI")
for k in names:
    print(f"{k:22}" + "".join(f"{res[k][m]:8.4f}" for m in ("OA", "recall", "precision", "IoU", "F1")) + f"   {out['iou_ci95'][k]}")
print(f"{'MSCFF (paper)':22}" + "".join(f"{MSCFF[m]:8.4f}" for m in MSCFF))
