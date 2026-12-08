"""Where are the errors? Missed / false cloud pixels by distance to the expert cloud boundary, 20 val images only."""
import json, sys
import numpy as np, torch
from scipy import ndimage
sys.path.insert(0, "/Users/justin/School/experiments/hrc_dinov2")
import hrc_dino as h

run = sys.argv[1] if len(sys.argv) > 1 else "lpft_lowlr"
cfg = json.load(open(h.OUT / run / "config.json"))
h.PREC["dtype"] = h.AMP[cfg.get("amp", "fp32")]
m = h.Seg(cfg.get("head", "linear")); m.load_state_dict(torch.load(h.OUT / run / "best.pt", map_location="cpu")["state"]); m.to(h.DEV).eval()
_, val, _ = h.split()
bins = [0, 2, 4, 8, 16, 32, 10**9]
fn = np.zeros(len(bins) - 1); fp = np.zeros(len(bins) - 1); px = np.zeros(len(bins) - 1)
for n in val:
    im, gt = h.load(n)
    pred = h.predict(m, im) >= 0.5
    edge = gt ^ ndimage.binary_erosion(gt)  # boundary pixels of the expert mask
    d = ndimage.distance_transform_edt(~edge) if edge.any() else np.full(gt.shape, 1e9)
    k = np.digitize(d, bins) - 1
    for i in range(len(bins) - 1):
        s = k == i
        fn[i] += (~pred & gt & s).sum(); fp[i] += (pred & ~gt & s).sum(); px[i] += s.sum()
lab = ["0-2", "2-4", "4-8", "8-16", "16-32", ">32"]
print(f"{run}: errors by distance (px) from the expert cloud boundary, 20 val images")
print(f"{'dist':>6} {'pixels%':>8} {'missed%':>8} {'false%':>8} {'missed k':>9} {'false k':>8}")
for i, l in enumerate(lab):
    print(f"{l:>6} {100*px[i]/px.sum():8.1f} {100*fn[i]/fn.sum():8.1f} {100*fp[i]/fp.sum():8.1f} {fn[i]/1e3:9.1f} {fp[i]/1e3:8.1f}")
print(f"{'total':>6} {'':8} {'':8} {'':8} {fn.sum()/1e3:9.1f} {fp.sum()/1e3:8.1f}")
w = sum(px[:4]) / px.sum()
print(f"within 16 px: {100*w:.1f}% of pixels hold {100*fn[:4].sum()/fn.sum():.0f}% of missed and {100*fp[:4].sum()/fp.sum():.0f}% of false cloud")
