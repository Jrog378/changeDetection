"""POST HOC, descriptive (asked 2026-11-30): (1) SAR under the clouds, (2) does SAR see buildings. No model fitted.
    -> out/sar/clouded_buildings.png, out/sar/sar_vs_buildings.png, printed numbers"""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from common import table, FOLDS, D

rows, y, area = table(); y = np.asarray(y); dev = np.isin(area, FOLDS)
lab = np.array([r["label"] for r in rows])
cl = {int(r["idx"]): r for r in csv.DictReader(open(D / "cloud.csv"))}
cb = np.array([float(cl[i]["cloud_bldg_before"]) for i in range(len(rows))])
vb = np.array([float(r["valid_before"]) for r in rows])
bad = (cb > 0.5) | (vb < 0.5)
st = {k: np.array([float(r[k]) for r in csv.DictReader(open("out/sar/stacked.csv"))]) for k in ("dvh", "dvv", "vh_pre", "vv_pre")}
dpm = np.array([float(r["dpm_mean"]) for r in csv.DictReader(open(D / "dpm.csv"))])

print("== 1. SAR under clouds (development buildings; clouded/missing before n=%d, clear n=%d)" % ((dev & bad).sum(), (dev & ~bad).sum()))
for k, v in list(st.items()) + [("dpm", dpm)]:
    a, b = v[dev & bad], v[dev & ~bad]
    print(f"  {k:7s} clouded median {np.median(a):+.2f}  clear median {np.median(b):+.2f}   (no-damage only: clouded {np.median(v[dev&bad&(lab=='no damage')]):+.2f} clear {np.median(v[dev&~bad&(lab=='no damage')]):+.2f})")
m = dev & bad & np.isin(lab, ["no damage", "major damage", "destroyed"])
print("  damaged among clouded:", int(np.isin(lab[m], ["major damage", "destroyed"]).sum()), "| DPM per clouded damaged building:",
      [(int(i), lab[i][:5], round(float(dpm[i]), 2), round(float(st['dvh'][i]), 2)) for i in np.where(m & np.isin(lab, ["major damage", "destroyed"]))[0]])
print("  clouded no-damage DPM median", round(float(np.median(dpm[dev & bad & (lab == "no damage")])), 2))

# figure 1: clouded buildings, damaged first then a few intact
ids = list(np.where(dev & bad & np.isin(lab, ["major damage", "destroyed"]))[0]) + list(np.where(dev & bad & (lab == "no damage"))[0][:3]) + list(np.where(dev & bad & (lab == "minor damage"))[0][:1])
cbi, cai = (np.load(D / f"ctx_{d}.npy", mmap_mode="r") for d in ("before", "after"))
sb, sa = (np.load(D / f"sar_{d}.npy", mmap_mode="r") for d in ("before", "after"))
dp = np.load(D / "dpm_after.npy", mmap_mode="r"); t = np.load(D / "mask_target.npy", mmap_mode="r")
f, ax = plt.subplots(len(ids), 6, figsize=(16, 2.7 * len(ids)))
for r, i in enumerate(ids):
    vh_d = sa[i, 1].astype(float) - sb[i, 1].astype(float)
    panels = [(cbi[i][112:336, 112:336], "RGB before (cloud)", {}), (cai[i][112:336, 112:336], "RGB after", {}),
              (sb[i, 1].astype(float), "VH before", dict(cmap="gray", vmin=.2, vmax=.8)),
              (sa[i, 1].astype(float), "VH after", dict(cmap="gray", vmin=.2, vmax=.8)),
              (vh_d * 25, "VH change dB", dict(cmap="RdBu_r", vmin=-4, vmax=4)),
              (dp[i].astype(float), "NASA DPM", dict(cmap="Reds", vmin=0, vmax=1))]
    for c, (im, ti, kw) in enumerate(panels):
        ax[r, c].imshow(im, **kw); ax[r, c].contour(t[i], [0.5], colors="y", linewidths=1); ax[r, c].axis("off")
        ax[r, c].set_title(f"#{i} {lab[i]} | {ti}" if c == 0 else f"{ti}" + (f" ({st['dvh'][i]:+.1f})" if c == 4 else f" ({dpm[i]:.2f})" if c == 5 else ""), fontsize=8)
plt.tight_layout(); plt.savefig("out/sar/clouded_buildings.png", dpi=75); plt.close()

print("\n== 2. Does SAR see buildings? 10 m cells (20 x 20 px of 0.5 m) inside every development crop, pre-storm stack")
ma = np.load(D / "mask_all.npy", mmap_mode="r")
bf, vv, vh = [], [], []
for i in np.where(dev)[0][::2]:                       # every 2nd crop (overlapping windows)
    m = ma[i][2:222, 2:222].reshape(11, 20, 11, 20).mean((1, 3))
    s = sb[i][:, 2:222, 2:222].astype(np.float32).reshape(2, 11, 20, 11, 20).mean((2, 4)) * 25 - 25
    bf.append(m.ravel()); vv.append(s[0].ravel()); vh.append(s[1].ravel())
bf, vv, vh = map(np.concatenate, (bf, vv, vh))
land = vv > -18                                        # drop open water (very dark)
print(f"  cells {len(bf)}, land {land.sum()}")
for nm, x in (("VV", vv), ("VH", vh)):
    c = np.corrcoef(bf[land], x[land])[0, 1]
    sel = land & ((bf >= 0.5) | (bf == 0))
    print(f"  {nm}: corr with building share {c:+.3f}; AUC building-cell (>=50%) vs no-building land cell {roc_auc_score(bf[sel] >= 0.5, x[sel]):.3f};"
          f" median dB by share 0 / 0-0.25 / 0.25-0.5 / >0.5: " +
          " / ".join(f"{np.median(x[land & msk]):.1f}" for msk in (bf == 0, (bf > 0) & (bf <= .25), (bf > .25) & (bf <= .5), bf > .5)))
f, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, (nm, x) in zip(ax, (("VV", vv), ("VH", vh))):
    bins = np.linspace(0, 1, 11); mids = (bins[:-1] + bins[1:]) / 2
    med = [np.median(x[land & (bf >= lo) & (bf < hi + (hi == 1))]) for lo, hi in zip(bins[:-1], bins[1:])]
    a.hexbin(bf[land], x[land], gridsize=30, cmap="Greys", mincnt=1); a.plot(mids, med, "r-o", ms=4, label="median")
    a.set_xlabel("building share of 10 m cell (from 0.5 m outlines)"); a.set_ylabel(f"{nm} pre-storm (dB)"); a.legend(); a.set_title(f"Sentinel-1 {nm} vs buildings")
plt.tight_layout(); plt.savefig("out/sar/sar_vs_buildings.png", dpi=90)
