"""GGS 662 paper figures: a results panel plot and a panel map. Dev areas only (Boone, LCSO, TFD); DIRT stays sealed.

Inputs: out-of-fold predictions already saved by the experiments (nothing is retrained).
  DINOv2 ViT-L + linear classifier: experiments/ian_dino_layers/out/lp_LB/oof.npy
  DINOv2 ViT-g + linear classifier: experiments/ian_dino_layers/out/lp_LB_vg/oof.npy
  Gemma 4 31B (Version C):           Fall2026/changeDetection/out/vlm31_V/fold_*/probs.json
Outputs: Fall2026/changeDetection/figures/paper/fig_results_panel.png, fig_map_panel.png
"""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import f1_score, confusion_matrix
import rasterio
plt.rcParams.update({"font.size": 15, "axes.titlesize": 15, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 13})
from rasterio.windows import from_bounds
from rasterio.enums import Resampling

ROOT = Path("/Users/justin/school")
EXP = ROOT / "experiments/ian_dino_layers"
CD = ROOT / "Fall2026/changeDetection"
OUT = CD / "figures/paper"; OUT.mkdir(parents=True, exist_ok=True)
AREAS = ["Boone", "LCSO", "TFD"]
CLS = ["no damage", "minor damage", "major damage", "destroyed"]
SHORT = ["None", "Minor", "Major", "Destroyed"]
COL = ["#2c7bb6", "#fdae61", "#d7191c", "#5e0b0b"]
SEED, NBOOT = 662, 2000

b = pd.read_csv(EXP / "data/buildings.csv")
b = b[b.fold.isin(AREAS) & b.label.isin(CLS)].copy()          # DIRT ("test") and unlabeled rows excluded
b["y"] = b.label.map(CLS.index)

def oof(name):
    p = np.load(EXP / "out" / name / "oof.npy")[b.idx.values, :4]
    return p.argmax(1)

def gemma31():
    p = {}
    for f in AREAS:
        p.update(json.load(open(CD / f"out/vlm31_V/fold_{f}/probs.json")))
    return np.array([int(np.argmax(p[str(i)])) for i in b.idx.values])

MODELS = {"DINOv2 ViT-L + linear": oof("lp_LB"), "DINOv2 ViT-g + linear": oof("lp_LB_vg"), "Gemma 4 31B (C)": gemma31()}
MCOL = ["#4d4d4d", "#9e9e9e", "#e6ab02"]
y = b.y.values
mf1 = lambda t, p: f1_score(t, p, labels=range(4), average="macro", zero_division=0)

def boot_ci(t, p):
    rng = np.random.default_rng(SEED); n = len(t)
    s = [mf1(t[i], p[i]) for i in (rng.integers(0, n, n) for _ in range(NBOOT))]
    return np.percentile(s, [2.5, 97.5])

# ---------------------------------------------------------------- Figure: results panel
rows = []
for m, p in MODELS.items():
    for a in AREAS + ["All three"]:
        k = np.ones(len(y), bool) if a == "All three" else (b.fold.values == a)
        lo, hi = boot_ci(y[k], p[k])
        rows.append(dict(model=m, area=a, f1=mf1(y[k], p[k]), lo=lo, hi=hi))
res = pd.DataFrame(rows); res.to_csv(OUT / "fig_results_panel_numbers.csv", index=False)
print(res.round(3).to_string(index=False))

fig, ax = plt.subplots(2, 2, figsize=(12, 9.5))
# (a) macro-F1 by held-out area
a0 = ax[0, 0]; groups = AREAS + ["All three"]; w = 0.26
for j, m in enumerate(MODELS):
    r = res[res.model == m].set_index("area").loc[groups]
    x = np.arange(len(groups)) + (j - 1) * w
    a0.bar(x, r.f1, w, color=MCOL[j], label=m, edgecolor="black", linewidth=0.4)
    a0.errorbar(x, r.f1, yerr=[r.f1 - r.lo, r.hi - r.f1], fmt="none", ecolor="black", capsize=2, lw=0.8)
a0.set_xticks(range(len(groups)), [f"{g}\n(n={int((b.fold == g).sum()) if g in AREAS else len(b)})" for g in groups])
a0.set_ylabel("Four-class macro-F1"); a0.set_ylim(0, 1); a0.legend(frameon=False, loc="upper left")
a0.set_title("(a) Macro-F1 by held-out area, 95% CI", loc="left", fontsize=15)
# (b) per-class F1, all three areas
a1 = ax[0, 1]
for j, (m, p) in enumerate(MODELS.items()):
    f = f1_score(y, p, labels=range(4), average=None, zero_division=0)
    a1.bar(np.arange(4) + (j - 1) * w, f, w, color=MCOL[j], label=m, edgecolor="black", linewidth=0.4)
a1.set_xticks(range(4), [f"{s}\n(n={int((y == i).sum())})" for i, s in enumerate(SHORT)])
a1.set_ylabel("F1 (all three areas)"); a1.set_ylim(0, 1)
a1.set_title("(b) F1 by damage class", loc="left", fontsize=15)
# (c, d) confusion matrices, row-normalised
for axx, m, lab in [(ax[1, 0], "DINOv2 ViT-L + linear", "(c)"), (ax[1, 1], "Gemma 4 31B (C)", "(d)")]:
    cm = confusion_matrix(y, MODELS[m], labels=range(4)); rn = cm / cm.sum(1, keepdims=True)
    axx.imshow(rn, cmap="Greys", vmin=0, vmax=1)
    for i in range(4):
        for k in range(4):
            axx.text(k, i, f"{cm[i, k]}\n{rn[i, k]:.0%}", ha="center", va="center", fontsize=13,
                     color="white" if rn[i, k] > 0.55 else "black")
    axx.set_xticks(range(4), SHORT); axx.set_yticks(range(4), SHORT)
    axx.set_xlabel("Predicted"); axx.set_ylabel("True (CRASAR-U-DROIDs)")
    axx.set_title(f"{lab} {m}, all three areas", loc="left", fontsize=15)
fig.tight_layout(); fig.savefig(OUT / "fig_results_panel.png", dpi=300); fig.savefig(OUT / "fig_results_panel.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Figure: panel map
after = sorted(glob.glob(str(ROOT / "data/Maxar/after/*-visual.tif")))

def basemap(axx, x0, y0, x1, y1):
    for f in after:
        with rasterio.open(f) as src:
            l, bt, r, t = src.bounds
            if r < x0 or l > x1 or t < y0 or bt > y1: continue
            win = from_bounds(max(x0, l), max(y0, bt), min(x1, r), min(y1, t), src.transform)
            sc = max(1, int(max(win.width, win.height) / 1800))
            im = src.read([1, 2, 3], window=win, out_shape=(3, max(1, int(win.height / sc)), max(1, int(win.width / sc))),
                          resampling=Resampling.average, boundless=False)
            if im.size == 0 or im.max() == 0: continue
            wb = rasterio.windows.bounds(win, src.transform)
            axx.imshow(np.moveaxis(im, 0, -1), extent=(wb[0], wb[2], wb[1], wb[3]), zorder=0)

cols = [("Ground truth", y), ("DINOv2 ViT-L + linear", MODELS["DINOv2 ViT-L + linear"]), ("Gemma 4 31B (C)", MODELS["Gemma 4 31B (C)"])]
fig, ax = plt.subplots(3, 3, figsize=(13, 13))
for r, a in enumerate(AREAS):
    k = b.fold.values == a; xs, ys = b.cx.values[k], b.cy.values[k]
    pad = 60; x0, x1, y0, y1 = xs.min() - pad, xs.max() + pad, ys.min() - pad, ys.max() + pad
    span = max(x1 - x0, y1 - y0); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0, x1, y0, y1 = cx - span / 2, cx + span / 2, cy - span / 2, cy + span / 2
    for c, (title, lab) in enumerate(cols):
        axx = ax[r, c]; basemap(axx, x0, y0, x1, y1)
        axx.add_patch(plt.Rectangle((x0, y0), span, span, color='white', alpha=0.25, zorder=1))
        axx.scatter(xs, ys, c=[COL[v] for v in lab[k]], s=22, edgecolor="white", linewidth=0.4, zorder=2)
        if c > 0:
            wrong = lab[k] != y[k]
            axx.scatter(xs[wrong], ys[wrong], s=55, facecolor="none", edgecolor="black", linewidth=0.7, zorder=3)
            axx.text(0.02, 0.02, f"macro-F1 {mf1(y[k], lab[k]):.3f}", transform=axx.transAxes, fontsize=14,
                     bbox=dict(fc="white", ec="none", alpha=0.85), zorder=4)
        axx.set_xlim(x0, x1); axx.set_ylim(y0, y1); axx.set_xticks([]); axx.set_yticks([]); axx.set_aspect("equal")
        if r == 0: axx.set_title(title, fontsize=17)
        if c == 0: axx.set_ylabel(f"{a} (n={k.sum()})", fontsize=17)
    # scale bar (200 m) on the first column
    ax[r, 0].plot([x0 + 0.06 * span, x0 + 0.06 * span + 200], [y1 - 0.06 * span] * 2, color="black", lw=3, zorder=4)
    ax[r, 0].text(x0 + 0.06 * span + 100, y1 - 0.11 * span, "200 m", ha="center", fontsize=13, zorder=4,
                  bbox=dict(fc="white", ec="none", alpha=0.8))
handles = [Line2D([], [], marker="o", ls="", color=COL[i], markeredgecolor="white", markersize=8, label=SHORT[i]) for i in range(4)]
handles.append(Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor="black", markersize=10, label="Misclassified"))
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=16)
fig.suptitle("Hurricane Ian building damage, Fort Myers Beach: labels vs held-out predictions\n"
             "Maxar post-event imagery (2022-09-30), EPSG:32617; each area predicted by a model trained on the other two",
             fontsize=16)
fig.tight_layout(rect=(0, 0.04, 1, 0.965)); fig.savefig(OUT / "fig_map_panel.png", dpi=300); plt.close(fig)
print("saved", OUT)
