"""Line plot of the kernel-size sweep: clear/cloud separation vs ksize, one line per sigma, panels lambda x gamma.

    /Users/justin/School/.venv/bin/python -I plot_ksize_lines.py --image barren_1
"""
import argparse
import itertools
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = "/Users/justin/School/experiments/gabor/out"
PLOTS = "/Users/justin/School/Fall2026/plots"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
BLUES = ["#c6dbf2", "#9ec4ea", "#6fa6de", "#3f87d0", "#2a6fbd", "#1f5699", "#163d6e"]  # sigma 1 (light) -> 8 (dark)
PICKS = {(4, 1.0): [(2, 9, "fast"), (3, 19, "recommended"), (4, 25, "best value")]}

ap = argparse.ArgumentParser()
ap.add_argument("--image", default="barren_1")
a = ap.parse_args()
df = pd.read_csv(f"{OUT}/gabor_ksize_{a.image}.csv")
sigmas = sorted(df.sigma.unique())
fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, facecolor=SURFACE)
for (r, lam), (c, gam) in itertools.product(enumerate([4, 8]), enumerate([0.5, 1.0])):
    ax = axes[r, c]
    ax.set_facecolor(SURFACE)
    d = df[(df.wavelength == lam) & (df.gamma == gam)]
    lo_, hi_ = d.ratio.min(), d.ratio.max()
    gap, placed = (hi_ - lo_) * 0.045, []
    ends = sorted((d[d.sigma == s].sort_values("ksize").ratio.iloc[-1], s) for s in sigmas)
    for val, sig in ends:  # nudge end labels apart
        placed.append(max(val, placed[-1] + gap) if placed else val)
    ylab = {sig: y for (val, sig), y in zip(ends, placed)}
    for sig, col in zip(sigmas, BLUES):
        e = d[d.sigma == sig].sort_values("ksize")
        ax.plot(e.ksize, e.ratio, color=col, lw=2, label=f"σ = {sig}")
        rule = 2 * math.ceil(3 * sig / gam) + 1
        if rule in set(e.ksize):
            ax.plot(rule, e[e.ksize == rule].ratio.iloc[0], marker="|", ms=11, mew=2, color=INK, zorder=4)
        ax.annotate(f"σ {sig}", (e.ksize.iloc[-1], e.ratio.iloc[-1]), xytext=(e.ksize.iloc[-1] + 1.5, ylab[sig]),
                    textcoords="data", va="center", fontsize=8, color=INK2)
    for i, (sig, ks, tag) in enumerate(PICKS.get((lam, gam), [])):
        y = d[(d.sigma == sig) & (d.ksize == ks)].ratio.iloc[0]
        ax.plot(ks, y, marker="o", ms=9, mfc="none", mec="#eb6834", mew=2, zorder=5)
        ax.annotate(f"{tag}: σ {sig}, ksize {ks} → {y:.2f}", (ks, y), xytext=(48, 3.55 - 0.38 * i), textcoords="data",
                    fontsize=8.5, color=INK, va="center",
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkA=2, shrinkB=5))
    ax.set_title(f"λ = {lam} px, γ = {gam}", loc="left", fontsize=11, fontweight="bold", color=INK)
    ax.set_xlim(1, 82)
    ax.grid(axis="y", color=GRID)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, colors=INK2)
    if c == 0:
        ax.set_ylabel("Clear ÷ cloud energy", color=INK2)
    if r == 1:
        ax.set_xlabel("Kernel size (px, odd)", color=INK2)
h, l = axes[0, 0].get_legend_handles_labels()
h += [plt.Line2D([], [], marker="|", ms=11, mew=2, color=INK, ls=""),
      plt.Line2D([], [], marker="o", ms=9, mfc="none", mec="#eb6834", mew=2, ls="")]
l += ["rule of thumb 2·⌈3σ/γ⌉+1", "recommended settings"]
fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.05, 0.955), ncol=9, frameon=False, fontsize=9)
fig.suptitle(f"Gabor separation vs kernel size, image {a.image} (max over 12 angles)", x=0.05, y=0.995, ha="left",
             fontsize=13, fontweight="bold", color=INK)
fig.text(0.05, 0.005, "Each line climbs until the kernel holds the whole envelope (black tick); for σ ≥ 3 it then goes "
         "flat, while small σ (1-2) slowly declines with oversized kernels.\nλ = 8 with tiny kernels (left edge) is not "
         "a real Gabor response.", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0.02, 0.02, 1, 0.93))
path = f"{PLOTS}/gabor_ksize_lines_{a.image}.png"
fig.savefig(path, dpi=150, facecolor=SURFACE)
print(path)
