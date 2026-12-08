"""Pair-grid plots of the Canny threshold sweep: low threshold down the rows, high threshold across the columns.

    /Users/justin/School/.venv/bin/python -I plot_canny_pairs.py [--example barren_1]

  Fall2026/plots/canny_pairs_<image>.png   edge map of one development image for every (low, high) window
  Fall2026/plots/canny_pairs_density.png   mean edge density over the 120 development images per window:
                                           clear sky | inside cloud | clear / cloud (how much better edges separate them)
Reads out/canny_edge_density.csv from canny_sweep.py (run that first). 255 stands in for 250 on the grid.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script's folder from the path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from canny_sweep import GRID, OUT, PLOTS, dev_images, load, windows

SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
LOWS, HIGHS = GRID[:-1], GRID[1:]          # rows: 0..225, columns: 25..255


def maxpool(e, k=4):
    """Shrink a binary edge map by taking the max of each k x k block, so thin edges survive at thumbnail size."""
    h, w = e.shape[0] // k * k, e.shape[1] // k * k
    return e[:h, :w].reshape(h // k, k, w // k, k).max(axis=(1, 3))


def pair_edges(name):
    grey, cloud = load(name)
    pairs = {(lo, hi) for ws in windows().values() for lo, hi in ws}
    n = len(LOWS)
    fig, axes = plt.subplots(n, n, figsize=(n * 2.1, n * 1.35), facecolor=SURFACE)
    for r, lo in enumerate(LOWS):
        for c, hi in enumerate(HIGHS):
            ax = axes[r, c]
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if (lo, hi) in pairs:
                ax.imshow(maxpool(cv2.Canny(grey, lo, hi)), cmap="gray_r", interpolation="nearest")
                ax.set_title(f"{lo}-{hi}", fontsize=7, color=INK2, pad=2)
            if c == 0:
                ax.set_ylabel(f"low {lo}", fontsize=8, color=INK)
            if r == 0:
                ax.set_title(f"high {hi}\n{lo}-{hi}" if (lo, hi) in pairs else f"high {hi}", fontsize=8, color=INK, pad=2)
    # the empty lower triangle holds the image and its expert cloud mask
    big = fig.add_axes([0.04, 0.05, 0.36, 0.36])
    big.imshow(grey, cmap="gray")
    big.contour(cloud, levels=[0.5], colors="#eb6834", linewidths=0.8)
    big.set_title(f"{name}: grey, expert cloud outline (orange)", fontsize=9, color=INK)
    big.axis("off")
    fig.suptitle(f"Canny edges for every threshold pair (low ↓, high →), {name}", x=0.02, ha="left",
                 fontsize=13, fontweight="bold", color=INK)
    fig.subplots_adjust(left=0.03, right=0.995, top=0.93, bottom=0.01, wspace=0.05, hspace=0.25)
    path = PLOTS / f"canny_pairs_{name}.png"
    fig.savefig(path, dpi=120, facecolor=SURFACE)
    plt.close(fig)
    return path


def pair_density():
    df = pd.read_csv(OUT / "canny_edge_density.csv")
    m = df.groupby(["low", "high"])[["edge_clear", "edge_cloud"]].mean()
    m["ratio"] = m.edge_clear / m.edge_cloud
    panels = [("edge_clear", "Edge pixels in clear sky (share)", "Blues", "{:.3f}"),
              ("edge_cloud", "Edge pixels inside cloud (share)", "Blues", "{:.3f}"),
              ("ratio", "Clear ÷ cloud (higher = edges separate them better)", "Blues", "{:.1f}")]
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.4), facecolor=SURFACE)
    for ax, (col, title, cmap, fmt) in zip(axes, panels):
        grid = np.full((len(LOWS), len(HIGHS)), np.nan)
        for (lo, hi), v in m[col].items():
            grid[LOWS.index(lo), HIGHS.index(hi)] = v
        im = ax.imshow(grid, cmap=cmap, aspect="auto")
        for r in range(len(LOWS)):
            for c in range(len(HIGHS)):
                if not np.isnan(grid[r, c]):
                    v = grid[r, c]
                    dark = (v - np.nanmin(grid)) / (np.nanmax(grid) - np.nanmin(grid)) > 0.6
                    ax.text(c, r, fmt.format(v), ha="center", va="center", fontsize=7.5,
                            color="#ffffff" if dark else INK)
        ax.set_xticks(range(len(HIGHS)), HIGHS, fontsize=8)
        ax.set_yticks(range(len(LOWS)), LOWS, fontsize=8)
        ax.set_xlabel("High threshold", color=INK2)
        ax.set_ylabel("Low threshold", color=INK2)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
        ax.tick_params(length=0, colors=INK2)
        for s in ax.spines.values():
            s.set_visible(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).outline.set_visible(False)
    fig.suptitle("Canny threshold pairs on HRC_WHU: mean over the 120 development images", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 0.01, "Each cell is one (low, high) window; blank cells are low ≥ high or width above 225. "
             "255 stands in for 250. Cloud/clear from the expert masks; the 30 test images are not used.",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    path = PLOTS / "canny_pairs_density.png"
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--example", default="barren_1")
    a = ap.parse_args()
    assert a.example in dev_images(), "the example must be a development image"
    print(pair_edges(a.example))
    print(pair_density())
