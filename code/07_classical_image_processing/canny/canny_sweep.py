"""Canny edge sweep over hysteresis-threshold windows (low, high) on HRC_WHU's 120 development images.

    /Users/justin/School/.venv/bin/python -I canny_sweep.py            # all windows, all 120 dev images
    /Users/justin/School/.venv/bin/python -I canny_sweep.py --list     # just print the windows

Windows (low, high) on the 0-255 grey scale:
  grid = 0, 25, 50, ..., 225, 255 (the last step is 30 so every width's last window ends at 255)
  width 25    : every pair of neighbouring grid points    0-25, 25-50, ..., 200-225, 225-255
  width 50    : every pair two grid points apart          0-50, 25-75, ..., 175-225, 200-255
  width 75    : three apart                               0-75, 25-100, ..., 150-225, 175-255
  width 100   : four apart                                0-100, 25-125, ..., 125-225, 150-255
  width 125   : five apart                                0-125, 25-150, ..., 100-225, 125-255
  ... up to
  width 225   : nine apart                                0-225, 25-255
  i.e. every pair of grid points with width 25 to 225 (k = 1..9 grid steps), 54 windows; 255 stands in for 250, so
  windows ending at 255 are 5 wider than their label. Every width slides in steps of 25.
Canny: OpenCV, greyscale (BT.601), 3x3 Sobel, L1 gradient. Per image and window it records the share of pixels that are
edges overall, inside the expert cloud mask and in clear sky. The 30 test images are never read.
Outputs: out/canny_edge_density.csv and Fall2026/plots/canny_windows_<image>.png (edge maps of one image).
"""
import argparse
import math
import re
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

HRC = Path("/Users/justin/School/data/HRC_WHU/data")
OUT = Path("/Users/justin/School/experiments/canny/out")
PLOTS = Path("/Users/justin/School/Fall2026/plots")
GRID = [0, 25, 50, 75, 100, 125, 150, 175, 200, 225, 255]


def windows():
    """Width 25k: every pair of grid points k apart (k = 1..9, widths 25-225), sliding in steps of 25."""
    return {f"width {25 * k}": [(GRID[i], GRID[i + k]) for i in range(len(GRID) - k)] for k in range(1, 10)}


def dev_images():
    """The authors' 120 training images (the 30 test images are not returned)."""
    txt = (HRC / "List of training and test data.txt").read_text()
    train = txt.split("training data (120 images):")[1].split("test data (30 images):")[0]
    names = [n[:-4] for n in re.findall(r"^\s*(\w+_\d+\.tif)\s*$", train, re.M)]
    assert len(names) == 120
    return names


def load(name):
    rgb = np.array(Image.open(HRC / "HRC_WHU" / f"{name}.tif").convert("RGB"))
    cloud = np.array(Image.open(HRC / "HRC_WHU" / f"{name}_ReferenceMask.tif")) > 127
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cloud


def sweep(names, wins, save_dir=None):
    rows = []
    for name in names:
        grey, cloud = load(name)
        for family, ws in wins.items():
            for lo, hi in ws:
                raw = cv2.Canny(grey, lo, hi)
                if save_dir:  # full-resolution edge map: white edges on black, one folder per (low, high) pair
                    d = save_dir / f"{lo:03d}-{hi:03d}"
                    d.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(d / f"{name}.png"), raw, [cv2.IMWRITE_PNG_COMPRESSION, 9])
                e = raw > 0
                rows.append(dict(image=name, cover=name.split("_")[0], width=int(family.split()[1]), low=lo, high=hi,
                                 edge_all=e.mean(),
                                 edge_cloud=e[cloud].mean() if cloud.any() else np.nan,
                                 edge_clear=e[~cloud].mean() if (~cloud).any() else np.nan))
    return pd.DataFrame(rows)


def montage(name, wins):
    grey, _ = load(name)
    flat = [(f, lo, hi) for f, ws in wins.items() for lo, hi in ws]
    cols = 10
    rows = math.ceil((len(flat) + 1) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 1.55), facecolor="#fcfcfb")
    axes = axes.ravel()
    axes[0].imshow(grey, cmap="gray")
    axes[0].set_title(f"{name} (grey)", fontsize=8)
    for ax, (f, lo, hi) in zip(axes[1:], flat):
        ax.imshow(cv2.Canny(grey, lo, hi), cmap="gray_r")
        ax.set_title(f"{f}: {lo}-{hi}", fontsize=8)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    PLOTS.mkdir(parents=True, exist_ok=True)
    path = PLOTS / f"canny_windows_{name}.png"
    fig.savefig(path, dpi=130, facecolor="#fcfcfb")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="print the windows and stop")
    ap.add_argument("--example", default="barren_1", help="development image for the edge-map montage")
    ap.add_argument("--save-edges", action="store_true", help="write every edge map to Fall2026/plots/canny_edges/")
    ap.add_argument("--only", nargs="*", help="restrict to these development images (e.g. for a size test)")
    a = ap.parse_args()
    wins = windows()
    for f, ws in wins.items():
        print(f"{f:11} ({len(ws):2}): " + ", ".join(f"{lo}-{hi}" for lo, hi in ws))
    if a.list:
        raise SystemExit
    names = dev_images()
    assert a.example in names, "the example must be a development image"
    if a.only:
        assert set(a.only) <= set(names), "--only takes development images only"
        names = a.only
    df = sweep(names, wins, PLOTS / "canny_edges" if a.save_edges else None)
    if a.only:
        raise SystemExit
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "canny_edge_density.csv", index=False)
    summary = (df.groupby(["width", "low", "high"])[["edge_all", "edge_cloud", "edge_clear"]].mean()
               .assign(clear_over_cloud=lambda d: d.edge_clear / d.edge_cloud))
    print(summary.round(4).to_string())
    print("montage:", montage(a.example, wins))
