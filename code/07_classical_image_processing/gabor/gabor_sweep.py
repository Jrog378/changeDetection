"""Gabor filter sweep on HRC_WHU's 120 development images: every combination of the grid below, at 12 orientations
theta = 0, pi/12, ..., 11pi/12 (theta = pi is the same filter as 0), plus the orientations combined.

    /Users/justin/School/.venv/bin/python -I gabor_sweep.py --image barren_1   # one image (default)
    /Users/justin/School/.venv/bin/python -I gabor_sweep.py --all              # all 120 development images
    /Users/justin/School/.venv/bin/python -I gabor_sweep.py --list    # print the filter grid and stop

Grid (pixels; HRC_WHU's pixel size varies 0.5-15 m per image):
  wavelength lambda   4, 8, 16, 32
  bandwidth sigma/lambda 0.35, 0.56 (~1 octave), 1.0, 1.5, 2.0, 3.0
  aspect gamma        0.5 (elongated), 1.0 (round)
  phase               even (psi = 0) and odd (psi = pi/2) pair -> energy = sqrt(even^2 + odd^2)
  kernel size         2 * ceil(3 sigma / gamma) + 1 (v1 used 3 sigma, which cut off the gamma = 0.5 envelope)
Orientations combined: "max" (the strongest of the 12 at each pixel) and "mean" (their average).
Per image and filter it records the mean Gabor energy inside the expert cloud mask and in clear sky (grey 0-1 input,
OpenCV filter2D). The 30 test images are never read. No per-image response maps are saved.
Outputs: out/gabor_energy_<image>.csv (or gabor_energy.csv with --all), Fall2026/plots/gabor_*.png
"""
import argparse
import itertools
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/justin/School/experiments/canny")  # reuse the HRC_WHU loaders (dev images only)
from canny_sweep import PLOTS, dev_images, load  # noqa: E402

OUT = Path("/Users/justin/School/experiments/gabor/out")
THETAS = [k * math.pi / 12 for k in range(12)]
LAMBDAS = [4, 8, 16, 32]
BANDWIDTHS = [0.35, 0.56, 1.0, 1.5, 2.0, 3.0]
GAMMAS = [0.5, 1.0]
SETTINGS = list(itertools.product(LAMBDAS, BANDWIDTHS, GAMMAS))


def kernels(lam, bw, gamma, theta):
    sigma = bw * lam
    k = 2 * math.ceil(3 * sigma / gamma) + 1  # envelope reaches 3 sigma/gamma along the stripes, so cover it
    even = cv2.getGaborKernel((k, k), sigma, theta, lam, gamma, 0, ktype=cv2.CV_32F)
    odd = cv2.getGaborKernel((k, k), sigma, theta, lam, gamma, math.pi / 2, ktype=cv2.CV_32F)
    even -= even.mean()  # zero-mean so flat brightness gives no response
    return even, odd


def energy(grey, lam, bw, gamma, theta):
    e, o = kernels(lam, bw, gamma, theta)
    re = cv2.filter2D(grey, cv2.CV_32F, e, borderType=cv2.BORDER_REFLECT)
    ro = cv2.filter2D(grey, cv2.CV_32F, o, borderType=cv2.BORDER_REFLECT)
    return np.sqrt(re * re + ro * ro)


def one_image(name):
    cv2.setNumThreads(1)
    grey, cloud = load(name)
    grey = grey.astype(np.float32) / 255
    rows = []
    for lam, bw, gamma in SETTINGS:
        maps = []
        for k, th in enumerate(THETAS):
            en = energy(grey, lam, bw, gamma, th)
            maps.append(en)
            rows.append(dict(image=name, cover=name.split("_")[0], wavelength=lam, bandwidth=bw, gamma=gamma,
                             angle=f"{k}pi/12", angle_deg=k * 15, energy_cloud=en[cloud].mean() if cloud.any() else np.nan,
                             energy_clear=en[~cloud].mean() if (~cloud).any() else np.nan))
        stack = np.stack(maps)
        for comb, m in (("max", stack.max(0)), ("mean", stack.mean(0))):
            rows.append(dict(image=name, cover=name.split("_")[0], wavelength=lam, bandwidth=bw, gamma=gamma,
                             angle=comb, angle_deg=np.nan, energy_cloud=m[cloud].mean() if cloud.any() else np.nan,
                             energy_clear=m[~cloud].mean() if (~cloud).any() else np.nan))
    return rows


def plots(df, example, n_img):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
    PLOTS.mkdir(parents=True, exist_ok=True)

    # 1) separation heatmaps for the orientation-combined response: wavelength x bandwidth, one panel per gamma/combiner
    m = df.groupby(["wavelength", "bandwidth", "gamma", "angle"])[["energy_clear", "energy_cloud"]].mean()
    m["ratio"] = m.energy_clear / m.energy_cloud
    fig, axes = plt.subplots(1, 4, figsize=(18, 1.1 + 0.9 * len(BANDWIDTHS)), facecolor=SURFACE)
    for ax, (gamma, comb) in zip(axes, itertools.product(GAMMAS, ("max", "mean"))):
        g = np.array([[m.loc[(lam, bw, gamma, comb), "ratio"] for lam in LAMBDAS] for bw in BANDWIDTHS])
        im = ax.imshow(g, cmap="Blues", aspect="auto", vmin=m.ratio.min(), vmax=m.ratio.max())
        for r in range(len(BANDWIDTHS)):
            for c in range(len(LAMBDAS)):
                dark = (g[r, c] - m.ratio.min()) / (m.ratio.max() - m.ratio.min()) > 0.6
                ax.text(c, r, f"{g[r, c]:.2f}", ha="center", va="center", fontsize=9, color="#ffffff" if dark else INK)
        ax.set_xticks(range(len(LAMBDAS)), LAMBDAS)
        ax.set_yticks(range(len(BANDWIDTHS)), BANDWIDTHS)
        ax.set_xlabel("Wavelength λ (px)", color=INK2)
        ax.set_ylabel("Bandwidth σ/λ", color=INK2)
        ax.set_title(f"γ = {gamma}, {comb} over 12 angles", loc="left", fontsize=10, fontweight="bold", color=INK)
        ax.tick_params(length=0, colors=INK2)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01).outline.set_visible(False)
    scope = f"image {example}" if n_img == 1 else f"mean over {n_img} development images"
    fig.suptitle(f"Gabor energy, clear sky ÷ cloud (higher = separates them better), {scope}",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.savefig(PLOTS / "gabor_separation.png", dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)

    # 2) separation by orientation: one line per wavelength (bandwidth 0.56, gamma 0.5)
    fig, ax = plt.subplots(figsize=(9, 4.8), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
    for lam, col in zip(LAMBDAS, cols):
        r = [m.loc[(lam, 0.56, 0.5, f"{k}pi/12"), "ratio"] for k in range(12)]
        ax.plot([k * 15 for k in range(12)], r, color=col, lw=2, marker="o", ms=5, mec=SURFACE, label=f"λ = {lam} px")
        ax.annotate(f"max {m.loc[(lam, 0.56, 0.5, 'max'), 'ratio']:.2f}", (165, r[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=INK2)
    ax.set_xticks(range(0, 180, 15), [f"{k}π/12" if k else "0" for k in range(12)])
    ax.set_xlabel("Filter orientation θ", color=INK2)
    ax.set_ylabel("Clear ÷ cloud energy", color=INK2)
    ax.set_title(f"Separation by orientation (σ/λ = 0.56, γ = 0.5), {scope}", loc="left", fontsize=11, fontweight="bold")
    ax.grid(axis="y", color="#e6e5e1")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, colors=INK2)
    ax.legend(frameon=False, fontsize=9, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(PLOTS / "gabor_by_angle.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)

    # 2b) every single-angle filter (all 288): rows = bandwidth, columns = gamma, one line per wavelength
    fig, axes = plt.subplots(len(BANDWIDTHS), len(GAMMAS), figsize=(12, 3.1 * len(BANDWIDTHS)), sharex=True, sharey=True,
                             facecolor=SURFACE)
    for (r, bw), (c, gamma) in itertools.product(enumerate(BANDWIDTHS), enumerate(GAMMAS)):
        ax = axes[r, c]
        ax.set_facecolor(SURFACE)
        for lam, col in zip(LAMBDAS, cols):
            v = [m.loc[(lam, bw, gamma, f"{k}pi/12"), "ratio"] for k in range(12)]
            ax.plot([k * 15 for k in range(12)], v, color=col, lw=2, marker="o", ms=4, mec=SURFACE,
                    label=f"λ = {lam} px")
            ax.annotate(f"{m.loc[(lam, bw, gamma, 'max'), 'ratio']:.2f}", (165, v[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=8, color=INK2)
        ax.axhline(1, color="#8a8984", lw=1, ls=(0, (4, 3)))
        ax.set_title(f"σ/λ = {bw}, γ = {gamma}", loc="left", fontsize=10, fontweight="bold", color=INK)
        ax.set_xticks(range(0, 180, 30), [f"{k}π/12" if k else "0" for k in range(0, 12, 2)])
        ax.grid(axis="y", color="#e6e5e1")
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=0, colors=INK2)
        if c == 0:
            ax.set_ylabel("Clear ÷ cloud energy", color=INK2)
        if r == len(BANDWIDTHS) - 1:
            ax.set_xlabel("Filter orientation θ", color=INK2)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.06, 0.955), ncol=4, frameon=False, fontsize=9)
    fig.suptitle(f"All 288 Gabor filters: clear ÷ cloud energy by orientation, {scope}", x=0.06, y=0.995,
                 ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.06, 0.005, "End labels = the same setting with the 12 orientations combined (max). Dashed line = no "
             "separation (ratio 1).", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0.02, 0.02, 1, 0.93))
    fig.savefig(PLOTS / "gabor_all_filters.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)

    # 3) response montage for one image: rows = 12 angles + max, columns = wavelengths (sigma/lambda 0.56, gamma 0.5)
    grey, cloud = load(example)
    g = grey.astype(np.float32) / 255
    fig, axes = plt.subplots(13, 4, figsize=(4 * 2.6, 13 * 1.55), facecolor=SURFACE)
    for c, lam in enumerate(LAMBDAS):
        maps = [energy(g, lam, 0.56, 0.5, th) for th in THETAS]
        vmax = np.percentile(np.stack(maps), 99.5)
        for r, mp in enumerate(maps + [np.max(maps, 0)]):
            ax = axes[r, c]
            ax.imshow(mp, cmap="magma", vmin=0, vmax=vmax)
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(f"λ = {lam} px", fontsize=9, color=INK)
            if c == 0:
                ax.set_ylabel("max of 12" if r == 12 else f"{r}π/12", fontsize=8, color=INK)
    fig.suptitle(f"Gabor energy by orientation and wavelength, {example} (σ/λ 0.56, γ 0.5)", x=0.02, ha="left",
                 fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(PLOTS / f"gabor_montage_{example}.png", dpi=110, facecolor=SURFACE)
    plt.close(fig)
    return [PLOTS / "gabor_separation.png", PLOTS / "gabor_by_angle.png", PLOTS / "gabor_all_filters.png", PLOTS / f"gabor_montage_{example}.png"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--image", default="barren_1", help="the development image to analyse (and montage)")
    ap.add_argument("--all", action="store_true", help="run on all 120 development images instead of one")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--plots-only", action="store_true", help="redraw plots from the saved CSV")
    a = ap.parse_args()
    print(f"angles ({len(THETAS)}): " + ", ".join(f"{k}π/12" for k in range(12)))
    print(f"settings ({len(SETTINGS)}): wavelength {LAMBDAS} x bandwidth {BANDWIDTHS} x gamma {GAMMAS}")
    print(f"filter pairs per image: {len(SETTINGS) * len(THETAS)} (+ max and mean over angles per setting)")
    if a.list:
        raise SystemExit
    names = dev_images()
    assert a.image in names, "the image must be one of the 120 development images"
    a.example = a.image
    if not a.all:
        names = [a.image]
    csv = OUT / ("gabor_energy.csv" if a.all else f"gabor_energy_{a.image}.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.plots_only:
        with ProcessPoolExecutor(a.workers) as ex:
            rows = [r for i, rs in enumerate(ex.map(one_image, names)) for r in rs]
        pd.DataFrame(rows).to_csv(csv, index=False)
    df = pd.read_csv(csv)
    best = (df[df.angle.isin(["max", "mean"])].groupby(["wavelength", "bandwidth", "gamma", "angle"])
            [["energy_clear", "energy_cloud"]].mean().assign(ratio=lambda d: d.energy_clear / d.energy_cloud)
            .sort_values("ratio", ascending=False))
    print(best.round(4).head(10).to_string())
    for p in plots(df, a.example, len(names)):
        print(p)
