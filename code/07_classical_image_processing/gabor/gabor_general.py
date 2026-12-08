"""Do the Gabor settings tuned on barren_1 hold across images? Per-image AUC (clear vs cloud pixels) on all 120 HRC_WHU
development images, for sigma x wavelength x pooling window; ksize = 2*ceil(3 sigma / gamma) + 1, gamma 1, energy =
max over 12 orientations of the even/odd pair, then a box pooling window. The 30 test images are never read.

    /Users/justin/School/.venv/bin/python -I gabor_general.py
Outputs: out/gabor_general.csv (one row per image x setting), Fall2026/plots/gabor_general_*.png
"""
import argparse
import itertools
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/justin/School/experiments/canny")
from canny_sweep import PLOTS, dev_images, load  # noqa: E402

sys.path.insert(0, "/Users/justin/School/experiments/gabor")
from gabor_sweep import OUT, THETAS  # noqa: E402

SIGMAS = [1, 2, 3, 4, 5, 6, 8]
LAMBDAS = [4, 8]
POOLS = [1, 9, 21, 31, 45]
GAMMA = 1.0
N_SAMPLE = 20000


def auc(pos, neg, rng):
    """P(random clear pixel > random cloud pixel), ties half, from up to N_SAMPLE pixels of each."""
    a = rng.choice(pos, min(N_SAMPLE, pos.size), replace=False)
    b = np.sort(rng.choice(neg, min(N_SAMPLE, neg.size), replace=False))
    lo, hi = np.searchsorted(b, a, "left"), np.searchsorted(b, a, "right")
    return float(((lo + hi) / 2).mean() / b.size)


def one_image(name):
    cv2.setNumThreads(1)
    grey, cloud = load(name)
    g = grey.astype(np.float32) / 255
    frac = cloud.mean()
    rows = []
    if frac < 0.01 or frac > 0.99:  # AUC needs both classes
        return rows
    rng = np.random.default_rng(662)
    for sig, lam in itertools.product(SIGMAS, LAMBDAS):
        ks = 2 * math.ceil(3 * sig / GAMMA) + 1
        E = None
        for th in THETAS:
            r = []
            for psi in (0, math.pi / 2):
                k = cv2.getGaborKernel((ks, ks), sig, th, lam, GAMMA, psi, ktype=cv2.CV_32F)
                r.append(cv2.filter2D(g, cv2.CV_32F, k - k.mean(), borderType=cv2.BORDER_REFLECT))
            e = np.hypot(*r)
            E = e if E is None else np.maximum(E, e)
        for w in POOLS:
            P = cv2.blur(E, (w, w), borderType=cv2.BORDER_REFLECT) if w > 1 else E
            rows.append(dict(image=name, cover=name.split("_")[0], cloud_frac=frac, sigma=sig, wavelength=lam,
                             ksize=ks, pool=w, auc=auc(P[~cloud], P[cloud], rng),
                             ratio=P[~cloud].mean() / max(P[cloud].mean(), 1e-9)))
    return rows


def plots(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
    # 1) mean per-image AUC: sigma x pooling, one panel per wavelength
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), facecolor=SURFACE)
    m = df.groupby(["wavelength", "sigma", "pool"]).auc.mean()
    lo, hi = m.min(), m.max()
    for ax, lam in zip(axes, LAMBDAS):
        grid = np.array([[m.loc[(lam, s, w)] for w in POOLS] for s in SIGMAS])
        im = ax.imshow(grid, cmap="Blues", aspect="auto", vmin=lo, vmax=hi)
        for r, c in itertools.product(range(len(SIGMAS)), range(len(POOLS))):
            dark = (grid[r, c] - lo) / (hi - lo) > 0.6
            ax.text(c, r, f"{grid[r, c]:.3f}", ha="center", va="center", fontsize=8.5,
                    color="#ffffff" if dark else INK)
        ax.set_xticks(range(len(POOLS)), ["none" if w == 1 else w for w in POOLS])
        ax.set_yticks(range(len(SIGMAS)), [f"{s} (k{2 * math.ceil(3 * s) + 1})" for s in SIGMAS])
        ax.set_xlabel("Pooling window (px)", color=INK2)
        ax.set_ylabel("σ (ksize)", color=INK2)
        ax.set_title(f"λ = {lam} px", loc="left", fontsize=11, fontweight="bold", color=INK)
        ax.tick_params(length=0, colors=INK2)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01).outline.set_visible(False)
    n = df.image.nunique()
    fig.suptitle(f"Gabor energy as a cloud cue: mean per-image AUC over {n} development images", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, -0.02, "AUC = chance a random clear-sky pixel has more Gabor energy than a random cloud pixel "
             "(0.5 = no information, 1 = perfect). γ = 1, max over 12 angles.", fontsize=8.5, color=INK2)
    fig.savefig(PLOTS / "gabor_general_auc.png", dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)

    # 2) the barren_1 recommendation vs the overall best, by land cover (per-image AUC distribution)
    best = m.idxmax()
    picks = {"barren_1 pick (λ4, σ3, no pooling)": (4, 3, 1), f"overall best (λ{best[0]}, σ{best[1]}, pool {best[2]})": best}
    covers = sorted(df.cover.unique())
    fig, ax = plt.subplots(figsize=(11, 4.8), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    cols = ["#2a78d6", "#eb6834"]
    for j, ((lab, (lam, s, w)), col) in enumerate(zip(picks.items(), cols)):
        d = df[(df.wavelength == lam) & (df.sigma == s) & (df.pool == w)]
        for i, cv in enumerate(covers):
            v = d[d.cover == cv].auc.values
            x = i + (j - 0.5) * 0.3
            ax.scatter(np.full(v.size, x) + np.random.default_rng(i).uniform(-0.06, 0.06, v.size), v, s=14,
                       color=col, alpha=0.55, lw=0)
            ax.plot([x - 0.1, x + 0.1], [np.median(v)] * 2, color=col, lw=3)
        ax.scatter([], [], color=col, label=lab)
    ax.axhline(0.5, color="#8a8984", lw=1, ls=(0, (4, 3)))
    ax.text(len(covers) - 0.45, 0.505, "no information", fontsize=8, color=INK2, ha="right")
    ax.set_xticks(range(len(covers)), covers)
    ax.set_ylabel("Per-image AUC (clear > cloud)", color=INK2)
    ax.set_title(f"Does it generalise? Per-image AUC by land cover ({n} development images; bar = median)",
                 loc="left", fontsize=11, fontweight="bold", color=INK)
    ax.grid(axis="y", color=GRID)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, colors=INK2)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(PLOTS / "gabor_general_by_cover.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return [PLOTS / "gabor_general_auc.png", PLOTS / "gabor_general_by_cover.png"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--plots-only", action="store_true")
    a = ap.parse_args()
    csv = OUT / "gabor_general.csv"
    if not a.plots_only:
        names = dev_images()
        with ProcessPoolExecutor(a.workers) as ex:
            df = pd.DataFrame([r for rs in ex.map(one_image, names) for r in rs])
        df.to_csv(csv, index=False)
        print(f"{df.image.nunique()} of {len(names)} images scored (others are <1% or >99% cloud)")
    df = pd.read_csv(csv)
    m = df.groupby(["wavelength", "sigma", "pool"]).auc.agg(["mean", "median", "min", "std"])
    print("\ntop 8 settings by mean per-image AUC:\n" + m.sort_values("mean", ascending=False).head(8).round(3).to_string())
    print("\nbarren_1 pick (λ4 σ3, no pooling):\n" + m.loc[(4, 3, 1)].round(3).to_string())
    print("\nbarren_1 pick, by land cover (median AUC):")
    print(df[(df.wavelength == 4) & (df.sigma == 3) & (df.pool == 1)].groupby("cover").auc.median().round(3).to_string())
    b = m["mean"].idxmax()
    print(f"\noverall best {b}, by land cover (median AUC):")
    print(df[(df.wavelength == b[0]) & (df.sigma == b[1]) & (df.pool == b[2])].groupby("cover").auc.median().round(3)
          .to_string())
    print(f"\nbarren_1 itself, pick: {df[(df.image == 'barren_1') & (df.wavelength == 4) & (df.sigma == 3) & (df.pool == 1)].auc.iloc[0]:.3f}")
    for p in plots(df):
        print(p)
