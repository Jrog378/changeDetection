"""Kernel-size sweep for Gabor filters on one HRC_WHU development image: every odd ksize 3-73 x sigma x wavelength x
gamma, response = max over 12 orientations (0, pi/12, ..., 11pi/12) of the even/odd energy. Even ksizes are skipped
because cv2.getGaborKernel rounds them up to the next odd size (ksize 4 returns a 5x5 kernel).

    /Users/justin/School/.venv/bin/python -I gabor_ksize.py --image barren_1
Outputs: out/gabor_ksize_<image>.csv, Fall2026/plots/gabor_ksize_<image>.png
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

KSIZES = list(range(3, 74, 2))
SIGMAS = [1, 2, 3, 4, 5, 6, 8]
LAMBDAS = [4, 8]
GAMMAS = [0.5, 1.0]
_G = {}


def init(name):
    cv2.setNumThreads(1)
    grey, cloud = load(name)
    _G["g"], _G["m"] = grey.astype(np.float32) / 255, cloud


def score(args):
    ks, sig, lam, gam = args
    g, m = _G["g"], _G["m"]
    best = None
    for th in THETAS:
        r = []
        for psi in (0, math.pi / 2):
            k = cv2.getGaborKernel((ks, ks), sig, th, lam, gam, psi, ktype=cv2.CV_32F)
            r.append(cv2.filter2D(g, cv2.CV_32F, k - k.mean(), borderType=cv2.BORDER_REFLECT))
        e = np.hypot(*r)
        best = e if best is None else np.maximum(best, e)
    return dict(ksize=ks, sigma=sig, wavelength=lam, gamma=gam, energy_clear=best[~m].mean(),
                energy_cloud=best[m].mean(), ratio=best[~m].mean() / best[m].mean())


def plot(df, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
    fig, axes = plt.subplots(len(LAMBDAS), len(GAMMAS), figsize=(15, 8.5), facecolor=SURFACE)
    lo, hi = df.ratio.min(), df.ratio.max()
    for (r, lam), (c, gam) in itertools.product(enumerate(LAMBDAS), enumerate(GAMMAS)):
        ax = axes[r, c]
        d = df[(df.wavelength == lam) & (df.gamma == gam)].pivot(index="sigma", columns="ksize", values="ratio")
        im = ax.imshow(d.values, cmap="Blues", aspect="auto", vmin=lo, vmax=hi)
        for i, sig in enumerate(d.index):  # mark each sigma's best ksize and the rule-of-thumb size
            j = int(np.nanargmax(d.values[i]))
            ax.plot(j, i, marker="o", ms=7, mfc="none", mec="#eb6834", mew=2)
            rule = 2 * math.ceil(3 * sig / gam) + 1
            if rule in d.columns:
                ax.plot(list(d.columns).index(rule), i, marker="|", ms=12, mew=2, color=INK)
        b = df[(df.wavelength == lam) & (df.gamma == gam)].nlargest(1, "ratio").iloc[0]
        ax.set_title(f"λ = {lam} px, γ = {gam}: best ksize {int(b.ksize)}, σ {int(b.sigma)} → {b.ratio:.2f}",
                     loc="left", fontsize=10, fontweight="bold", color=INK)
        ax.set_yticks(range(len(d.index)), d.index)
        ticks = [i for i, k in enumerate(d.columns) if (k - 3) % 10 == 0]
        ax.set_xticks(ticks, [d.columns[i] for i in ticks])
        ax.set_xlabel("Kernel size (px, odd)", color=INK2)
        ax.set_ylabel("σ (px)", color=INK2)
        ax.tick_params(length=0, colors=INK2)
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
    cb.outline.set_visible(False)
    cb.set_label("Clear ÷ cloud energy", color=INK2)
    fig.suptitle(f"Gabor kernel size × σ, image {name} (max over 12 angles)", x=0.01, ha="left", fontsize=13,
                 fontweight="bold", color=INK)
    fig.text(0.01, 0.005, "Orange ring = best kernel size for that σ. Black tick = rule of thumb 2·⌈3σ/γ⌉+1.",
             fontsize=9, color=INK2)
    path = PLOTS / f"gabor_ksize_{name}.png"
    fig.savefig(path, dpi=140, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="barren_1")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--plots-only", action="store_true")
    a = ap.parse_args()
    assert a.image in dev_images(), "the image must be one of the 120 development images"
    csv = OUT / f"gabor_ksize_{a.image}.csv"
    grid = list(itertools.product(KSIZES, SIGMAS, LAMBDAS, GAMMAS))
    print(f"{len(grid)} settings: ksize {KSIZES[0]}-{KSIZES[-1]} (odd, {len(KSIZES)}) x sigma {SIGMAS} x "
          f"lambda {LAMBDAS} x gamma {GAMMAS}; 12 angles each")
    if not a.plots_only:
        with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a.image,)) as ex:
            df = pd.DataFrame(list(ex.map(score, grid, chunksize=8)))
        OUT.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv, index=False)
    df = pd.read_csv(csv)
    for (lam, gam), d in df.groupby(["wavelength", "gamma"]):
        print(f"\nλ={lam} γ={gam}: best per σ")
        for sig, e in d.groupby("sigma"):
            b = e.loc[e.ratio.idxmax()]
            rule = 2 * math.ceil(3 * sig / gam) + 1
            r = e[e.ksize == rule].ratio
            print(f"  σ={sig}: best ksize {int(b.ksize):2d} -> {b.ratio:.3f}   (rule {rule}: "
                  f"{r.iloc[0]:.3f})" if len(r) else f"  σ={sig}: best ksize {int(b.ksize):2d} -> {b.ratio:.3f}")
    top = df.nlargest(8, "ratio")
    print("\ntop 8 overall:\n" + top.round(3).to_string(index=False))
    print(plot(df, a.image))
