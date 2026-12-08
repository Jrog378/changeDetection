"""Brightness and colour feature maps for an RGB image (nothing removed or altered), plus each map's cloud/clear AUC
against the HRC_WHU expert mask when one exists.

    /Users/justin/School/.venv/bin/python -I color_features.py --image barren_1
"""
import argparse
import sys

import cv2
import numpy as np

sys.path.insert(0, "/Users/justin/School/experiments/canny")
from canny_sweep import HRC, PLOTS, dev_images  # noqa: E402
from PIL import Image  # noqa: E402


def color_features(rgb01, window=15, context=31):
    """rgb01: HxWx3 float 0-1 -> dict of HxW float maps."""
    R, G, B = rgb01[..., 0], rgb01[..., 1], rgb01[..., 2]
    mx, mn, mean = rgb01.max(2), rgb01.min(2), rgb01.mean(2)
    lab = cv2.cvtColor(rgb01, cv2.COLOR_RGB2Lab)                       # L 0-100, a/b about -128..127
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (window, window))
    return {
        "luminance Y": Y,
        "max channel (V)": mx,
        "min channel": mn,
        "saturation S": (mx - mn) / (mx + 1e-6),
        "chroma (Lab)": np.hypot(lab[..., 1], lab[..., 2]),
        "whiteness": np.abs(rgb01 - mean[..., None]).sum(2) / (mean + 1e-6),
        "blue / red": B / (R + 1e-3),
        "HOT (B - 0.5R)": B - 0.5 * R,
        f"dark channel ({window} px)": cv2.erode(mn, ker, borderType=cv2.BORDER_REFLECT),
        f"local contrast ({context} px)": Y - cv2.blur(Y, (context, context), borderType=cv2.BORDER_REFLECT),
    }


def auc(pos, neg, rng, n=20000):
    a = rng.choice(pos, min(n, pos.size), replace=False)
    b = np.sort(rng.choice(neg, min(n, neg.size), replace=False))
    return float(((np.searchsorted(b, a, "left") + np.searchsorted(b, a, "right")) / 2).mean() / b.size)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="barren_1")
    a = ap.parse_args()
    assert a.image in dev_images(), "development images only"
    rgb = np.array(Image.open(HRC / "HRC_WHU" / f"{a.image}.tif").convert("RGB")).astype(np.float32) / 255
    cloud = np.array(Image.open(HRC / "HRC_WHU" / f"{a.image}_ReferenceMask.tif")) > 127
    F = color_features(rgb)
    rng = np.random.default_rng(662)
    scores = {k: auc(v[cloud], v[~cloud], rng) for k, v in F.items()}   # P(cloud pixel > clear pixel)
    print(f"{a.image}: AUC = P(cloud pixel scores higher than clear pixel); <0.5 means cloud scores LOWER")
    for k, s in sorted(scores.items(), key=lambda kv: -abs(kv[1] - 0.5)):
        print(f"  {k:24s} {s:.3f}   separation {abs(s - 0.5) * 2:.2f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SURFACE, INK = "#fcfcfb", "#0b0b0b"
    fig, axes = plt.subplots(3, 4, figsize=(16, 8.4), facecolor=SURFACE)
    axes = axes.ravel()
    axes[0].imshow(rgb)
    axes[0].contour(cloud, levels=[0.5], colors="#eb6834", linewidths=0.8)
    axes[0].set_title(f"{a.image} (orange = expert cloud)", fontsize=9, color=INK)
    for ax, (k, v) in zip(axes[1:], F.items()):
        lo, hi = np.percentile(v, [1, 99])
        ax.imshow(v, cmap="gray", vmin=lo, vmax=hi)
        ax.set_title(f"{k}  AUC {scores[k]:.2f}", fontsize=9, color=INK)
    for ax in axes:
        ax.axis("off")
    fig.suptitle("Brightness and colour features (grey = 1st-99th percentile; AUC > 0.5: cloud brighter in the map)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.6)
    out = PLOTS / f"color_features_{a.image}.png"
    fig.savefig(out, dpi=120, facecolor=SURFACE)
    print(out)
