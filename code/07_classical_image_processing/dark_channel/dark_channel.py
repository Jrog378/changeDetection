"""Extract the dark channel (He, Sun & Tang 2009) of an image as a map. Nothing is removed or dehazed.

    /Users/justin/School/.venv/bin/python -I dark_channel.py <image> [--window 15]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def dark_channel(rgb01, window=15):
    """rgb01: HxWx3 float in [0,1]. Returns HxW: min over R,G,B, then min over a window x window square."""
    per_pixel = rgb01.min(axis=2)                                    # step 1: darkest colour channel
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (window, window))
    return cv2.erode(per_pixel, kernel, borderType=cv2.BORDER_REFLECT)  # step 2: darkest pixel nearby


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--window", type=int, default=15)
    ap.add_argument("--out", default="/Users/justin/School/Fall2026/plots")
    a = ap.parse_args()
    bgr = cv2.imread(a.image, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    dc = dark_channel(rgb, a.window)
    out = Path(a.out) / f"dark_channel_{Path(a.image).stem}_w{a.window}.png"
    cv2.imwrite(str(out), (dc * 255).round().astype(np.uint8))      # bright = hazy / cloudy, dark = clear
    print(out, f"range {dc.min():.3f}-{dc.max():.3f}")
