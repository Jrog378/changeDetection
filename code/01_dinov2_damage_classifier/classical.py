"""Layer F: the 12 classical maps of `hrc_dinov2/PLAN.md` Addendum 4 (the cloud `formatter()` of the final notebook:
blue channel, Canny 0/85), computed on each building's 448 px context window and kept for the central 224 px crop.

    /Users/justin/School/.venv/bin/python classical.py
      -> data/classical_after.npy, data/classical_before.npy   uint8 [N, 12, 224, 224], channel order = MAPS
"""
from pathlib import Path

import cv2
import numpy as np

D = Path(__file__).resolve().parent / "data"
O, CROP = (448 - 224) // 2, 224
MAPS = ["equalized", "enhanced", "gaussianBlurred", "dark", "cannyGray", "cannyEqualized", "cannyEnhanced",
        "cannyBlurred", "laplacian", "sobelGray", "sobelEqualized", "sobelEnhanced"]
K1, K2, K3 = MAPS[0:3], MAPS[4:12], MAPS[3:4]   # contrast / edges / dark channel (Addendum 5 groups)


def maps(rgb, lo=0, hi=85):
    v = rgb[..., 2]                                 # "v" in final.ipynb is the blue channel
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    eq, en = cv2.equalizeHist(v), clahe.apply(v)
    bl = cv2.GaussianBlur(clahe.apply(en), (11, 11), 0)
    dark = cv2.erode(rgb.min(2), cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)), borderType=cv2.BORDER_REFLECT)
    sob = lambda b: cv2.bitwise_or(np.uint8(np.abs(cv2.Sobel(b, cv2.CV_64F, 1, 0))),
                                   np.uint8(np.abs(cv2.Sobel(b, cv2.CV_64F, 0, 1))))
    lap = np.uint8(np.abs(cv2.Laplacian(v, cv2.CV_64F)))
    out = [eq, en, bl, dark, cv2.Canny(v, lo, hi), cv2.Canny(eq, lo, hi), cv2.Canny(en, lo, hi), cv2.Canny(bl, lo, hi),
           lap, sob(v), sob(eq), sob(en)]
    return np.stack(out)[:, O:O + CROP, O:O + CROP]


def main():
    for d in ("after", "before"):
        ctx = np.load(D / f"ctx_{d}.npy", mmap_mode="r")
        out = np.lib.format.open_memmap(D / f"classical_{d}.npy", "w+", np.uint8, (len(ctx), 12, CROP, CROP))
        for i in range(len(ctx)):
            out[i] = maps(np.ascontiguousarray(ctx[i]))
        out.flush()
        print(d, out.shape)


if __name__ == "__main__":
    main()
