"""HRC_WHU cloud masks -> an Ultralytics YOLO-seg dataset (one class: cloud).

    /Users/justin/miniconda3/bin/python -I hrc_yolo_dataset.py
      -> Fall2026/datasets/hrc_yolo/images/{train,val}/*.tif   symlinks to the original RGB images
      -> Fall2026/datasets/hrc_yolo/labels/{train,val}/*.txt   one polygon per line: "0 x1 y1 x2 y2 ..." (0-1)
      -> Fall2026/datasets/hrc_yolo/hrc_cloud.yaml             the data file for model.train(data=...)

Split: the same 100 train / 20 val as experiments/hrc_dinov2/hrc_dino.py (4 val images per land cover, seed 662),
so YOLO and DINOv2 are judged on the same images. The 30 test images are NOT written: the test set stays sealed.

Masks are 0/255. Each connected cloud region becomes one polygon (outer contour, cv2.findContours). YOLO-seg
polygons cannot hold holes, so clear-sky gaps inside a cloud are filled; regions under MIN_AREA px are dropped.
The script reports how much of the masks the polygons keep (IoU of re-drawn polygons against the mask).
"""
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path("/Users/justin/School")
HRC = ROOT / "data/HRC_WHU/data"
OUT = ROOT / "Fall2026/datasets/hrc_yolo"
SEED = 662
COVERS = ["water", "barren", "snow", "urban", "vegetation"]
MIN_AREA = 20      # px; smaller specks are dropped
EPS = 1.0          # px; polygon simplification tolerance (cv2.approxPolyDP)


def split():
    """Copied from hrc_dino.split() so this script needs no torch/timm."""
    txt = (HRC / "List of training and test data.txt").read_text()
    tr, te = txt.split("training data (120 images):")[1].split("test data (30 images):")
    names = lambda s: [n[:-4] for n in re.findall(r"^\s*(\w+_\d+\.tif)\s*$", s, re.M)]
    train, test = names(tr), names(te)
    assert len(train) == 120 and len(test) == 30 and not set(train) & set(test)
    rng = np.random.default_rng(SEED)
    val = []
    for c in COVERS:
        pool = sorted(n for n in train if n.startswith(c + "_"))
        val += list(rng.choice(pool, 4, replace=False))
    return sorted(set(train) - set(val)), sorted(val), test


def polygons(mask):
    cs, _ = cv2.findContours((mask > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        if cv2.contourArea(c) < MIN_AREA:
            continue
        p = cv2.approxPolyDP(c, EPS, True).reshape(-1, 2)
        if len(p) >= 3:
            out.append(p)
    return out


def main():
    tr, va, te = split()
    inter = union = 0
    for part, names in (("train", tr), ("val", va)):
        (OUT / "images" / part).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / part).mkdir(parents=True, exist_ok=True)
        n_poly = 0
        for n in names:
            img = OUT / "images" / part / f"{n}.tif"
            if not img.exists():
                img.symlink_to(HRC / "HRC_WHU" / f"{n}.tif")
            m = np.array(Image.open(HRC / "HRC_WHU" / f"{n}_ReferenceMask.tif"))
            h, w = m.shape
            ps = polygons(m)
            n_poly += len(ps)
            lines = ["0 " + " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in p) for p in ps]
            (OUT / "labels" / part / f"{n}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            redraw = np.zeros_like(m, dtype=np.uint8)
            cv2.fillPoly(redraw, [p.astype(np.int32) for p in ps], 1)
            inter += int(((m > 127) & (redraw > 0)).sum())
            union += int(((m > 127) | (redraw > 0)).sum())
        print(f"{part}: {len(names)} images, {n_poly} polygons")
    (OUT / "hrc_cloud.yaml").write_text(
        f"# HRC_WHU cloud segmentation (Li et al. 2019); split as experiments/hrc_dinov2 (test images not included)\n"
        f"path: {OUT}\ntrain: images/train\nval: images/val\nnames:\n  0: cloud\n")
    assert not any((OUT / "images" / p / f"{n}.tif").exists() for p in ("train", "val") for n in te)
    print(f"polygons vs masks, IoU over train + val pixels: {inter / union:.4f} (holes filled, specks dropped)")
    print(OUT / "hrc_cloud.yaml")


if __name__ == "__main__":
    main()
