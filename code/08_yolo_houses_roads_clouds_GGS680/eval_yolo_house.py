"""Pixel-level evaluation of the YOLO26x-seg house model on the validation area (DIRT), the same way as the cloud model
(eval_yolo_cloud.py). The test area (Boone) is NOT read.

    ~/miniconda3/bin/python eval_yolo_house.py [run folder, default runs/segment/house_seg]
      -> <run>/pixel_eval.csv    pooled OA / precision / recall / IoU / F1 per confidence cut-off
      -> <run>/pixel_eval.json   the chosen cut-off, its scores and the per-tile scores

A pixel is "building" when any predicted building at or above the cut-off covers it; counts are pooled over all
validation tiles and scored against the 0/255 ReferenceMask of each tile (data/house_masks). The cut-off is chosen on
the same tiles (highest pooled IoU), so the val score is optimistic, as for the clouds.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from eval_yolo_cloud import CUTS, scores

FALL = Path("/Users/justin/School/Fall2026")
TILES = Path("/Users/justin/School/data/house_masks/data/house_masks")
RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else FALL / "runs/segment/house_seg"
VAL = sorted(p.stem for p in (FALL / "datasets/house_yolo/images/val").glob("*.tif"))


def main():
    assert VAL and not any(n.startswith("Boone_") for n in VAL)
    model = YOLO(RUN / "weights/best.pt")
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tot = {t: np.zeros(4, np.int64) for t in CUTS}
    per = {t: {} for t in CUTS}
    for n in VAL:
        gt = np.array(Image.open(TILES / f"{n}_ReferenceMask.tif")) > 127
        r = model.predict(str(TILES / f"{n}.tif"), imgsz=640, conf=min(CUTS), iou=0.7, max_det=1000,
                          retina_masks=True, device=dev, verbose=False)[0]
        if r.masks is None:
            inst, conf = np.zeros((0, *gt.shape), bool), np.zeros(0)
        else:
            inst, conf = r.masks.data.cpu().numpy() > 0.5, r.boxes.conf.cpu().numpy()
        for t in CUTS:
            pred = inst[conf >= t].any(0) if (conf >= t).any() else np.zeros_like(gt)
            c = np.array([(pred & gt).sum(), (pred & ~gt).sum(), (~pred & gt).sum(), (~pred & ~gt).sum()])
            tot[t] += c
            per[t][n] = scores(*c)
    rows = {t: scores(*tot[t]) for t in CUTS}
    best = max(CUTS, key=lambda t: rows[t]["IoU"])
    with open(RUN / "pixel_eval.csv", "w") as f:
        f.write("conf,OA,precision,recall,IoU,F1\n")
        for t in CUTS:
            f.write(f"{t}," + ",".join(f"{rows[t][k]:.4f}" for k in ("OA", "precision", "recall", "IoU", "F1")) + "\n")
    json.dump(dict(run=str(RUN), weights="best.pt", val_tiles=VAL, chosen_conf=best, pooled=rows[best],
                   per_tile=per[best], note="cut-off chosen on the DIRT val tiles; Boone test area not read"),
              open(RUN / "pixel_eval.json", "w"), indent=1)
    print(f"{len(VAL)} val tiles; best cut-off {best}: IoU {rows[best]['IoU']:.3f}, F1 {rows[best]['F1']:.3f}")


if __name__ == "__main__":
    main()
