"""Pixel-level evaluation of the YOLO26x-seg cloud model on the 20 HRC_WHU validation images (test set NOT read).

    ~/miniconda3/bin/python eval_yolo_cloud.py [run folder, default runs/segment/hrc_cloud-2]
      -> <run>/pixel_eval.csv    pooled OA / precision / recall / IoU / F1 per confidence cut-off
      -> <run>/pixel_eval.json   the chosen cut-off, its scores and the per-image scores

YOLO gives cloud instances with a confidence each. A pixel is "cloud" when any instance at or above the cut-off covers
it. Scores are pooled over all val pixels exactly as hrc_dino.py does (counts summed over images, then IoU/F1), against
the original 0/255 ReferenceMask (not the polygon labels), so the numbers sit beside the DINOv2 val scores.
The cut-off is chosen on these same 20 images (highest pooled IoU), so the val score is optimistic; the 30 test images
stay sealed for one final read.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

FALL = Path("/Users/justin/School/Fall2026")
HRC = Path("/Users/justin/School/data/HRC_WHU/data/HRC_WHU")
RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else FALL / "runs/segment/hrc_cloud-2"
VAL = sorted(p.stem for p in (FALL / "datasets/hrc_yolo/images/val").glob("*.tif"))
CUTS = [0.001, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7]


def scores(tp, fp, fn, tn):
    r, p = tp / max(tp + fn, 1), tp / max(tp + fp, 1)
    return dict(OA=(tp + tn) / (tp + fp + fn + tn), precision=p, recall=r,
                IoU=tp / max(tp + fp + fn, 1), F1=2 * p * r / max(p + r, 1e-12))


def main():
    assert len(VAL) == 20
    model = YOLO(RUN / "weights/best.pt")
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tot = {t: np.zeros(4, np.int64) for t in CUTS}
    per = {t: {} for t in CUTS}
    for n in VAL:
        gt = np.array(Image.open(HRC / f"{n}_ReferenceMask.tif")) > 127
        r = model.predict(str(HRC / f"{n}.tif"), imgsz=1280, conf=min(CUTS), iou=0.7, max_det=1000,
                          retina_masks=True, device=dev, verbose=False)[0]
        if r.masks is None:
            inst, conf = np.zeros((0, *gt.shape), bool), np.zeros(0)
        else:
            inst, conf = r.masks.data.cpu().numpy() > 0.5, r.boxes.conf.cpu().numpy()
        assert inst.shape[1:] == gt.shape, (n, inst.shape, gt.shape)
        for t in CUTS:
            pred = inst[conf >= t].any(0) if (conf >= t).any() else np.zeros_like(gt)
            c = np.array([(pred & gt).sum(), (pred & ~gt).sum(), (~pred & gt).sum(), (~pred & ~gt).sum()])
            tot[t] += c
            per[t][n] = scores(*c)
        print(f"{n:14} {len(conf):4d} instances, max conf {conf.max() if len(conf) else 0:.3f}")
    rows = {t: scores(*tot[t]) for t in CUTS}
    best = max(CUTS, key=lambda t: rows[t]["IoU"])
    with open(RUN / "pixel_eval.csv", "w") as f:
        f.write("conf,OA,precision,recall,IoU,F1\n")
        for t in CUTS:
            f.write(f"{t}," + ",".join(f"{rows[t][k]:.4f}" for k in ("OA", "precision", "recall", "IoU", "F1")) + "\n")
    json.dump(dict(run=str(RUN), weights="best.pt", val_images=VAL, chosen_conf=best, pooled=rows[best],
                   per_image=per[best], note="cut-off chosen on these val images; test set not read"),
              open(RUN / "pixel_eval.json", "w"), indent=1)
    print("\n conf     OA   prec    rec    IoU     F1")
    for t in CUTS:
        s = rows[t]
        print(f"{t:6.3f} " + " ".join(f"{s[k]:.3f}" for k in ("OA", "precision", "recall", "IoU", "F1"))
              + ("  <- chosen" if t == best else ""))


if __name__ == "__main__":
    main()
