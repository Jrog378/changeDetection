"""Single HRC_WHU test read for the YOLO cloud models (experiments/hrc_dinov2/PLAN.md Addendum 6), at the cut-offs
fixed on validation. Writes per-image pixel counts; joint_test.py combines them with the DINOv2 arms.
    ~/miniconda3/bin/python test_yolo_cloud.py   -> runs/segment/yolo_cloud_test.json
"""
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

FALL = Path("/Users/justin/School/Fall2026")
HRC = Path("/Users/justin/School/data/HRC_WHU/data/HRC_WHU")
MODELS = {"yolo_hrc_cloud-2": ("hrc_cloud-2", 0.02), "yolo_hrc_cloud_fixed": ("hrc_cloud_fixed", 0.03),
          "yolo_hrc_cloud_avg": ("hrc_cloud_avg", 0.05)}


def test_names():
    txt = (HRC.parent / "List of training and test data.txt").read_text()
    te = txt.split("test data (30 images):")[1]
    names = [n[:-4] for n in re.findall(r"^\s*(\w+_\d+\.tif)\s*$", te, re.M)]
    assert len(names) == 30
    return names


def main():
    te = test_names()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    out = {}
    for key, (run, conf) in MODELS.items():
        model = YOLO(FALL / f"runs/segment/{run}/weights/best.pt")
        cnt = {}
        for n in te:
            gt = np.array(Image.open(HRC / f"{n}_ReferenceMask.tif")) > 127
            r = model.predict(str(HRC / f"{n}.tif"), imgsz=1280, conf=conf, iou=0.7, max_det=1000, retina_masks=True,
                              device=dev, verbose=False)[0]
            pred = (r.masks.data.cpu().numpy() > 0.5).any(0) if r.masks is not None else np.zeros_like(gt)
            assert pred.shape == gt.shape
            cnt[n] = dict(tp=int((pred & gt).sum()), fp=int((pred & ~gt).sum()), fn=int((~pred & gt).sum()),
                          tn=int((~pred & ~gt).sum()))
        out[key] = dict(run=run, weights="best.pt", conf=conf, counts=cnt)
        print(key, "done", flush=True)
    json.dump(out, open(FALL / "runs/segment/yolo_cloud_test.json", "w"), indent=1)


if __name__ == "__main__":
    main()
