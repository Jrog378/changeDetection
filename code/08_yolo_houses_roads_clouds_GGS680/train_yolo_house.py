"""YOLO26x-seg on CRASAR buildings (Maxar after image), run as its own process (not in the notebook kernel).

    cd /Users/justin/School/Fall2026
    caffeinate -i ~/miniconda3/bin/python train_yolo_house.py           > runs/segment/house_seg.log 2>&1   # fresh run
    caffeinate -i ~/miniconda3/bin/python train_yolo_house.py --resume  > runs/segment/house_seg.log 2>&1   # after a crash

Dataset: datasets/house_yolo (house_yolo_dataset.py) - 640 x 640 crops at 0.305 m, ~19 buildings per crop.
Train only when the GPU is free (not while the cloud run is going).
"""
import sys

import mps_fix  # noqa: F401  Apple-GPU workaround, must come before training
from ultralytics import YOLO

RUN = "/Users/justin/School/Fall2026/runs/segment/house_seg"

if "--resume" in sys.argv:
    YOLO(f"{RUN}/weights/last.pt").train(resume=True)
else:
    model = YOLO("yolo26x-seg.yaml").load("yolo26x-seg.pt")
    model.train(data="/Users/justin/School/Fall2026/datasets/house_yolo/houses.yaml",
                epochs=100, imgsz=640, batch=8, device="mps", patience=20, seed=662,
                save_period=5,
                project="/Users/justin/School/Fall2026/runs/segment", name="house_seg", exist_ok=False)
