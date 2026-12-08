"""YOLO26x-seg on HRC_WHU clouds, run as its own process (not in the notebook kernel).

    cd /Users/justin/School/Fall2026
    caffeinate -i ~/miniconda3/bin/python train_yolo_hrc.py           > runs/segment/hrc_cloud_fixed.log 2>&1   # fresh run
    caffeinate -i ~/miniconda3/bin/python train_yolo_hrc.py --resume  > runs/segment/hrc_cloud_fixed.log 2>&1   # after a crash

Why a separate process: when it ends or crashes, macOS frees all of its GPU memory, so a crash can never leave memory
held for the next try (the notebook kernel keeps it until restarted). The notebook only reads the results afterwards.
"""
import sys

import mps_fix  # noqa: F401  Apple-GPU workaround, must come before training
from ultralytics import YOLO

RUN = "/Users/justin/School/Fall2026/runs/segment/hrc_cloud_fixed"

if "--resume" in sys.argv:
    YOLO(f"{RUN}/weights/last.pt").train(resume=True)
else:
    model = YOLO("yolo26x-seg.yaml").load("yolo26x-seg.pt")
    model.train(data="/Users/justin/School/Fall2026/datasets/hrc_yolo/hrc_cloud.yaml",
                epochs=100, imgsz=1280, batch=2, device="mps", patience=20, seed=662,  # batch 2: ~40 GB, fits the 64 GB of RAM
                save_period=5,  # also keep a checkpoint every 5 epochs, not just last/best
                project="/Users/justin/School/Fall2026/runs/segment", name="hrc_cloud_fixed", exist_ok=False)
