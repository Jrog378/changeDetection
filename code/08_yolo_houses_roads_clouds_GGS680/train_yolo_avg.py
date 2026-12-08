"""YOLO26x-seg with mean pooling in SPPF (avgpool_fix.py) instead of max pooling; otherwise the same settings as
train_yolo_house.py / train_yolo_hrc.py, so the two runs differ only in the pooling. Own process, fresh run only
(never resumed on this Mac).

    cd /Users/justin/School/Fall2026
    ~/miniconda3/bin/python train_yolo_avg.py house > runs/segment/house_seg_avg.log 2>&1   # ~ the house_seg run
    ~/miniconda3/bin/python train_yolo_avg.py cloud > runs/segment/hrc_cloud_avg.log 2>&1   # ~ the hrc_cloud_fixed run
Then score it the same way as the max-pooling run:
    ~/miniconda3/bin/python eval_yolo_house.py runs/segment/house_seg_avg
    ~/miniconda3/bin/python eval_yolo_cloud.py runs/segment/hrc_cloud_avg
Train only when the GPU is free.
"""
import sys

import mps_fix  # noqa: F401  Apple-GPU workaround, must come before training
import avgpool_fix  # noqa: F401  SPPF: mean pooling instead of max pooling
from ultralytics import YOLO

ROOT = "/Users/justin/School/Fall2026"
TASKS = {
    "house": dict(data=f"{ROOT}/datasets/house_yolo/houses.yaml", imgsz=640, batch=8, name="house_seg_avg"),
    "cloud": dict(data=f"{ROOT}/datasets/hrc_yolo/hrc_cloud.yaml", imgsz=1280, batch=2, name="hrc_cloud_avg"),
}

task = TASKS[sys.argv[1]]
model = YOLO("yolo26x-seg.yaml").load("yolo26x-seg.pt")
assert type(model.model.model[9].m).__name__ == "AvgPool2d"
model.train(epochs=100, device="mps", patience=20, seed=662, save_period=5, project=f"{ROOT}/runs/segment",
            exist_ok=False, **task)
