"""Layer B2: house YOLO (`Fall2026/runs/segment/house_seg/weights/best.pt`) building masks on the after image.
Boone is the house-detection sealed test area: its rows are left empty (-1) until that test read is done.
LCSO/TFD were YOLO training tiles (in-sample) and DIRT its validation area, so B2 is a realism check (PLAN Addendum 1).

    ~/miniconda3/bin/python b2_yolo.py      (ultralytics lives in miniconda)
      -> data/mask_yolo.npy   uint8 [N, 224, 224]  1 = YOLO building (conf >= 0.05, the val-chosen pixel cut-off);
                              255 = not made (Boone)
      -> data/b2.csv          per building: share of its outline covered by YOLO, IoU of the best-matching instance
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "/Users/justin/School/Fall2026")
import mps_fix  # noqa: E402,F401
from ultralytics import YOLO  # noqa: E402

D = Path(__file__).resolve().parent / "data"
W = "/Users/justin/School/Fall2026/runs/segment/house_seg/weights/best.pt"
O, CROP, UP = (448 - 224) // 2, 224, 734      # 448 px at 0.5 m -> 734 px at 0.305 m (the YOLO training scale)
CONF = 0.05


def main():
    rows = list(csv.DictReader(open(D / "buildings.csv")))
    ctx = np.load(D / "ctx_after.npy", mmap_mode="r")
    tgt = np.load(D / "mask_target.npy", mmap_mode="r")
    out = np.lib.format.open_memmap(D / "mask_yolo.npy", "w+", np.uint8, (len(rows), CROP, CROP))
    model = YOLO(W)
    stats = []
    for i, r in enumerate(rows):
        if r["area"] == "Boone":
            out[i] = 255
            stats.append((i, -1, -1))
            continue
        img = cv2.resize(np.ascontiguousarray(ctx[i]), (UP, UP), interpolation=cv2.INTER_CUBIC)
        res = model.predict(img[..., ::-1], imgsz=736, conf=CONF, iou=0.7, max_det=1000, retina_masks=True,
                            device="mps", verbose=False)[0]
        t = tgt[i] > 0
        if res.masks is None:
            out[i] = 0
            stats.append((i, 0.0, 0.0))
            continue
        inst = res.masks.data.cpu().numpy() > 0.5
        inst = np.stack([cv2.resize(m.astype(np.uint8), (448, 448), interpolation=cv2.INTER_NEAREST)
                         for m in inst])[:, O:O + CROP, O:O + CROP] > 0
        out[i] = inst.any(0)
        iou = max(((m & t).sum() / max((m | t).sum(), 1) for m in inst), default=0.0)
        stats.append((i, round(float((inst.any(0) & t).sum() / max(t.sum(), 1)), 4), round(float(iou), 4)))
        if i % 200 == 0:
            print(i, flush=True)
    out.flush()
    with open(D / "b2.csv", "w") as f:
        f.write("idx,yolo_cover,yolo_iou\n" + "".join(f"{a},{b},{c}\n" for a, b, c in stats))
    s = np.array([x[1:] for x in stats if x[1] >= 0])
    print(f"{len(s)} buildings: median cover {np.median(s[:, 0]):.2f}, median best IoU {np.median(s[:, 1]):.2f},"
          f" found (IoU>=0.5) {np.mean(s[:, 1] >= 0.5):.2%}")


if __name__ == "__main__":
    main()
