"""Layer C: the HRC_WHU DINOv2 cloud model (`hrc_dinov2/out/lpft/best.pt`) on every building's 448 px context window,
both dates. The model never saw Maxar imagery, so the montages must be looked at before the layer is used.

    /Users/justin/School/.venv/bin/python cloud.py
      -> data/cloud_after.npy, data/cloud_before.npy   float16 [N, 224, 224] cloud probability on the model crop
      -> data/cloud.csv                                per building: share of crop / of building with p >= 0.5
      -> data/cloud_montage_<date>.png                 the 24 cloudiest crops (image | mask overlay)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "/Users/justin/School/experiments/hrc_dinov2")
import hrc_dino as H  # noqa: E402

D = Path(__file__).resolve().parent / "data"
RUN = Path("/Users/justin/School/experiments/hrc_dinov2/out/lpft")
CROP, O = 224, (448 - 224) // 2


def main():
    cfg = json.load(open(RUN / "config.json"))
    H.PREC["dtype"] = H.AMP[cfg.get("amp", "fp32")]
    model = H.Seg(cfg.get("head", "linear"))
    model.load_state_dict(torch.load(RUN / "best.pt", map_location="cpu")["state"])
    model.to(H.DEV).eval()
    tgt = np.load(D / "mask_target.npy", mmap_mode="r")
    share = {}
    for d in ("after", "before"):
        ctx = np.load(D / f"ctx_{d}.npy", mmap_mode="r")
        N = len(ctx)
        out = np.lib.format.open_memmap(D / f"cloud_{d}.npy", "w+", np.float16, (N, CROP, CROP))
        with torch.no_grad():
            for i in range(0, N, 8):
                x = np.ascontiguousarray(ctx[i:i + 8])
                p = torch.sigmoid(model(H.norm(x)))[:, 0, O:O + CROP, O:O + CROP]
                out[i:i + 8] = p.float().cpu().numpy().astype(np.float16)
        out.flush()
        cm = out >= 0.5
        share[f"cloud_crop_{d}"] = cm.mean((1, 2))
        share[f"cloud_bldg_{d}"] = (cm & (tgt > 0)).sum((1, 2)) / np.maximum(tgt.sum((1, 2)), 1)
        share[f"cloud_pmean_{d}"] = out.astype(np.float32).mean((1, 2))
        top = np.argsort(-share[f"cloud_crop_{d}"])[:24]
        tiles = []
        for k in top:
            im = ctx[k, O:O + CROP, O:O + CROP].astype(np.float32)
            ov = im.copy()
            ov[cm[k]] = 0.5 * ov[cm[k]] + 0.5 * np.array([255, 0, 255])
            tiles.append(np.concatenate([im, ov], 1))
        rows = [np.concatenate(tiles[r * 4:(r + 1) * 4], 1) for r in range(6)]
        Image.fromarray(np.concatenate(rows, 0).astype(np.uint8)).save(D / f"cloud_montage_{d}.png")
        print(d, f"buildings with >5% of crop cloudy: {(share[f'cloud_crop_{d}'] > 0.05).sum()},"
                 f" >5% of building cloudy: {(share[f'cloud_bldg_{d}'] > 0.05).sum()}", flush=True)
    with open(D / "cloud.csv", "w") as f:
        ks = list(share)
        f.write("idx," + ",".join(ks) + "\n")
        for i in range(len(tgt)):
            f.write(f"{i}," + ",".join(f"{share[k][i]:.4f}" for k in ks) + "\n")


if __name__ == "__main__":
    main()
