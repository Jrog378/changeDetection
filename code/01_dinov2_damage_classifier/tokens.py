"""Frozen DINOv2 patch tokens for every building, both dates (GGS 662 input: grey, before matched to after, 224 px).

    /Users/justin/School/.venv/bin/python tokens.py
      -> data/tokens.npy   float16 [N, 2, 256, 1024]  (before, after) final-layer patch tokens (after the last norm)
"""
import numpy as np
import timm
import torch

from common import D, DEV, DIM, MODEL, NP, TOKENS, grey_pair, to_input


def main():
    vit = timm.create_model(MODEL, pretrained=True, num_classes=0, img_size=224).to(DEV).eval()
    cb, ca = (np.load(D / f"ctx_{d}.npy", mmap_mode="r") for d in ("before", "after"))
    N = len(ca)
    out = np.lib.format.open_memmap(TOKENS, "w+", np.float16, (N, 2, NP, DIM))
    with torch.no_grad(), torch.autocast("mps", dtype=torch.bfloat16):
        for i in range(0, N, 16):
            pairs = [grey_pair(cb[k], ca[k]) for k in range(i, min(i + 16, N))]
            x = torch.from_numpy(to_input(np.array(pairs)).reshape(-1, 3, 224, 224)).to(DEV)
            t = vit.forward_features(x)[:, vit.num_prefix_tokens:]
            out[i:i + len(pairs)] = t.float().cpu().numpy().reshape(len(pairs), 2, NP, DIM).astype(np.float16)
            if i % 320 == 0:
                print(i, flush=True)
    out.flush()


if __name__ == "__main__":
    main()
