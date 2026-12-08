"""Version B out of the box (PLAN Amendment 19): DINOv2 tokens -> projector at its random starting weights ->
frozen Gemma 4 12B, no training. Fold TFD held-out houses, same scoring as vlmB.py.  -> out/vlmB_0/fold_TFD
"""
import json, sys, time
from pathlib import Path
import numpy as np
import mlx.core as mx
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlmB import HERE, Setup

fold = sys.argv[1] if len(sys.argv) > 1 else "fold_TFD"
mx.random.seed(662)
s = Setup(adapter_dir=None, lora=False); s.vb.eval()
out = HERE / "out/vlmB_0" / fold; out.mkdir(parents=True, exist_ok=True)
ids, _ = s.ids(); sel = mx.array(s.first); res = {}; t0 = time.time()
for n, i in enumerate(json.load(open(HERE / f"data/{fold}/split.json"))["test"]):
    z = np.array(s.logits(s.vb, ids, s.feats(i))[0, -1][sel].astype(mx.float32))
    p = np.exp(z - z.max()); res[i] = (p / p.sum()).round(5).tolist()
    if n % 50 == 0: print(f"{n} {(time.time() - t0) / (n + 1):.2f}s/bldg", flush=True)
json.dump(res, open(out / "probs.json", "w")); print("SCORE DONE", out, flush=True)
