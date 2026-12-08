"""Score a (fine-tuned) Gemma 4 VLM on held-out buildings. One forward pass per building: the prompt + assistant
prefix '{"label": "' and the next-token logits of the four class words -> class probabilities (no free text, no
parsing failures). Also used for the demo (--ids) and for the zero-shot baseline (no --adapter).
    .venv-vlm/bin/python src/vlm_score.py --fold fold_TFD --adapter out/vlmA/fold_TFD/adapters.safetensors --out out/vlmA/fold_TFD
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx_vlm import load
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import prepare_inputs
from mlx_vlm.utils import should_add_special_tokens

HERE = Path(__file__).resolve().parents[1]
META = json.load(open(HERE / "data/meta.json"))
CLASSES, PROMPT = META["classes"], META["prompt"]
MODEL = "mlx-community/gemma-4-12B-it-qat-4bit"
PREFIX = '{"label": "'


class Scorer:
    def __init__(self, adapter=None, model=MODEL, pair=True):
        self.pair = pair
        self.model, self.proc = load(model, adapter_path=adapter)
        self.cfg = self.model.config
        tok = getattr(self.proc, "tokenizer", self.proc)
        base = tok.encode(PREFIX, add_special_tokens=False)
        self.first = []
        for c in CLASSES:
            ids = tok.encode(PREFIX + c, add_special_tokens=False)
            self.first.append(ids[len(base)] if ids[:len(base)] == base else tok.encode(c, add_special_tokens=False)[0])
        assert len(set(self.first)) == 4, ("class first tokens collide", self.first)
        n = 1 if pair else 2
        self.text = apply_chat_template(self.proc, self.cfg, META["prompt_A"] if pair else PROMPT, num_images=n) + PREFIX
        self.special = should_add_special_tokens(self.cfg.model_type, self.proc)

    def probs(self, i):
        imgs = ([str(HERE / f"data/img/{i}_pair.png")] if self.pair else
                [str(HERE / f"data/img/{i}_before.png"), str(HERE / f"data/img/{i}_after.png")])
        inp = prepare_inputs(self.proc, images=imgs, prompts=self.text, add_special_tokens=self.special)
        ids, px = inp.pop("input_ids"), inp.pop("pixel_values", None)
        inp.pop("attention_mask", None)   # never pass it: a supplied mask REPLACES Gemma's causal mask (bug found 2026-12-02)
        out = self.model(ids, px, **inp)
        lg = (out.logits if hasattr(out, "logits") else out)[0, -1]
        z = np.array(lg[mx.array(self.first)].astype(mx.float32))
        p = np.exp(z - z.max())
        return p / p.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", nargs="*", type=int)
    ap.add_argument("--two-images", action="store_true")
    a = ap.parse_args()
    ids = a.ids or json.load(open(HERE / f"data/{a.fold}/split.json"))["test"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    s = Scorer(a.adapter, pair=not a.two_images)
    res, t0 = {}, time.time()
    for n, i in enumerate(ids):
        res[i] = s.probs(i).round(5).tolist()
        if a.ids:
            print(i, {c: round(v, 3) for c, v in zip(CLASSES, res[i])}, "->", CLASSES[int(np.argmax(res[i]))], flush=True)
        if n % 50 == 0:
            print(f"{n}/{len(ids)} {(time.time() - t0) / (n + 1):.2f}s/bldg", flush=True)
    json.dump(res, open(out / "probs.json", "w"))
    print("SCORE DONE", out, flush=True)


if __name__ == "__main__":
    main()
