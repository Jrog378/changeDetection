"""Arm VB: frozen DINOv2 ViT-L/14 patch tokens -> trained MLP projector -> Gemma 4 12B (+ LoRA on the language model).
Gemma's own vision tower is bypassed: each image becomes 256 DINO tokens placed at Gemma's image-token positions
(via cached_image_features). Same prompt, target, folds and scoring rule as VA (PLAN.md).
    .venv-vlm/bin/python src/vlmB.py train --fold fold_TFD
    .venv-vlm/bin/python src/vlmB.py score --fold fold_TFD
"""
import argparse, json, math, random, time
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_vlm import load
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import should_add_special_tokens
from mlx_vlm.trainer.peft.utils import get_peft_model

HERE = Path(__file__).resolve().parents[1]
META = json.load(open(HERE / "data/meta.json"))
CLASSES, PROMPT = META["classes"], META["prompt"]
MODEL = "mlx-community/gemma-4-12B-it-qat-4bit"
TOKENS = Path("/Users/justin/School/experiments/ian_dino_layers/data/tokens.npy")   # [N, 2, 256, 1024] fp16
PREFIX = '{"label": "'
NTOK = 64                                   # DINO 16x16 patch grid avg-pooled 2x2 -> 8x8 per image


class Projector(nn.Module):
    """DINO tokens -> Gemma's vision-embedding space. Mirrors Gemma's own patch embedder (LN -> Linear -> LN), then
    Gemma's PRETRAINED 2-D position embedding, position norm and embed_vision (frozen, held by reference)."""

    def __init__(self, d_in, d_mm, gemma):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_in)
        self.l1 = nn.Linear(d_in, d_mm)
        self.l2 = nn.Linear(d_mm, d_mm)
        self.ln2 = nn.LayerNorm(d_mm)
        self.when = mx.zeros((2, 1, d_mm))                       # learned before / after tag
        g = 8
        yy, xx = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
        self._xy = (mx.array(xx.reshape(-1)), mx.array(yy.reshape(-1)))
        self._gemma = [gemma]                                    # list: not registered as a sub-module

    def __call__(self, t):                                       # t [2, 64, 1024]
        g = self._gemma[0]
        ve = g.vision_embedder
        h = self.ln2(self.l2(nn.gelu(self.l1(self.ln1(t)))))
        pos = ve.pos_embedding[self._xy[0], 0] + ve.pos_embedding[self._xy[1], 1]   # [64, d_mm]
        h = ve.pos_norm(h + pos[None] + self.when)
        out = g.embed_vision(h)
        return out.reshape(-1, out.shape[-1])


class VB(nn.Module):
    def __init__(self, model, proj):
        super().__init__()
        self.model, self.proj = model, proj


class Setup:
    def __init__(self, adapter_dir=None, rank=16, alpha=32.0, lora=False):
        model, self.proc = load(MODEL)
        self.cfg = model.config
        self.tok = getattr(self.proc, "tokenizer", self.proc)
        model.freeze()
        if lora:                                  # off by default since Amendment 6 (LoRA runs diverged)
            get_peft_model(model.language_model, rank=rank, alpha=alpha, dropout=0.05, freeze=True, verbose=True)
            model.freeze()
            model.language_model.unfreeze(keys=["lora_a", "lora_b"], strict=False)
        self.vb = VB(model, Projector(1024, self.cfg.vision_config.mm_embed_dim, model))
        if adapter_dir:
            self.vb.load_weights(str(Path(adapter_dir) / "vb.safetensors"), strict=False)
        self.special = should_add_special_tokens(self.cfg.model_type, self.proc)
        text = apply_chat_template(self.proc, self.cfg, PROMPT, num_images=2)
        ph = getattr(self.proc, "image_token", None)
        boi, eoi = getattr(self.proc, "boi_token", ""), getattr(self.proc, "eoi_token", "")
        n = text.count(ph)
        assert n == 2, ("expected 2 image placeholders", n, ph, text[:300])
        full = boi + ph * NTOK + eoi
        self.prompt = text.replace(ph, "\x00").replace("\x00", full)
        if text.count(boi + ph + eoi) == 2:              # template already wraps the placeholder
            self.prompt = text.replace(boi + ph + eoi, full)
        self.img_id = self.cfg.image_token_id
        self.tokens = np.load(TOKENS, mmap_mode="r")
        base = self.tok.encode(PREFIX, add_special_tokens=False)
        self.first = []
        for c in CLASSES:
            ids = self.tok.encode(PREFIX + c, add_special_tokens=False)
            self.first.append(ids[len(base)])
        assert len(set(self.first)) == 4
        # Gemma 4 closes a turn with "<turn|>" (template: ...<turn|>\n<|turn>model\n...); "<eos>" is not predictable
        self.eot = "<turn|>" if "<turn|>" in self.tok.get_vocab() else "<end_of_turn>"

    def ids(self, answer=None):
        p = self.tok.encode(self.prompt, add_special_tokens=self.special)
        if answer is None:
            return p + self.tok.encode(PREFIX, add_special_tokens=False), None
        a = self.tok.encode(answer + self.eot, add_special_tokens=False)
        return p + a, len(p)

    def feats(self, i):
        t = np.asarray(self.tokens[i], dtype=np.float32).reshape(2, 8, 2, 8, 2, 1024).mean((2, 4))
        return mx.array(t.reshape(2, 64, 1024))

    def logits(self, vb, ids, t, keep=1):
        x = mx.array(ids)[None]
        f = vb.proj(t)
        assert int((x == self.img_id).sum()) == f.shape[0]
        out = vb.model(x, pixel_values=mx.zeros((1,)), cached_image_features=f, logits_to_keep=keep)
        return out.logits if hasattr(out, "logits") else out


def train(a):
    s = Setup(rank=16, alpha=32.0, lora=a.lora)
    d = HERE / "data" / a.fold
    rows = [json.loads(l) for l in open(d / "train.jsonl")]
    if a.limit:
        rows = rows[:a.limit]
    out = HERE / (a.outdir or "out/vlmB") / a.fold
    out.mkdir(parents=True, exist_ok=True)
    data = []
    for r in rows:
        ans = r["messages"][1]["content"]
        ids, start = s.ids(ans)
        data.append((r["idx"], ids, start))

    def loss_fn(vb, ids, start, t):
        n = len(ids) - start + 1
        lg = s.logits(vb, ids, t, keep=n)[0, :-1].astype(mx.float32)
        tgt = mx.array(ids[start:])
        return nn.losses.cross_entropy(lg, tgt).mean()

    lg_fn = nn.value_and_grad(s.vb, loss_fn)
    steps = a.epochs * len(data) // a.accum
    sched = optim.cosine_decay(a.lr, steps, a.lr * 0.1)
    opt = optim.Adam(learning_rate=sched)
    rnd = random.Random(662)
    ntr = sum(v.size for _, v in tree_flatten(s.vb.trainable_parameters()))
    print("trainable params", ntr, "steps", steps, flush=True)
    t0, acc, run, k = time.time(), None, [], 0
    for ep in range(a.epochs):
        rnd.shuffle(data)
        for n, (i, ids, start) in enumerate(data):
            tt = time.time()
            l, g = lg_fn(s.vb, ids, start, s.feats(i))
            acc = g if acc is None else tree_map2(acc, g)
            mx.eval(l, acc)
            run.append(l.item())
            if a.limit:
                print(f"  micro {n} {time.time() - tt:.2f}s loss {run[-1]:.3f}", flush=True)
            if (n + 1) % a.accum == 0:
                acc = tree_scale(acc, 1.0 / a.accum)
                acc, gn = optim.clip_grad_norm(acc, 1.0)
                opt.update(s.vb, acc)
                mx.eval(s.vb.parameters(), opt.state)
                acc, k = None, k + 1
                if k % 25 == 0 or a.limit:
                    print(f"ep {ep + 1} step {k}/{steps} loss {np.mean(run[-100:]):.4f} gnorm {gn.item():.2f} "
                          f"{(time.time() - t0) / 60:.1f} min", flush=True)
    s.vb.save_weights(str(out / "vb.safetensors"))
    json.dump(vars(a), open(out / "train_args.json", "w"))
    print("TRAIN DONE", out, flush=True)


def tree_map2(a, b):
    from mlx.utils import tree_map
    return tree_map(lambda x, y: x + y, a, b)


def tree_scale(a, c):
    from mlx.utils import tree_map
    return tree_map(lambda x: x * c, a)


def score(a):
    out = HERE / (a.outdir or "out/vlmB") / a.fold
    s = Setup(adapter_dir=out)
    if a.live:                                     # demo: same weights, results kept apart from the fold scores
        out = HERE / "out/live_B" / a.fold
        out.mkdir(parents=True, exist_ok=True)
    ids_test = a.ids or json.load(open(HERE / f"data/{a.fold}/split.json"))["test"]
    res, t0 = {}, time.time()
    ids, _ = s.ids()
    sel = mx.array(s.first)
    for n, i in enumerate(ids_test):
        lg = s.logits(s.vb, ids, s.feats(i))[0, -1]
        z = np.array(lg[sel].astype(mx.float32))
        p = np.exp(z - z.max())
        res[i] = (p / p.sum()).round(5).tolist()
        if a.ids:
            print(i, {c: round(v, 3) for c, v in zip(CLASSES, res[i])}, "->", CLASSES[int(np.argmax(res[i]))], flush=True)
        if n % 50 == 0:
            print(f"{n}/{len(ids_test)} {(time.time() - t0) / (n + 1):.2f}s/bldg", flush=True)
    json.dump(res, open(out / "probs.json", "w"))
    print("SCORE DONE", out, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--fold", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ids", nargs="*", type=int)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--outdir")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--lora", action="store_true")
    a = ap.parse_args()
    {"train": train, "score": score}[a.cmd](a)
