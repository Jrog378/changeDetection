"""Version A retry (PLAN Amendment 8, C4): encoder-free Gemma 4 12B on 48 m before|after crops.
Changes from Version A: tighter crop; lr 2e-5 with warm-up (was 1e-4, none); the patch input is trained too
(LoRA on its quantised linear layers, its norms and position table unfrozen); answer ends with <turn|>; and every
100 steps a collapse check on the validation houses (do the answers still differ from house to house?).
    .venv-vlm/bin/python src/vlmA2.py train --fold fold_TFD ;  .venv-vlm/bin/python src/vlmA2.py score --fold fold_TFD
"""
import argparse, json, random, time
from pathlib import Path
import numpy as np
import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
from mlx_vlm import load
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import prepare_inputs, should_add_special_tokens
from mlx_vlm.trainer.peft.utils import get_peft_model

HERE = Path(__file__).resolve().parents[1]
CLASSES = json.load(open(HERE / "data/meta.json"))["classes"]
MODEL = "mlx-community/gemma-4-12B-it-qat-4bit"
PREFIX = '{"label": "'


def dequant(q):
    """4-bit quantised linear -> ordinary full-precision linear, so its weights can be trained directly."""
    w = mx.dequantize(q.weight, q.scales, q.biases, q.group_size, q.bits).astype(mx.float32)
    lin = nn.Linear(w.shape[1], w.shape[0], bias="bias" in q)
    lin.weight = w
    if "bias" in q: lin.bias = q.bias.astype(mx.float32)
    return lin


class Setup:
    def __init__(self, weights=None, lora=True, proj=False):
        self.model, self.proc = load(MODEL)
        m = self.model
        self.tok = getattr(self.proc, "tokenizer", self.proc)
        m.freeze()
        if proj:   # Amendment 13: train ONLY Gemma's built-in image projection; the language model stays frozen
            m.vision_embedder.patch_dense = dequant(m.vision_embedder.patch_dense)
            m.embed_vision.embedding_projection = dequant(m.embed_vision.embedding_projection)
            m.freeze(); m.vision_embedder.unfreeze(); m.embed_vision.unfreeze()
        elif lora:
            get_peft_model(m.language_model, rank=16, alpha=32.0, dropout=0.05, freeze=True, verbose=False)
            for part in ("vision_embedder", "embed_vision"):
                try:
                    get_peft_model(getattr(m, part), rank=16, alpha=32.0, dropout=0.0, freeze=True, verbose=False)
                except Exception as e:
                    print("no LoRA on", part, type(e).__name__, str(e)[:80], flush=True)
            m.freeze()
            m.unfreeze(keys=["lora_a", "lora_b"], strict=False)
            m.vision_embedder.unfreeze(keys=["pos_embedding"], strict=False)
            for nm in ("patch_ln1", "patch_ln2", "pos_norm"):
                getattr(m.vision_embedder, nm).unfreeze()
        if weights:
            m.load_weights(str(weights), strict=False)
        self.special = should_add_special_tokens(m.config.model_type, self.proc)
        base = self.tok.encode(PREFIX, add_special_tokens=False)
        self.first = [self.tok.encode(PREFIX + c, add_special_tokens=False)[len(base)] for c in CLASSES]
        self.cls_pos = len(base)
        self.eot = "<turn|>"

    def inputs(self, row, answer=None):
        text = apply_chat_template(self.proc, self.model.config, row["messages"][0]["content"], num_images=1)
        full = text + (answer + self.eot if answer is not None else PREFIX)
        inp = prepare_inputs(self.proc, images=row["images"], prompts=full, add_special_tokens=self.special)
        n_ans = len(self.tok.encode(answer + self.eot, add_special_tokens=False)) if answer is not None else 0
        return inp, n_ans

    def logits(self, model, inp, keep=1):
        inp = dict(inp)
        ids, px = inp.pop("input_ids"), inp.pop("pixel_values", None)
        inp.pop("attention_mask", None)   # never pass it: a supplied mask REPLACES Gemma's causal mask (bug found 2026-12-02)
        out = model(ids, px, logits_to_keep=keep, **inp)
        return out.logits if hasattr(out, "logits") else out

    def probs(self, row):
        inp, _ = self.inputs(row)
        z = np.array(self.logits(self.model, inp)[0, -1][mx.array(self.first)].astype(mx.float32))
        p = np.exp(z - z.max())
        return p / p.sum()


def train(a):
    s = Setup(proj=a.proj_only)
    d = HERE / "data" / ("A2_" + a.fold)
    rows = [json.loads(l) for l in open(d / "train.jsonl")]
    val = [json.loads(l) for l in open(d / "valid.jsonl")]
    if a.limit: rows = rows[:a.limit]
    out = HERE / "out" / ("vlmA3" if a.proj_only else "vlmA2") / a.fold; out.mkdir(parents=True, exist_ok=True)
    sel = mx.array(s.first)

    def loss_fn(model, inp, n_ans, tgt):
        lg = s.logits(model, inp, keep=n_ans + 1)[0, :-1].astype(mx.float32)
        return nn.losses.cross_entropy(lg, tgt).mean()

    lg_fn = nn.value_and_grad(s.model, loss_fn)
    steps = a.epochs * len(rows) // a.accum
    warm = max(1, min(50, steps // 10))
    opt = optim.AdamW(learning_rate=optim.join_schedules([optim.linear_schedule(a.lr * 0.05, a.lr, warm), optim.cosine_decay(a.lr, steps - warm, a.lr * 0.05)], [warm]),
                      weight_decay=0.01, eps=1e-6)
    print("trainable", sum(v.size for _, v in tree_flatten(s.model.trainable_parameters())), "steps", steps, "rows", len(rows), flush=True)
    rnd = random.Random(662); t0 = time.time(); acc = None; run = []; k = 0
    for ep in range(a.epochs):
        rnd.shuffle(rows)
        for n, r in enumerate(rows):
            ans = r["messages"][1]["content"]
            inp, n_ans = s.inputs(r, ans)
            tgt = mx.array(s.tok.encode(ans + s.eot, add_special_tokens=False))
            l, g = lg_fn(s.model, inp, n_ans, tgt)
            acc = g if acc is None else tree_map(lambda x, y: x + y, acc, g)
            mx.eval(l, acc); run.append(l.item())
            if (n + 1) % a.accum == 0:
                acc, gn = optim.clip_grad_norm(tree_map(lambda x: x / a.accum, acc), 1.0)
                opt.update(s.model, acc); mx.eval(s.model.parameters(), opt.state); acc = None; k += 1
                if k % 25 == 0:
                    print(f"ep {ep + 1} step {k}/{steps} loss {np.mean(run[-100:]):.3f} gnorm {gn.item():.2f} {(time.time() - t0) / 60:.1f} min", flush=True)
                if k % 100 == 0 or k == steps:
                    s.model.eval()
                    P = np.array([s.probs(v) for v in val[:40]]); yv = [CLASSES.index(json.loads(v["messages"][1]["content"])["label"]) for v in val[:40]]
                    s.model.train()
                    print(f"  COLLAPSE CHECK step {k}: std of probabilities across {len(P)} val houses {P.std(0).round(3).tolist()} "
                          f"(Version A was <= 0.002) | val accuracy {np.mean(P.argmax(1) == np.array(yv)):.2f} | predicts {np.bincount(P.argmax(1), minlength=4).tolist()}", flush=True)
    mx.save_safetensors(str(out / "a2.safetensors"), dict(tree_flatten(s.model.trainable_parameters())))
    json.dump(vars(a), open(out / "train_args.json", "w")); print("TRAIN DONE", out, flush=True)


def score(a):
    d = HERE / "data" / ("A2_" + a.fold)
    if a.zero:
        s = Setup(lora=False); out = HERE / "out/vlm0_48" / a.fold
    else:
        out = HERE / "out" / ("vlmA3" if a.proj_only else "vlmA2") / a.fold; s = Setup(weights=out / "a2.safetensors", proj=a.proj_only)
    out.mkdir(parents=True, exist_ok=True); s.model.eval()
    prompt = json.loads(open(d / "valid.jsonl").readline())["messages"]
    ids = json.load(open(d / "split.json"))["test"]
    res, t0 = {}, time.time()
    for n, i in enumerate(ids):
        res[i] = s.probs(dict(images=[str(HERE / f"data/img48/{i}_pair.png")], messages=prompt)).round(5).tolist()
        if n % 50 == 0: print(f"{n}/{len(ids)} {(time.time() - t0) / (n + 1):.2f}s/bldg", flush=True)
    json.dump(res, open(out / "probs.json", "w")); print("SCORE DONE", out, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--fold", required=True)
    ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--limit", type=int); ap.add_argument("--zero", action="store_true")
    ap.add_argument("--proj-only", action="store_true")
    a = ap.parse_args()
    {"train": train, "score": score}[a.cmd](a)
