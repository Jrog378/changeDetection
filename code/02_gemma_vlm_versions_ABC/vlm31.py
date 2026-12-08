"""Gemma 4 31B through its OWN vision encoder, without and with training (PLAN Amendment 17; C2 / C3 of Amendment 8).
Same 48 m before|after pair crops, prompt and scoring as the 12B arms (src/vlmA2.py).
  31B-0  no training                                              -> out/vlm31_0
  31B-V  LoRA on the vision encoder + embed_vision, Gemma frozen  -> out/vlm31_V
    .venv-vlm/bin/python src/vlm31.py probe --fold fold_TFD            # leak check + 10-step timing, scores nothing
    .venv-vlm/bin/python src/vlm31.py score --fold fold_TFD --zero
    .venv-vlm/bin/python src/vlm31.py train --fold fold_TFD ; .venv-vlm/bin/python src/vlm31.py score --fold fold_TFD
"""
import argparse, json, random, time
from pathlib import Path
import numpy as np
import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
from mlx_vlm import load
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import prepare_inputs, should_add_special_tokens
from mlx_vlm.trainer.peft.lora_layers import LoRALinear

HERE = Path(__file__).resolve().parents[1]
CLASSES = json.load(open(HERE / "data/meta.json"))["classes"]
MODEL = "mlx-community/gemma-4-31b-it-4bit"
PREFIX = '{"label": "'


def add_lora(root, rank=16, alpha=32.0):
    """Wrap every (quantised) linear layer under `root` with LoRA; returns how many were wrapped."""
    todo = []
    for _, mod in root.named_modules():
        for k, child in mod.children().items():
            # input_proj is skipped: mlx-vlm reads its .weight.dtype directly, which a LoRA wrapper does not expose
            if isinstance(child, (nn.Linear, nn.QuantizedLinear)) and k != "input_proj":
                todo.append((mod, k, child))
    for mod, k, child in todo:
        setattr(mod, k, LoRALinear.from_base(child, r=rank, scale=alpha / rank, dropout=0.0))
    return len(todo)


class Setup:
    def __init__(self, weights=None, lora=True):
        self.model, self.proc = load(MODEL)
        m = self.model
        self.tok = getattr(self.proc, "tokenizer", self.proc)
        m.freeze()
        if lora:
            n = add_lora(m.vision_tower) + add_lora(m.embed_vision)
            m.freeze(); m.vision_tower.unfreeze(keys=["lora_a", "lora_b"], strict=False)
            m.embed_vision.unfreeze(keys=["lora_a", "lora_b"], strict=False)
            names = [k for k, _ in tree_flatten(m.trainable_parameters())]
            assert names and not any(k.startswith("language_model") for k in names), "language model must stay frozen"
            print("LoRA on", n, "linear layers of the vision side;", len(names), "trainable arrays", flush=True)
        if weights:
            m.load_weights(str(weights), strict=False)
        self.special = should_add_special_tokens(m.config.model_type, self.proc)
        base = self.tok.encode(PREFIX, add_special_tokens=False)
        self.first = [self.tok.encode(PREFIX + c, add_special_tokens=False)[len(base)] for c in CLASSES]
        assert len(set(self.first)) == 4, self.first
        self.eot = "<turn|>"

    def inputs(self, row, answer=None):
        text = apply_chat_template(self.proc, self.model.config, row["messages"][0]["content"], num_images=1)
        full = text + (answer + self.eot if answer is not None else PREFIX)
        inp = prepare_inputs(self.proc, images=row["images"], prompts=full, add_special_tokens=self.special)
        n_ans = len(self.tok.encode(answer + self.eot, add_special_tokens=False)) if answer is not None else 0
        return inp, n_ans

    def logits(self, model, inp, keep=1):
        inp = {k: v for k, v in dict(inp).items() if v is not None}
        ids, px = inp.pop("input_ids"), inp.pop("pixel_values", None)
        inp.pop("attention_mask", None)   # never pass it: a supplied mask REPLACES Gemma's causal mask (Amendment 15)
        out = model(ids, px, logits_to_keep=keep, **inp)   # mm_token_type_ids stays in: image tokens see each other
        return out.logits if hasattr(out, "logits") else out

    def probs(self, row):
        inp, _ = self.inputs(row)
        z = np.array(self.logits(self.model, inp)[0, -1][mx.array(self.first)].astype(mx.float32))
        p = np.exp(z - z.max())
        return p / p.sum()

    def answer_loss(self, model, inp, n_ans, tgt):
        lg = self.logits(model, inp, keep=n_ans + 1)[0, :-1].astype(mx.float32)
        return nn.losses.cross_entropy(lg, tgt).mean()


def gb():
    return f"{mx.get_peak_memory() / 2**30:.1f} GB peak"


def probe(a):
    """Leak check of Amendment 15 on 6 training rows, then a 10-step timing run. No held-out house is scored."""
    d = HERE / "data" / ("A2_" + a.fold)
    rows = [json.loads(l) for l in open(d / "train.jsonl")]
    s = Setup(lora=True)
    inp, n_ans = s.inputs(rows[0], rows[0]["messages"][1]["content"])
    print("inputs:", {k: (tuple(v.shape) if hasattr(v, "shape") else type(v).__name__) for k, v in dict(inp).items()}, flush=True)
    print("LEAK CHECK (untrained loss on the class word; near zero on every row would mean the answer is visible):", flush=True)
    for r in rows[:6]:
        ans = r["messages"][1]["content"]
        inp, n_ans = s.inputs(r, ans)
        lg = s.logits(s.model, inp, keep=n_ans + 1)[0, :-1].astype(mx.float32)
        tgt = mx.array(s.tok.encode(ans + s.eot, add_special_tokens=False))
        per = nn.losses.cross_entropy(lg, tgt)
        k = len(s.tok.encode(PREFIX, add_special_tokens=False))
        print(f"  {ans:28s} class-word loss {per[k].item():.3f}  mean answer loss {per.mean().item():.3f}", flush=True)
    lg_fn = nn.value_and_grad(s.model, s.answer_loss)
    opt = optim.AdamW(learning_rate=1e-4, weight_decay=0.01, eps=1e-6)
    acc, t0, ts = None, time.time(), []
    for n, r in enumerate(rows[:40]):
        ans = r["messages"][1]["content"]
        inp, n_ans = s.inputs(r, ans)
        tgt = mx.array(s.tok.encode(ans + s.eot, add_special_tokens=False))
        t1 = time.time()
        l, g = lg_fn(s.model, inp, n_ans, tgt)
        acc = g if acc is None else tree_map(lambda x, y: x + y, acc, g)
        mx.eval(l, acc); ts.append(time.time() - t1)
        if (n + 1) % 4 == 0:
            acc, gn = optim.clip_grad_norm(tree_map(lambda x: x / 4, acc), 1.0)
            opt.update(s.model, acc); mx.eval(s.model.parameters(), opt.state); acc = None
            print(f"step {(n + 1) // 4}/10 loss {l.item():.3f} gnorm {gn.item():.2f} {np.mean(ts[-4:]):.1f} s/example {gb()}", flush=True)
    per = float(np.median(ts[4:]))
    print(f"TIMING {per:.1f} s/example (median after the first step); {len(rows)} rows -> {per * len(rows) / 3600:.2f} h per epoch, "
          f"{3 * per * len(rows) / 3600:.2f} h for 3 epochs (plus collapse checks); {gb()}", flush=True)


def train(a):
    s = Setup(lora=True)
    d = HERE / "data" / ("A2_" + a.fold)
    rows = [json.loads(l) for l in open(d / "train.jsonl")]
    val = [json.loads(l) for l in open(d / "valid.jsonl")]
    if a.limit: rows = rows[:a.limit]
    out = HERE / "out/vlm31_V" / a.fold; out.mkdir(parents=True, exist_ok=True)
    lg_fn = nn.value_and_grad(s.model, s.answer_loss)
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
                    print(f"ep {ep + 1} step {k}/{steps} loss {np.mean(run[-100:]):.3f} gnorm {gn.item():.2f} {(time.time() - t0) / 60:.1f} min {gb()}", flush=True)
                if k % 100 == 0 or k == steps:
                    s.model.eval()
                    P = np.array([s.probs(v) for v in val[:40]]); yv = [CLASSES.index(json.loads(v["messages"][1]["content"])["label"]) for v in val[:40]]
                    s.model.train()
                    print(f"  COLLAPSE CHECK step {k}: std of probabilities across {len(P)} val houses {P.std(0).round(3).tolist()} "
                          f"| val accuracy {np.mean(P.argmax(1) == np.array(yv)):.2f} | predicts {np.bincount(P.argmax(1), minlength=4).tolist()}", flush=True)
                    mx.save_safetensors(str(out / "v.safetensors"), dict(tree_flatten(s.model.trainable_parameters())))
                    if k == 300 and (P.std(0) <= 0.005).all():
                        print("STOP RULE: collapsed at step 300 (Amendment 17); run ended.", flush=True)
                        json.dump(dict(vars(a), stopped_at=k), open(out / "train_args.json", "w")); return
    mx.save_safetensors(str(out / "v.safetensors"), dict(tree_flatten(s.model.trainable_parameters())))
    json.dump(vars(a), open(out / "train_args.json", "w")); print("TRAIN DONE", out, flush=True)


def score(a):
    d = HERE / "data" / ("A2_" + a.fold)
    if a.zero:
        s = Setup(lora=False); out = HERE / "out/vlm31_0" / a.fold
    else:
        out = HERE / "out/vlm31_V" / a.fold; s = Setup(weights=out / "v.safetensors", lora=True)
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
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--limit", type=int); ap.add_argument("--zero", action="store_true")
    a = ap.parse_args()
    {"train": train, "score": score, "probe": probe}[a.cmd](a)
