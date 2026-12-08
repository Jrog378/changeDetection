"""Arm VB (v2, PLAN Amendment 6): frozen DINOv2 ViT-L/14 -> trained projector -> Gemma 4 12B.
Image tokens given to Gemma (35 per building, in place of its own patch tokens):
  3 building tokens  = DINO patch tokens pooled over the building outline: before, after, after - before
                       (the same features the best DINO probe lp_LB uses)
  32 context tokens  = the 16x16 DINO grid of the 224 m scene, average-pooled to 4x4, before and after
Stage 1 (default): Gemma fully frozen, only the projector learns (LLaVA stage 1).
Stage 2 (--lora --init <stage-1 dir>): LoRA on the language model at a low learning rate.
    .venv-vlm/bin/python src/vlmB.py train --fold fold_TFD
    .venv-vlm/bin/python src/vlmB.py score --fold fold_TFD
"""
import argparse, json, random, time
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
from mlx_vlm import load
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import should_add_special_tokens
from mlx_vlm.trainer.peft.utils import get_peft_model

HERE = Path(__file__).resolve().parents[1]
META = json.load(open(HERE / "data/meta.json"))
CLASSES = META["classes"]
MODEL = "mlx-community/gemma-4-12B-it-qat-4bit"
MODEL_ID = [MODEL]                                      # --model overrides (e.g. the 31B for comparison C1)
TOKENS = Path("/Users/justin/School/experiments/ian_dino_layers/data/tokens.npy")   # [N, 2, 256, 1024] fp16
BLDG = HERE / "data/dino_bldg.npy"                                                  # [N, 3072] before|after|diff
PREFIX = '{"label": "'
G = 4                       # context grid per image
NTOK = 3 + 2 * G * G        # 35
PROMPT = """The image tokens above are DINOv2 satellite features of one building at Fort Myers Beach, Florida: the building before Hurricane Ian (January 2022), the same building two days after landfall (30 September 2022), the change between the two, and then its surroundings before and after.
Classify the damage to the building: no damage, minor damage (roof elements missing, debris or water around it), major damage (partial wall or roof collapse, surrounded by water/mud/debris with clear damage), destroyed (collapsed, washed away, gone).
Reply with JSON only: {"label": "<class>"}"""


class Projector(nn.Module):
    """DINO features -> Gemma's vision-embedding space, ending in Gemma's own frozen pos_norm + embed_vision."""

    def __init__(self, d_in, d_mm, gemma):
        super().__init__()
        self.ln_b, self.ln_c = nn.LayerNorm(d_in), nn.LayerNorm(d_in)
        self.b1, self.b2 = nn.Linear(d_in, d_mm), nn.Linear(d_mm, d_mm)
        self.c1, self.c2 = nn.Linear(d_in, d_mm), nn.Linear(d_mm, d_mm)
        self.ln2 = nn.LayerNorm(d_mm)
        self.tag_b = mx.zeros((3, d_mm))                          # before / after / change
        self.tag_c = mx.zeros((2, 1, d_mm))                       # context before / after
        self.pos = mx.zeros((G * G, d_mm))                        # used only when Gemma has no patch embedder
        yy, xx = np.meshgrid(np.arange(G), np.arange(G), indexing="ij")
        self._xy = (mx.array(xx.reshape(-1)), mx.array(yy.reshape(-1)))
        self._gemma = [gemma]                                     # list: not registered as a sub-module

    def __call__(self, bld, ctx):                                 # bld [3, 1024], ctx [2, G*G, 1024]
        g = self._gemma[0]
        ve = getattr(g, "vision_embedder", None)
        hb = self.b2(nn.gelu(self.b1(self.ln_b(bld)))) + self.tag_b
        if ve is not None:                                        # 12B (encoder-free): reuse its patch positions
            pos = ve.pos_embedding[self._xy[0], 0] + ve.pos_embedding[self._xy[1], 1]
        else:                                                     # 31B: learned 4x4 position table (Amendment 8)
            pos = self.pos
        hc = self.c2(nn.gelu(self.c1(self.ln_c(ctx)))) + pos[None] + self.tag_c
        h = self.ln2(mx.concatenate([hb, hc.reshape(-1, hc.shape[-1])], 0))
        out = g.embed_vision((ve.pos_norm(h) if ve is not None else h)[None])
        return out.reshape(-1, out.shape[-1])


class VB(nn.Module):
    def __init__(self, model, proj):
        super().__init__()
        self.model, self.proj = model, proj


class Setup:
    def __init__(self, adapter_dir=None, lora=False, rank=16, alpha=32.0):
        model, self.proc = load(MODEL_ID[0])
        self.cfg = model.config
        self.tok = getattr(self.proc, "tokenizer", self.proc)
        model.freeze()
        if lora:
            get_peft_model(model.language_model, rank=rank, alpha=alpha, dropout=0.05, freeze=True, verbose=True)
            model.freeze()
            model.language_model.unfreeze(keys=["lora_a", "lora_b"], strict=False)
        vc = self.cfg.vision_config
        d_mm = getattr(vc, "mm_embed_dim", None) or vc.hidden_size
        self.vb = VB(model, Projector(1024, d_mm, model))
        if adapter_dir:
            self.vb.load_weights(str(Path(adapter_dir) / "vb.safetensors"), strict=False)
        self.special = should_add_special_tokens(self.cfg.model_type, self.proc)
        text = apply_chat_template(self.proc, self.cfg, PROMPT, num_images=1)
        ph = getattr(self.proc, "image_token", None)
        boi, eoi = getattr(self.proc, "boi_token", ""), getattr(self.proc, "eoi_token", "")
        assert text.count(ph) == 1, ("expected 1 image placeholder", text[:300])
        full = boi + ph * NTOK + eoi
        self.prompt = text.replace(boi + ph + eoi, full) if (boi + ph + eoi) in text else text.replace(ph, full)
        self.img_id = self.cfg.image_token_id
        self.tokens = np.load(TOKENS, mmap_mode="r")
        self.bldg = np.load(BLDG, mmap_mode="r")
        base = self.tok.encode(PREFIX, add_special_tokens=False)
        self.first = [self.tok.encode(PREFIX + c, add_special_tokens=False)[len(base)] for c in CLASSES]
        assert len(set(self.first)) == 4
        self.cls_pos = len(base)                                  # index of the class word inside the answer
        self.eot = "<turn|>" if "<turn|>" in self.tok.get_vocab() else "<end_of_turn>"
        self._p = self.tok.encode(self.prompt, add_special_tokens=self.special)
        assert sum(t == self.img_id for t in self._p) == NTOK

    def ids(self, answer=None):
        if answer is None:
            return self._p + self.tok.encode(PREFIX, add_special_tokens=False), None
        return self._p + self.tok.encode(answer + self.eot, add_special_tokens=False), len(self._p)

    def feats(self, i):
        k = 16 // G
        c = np.asarray(self.tokens[i], dtype=np.float32).reshape(2, G, k, G, k, 1024).mean((2, 4))
        return mx.array(np.asarray(self.bldg[i], dtype=np.float32).reshape(3, 1024)), mx.array(c.reshape(2, G * G, 1024))

    def logits(self, vb, ids, f, keep=1):
        out = vb.model(mx.array(ids)[None], pixel_values=mx.zeros((1,)), cached_image_features=vb.proj(*f),
                       logits_to_keep=keep)
        return out.logits if hasattr(out, "logits") else out


def train(a):
    s = Setup(adapter_dir=(HERE / a.init / a.fold) if a.init else None, lora=a.lora)
    rows = [json.loads(l) for l in open(HERE / "data" / a.fold / "train.jsonl")]
    if a.limit:
        rows = rows[:a.limit]
    out = HERE / a.outdir / a.fold
    out.mkdir(parents=True, exist_ok=True)
    data = []
    for r in rows:
        ids, start = s.ids(r["messages"][1]["content"])
        data.append((r["idx"], ids, start))
    sel = mx.array(s.first)

    def loss_fn(vb, ids, start, f):
        n = len(ids) - start + 1
        lg = s.logits(vb, ids, f, keep=n)[0, :-1].astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, mx.array(ids[start:]))
        return ce.mean(), (lg[s.cls_pos][sel], ce[s.cls_pos])

    lg_fn = nn.value_and_grad(s.vb, loss_fn)
    steps = a.epochs * len(data) // a.accum
    warm = min(30, steps // 10)
    sched = optim.join_schedules([optim.linear_schedule(a.lr * 0.05, a.lr, warm),
                                  optim.cosine_decay(a.lr, steps - warm, a.lr * 0.05)], [warm])
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.01, eps=1e-6)
    opt_l = None
    if a.lora and a.lora_lr_mult != 1.0:                  # Amendment 18: LoRA at its own, lower learning rate
        ll = a.lr * a.lora_lr_mult
        opt_l = optim.AdamW(learning_rate=optim.join_schedules([optim.linear_schedule(ll * 0.05, ll, warm),
                            optim.cosine_decay(ll, steps - warm, ll * 0.05)], [warm]), weight_decay=0.01, eps=1e-6)
    rnd = random.Random(662)
    print("trainable params", sum(v.size for _, v in tree_flatten(s.vb.trainable_parameters())), "steps", steps,
          "rows", len(data), "lora", a.lora, "lr", a.lr, flush=True)
    t0, acc, run, hit, cl, k = time.time(), None, [], [], [], 0
    for ep in range(a.epochs):
        rnd.shuffle(data)
        for n, (i, ids, start) in enumerate(data):
            (l, (z, c)), g = lg_fn(s.vb, ids, start, s.feats(i))
            acc = g if acc is None else tree_map(lambda x, y: x + y, acc, g)
            mx.eval(l, z, c, acc)
            run.append(l.item()); cl.append(c.item())
            hit.append(int(s.first[int(z.argmax())] == ids[start + s.cls_pos]))
            if (n + 1) % a.accum == 0:
                acc, gn = optim.clip_grad_norm(tree_map(lambda x: x / a.accum, acc), 1.0)
                if opt_l is None:
                    opt.update(s.vb, acc)
                    mx.eval(s.vb.parameters(), opt.state)
                else:
                    opt.update(s.vb.proj, acc["proj"]); opt_l.update(s.vb.model, acc["model"])
                    mx.eval(s.vb.parameters(), opt.state, opt_l.state)
                acc, k = None, k + 1
                if k % 25 == 0:
                    print(f"ep {ep + 1} step {k}/{steps} loss {np.mean(run[-100:]):.3f} class-word loss "
                          f"{np.mean(cl[-100:]):.3f} train acc {np.mean(hit[-100:]):.2f} gnorm {gn.item():.2f} "
                          f"{(time.time() - t0) / 60:.1f} min", flush=True)
    w = dict(tree_flatten(s.vb.trainable_parameters()))
    mx.save_safetensors(str(out / "vb.safetensors"), w)
    json.dump(vars(a), open(out / "train_args.json", "w"))
    print("TRAIN DONE", out, flush=True)


def score(a):
    out = HERE / a.outdir / a.fold
    ta = json.load(open(out / "train_args.json"))
    if ta.get("model") and not a.model:
        MODEL_ID[0] = ta["model"]
    s = Setup(adapter_dir=out, lora=ta.get("lora", False))
    if a.live:
        out = HERE / "out/live_B" / a.fold
        out.mkdir(parents=True, exist_ok=True)
    ids_test = a.ids or json.load(open(HERE / f"data/{a.fold}/split.json"))["test"]
    res, t0 = {}, time.time()
    ids, _ = s.ids()
    sel = mx.array(s.first)
    for n, i in enumerate(ids_test):
        z = np.array(s.logits(s.vb, ids, s.feats(i))[0, -1][sel].astype(mx.float32))
        p = np.exp(z - z.max())
        res[i] = (p / p.sum()).round(5).tolist()
        if a.ids:
            print(i, {c: round(v, 3) for c, v in zip(CLASSES, res[i])}, "->", CLASSES[int(np.argmax(res[i]))], flush=True)
        elif n % 50 == 0:
            print(f"{n}/{len(ids_test)} {(time.time() - t0) / (n + 1):.2f}s/bldg", flush=True)
    json.dump(res, open(out / "probs.json", "w"))
    print("SCORE DONE", out, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--fold", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--lora-lr-mult", type=float, default=1.0)
    ap.add_argument("--init")
    ap.add_argument("--outdir", default="out/vlmB")
    ap.add_argument("--ids", nargs="*", type=int)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--model")
    a = ap.parse_args()
    if a.model:
        MODEL_ID[0] = a.model
    {"train": train, "score": score}[a.cmd](a)
