"""Why LoRA collapses (PLAN Amendment 18). Version B, fold TFD, the first 60 steps of the clean LoRA test
(Amendment 10), with fixed probes. Reads no held-out TFD house.
    .venv-vlm/bin/python src/lora_diag.py P A B B2 C D     -> out/lora_diag/<variant>.json
"""
import json, random, sys, time
from pathlib import Path
import numpy as np
import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
sys.path.insert(0, str(Path(__file__).resolve().parent))
import vlmB
from vlmB import HERE, CLASSES, Setup
from mlx_vlm.trainer.peft.utils import get_peft_model

FOLD, INIT, LR, TOTAL, WARM, ACCUM, NSTEP = "fold_TFD", "out/vlmB_s1b", 5e-5, 722, 30, 4, 60
CHECK = [0, 1, 2, 4, 8, 15, 30, 60]
VARIANTS = {  # lora?, LoRA lr factor, projector trained?, LoRA layers
    "P": (False, 0.0, True, None), "A": (True, 1.0, True, None), "B": (True, 0.1, True, None),
    "B2": (True, 0.01, True, None), "C": (True, 1.0, False, None), "D": (True, 1.0, True, ["q_proj", "v_proj"]),
}


def sched(lr):
    return optim.join_schedules([optim.linear_schedule(lr * 0.05, lr, WARM), optim.cosine_decay(lr, TOTAL - WARM, lr * 0.05)], [WARM])


def gnorm(t):
    return float(np.sqrt(sum(float((v.astype(mx.float32) ** 2).sum()) for _, v in tree_flatten(t)))) if t else 0.0


def run(name):
    lora, lf, train_proj, layers = VARIANTS[name]
    mx.random.seed(662)
    if lora and layers is None:
        s = Setup(adapter_dir=HERE / INIT / FOLD, lora=True)                      # exactly the c_lora setup
    else:
        s = Setup(adapter_dir=HERE / INIT / FOLD, lora=False)
        if lora:
            m = s.vb.model
            get_peft_model(m.language_model, linear_layers=layers, rank=16, alpha=32.0, dropout=0.05, freeze=True, verbose=False)
            m.freeze(); m.language_model.unfreeze(keys=["lora_a", "lora_b"], strict=False)
    if not train_proj:
        s.vb.proj.freeze()
        s.vb.model.language_model.unfreeze(keys=["lora_a", "lora_b"], strict=False)   # proj.freeze() reaches Gemma too
    rows = [json.loads(l) for l in open(HERE / "data" / FOLD / "train.jsonl")]
    val = [json.loads(l) for l in open(HERE / "data" / FOLD / "valid.jsonl")]
    probe_tr = random.Random(1).sample(rows, 48)
    sel = mx.array(s.first)
    prep = lambda r: (r["idx"],) + s.ids(r["messages"][1]["content"])

    def loss_fn(vb, ids, start, f):
        n = len(ids) - start + 1
        lg = s.logits(vb, ids, f, keep=n)[0, :-1].astype(mx.float32)
        ce = nn.losses.cross_entropy(lg, mx.array(ids[start:]))
        return ce.mean(), (lg[s.cls_pos][sel], ce[s.cls_pos])

    def probe(rs):
        was = s.vb.training; s.vb.eval(); L, P = [], []
        for r in rs:
            i, ids, start = prep(r)
            _, (z, c) = loss_fn(s.vb, ids, start, s.feats(i)); mx.eval(z, c)
            z = np.array(z); p = np.exp(z - z.max()); P.append(p / p.sum()); L.append(c.item())
        s.vb.train(was); P = np.array(P)
        y = np.array([CLASSES.index(json.loads(r["messages"][1]["content"])["label"]) for r in rs])
        return dict(loss=float(np.mean(L)), spread=float(P.std(0).mean()), acc=float((P.argmax(1) == y).mean()),
                    predicts=np.bincount(P.argmax(1), minlength=4).tolist())

    def check(k, extra):
        tr, va = probe(probe_tr), probe(val)
        pl = dict(tree_flatten(s.vb.trainable_parameters()))
        b = [float(mx.abs(v).mean()) for n, v in pl.items() if "lora_b" in n]
        rec = dict(step=k, train_loss=round(tr["loss"], 4), train_acc=round(tr["acc"], 3), val_loss=round(va["loss"], 4),
                   val_spread=round(va["spread"], 4), val_acc=round(va["acc"], 3), val_predicts=va["predicts"],
                   mean_abs_lora_b=float(np.mean(b)) if b else 0.0, **extra)
        print(name, json.dumps(rec), flush=True)
        return rec

    lg_fn = nn.value_and_grad(s.vb, loss_fn)
    opt_p = optim.AdamW(learning_rate=sched(LR), weight_decay=0.01, eps=1e-6)
    opt_l = optim.AdamW(learning_rate=sched(LR * lf), weight_decay=0.01, eps=1e-6) if lora else None
    print(name, "training mode", s.vb.training, "trainable", sum(v.size for _, v in tree_flatten(s.vb.trainable_parameters())), flush=True)
    data = [prep(r) for r in rows]
    random.Random(662).shuffle(data)                       # same house order as vlmB.py epoch 1
    out = [check(0, {})]; acc = None; k = 0; t0 = time.time(); gp = gl = 0.0
    for n, (i, ids, start) in enumerate(data):
        (l, (z, c)), g = lg_fn(s.vb, ids, start, s.feats(i))
        acc = g if acc is None else tree_map(lambda x, y: x + y, acc, g)
        mx.eval(l, acc)
        if (n + 1) % ACCUM == 0:
            acc, _ = optim.clip_grad_norm(tree_map(lambda x: x / ACCUM, acc), 1.0)
            gp, gl = gnorm(acc.get("proj")), gnorm(acc.get("model"))
            if train_proj and acc.get("proj"): opt_p.update(s.vb.proj, acc["proj"])
            if lora and acc.get("model"): opt_l.update(s.vb.model, acc["model"])
            mx.eval(s.vb.parameters(), opt_p.state, opt_l.state if opt_l else [])
            acc = None; k += 1
            if k in CHECK:
                out.append(check(k, dict(gnorm_proj=round(gp, 3), gnorm_lora=round(gl, 3), min=round((time.time() - t0) / 60, 1))))
            if k >= NSTEP: break
    (HERE / "out/lora_diag").mkdir(exist_ok=True)
    json.dump(out, open(HERE / f"out/lora_diag/{name}.json", "w"), indent=1)


if __name__ == "__main__":
    run(sys.argv[1])
