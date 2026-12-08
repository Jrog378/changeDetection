"""HRC_WHU cloud segmentation with DINOv2 ViT-L/14 (RGB only). See PLAN.md.

    python -I hrc_dino.py train --arm ft      # full fine-tune
    python -I hrc_dino.py train --arm lp      # linear probe (frozen backbone)
    python -I hrc_dino.py test --i-mean-it    # the one read of the 30 test images, after both arms are frozen
"""
import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ROOT = Path("/Users/justin/School")
HRC = ROOT / "data/HRC_WHU/data"
OUT = ROOT / "experiments/hrc_dinov2/out"
MODEL = "vit_large_patch14_reg4_dinov2.lvd142m"
SEED, TILE, STRIDE, PATCH = 662, 448, 224, 14
COVERS = ["water", "barren", "snow", "urban", "vegetation"]
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
AMP = {"fp32": None, "bf16": torch.bfloat16}
PREC = {"dtype": None}  # forward-pass precision for this process (set from --amp or the run config)
MSCFF = {"OA": 0.9599, "recall": 0.9441, "precision": 0.9543, "IoU": 0.903, "F1": 0.949}


def split():
    txt = (HRC / "List of training and test data.txt").read_text()
    tr, te = txt.split("training data (120 images):")[1].split("test data (30 images):")
    names = lambda s: [n[:-4] for n in re.findall(r"^\s*(\w+_\d+\.tif)\s*$", s, re.M)]
    train, test = names(tr), names(te)
    assert len(train) == 120 and len(test) == 30 and not set(train) & set(test)
    rng = np.random.default_rng(SEED)
    val = []
    for c in COVERS:
        pool = sorted(n for n in train if n.startswith(c + "_"))
        val += list(rng.choice(pool, 4, replace=False))
    return sorted(set(train) - set(val)), sorted(val), test


def load(name):
    im = np.array(Image.open(HRC / "HRC_WHU" / f"{name}.tif").convert("RGB"))
    m = np.array(Image.open(HRC / "HRC_WHU" / f"{name}_ReferenceMask.tif")) > 127
    return im, m


LAYERS = [5, 11, 17, 23]  # DINOv2 blocks the decoder reads (0-based), as in DPT-style heads


def cbr(cin, cout, stride=1):
    """3x3 conv + GroupNorm + GELU (GroupNorm because batches are only 4 crops)."""
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.GroupNorm(8, cout), nn.GELU())


class Decoder(nn.Module):
    """Small upsampling decoder: 4 DINOv2 layers at 1/14 resolution, fused with a shallow conv stem on the RGB crop at
    1/4, 1/2 and full resolution, so cloud boundaries are drawn per pixel instead of per 14 px patch."""

    def __init__(self, dim=1024, n=len(LAYERS)):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(dim * n, 256, 1, bias=False), nn.GroupNorm(8, 256), nn.GELU(), cbr(256, 256))
        self.stem1, self.stem2, self.stem4 = cbr(3, 32), cbr(32, 64, 2), cbr(64, 96, 2)
        self.fuse4 = nn.Sequential(cbr(256 + 96, 128), cbr(128, 128))
        self.fuse2 = nn.Sequential(cbr(128 + 64, 64), cbr(64, 64))
        self.fuse1 = nn.Sequential(cbr(64 + 32, 32), cbr(32, 32))
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, feats, x):
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        s1 = self.stem1(x)
        s2 = self.stem2(s1)
        s4 = self.stem4(s2)
        f = self.proj(torch.cat(feats, 1))
        f = self.fuse4(torch.cat([up(f, s4), s4], 1))
        f = self.fuse2(torch.cat([up(f, s2), s2], 1))
        f = self.fuse1(torch.cat([up(f, s1), s1], 1))
        return self.out(f)


class LinDec(nn.Module):
    """LP-FT with a decoder added at fine-tuning (PLAN Addendum 7): the linear probe's per-patch logit (upsampled, as
    the linear arms) + a decoder refinement whose output conv starts at zero, so step 0 = the linear-probe model."""

    def __init__(self, dim=1024):
        super().__init__()
        self.lin = nn.Linear(dim, 1)
        self.dec = Decoder(dim)
        nn.init.zeros_(self.dec.out.weight)
        nn.init.zeros_(self.dec.out.bias)

    def forward(self, feats, x):
        t = feats[-1]                                   # last block, normed = the linear arms' tokens, NCHW
        lin = self.lin(t.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        lin = F.interpolate(lin.float(), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return lin + self.dec(feats, x).float()


class Seg(nn.Module):
    def __init__(self, head="linear"):
        super().__init__()
        self.kind = head
        self.vit = timm.create_model(MODEL, pretrained=True, num_classes=0, img_size=TILE, dynamic_img_size=True)
        self.head = (nn.Linear(self.vit.num_features, 1) if head == "linear" else
                     LinDec(self.vit.num_features) if head == "lindec" else Decoder(self.vit.num_features))

    def forward(self, x):  # x: float [B,3,H,W], ImageNet-normalised, H,W multiples of 14
        B, _, H, W = x.shape
        dt = PREC["dtype"]
        with torch.autocast(DEV.type, dtype=dt or torch.float16, enabled=dt is not None):
            if self.kind in ("decoder", "lindec"):
                feats = self.vit.forward_intermediates(x, indices=LAYERS, output_fmt="NCHW", intermediates_only=True,
                                                       norm=True)
                return self.head(feats, x).float()
            t = self.vit.forward_features(x)[:, self.vit.num_prefix_tokens:]
            logit = self.head(t)
        logit = logit.float().transpose(1, 2).reshape(B, 1, H // PATCH, W // PATCH)
        return F.interpolate(logit, size=(H, W), mode="bilinear", align_corners=False)


def norm(u8):  # uint8 [B,H,W,3] numpy -> normalised tensor on DEV
    x = torch.from_numpy(u8).permute(0, 3, 1, 2).float() / 255
    return ((x - MEAN) / STD).to(DEV)


def starts(n):
    s = list(range(0, n - TILE, STRIDE)) + [n - TILE]
    return sorted(set(s))


@torch.no_grad()
def predict(model, im):
    """Sliding-window probability map for one HxWx3 uint8 image."""
    H, W, _ = im.shape
    acc = torch.zeros(H, W, device=DEV)
    cnt = torch.zeros(H, W, device=DEV)
    boxes = [(y, x) for y in starts(H) for x in starts(W)]
    for i in range(0, len(boxes), 4):
        bb = boxes[i:i + 4]
        p = torch.sigmoid(model(norm(np.stack([im[y:y + TILE, x:x + TILE] for y, x in bb]))))[:, 0]
        for (y, x), pi in zip(bb, p):
            acc[y:y + TILE, x:x + TILE] += pi
            cnt[y:y + TILE, x:x + TILE] += 1
    return (acc / cnt).cpu().numpy()


def counts(prob, m, t=0.5):
    p = prob >= t
    return dict(tp=int((p & m).sum()), fp=int((p & ~m).sum()), fn=int((~p & m).sum()), tn=int((~p & ~m).sum()))


def scores(c):
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    r, p = tp / max(tp + fn, 1), tp / max(tp + fp, 1)
    return dict(OA=(tp + tn) / (tp + fp + fn + tn), recall=r, precision=p,
                IoU=tp / max(tp + fp + fn, 1), F1=2 * p * r / max(p + r, 1e-12))


def pooled(cs):
    return scores({k: sum(c[k] for c in cs) for k in ("tp", "fp", "fn", "tn")})


def train(arm, epochs, crops_per_img, bs, name=None, init_head=None, amp="fp32", lr_backbone=2e-5, lr_head=1e-3,
          layer_decay=1.0, warmup=100, head="linear", ema=0.0):
    PREC["dtype"] = AMP[amp]
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    tr, va, _ = split()
    out = OUT / (name or arm)
    out.mkdir(parents=True, exist_ok=True)
    data = [load(n) for n in tr]
    vdata = [load(n) for n in va]
    model = Seg(head)
    if init_head:
        target = model.head.lin if head == "lindec" else model.head     # lindec: the probe's linear head
        target.load_state_dict(torch.load(init_head, map_location="cpu")["state"])
    model.to(DEV)
    if arm == "lp":
        for p in model.vit.parameters():
            p.requires_grad = False
        model.vit.eval()
        groups = [{"params": model.head.parameters(), "lr": lr_head}]
    elif layer_decay == 1.0:
        groups = [{"params": model.vit.parameters(), "lr": lr_backbone}, {"params": model.head.parameters(), "lr": lr_head}]
    else:  # layer-wise decay: last block lr_backbone, each block below x layer_decay, embeddings one step lower
        L = len(model.vit.blocks)
        depth = {}
        for n, p in model.vit.named_parameters():
            depth[n] = int(n.split(".")[1]) if n.startswith("blocks.") else (L if n.startswith("norm") else -1)
        groups = [{"params": [p for n, p in model.vit.named_parameters() if depth[n] == d],
                   "lr": lr_backbone * layer_decay ** (L - 1 - min(d, L - 1))} for d in sorted(set(depth.values()))]
        groups.append({"params": model.head.parameters(), "lr": lr_head})
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    base = [g["lr"] for g in groups]
    steps_ep = len(data) * crops_per_img // bs
    total, warm, step = steps_ep * epochs, warmup, 0
    log, best = [], -1.0
    averaged = None
    if ema and arm == "ft":  # exponential moving average of the weights, updated every step
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
        averaged = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(ema), use_buffers=True)
    json.dump(dict(arm=arm, train=tr, val=va, epochs=epochs, crops_per_img=crops_per_img, bs=bs, lr=base,
                   model=MODEL, tile=TILE, stride=STRIDE, seed=SEED, init_head=str(init_head), amp=amp, lr_backbone=lr_backbone,
                   lr_head=lr_head, layer_decay=layer_decay, warmup=warmup, head=head, ema=ema), open(out / "config.json", "w"), indent=1)
    for ep in range(epochs):
        if arm == "ft":
            model.train()
        else:
            model.head.train()
        t0, losses = time.time(), []
        for _ in range(steps_ep):
            xs, ms = [], []
            for _ in range(bs):
                im, m = data[rng.integers(len(data))]
                y, x = rng.integers(im.shape[0] - TILE + 1), rng.integers(im.shape[1] - TILE + 1)
                a, b = im[y:y + TILE, x:x + TILE], m[y:y + TILE, x:x + TILE]
                k = rng.integers(4)
                a, b = np.rot90(a, k), np.rot90(b, k)
                if rng.random() < .5:
                    a, b = a[:, ::-1], b[:, ::-1]
                xs.append(np.ascontiguousarray(a))
                ms.append(np.ascontiguousarray(b))
            lr_f = step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / (total - warm)))
            for g, b0 in zip(opt.param_groups, base):
                g["lr"] = b0 * lr_f
            logit = model(norm(np.stack(xs)))
            loss = F.binary_cross_entropy_with_logits(logit[:, 0], torch.from_numpy(np.stack(ms)).float().to(DEV))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if averaged is not None:
                averaged.update_parameters(model)
            losses.append(loss.item())
            step += 1
        judged = averaged.module if averaged is not None else model  # with EMA, the averaged weights are scored/saved
        judged.eval()
        vc = [counts(predict(judged, im), m) for im, m in vdata]
        v = pooled(vc)
        row = dict(epoch=ep + 1, loss=float(np.mean(losses)), sec=round(time.time() - t0), **{f"val_{k}": v[k] for k in v})
        log.append(row)
        print(json.dumps(row), flush=True)
        if v["IoU"] > best:
            best = v["IoU"]
            sd = judged.head.state_dict() if arm == "lp" else judged.state_dict()
            torch.save(dict(state=sd, epoch=ep + 1, val=v), out / "best.pt")
        json.dump(log, open(out / "log.json", "w"), indent=1)
    print(f"best val IoU {best:.4f}", flush=True)


def boot(per, covers, n=2000):
    rng = np.random.default_rng(SEED)
    idx = {c: [i for i, k in enumerate(covers) if k == c] for c in sorted(set(covers))}
    for _ in range(n):
        yield [j for c in idx for j in rng.choice(idx[c], len(idx[c]), replace=True)]


def test():
    _, _, te = split()
    lock = OUT / "TEST_READ.json"
    assert not lock.exists(), f"test set already read once: {lock}"
    res, cnts = {}, {}
    arms = [a for a in ("ft", "lp", "lpft", "lpft_lowlr", "dec_ft") if (OUT / a / "best.pt").exists()]
    for arm in arms:
        ck = torch.load(OUT / arm / "best.pt", map_location="cpu")
        cfg = json.load(open(OUT / arm / "config.json"))
        PREC["dtype"] = AMP[cfg.get("amp", "fp32")]
        model = Seg(cfg.get("head", "linear"))
        (model.head if cfg["arm"] == "lp" else model).load_state_dict(ck["state"])
        model.to(DEV).eval()
        cnts[arm] = []
        for n in te:
            im, m = load(n)
            cnts[arm].append(counts(predict(model, im), m))
        res[arm] = dict(epoch=ck["epoch"], val=ck["val"], test=pooled(cnts[arm]),
                        per_image={n: scores(c) for n, c in zip(te, cnts[arm])},
                        counts={n: c for n, c in zip(te, cnts[arm])})   # for the joint YOLO comparison
        del model
    covers = [n.split("_")[0] for n in te]
    ci = {k: [] for k in arms + [f"{a}_minus_{b}" for i, a in enumerate(arms) for b in arms[i + 1:]]}
    for s in boot(te, covers):
        v = {a: pooled([cnts[a][j] for j in s])["IoU"] for a in arms}
        for k in ci:
            ci[k].append(v[k] if k in v else v[k.split("_minus_")[0]] - v[k.split("_minus_")[1]])
    for a, v in ci.items():
        res.setdefault("bootstrap_IoU_95ci", {})[a] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    res["MSCFF"] = MSCFF
    res["test_images"] = te
    json.dump(res, open(OUT / "test_results.json", "w"), indent=1)
    json.dump(dict(read=time.strftime("%Y-%m-%d %H:%M:%S")), open(lock, "w"))
    print(f"{'':6}{'OA':>8}{'recall':>8}{'prec':>8}{'IoU':>8}{'F1':>8}")
    for a in arms:
        print(f"{a:6}" + "".join(f"{res[a]['test'][k]:8.4f}" for k in MSCFF))
    print(f"{'MSCFF':6}" + "".join(f"{MSCFF[k]:8.4f}" for k in MSCFF))
    print("IoU 95% CI:", json.dumps(res["bootstrap_IoU_95ci"]))


def posthoc(arm):
    """Post hoc test score for an arm trained after the single test read (PLAN Addenda 6-7): same 30 images, same
    pixel rule and bootstrap as test(); also the paired IoU differences against the pre-registered arms' saved counts.
    Writes out/posthoc_<arm>.json; never touches test_results.json."""
    _, _, te = split()
    assert (OUT / "TEST_READ.json").exists(), "the pre-registered read comes first"
    ck = torch.load(OUT / arm / "best.pt", map_location="cpu")
    cfg = json.load(open(OUT / arm / "config.json"))
    PREC["dtype"] = AMP[cfg.get("amp", "fp32")]
    model = Seg(cfg.get("head", "linear"))
    (model.head if cfg["arm"] == "lp" else model).load_state_dict(ck["state"])
    model.to(DEV).eval()
    cnt = [counts(predict(model, im), m) for im, m in (load(n) for n in te)]
    ref = json.load(open(OUT / "test_results.json"))
    others = {a: [ref[a]["counts"][n] for n in te] for a in ("ft", "lp", "lpft", "lpft_lowlr", "dec_ft")}
    covers = [n.split("_")[0] for n in te]
    iou, diff = [], {a: [] for a in others}
    for s in boot(te, covers):
        v = pooled([cnt[j] for j in s])["IoU"]
        iou.append(v)
        for a in others:
            diff[a].append(v - pooled([others[a][j] for j in s])["IoU"])
    res = dict(arm=arm, post_hoc=True, epoch=ck["epoch"], val=ck["val"], test=pooled(cnt),
               iou_ci95=np.percentile(iou, [2.5, 97.5]).tolist(),
               minus={a: dict(diff=pooled(cnt)["IoU"] - pooled(others[a])["IoU"],
                              ci95=np.percentile(v, [2.5, 97.5]).tolist()) for a, v in diff.items()},
               counts={n: c for n, c in zip(te, cnt)})
    json.dump(res, open(OUT / f"posthoc_{arm}.json", "w"), indent=1)
    print("POST HOC", arm, json.dumps({k: round(v, 4) for k, v in res["test"].items()}), "IoU CI", res["iou_ci95"])
    for a, v in res["minus"].items():
        print(f"  {arm} - {a}: {v['diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "test", "posthoc"])
    ap.add_argument("--arm", choices=["ft", "lp"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--crops", type=int, default=8)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--name")
    ap.add_argument("--lr-backbone", type=float, default=2e-5)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--layer-decay", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=100, help="warmup steps")
    ap.add_argument("--amp", choices=list(AMP), default="fp32")
    ap.add_argument("--init-head")
    ap.add_argument("--head", choices=["linear", "decoder", "lindec"], default="linear")
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay of the weights (0 = off; fine-tune only)")
    ap.add_argument("--i-mean-it", action="store_true")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.arm, a.epochs, a.crops, a.bs, a.name, a.init_head, a.amp, a.lr_backbone, a.lr_head,
              a.layer_decay, a.warmup, a.head, a.ema)
    elif a.cmd == "posthoc":
        posthoc(a.name)
    else:
        assert a.i_mean_it, "the test set is read once; pass --i-mean-it"
        test()
