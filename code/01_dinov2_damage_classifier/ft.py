"""Fine-tuned arms (Stage 1 FT baseline, Stage 3 insertion point E): DINOv2 ViT-L/14 fine-tuned end to end, LP-FT.
Leave-one-area-out over Boone / LCSO / TFD; a fixed number of epochs (no early stopping, so the held-out area picks
nothing). DIRT is never scored here.

Per building: before + after grey crops (GGS 662 recipe) -> DINOv2 -> patch tokens averaged inside the building
outline -> [before, after, after - before] -> linear head (6 classes, class-weighted cross-entropy).
  stage 1 (LP): head only, on frozen pooled features
  stage 2 (FT): whole model, backbone lr with layer decay, head at a lower lr
Insertion point E (--channels): extra input maps go through their own 14x14 conv whose weights start at zero, added
to the RGB patch embedding (so step 0 = the RGB model); that conv trains at --lr-new outside the layer decay.
Insertion point T (--token B|C): per-image numbers (standardised on the training areas) -> MLP (k -> 256 -> 1024, last
layer zero-init) + a learned base token (starts as the mean of the 4 register tokens) -> one extra token next to CLS
and the registers. B: log area, built-up share (same for both dates); C: cloud share of the building and of the crop
of that date.
Insertion point L (--late B|C): the lp.py summaries (B: 2, C: 4 columns) concatenated to [before, after, diff] before
the head, group-scaled x sqrt(3072 / k) in the LP stage as in lp.py.
Auxiliary target X (--aux C): a linear head on every patch token predicts the cloud share of that patch (before date
only: the after-date detections are false, PLAN Addendum 2), BCE x --aux-weight added to the loss; training only.

    /Users/justin/School/.venv/bin/python ft.py --name ft                       # FT baseline (RGB only)
    /Users/justin/School/.venv/bin/python ft.py --name ft_EC --channels C       # + cloud probability at E
    /Users/justin/School/.venv/bin/python ft.py --name ft_TB --token B          # + building summaries as a token
    /Users/justin/School/.venv/bin/python ft.py --name ft_LB --late B           # + building summaries at the head
    /Users/justin/School/.venv/bin/python ft.py --name ft_XC --aux C            # + auxiliary cloud target
      channels: C cloud prob (that date), B building mask (B1, all buildings), T target outline,
                S Sentinel-1 VV+VH of that date (2), D ARIA DPM (after image; zeros before),
                K1 / K2 / K3 classical groups, F all 12 classical maps
      -> out/<name>/oof.npy, out/<name>/report.json, out/<name>/log.json
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import BACKBONE, CLASSES, D, DEV, DIM, FOLDS, G, MODEL, NP, O, CROP, grey_pair, patch_weights, report, table, \
    MEAN, STD

OUT = Path(__file__).resolve().parent / "out"
SEED = 662
CL_IDX = {"K1": [0, 1, 2], "K2": [4, 5, 6, 7, 8, 9, 10, 11], "K3": [3], "F": list(range(12))}


class ExtraEmbed(nn.Module):
    """RGB patch embedding + a zero-initialised conv for k extra channels."""

    def __init__(self, proj, k):
        super().__init__()
        self.proj, self.k = proj, k
        self.extra = nn.Conv2d(k, proj.out_channels, proj.kernel_size, proj.stride, bias=False)
        nn.init.zeros_(self.extra.weight)

    def forward(self, x):
        return self.proj(x[:, :3]) + self.extra(x[:, 3:])


class Net(nn.Module):
    def __init__(self, k=0, kt=0, kl=0, aux=False, n_out=len(CLASSES), drop_path=0.0):
        super().__init__()
        self.vit = timm.create_model(MODEL, pretrained=True, num_classes=0, img_size=224, drop_path_rate=drop_path)
        if k:
            self.vit.patch_embed.proj = ExtraEmbed(self.vit.patch_embed.proj, k)
        self.kt, self.kl = kt, kl
        if kt:                                              # T: one extra token from per-image numbers
            assert BACKBONE == "v2", "T arms are built for the timm VisionTransformer (DINOv2) only"
            self.tok = nn.Sequential(nn.Linear(kt, 256), nn.GELU(), nn.Linear(256, 1024))
            nn.init.zeros_(self.tok[2].weight)
            nn.init.zeros_(self.tok[2].bias)
            self.tok_base = nn.Parameter(self.vit.reg_token.detach().mean(1, keepdim=True).clone())
        self.head = nn.Linear(3 * DIM + kl, n_out)   # DIM: token width (1024 ViT-L, 1536 ViT-g)
        self.aux = nn.Linear(DIM, 1) if aux else None

    def patch_tokens(self, x, s_tok):   # x [B*2, C, 224, 224] -> [B*2, NP, 1024]
        v = self.vit
        if not self.kt:
            return v.forward_features(x)[:, v.num_prefix_tokens:]
        h = v._pos_embed(v.patch_embed(x))
        n = v.num_prefix_tokens
        if self.kt:
            t = self.tok_base + self.tok(s_tok.flatten(0, 1)).unsqueeze(1)
            h = torch.cat([h[:, :n], t.to(h.dtype), h[:, n:]], 1)
            n += 1
        h = v.norm(v.blocks(v.norm_pre(v.patch_drop(h))))
        return h[:, n:]

    def pool(self, x, w, s_tok=None, s_late=None, tokens=False):   # w [B, 2, 256] -> [B, 3072 (+ kl)]
        t = self.patch_tokens(x, s_tok).float().view(w.shape[0], 2, NP, -1)
        f = (t * w[..., None]).sum(2) / w.sum(2, keepdim=True)
        z = torch.cat([f[:, 0], f[:, 1], f[:, 1] - f[:, 0]], 1)
        if self.kl:
            z = torch.cat([z, s_late], 1)
        return (z, t) if tokens else z

    def forward(self, x, w, s_tok=None, s_late=None):   # -> logits [B, 6], aux logits [B, 2, 256] or None
        z, t = self.pool(x, w, s_tok, s_late, tokens=True)
        return self.head(z), (self.aux(t).squeeze(-1) if self.aux is not None else None)


class Data:
    """Model inputs for one building: [2, 3 + k, 224, 224] float and pooling weights [2, 256]."""

    def __init__(self, channels, token="", late="", aux=""):
        self.cb, self.ca = (np.load(D / f"ctx_{d}.npy", mmap_mode="r") for d in ("before", "after"))
        self.tgt = np.load(D / "mask_target.npy", mmap_mode="r")
        self.ch = [c for c in channels if c]
        self.cloud = {d: np.load(D / f"cloud_{d}.npy", mmap_mode="r") for d in ("before", "after")}
        self.mall = np.load(D / "mask_all.npy", mmap_mode="r")
        self.cls = {d: np.load(D / f"classical_{d}.npy", mmap_mode="r") for d in ("before", "after")}
        self.k = sum({"C": 1, "B": 1, "T": 1, "S": 2, "D": 1}.get(c, len(CL_IDX.get(c, []))) for c in self.ch)
        if "S" in self.ch:   # Addendum 9: Sentinel-1 VV, VH up-sampled to the crop grid (pre / post-storm stacks)
            self.sar = {d: np.load(D / f"sar_{d}.npy", mmap_mode="r") for d in ("before", "after")}
        if "D" in self.ch:   # Addendum 9: ARIA damage proxy map, after image only
            self.dpm = np.load(D / "dpm_after.npy", mmap_mode="r")
        rows, _, _ = table()
        cl = {int(r["idx"]): r for r in csv.DictReader(open(D / "cloud.csv"))}
        cv = lambda k: np.array([float(cl[i][k]) for i in range(len(rows))], np.float32)
        b = np.stack([np.log([float(r["area_m2"]) for r in rows]),
                      np.asarray(self.mall).reshape(len(rows), -1).mean(1)], 1).astype(np.float32)
        # T: per image [N, 2, kt]; L: per building [N, kl]; both standardised later on the training areas (set_stats)
        self.tok = {"": np.zeros((len(rows), 2, 0), np.float32), "B": np.stack([b, b], 1),
                    "C": np.stack([np.stack([cv(f"cloud_bldg_{d}"), cv(f"cloud_crop_{d}")], 1)
                                   for d in ("before", "after")], 1)}[token]
        self.late = {"": np.zeros((len(rows), 0), np.float32), "B": b,
                     "C": np.stack([cv(k) for k in ("cloud_bldg_before", "cloud_crop_before", "cloud_bldg_after",
                                                    "cloud_crop_after")], 1)}[late]
        self.kt, self.kl, self.aux = self.tok.shape[2], self.late.shape[1], aux == "C"
        self.raw = (self.tok, self.late)
        # X: cloud share of every patch, before date only (after-date detections are false); [N, 256]
        self.cloud_patch = patch_weights(np.asarray(self.cloud["before"]).astype(np.float32)) if self.aux else None

    def set_stats(self, tr):
        """Standardise the T / L numbers with the training-area mean and std."""
        t, l = self.raw
        tm, ts = t[tr].reshape(len(tr) * 2, self.kt).mean(0), t[tr].reshape(len(tr) * 2, self.kt).std(0) + 1e-6
        self.tok = (t - tm) / ts
        self.late = (l - l[tr].mean(0)) / (l[tr].std(0) + 1e-6)

    def get(self, i):
        gb, ga = grey_pair(self.cb[i], self.ca[i])
        x = [((np.repeat(g[..., None].astype(np.float32) / 255, 3, -1) - MEAN) / STD).transpose(2, 0, 1)
             for g in (gb, ga)]
        for j, d in enumerate(("before", "after")):
            extra = []
            for c in self.ch:
                if c == "C":
                    extra.append(self.cloud[d][i].astype(np.float32)[None])
                elif c == "B":
                    extra.append(self.mall[i].astype(np.float32)[None])
                elif c == "T":
                    extra.append(self.tgt[i].astype(np.float32)[None])
                elif c == "S":
                    extra.append(self.sar[d][i].astype(np.float32))
                elif c == "D":
                    extra.append((self.dpm[i].astype(np.float32) if d == "after"
                                  else np.zeros(self.tgt[i].shape, np.float32))[None])
                else:
                    extra.append(self.cls[d][i, CL_IDX[c]].astype(np.float32) / 255)
            if extra:
                x[j] = np.concatenate([x[j]] + extra, 0)
        w = patch_weights(np.asarray(self.tgt[i]))[None].repeat(2, 0) + 1e-6
        a = np.zeros((2, NP), np.float32)                  # aux target (before date) and its weight (row 1 = 0)
        if self.aux:
            a[0] = self.cloud_patch[i]
        return np.stack(x), np.stack([w.astype(np.float32), a])

    cloud_p = 0.0                                           # Addendum 11: P(before RGB -> white cloud) in training
    WHITE = ((1.0 - MEAN) / STD).astype(np.float32)          # a white pixel after normalisation, per RGB channel

    def batch(self, idx, aug=False, rng=None, blank=False):
        """-> x [B*2, C, 224, 224], w [B, 2, 256], dict(s_tok [B, 2, kt], s_late [B, kl]), aux target [B, 256]
        blank: every before RGB replaced by white cloud (Addendum 11 stress test); extra channels untouched."""
        xs, ws = zip(*(self.get(i) for i in idx))
        x, w = np.stack(xs), np.stack(ws)                   # [B, 2, C, 224, 224], [B, 2 (weights, aux), 2, 256]
        for b in range(len(idx)):
            if blank or (aug and self.cloud_p > 0 and rng.random() < self.cloud_p):
                x[b, 0, :3] = self.WHITE[:, None, None]
        if aug:                                             # same flip / rotation for image, layers and weights
            for b in range(len(idx)):
                r, fl = rng.integers(4), rng.integers(2)
                xb, wb = x[b], w[b].reshape(2, 2, G, G)
                xb, wb = np.rot90(xb, r, (2, 3)), np.rot90(wb, r, (2, 3))
                if fl:
                    xb, wb = xb[..., ::-1], wb[..., ::-1]
                x[b], w[b] = np.ascontiguousarray(xb), np.ascontiguousarray(wb).reshape(2, 2, NP)
        x = torch.from_numpy(x).flatten(0, 1).to(DEV)
        extra = dict(s_tok=torch.from_numpy(self.tok[idx]).to(DEV), s_late=torch.from_numpy(self.late[idx]).to(DEV))
        w = torch.from_numpy(w).to(DEV)
        return x, w[:, 0], extra, w[:, 1, 0]


def class_weights(y):
    cnt = np.bincount(y, minlength=len(CLASSES)).astype(np.float64)
    w = np.where(cnt > 0, len(y) / (len(CLASSES) * np.maximum(cnt, 1)), 0.0)
    return torch.tensor(np.minimum(w, 20.0), dtype=torch.float32, device=DEV)   # capped: "obscured" has 1 building


def param_groups(net, lr, decay, lr_head, lr_new, wd):
    n_blocks = len(net.vit.blocks)
    groups = {}
    for name, p in net.named_parameters():
        if name.startswith("head."):
            key, lr_ = "head", lr_head
        elif ".extra." in name or name.startswith(("tok", "aux.")):
            key, lr_ = "new", lr_new
        elif name.startswith("vit.blocks."):
            i = int(name.split(".")[2])
            key, lr_ = f"b{i}", lr * decay ** (n_blocks - i)
        elif name.startswith("vit.norm"):
            key, lr_ = "norm", lr
        else:                                               # patch embed, cls / register tokens, position embedding
            key, lr_ = "embed", lr * decay ** (n_blocks + 1)
        nd = p.ndim <= 1 or name.endswith(".bias") or "token" in name or "pos_embed" in name or name == "tok_base"
        g = groups.setdefault((key, nd), dict(params=[], lr=lr_, weight_decay=0.0 if nd else wd))
        g["params"].append(p)
    for g in groups.values():
        g["base_lr"] = g["lr"]
    return list(groups.values())


@torch.no_grad()
def predict(net, data, idx, amp, blank=False):
    net.eval()
    out = []
    for s in range(0, len(idx), 16):
        x, w, ex, _ = data.batch(idx[s:s + 16], blank=blank)
        with torch.autocast("mps", dtype=torch.bfloat16, enabled=amp):
            out.append(torch.softmax(net(x, w, **ex)[0].float(), 1).cpu().numpy())
    return np.concatenate(out)


def run_fold(held, a, data, y, area, log, tr=None, te=None, n_out=len(CLASSES), weighted=True, drop_path=0.0,
             save=None):
    """Train on tr, predict te (default: leave one area out). save: path for the fine-tuned weights."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    if tr is None:
        tr = np.where(np.isin(area, FOLDS) & (area != held))[0]
        te = np.where(area == held)[0]
    data.set_stats(tr)
    net = Net(data.k, data.kt, data.kl, data.aux, n_out, drop_path).to(DEV)
    cw = class_weights(y[tr]) if weighted else None
    yt = torch.from_numpy(y).to(DEV)

    # stage 1 (LP): head only, on pooled features of the frozen backbone (no augmentation, computed once)
    with torch.no_grad():
        net.eval()
        feats = []
        for s in range(0, len(tr), 16):
            x, w, ex, _ = data.batch(tr[s:s + 16])
            with torch.autocast("mps", dtype=torch.bfloat16, enabled=a.amp):
                feats.append(net.pool(x, w, **ex).float())
        feats = torch.cat(feats)
    mu, sd = feats.mean(0), feats.std(0) + 1e-6
    g = torch.ones_like(mu)                                 # L: summary group scaled as in lp.py
    if data.kl:
        g[-data.kl:] = math.sqrt((len(g) - data.kl) / data.kl)
    sd = sd / g
    lin = nn.Linear(feats.shape[1], n_out).to(DEV)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-3, weight_decay=a.lp_wd)
    for ep in range(a.lp_epochs):
        perm = torch.randperm(len(tr), device=DEV)
        for s in range(0, len(tr), 64):
            b = perm[s:s + 64]
            loss = F.cross_entropy(lin((feats[b] - mu) / sd), yt[tr][b], weight=cw)
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():                                   # fold the standardisation into the head
        net.head.weight.copy_(lin.weight / sd)
        net.head.bias.copy_(lin.bias - (lin.weight * (mu / sd)).sum(1))
    del feats

    # stage 2 (FT): whole model
    opt = torch.optim.AdamW(param_groups(net, a.lr, a.layer_decay, a.lr_head, a.lr_new, a.wd))
    steps = a.epochs * math.ceil(len(tr) / a.bs)
    warm = min(a.warmup, steps // 10)
    step = 0
    for ep in range(a.epochs):
        net.train()
        perm = rng.permutation(tr)
        tot, t0 = 0.0, time.time()
        for s in range(0, len(perm), a.bs):
            b = perm[s:s + a.bs]
            x, w, ex, at = data.batch(b, aug=True, rng=rng)
            f = min(1.0, (step + 1) / max(warm, 1)) * 0.5 * (1 + math.cos(math.pi * step / steps))
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * f
            with torch.autocast("mps", dtype=torch.bfloat16, enabled=a.amp):
                logit, aux = net(x, w, **ex)
            loss = F.cross_entropy(logit.float(), yt[b], weight=cw)
            if aux is not None:                             # X: before-date patch cloud share
                loss = loss + a.aux_weight * F.binary_cross_entropy_with_logits(aux[:, 0].float(), at)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b)
            step += 1
        log.append(dict(fold=held, epoch=ep + 1, loss=tot / len(tr), sec=round(time.time() - t0)))
        print(f"{held} ep {ep + 1}/{a.epochs} loss {tot / len(tr):.4f} ({time.time() - t0:.0f}s)", flush=True)
    p = predict(net, data, te, a.amp)
    if getattr(a, "blank_test", False):
        data.last_blank = predict(net, data, te, a.amp, blank=True)
    if save:
        torch.save(net.state_dict(), save)
    del net, opt
    torch.mps.empty_cache()
    return te, p


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--channels", default="")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=8, help="buildings per step (2 images each)")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--layer-decay", type=float, default=0.75)
    ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--lr-new", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--lp-epochs", type=int, default=100)
    ap.add_argument("--lp-wd", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--folds", default=",".join(FOLDS))
    ap.add_argument("--token", default="", choices=["", "B", "C"])
    ap.add_argument("--late", default="", choices=["", "B", "C"])
    ap.add_argument("--aux", default="", choices=["", "C"])
    ap.add_argument("--aux-weight", type=float, default=1.0)
    ap.add_argument("--cloud-aug", type=float, default=0.0, help="P(before RGB -> white cloud) in training (Add. 11)")
    ap.add_argument("--blank-test", action="store_true", help="also predict with every before RGB blanked (Add. 11)")
    ap.add_argument("--save", action="store_true", help="keep each fold's fine-tuned weights (out/<name>/model_<area>.pt)")
    return ap


def main():
    a = parser().parse_args()
    out = OUT / a.name
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(a), open(out / "config.json", "w"), indent=1)
    rows, y, area = table()
    data = Data(a.channels.split(","), a.token, a.late, a.aux)
    data.cloud_p = a.cloud_aug
    oof = np.full((len(y), len(CLASSES)), np.nan)
    oofb = np.full((len(y), len(CLASSES)), np.nan)
    if (out / "oof.npy").exists():                          # folds finished by an earlier (crashed) run are kept
        oof = np.load(out / "oof.npy")
    if (out / "oof_blank.npy").exists():
        oofb = np.load(out / "oof_blank.npy")
    log = []
    for held in a.folds.split(","):
        if not np.isnan(oof[area == held]).any():
            print(held, "done before, skipped")
            continue
        te, p = run_fold(held, a, data, y, area, log, save=out / f"model_{held}.pt" if a.save else None)
        oof[te] = p
        np.save(out / "oof.npy", oof)
        if a.blank_test:
            oofb[te] = data.last_blank
            np.save(out / "oof_blank.npy", oofb)
        json.dump(log, open(out / "log.json", "w"), indent=1)
    dev = np.isin(area, FOLDS)
    if np.isnan(oof[dev]).any():
        return
    rep = dict(name=a.name, config=vars(a), pooled=report(y, oof, dev), per_area={f: report(y, oof, area == f)
                                                                                 for f in FOLDS})
    if a.blank_test:
        rep["pooled_blank_before"] = report(y, oofb, dev)
    json.dump(rep, open(out / "report.json", "w"), indent=1)
    p = rep["pooled"]
    print(f"{a.name}: 4-class macro-F1 {p['macroF1_4']:.3f} (acc {p['acc_4']:.3f}), 6-class {p['macroF1_6']:.3f}, "
          f"3-class {p['macroF1_3']:.3f}, any-damage F1 {p['F1_any_damage']:.3f}, "
          f"major/destroyed F1 {p['F1_major_or_destroyed']:.3f}; per-class F1 {np.round(p['f1_4'], 3).tolist()}")


if __name__ == "__main__":
    main()
