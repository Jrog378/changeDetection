"""Part B of PLAN.md: training-free patch-feature change maps (GeoAI-Descriptions change.py method) over the three
development areas, then a per-building score (mean change inside the outline) against the CRASAR labels.
DIRT is never read.

    cd /Users/justin/School/experiments/ian_change
    /Users/justin/School/.venv/bin/python changemap.py maps v2 v2ft v3 v3rgb v3ft   # GPU, one backbone after another
    /Users/justin/School/.venv/bin/python changemap.py score                    # CPU
      -> out/maps/<area>_<backbone>.npy (float16 change per pixel, 0.5 m), out/maps/<area>_grid.json,
         out/change_scores.csv, out/change_report.json, out/figs/<area>.png
"""
import csv
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.merge import merge
from rasterio.transform import from_origin
from shapely import wkt as swkt

LAYERS = Path("/Users/justin/School/experiments/ian_dino_layers")
sys.path.insert(0, str(LAYERS))
from common import FOLDS, MEAN, STD, match, table  # noqa: E402

ROOT = Path("/Users/justin/School")
OUT = Path(__file__).resolve().parent / "out"
MAPS, FIGS = OUT / "maps", OUT / "figs"
RES, MARGIN_M = 0.5, 112.0
KEEP, PAD = 448, 112                 # tile: 672 px read, the central 448 px kept
RADIUS = 3                           # best-match search, patches
BACKBONES = {
    "v2": dict(model="vit_large_patch14_reg4_dinov2.lvd142m", patch=14, rgb=False),
    "v2ft": dict(model="vit_large_patch14_reg4_dinov2.lvd142m", patch=14, rgb=False),
    "v3": dict(model="vit_large_patch16_dinov3.sat493m", patch=16, rgb=False),
    "v3rgb": dict(model="vit_large_patch16_dinov3.sat493m", patch=16, rgb=True),
    "v3ft": dict(model="vit_large_patch16_dinov3.sat493m", patch=16, rgb=False),
}
FT_RUN = {"v2ft": "ft_save", "v3ft": "ft_v3"}    # leave-one-area-out fine-tuned weights in ian_dino_layers/out/


def area_images(area):
    """Both dates over the area's buildings + 112 m, 0.5 m: (before RGB, after RGB, transform, shape)."""
    rows, _, ar = table()
    xs = np.array([float(r["cx"]) for r in rows])[ar == area]
    ys = np.array([float(r["cy"]) for r in rows])[ar == area]
    x0, x1 = xs.min() - MARGIN_M, xs.max() + MARGIN_M
    y0, y1 = ys.min() - MARGIN_M, ys.max() + MARGIN_M
    imgs = {}
    for d in ("before", "after"):
        srcs = [rasterio.open(f) for f in sorted(glob.glob(str(ROOT / f"data/Maxar/{d}/*.tif")))]
        img, _ = merge(srcs, bounds=(x0, y0, x1, y1), res=RES, indexes=[1, 2, 3], nodata=0,
                       resampling=Resampling.bilinear)
        imgs[d] = np.ascontiguousarray(np.moveaxis(img, 0, -1))
    h = min(imgs["before"].shape[0], imgs["after"].shape[0])
    w = min(imgs["before"].shape[1], imgs["after"].shape[1])
    return imgs["before"][:h, :w], imgs["after"][:h, :w], from_origin(x0, y1, RES, RES), (h, w)


def grey_matched(before, after):
    gb, ga = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (before, after))
    return match(gb, ga, before.max(2) > 0, after.max(2) > 0), ga


def load_backbone(name, area):
    import timm
    import torch
    cfg = BACKBONES[name]
    if name in FT_RUN:                                     # fine-tuned on the other two areas (leave-one-area-out)
        m = timm.create_model(cfg["model"], pretrained=False, num_classes=0, img_size=224, dynamic_img_size=True)
        sd = torch.load(LAYERS / f"out/{FT_RUN[name]}/model_{area}.pt", map_location="cpu")
        m.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("vit.")})
    else:
        m = timm.create_model(cfg["model"], pretrained=True, num_classes=0, dynamic_img_size=True)
    if cfg["model"].startswith("vit_large_patch14"):
        mean, std = MEAN, STD                              # ImageNet, as in every ian_dino_layers run
    else:
        dc = timm.data.resolve_data_config({}, model=m)
        mean, std = np.array(dc["mean"], np.float32), np.array(dc["std"], np.float32)
    return m.eval().to("mps"), mean, std


def change_tile(m, x, patch):
    """x: float [2, 3, 672, 672] (before, after) -> change [g, g] = 1 - best cosine match within RADIUS patches."""
    import torch
    import torch.nn.functional as F
    with torch.no_grad(), torch.autocast("mps", dtype=torch.bfloat16):
        f = m.forward_features(torch.from_numpy(x).to("mps"))[:, m.num_prefix_tokens:].float()
    g = x.shape[-1] // patch
    f = F.normalize(f, dim=-1).reshape(2, g, g, -1).permute(0, 3, 1, 2)
    pre = F.pad(f[0], (RADIUS,) * 4)                      # zero vectors never win the max
    best = torch.full((g, g), -1.0, device="mps")
    for dy in range(2 * RADIUS + 1):
        for dx in range(2 * RADIUS + 1):
            best = torch.maximum(best, (f[1] * pre[:, dy:dy + g, dx:dx + g]).sum(0))
    return (1 - best).cpu().numpy()


def make_maps(name, area):
    import torch
    cfg = BACKBONES[name]
    p = cfg["patch"]
    before, after, tf, (h, w) = area_images(area)
    if cfg["rgb"]:
        b_in, a_in = before, after
    else:
        gb, ga = grey_matched(before, after)
        b_in, a_in = (np.repeat(g[..., None], 3, -1) for g in (gb, ga))
    nt_y, nt_x = -(-h // KEEP), -(-w // KEEP)
    H, W = nt_y * KEEP + 2 * PAD, nt_x * KEEP + 2 * PAD
    pads = []
    for img in (b_in, a_in):
        z = np.zeros((H, W, 3), np.uint8)
        z[PAD:PAD + h, PAD:PAD + w] = img
        pads.append(z)
    valid = [np.zeros((H, W), bool) for _ in range(2)]
    for v, img in zip(valid, (before, after)):
        v[PAD:PAD + h, PAD:PAD + w] = img.max(2) > 0
    m, mean, std = load_backbone(name, area)
    gk, gm = KEEP // p, PAD // p
    out = np.zeros((nt_y * gk, nt_x * gk), np.float32)
    for i in range(nt_y):
        for j in range(nt_x):
            sl = (slice(i * KEEP, i * KEEP + KEEP + 2 * PAD), slice(j * KEEP, j * KEEP + KEEP + 2 * PAD))
            x = np.stack([((t[sl].astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1) for t in pads])
            c = change_tile(m, x.astype(np.float32), p)[gm:gm + gk, gm:gm + gk]
            has = [v[sl][PAD:PAD + KEEP, PAD:PAD + KEEP].reshape(gk, p, gk, p).mean((1, 3)) >= 0.5
                   for v in valid]                      # True = at least half the patch has imagery
            c[~(has[0] & has[1])] = 0.0
            out[i * gk:(i + 1) * gk, j * gk:(j + 1) * gk] = c
    pix = np.kron(out, np.ones((p, p), np.float32))[:h, :w]
    MAPS.mkdir(parents=True, exist_ok=True)
    np.save(MAPS / f"{area}_{name}.npy", pix.astype(np.float16))
    json.dump(dict(transform=list(tf)[:6], shape=[h, w]), open(MAPS / f"{area}_grid.json", "w"))
    if not (MAPS / f"{area}_rgb.npz").exists():
        np.savez_compressed(MAPS / f"{area}_rgb.npz", before=before[::4, ::4], after=after[::4, ::4])
    del m
    torch.mps.empty_cache()
    print(name, area, "map", pix.shape, "mean change", round(float(pix.mean()), 4), flush=True)


def building_scores():
    rows, _, ar = table()
    outl = json.load(open(LAYERS / "data/outlines.json"))["wkt"]
    out = []
    for area in FOLDS:
        g = json.load(open(MAPS / f"{area}_grid.json"))
        tf = rasterio.Affine(*g["transform"])
        idx = np.where(ar == area)[0]
        lab = rasterize([(swkt.loads(outl[i]), int(i) + 1) for i in idx], out_shape=tuple(g["shape"]), transform=tf,
                        fill=0, dtype="int32")
        sc = {}
        for name in BACKBONES:
            f = MAPS / f"{area}_{name}.npy"
            if f.exists():
                mp = np.load(f).astype(np.float64)
                s = np.bincount(lab.ravel(), mp.ravel(), minlength=len(rows) + 1)
                n = np.bincount(lab.ravel(), minlength=len(rows) + 1)
                sc[name] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
        for i in idx:
            out.append(dict(idx=int(i), area=area, label=rows[i]["label"], **{k: v[i + 1] for k, v in sc.items()}))
    return out


def score():
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    from binary import task
    _, _, _, block, _ = task()
    recs = building_scores()
    names = [n for n in BACKBONES if n in recs[0]]
    with open(OUT / "change_scores.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["idx", "area", "label"] + names)
        wr.writeheader()
        wr.writerows(recs)
    ordinal = {"no damage": 0, "minor damage": 1, "major damage": 2, "destroyed": 3}
    idx = np.array([r["idx"] for r in recs])
    lab = np.array([ordinal.get(r["label"], -1) for r in recs])
    area = np.array([r["area"] for r in recs])
    S = {n: np.array([r[n] for r in recs], float) for n in names}
    ok = (lab >= 0) & np.all([np.isfinite(S[n]) for n in names], 0)
    tasks = {"damaged_vs_intact": (lab == 0) | (lab >= 2), "any_damage_vs_intact": lab >= 0}

    def metrics(sel, s):
        out = {}
        for t, m in tasks.items():
            k = sel & m
            yb = (lab[k] >= (2 if t == "damaged_vs_intact" else 1)).astype(int)
            out[f"AUC_{t}"] = roc_auc_score(yb, s[k]) if 0 < yb.sum() < len(yb) else None
        out["spearman_4level"] = float(spearmanr(lab[sel], s[sel])[0])
        return out

    rng = np.random.default_rng(662)
    blocks = block[idx]
    ub = np.unique(blocks[ok])
    members = {b: np.where(ok & (blocks == b))[0] for b in ub}
    boot = [np.concatenate([members[b] for b in rng.choice(ub, len(ub))]) for _ in range(2000)]

    def auc_of(s, rows_):
        k = rows_[tasks["damaged_vs_intact"][rows_]]
        yb = (lab[k] >= 2).astype(int)
        return roc_auc_score(yb, s[k])

    rep = dict(n=int(ok.sum()), counts={int(c): int((lab[ok] == c).sum()) for c in range(4)}, maps={})
    for n in names:
        b = [auc_of(S[n], r) for r in boot]
        rep["maps"][n] = dict(pooled=metrics(ok, S[n]), AUC_damaged_CI=np.percentile(b, [2.5, 97.5]).tolist(),
                              per_area={a: metrics(ok & (area == a), S[n]) for a in FOLDS})
    rep["paired_AUC_damaged_diff"] = {}
    for i, a in enumerate(names):
        for b_ in names[i + 1:]:
            d = [auc_of(S[a], r) - auc_of(S[b_], r) for r in boot]
            rep["paired_AUC_damaged_diff"][f"{a}-{b_}"] = dict(
                diff=auc_of(S[a], np.where(ok)[0]) - auc_of(S[b_], np.where(ok)[0]),
                CI=np.percentile(d, [2.5, 97.5]).tolist())
    json.dump(rep, open(OUT / "change_report.json", "w"), indent=1)
    for n in names:
        p = rep["maps"][n]
        print(f"{n:6s} AUC damaged {p['pooled']['AUC_damaged_vs_intact']:.3f} "
              f"[{p['AUC_damaged_CI'][0]:.3f}, {p['AUC_damaged_CI'][1]:.3f}]  any {p['pooled']['AUC_any_damage_vs_intact']:.3f}"
              f"  spearman {p['pooled']['spearman_4level']:.3f}  per area "
              f"{ {a: round(v['AUC_damaged_vs_intact'] or float('nan'), 3) for a, v in p['per_area'].items()} }")
    for k, v in rep["paired_AUC_damaged_diff"].items():
        print(f"  {k}: {v['diff']:+.3f} [{v['CI'][0]:+.3f}, {v['CI'][1]:+.3f}]")
    figures(names, recs)


def figures(names, recs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGS.mkdir(parents=True, exist_ok=True)
    for area in FOLDS:
        rgb = np.load(MAPS / f"{area}_rgb.npz")
        maps = [np.load(MAPS / f"{area}_{n}.npy")[::4, ::4].astype(np.float32) for n in names]
        fig, ax = plt.subplots(1, 2 + len(names), figsize=(4 * (2 + len(names)), 4.4))
        ax[0].imshow(rgb["before"]); ax[0].set_title(f"{area} before 2022-01-21")
        ax[1].imshow(rgb["after"]); ax[1].set_title("after 2022-09-30")
        for a, n, mp in zip(ax[2:], names, maps):
            a.imshow(mp, cmap="magma", vmin=0, vmax=np.percentile(mp, 99.5)); a.set_title(f"change: {n}")
        for a in ax:
            a.axis("off")
        fig.tight_layout()
        fig.savefig(FIGS / f"{area}.png", dpi=110)
        plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1] == "maps":
        for name in sys.argv[2:]:
            for area in FOLDS:
                make_maps(name, area)
    else:
        score()
