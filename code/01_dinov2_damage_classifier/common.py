"""Shared pieces: data loading, the GGS 662 input recipe (grey, before histogram-matched to after), DINOv2, scoring."""
import csv
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score

D = Path(__file__).resolve().parent / "data"
# Backbone switch: BACKBONE=v3 in the environment runs every script on DINOv3 ViT-L/16 SAT-493M instead of DINOv2
# (same 224 px grey crops at 0.5 m; 14 x 14 patches of 16 px; DINOv3-SAT normalisation). Outputs get the TAG suffix.
BACKBONE = os.environ.get("BACKBONE", "v2")
assert BACKBONE in ("v2", "v3", "vg"), BACKBONE
TAG = {"v2": "", "v3": "_v3", "vg": "_vg"}[BACKBONE]   # vg = DINOv2 ViT-g/14 (changeDetection PLAN Amendment 21)
MODEL = {"v2": "vit_large_patch14_reg4_dinov2.lvd142m", "v3": "vit_large_patch16_dinov3.sat493m",
         "vg": "vit_giant_patch14_reg4_dinov2.lvd142m"}[BACKBONE]
DIM = {"v2": 1024, "v3": 1024, "vg": 1536}[BACKBONE]   # token width
O, CROP = 112, 224                             # crop offset in the 448 window, crop px
PATCH, G = {"v2": (14, 16), "v3": (16, 14), "vg": (14, 16)}[BACKBONE]   # patch px, patches per side
NP = G * G                                     # patch tokens per crop
TOKENS = D / f"tokens{TAG}.npy"
CLASSES = ["no damage", "minor damage", "major damage", "destroyed", "un-classified", "obscured"]
DAMAGE = CLASSES[:4]
FOLDS = ["Boone", "LCSO", "TFD"]               # leave-one-area-out; DIRT = sealed test
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
MEAN = np.array({"v2": [0.485, 0.456, 0.406], "v3": [0.430, 0.411, 0.296], "vg": [0.485, 0.456, 0.406]}[BACKBONE], np.float32)
STD = np.array({"v2": [0.229, 0.224, 0.225], "v3": [0.213, 0.156, 0.143], "vg": [0.229, 0.224, 0.225]}[BACKBONE], np.float32)


def table():
    rows = list(csv.DictReader(open(D / "buildings.csv")))
    y = np.array([CLASSES.index(r["label"]) for r in rows])
    area = np.array([r["area"] for r in rows])
    return rows, y, area


def match(src, ref, valid_src, valid_ref):
    """Histogram-match src to ref (uint8 grey), using only pixels with imagery."""
    if valid_src.sum() < 100 or valid_ref.sum() < 100:
        return src
    s_vals, s_cnt = np.unique(src[valid_src], return_counts=True)
    r_vals, r_cnt = np.unique(ref[valid_ref], return_counts=True)
    s_cdf, r_cdf = np.cumsum(s_cnt) / s_cnt.sum(), np.cumsum(r_cnt) / r_cnt.sum()
    lut = np.interp(s_cdf, r_cdf, r_vals)
    out = np.interp(src.astype(np.float64), s_vals, lut)
    return np.where(valid_src, out, 0).astype(np.uint8)


def grey_pair(ctx_b, ctx_a):
    """Model crops for one building: (before, after) grey uint8 224x224, before matched to after."""
    b, a = ctx_b[O:O + CROP, O:O + CROP], ctx_a[O:O + CROP, O:O + CROP]
    gb, ga = cv2.cvtColor(np.ascontiguousarray(b), cv2.COLOR_RGB2GRAY), cv2.cvtColor(np.ascontiguousarray(a),
                                                                                    cv2.COLOR_RGB2GRAY)
    return match(gb, ga, b.max(2) > 0, a.max(2) > 0), ga


def to_input(grey):
    """uint8 [..., H, W] grey -> float [..., 3, H, W] ImageNet-normalised (grey copied to 3 channels)."""
    x = grey.astype(np.float32)[..., None] / 255
    x = (np.repeat(x, 3, -1) - MEAN) / STD
    return np.moveaxis(x, -1, -3)


def patch_weights(mask):
    """[..., 224, 224] 0/1 -> [..., 256] share of each 14x14 patch covered."""
    m = mask.reshape(*mask.shape[:-2], G, PATCH, G, PATCH).astype(np.float32).mean((-3, -1))
    return m.reshape(*mask.shape[:-2], G * G)


def report(y, prob, idx=None):
    """All views of one set of predictions. y: 6-class labels, prob: [n, 6] probabilities."""
    if idx is not None:
        y, prob = y[idx], prob[idx]
    p6 = prob.argmax(1)
    dmg = y < 4
    p4 = prob[dmg, :4].argmax(1)
    y4 = y[dmg]
    m3 = lambda v: np.minimum(v, 2)            # major + destroyed merged
    out = dict(
        n=int(len(y)),
        macroF1_6=float(f1_score(y, p6, labels=sorted(set(y) | set(p6)), average="macro", zero_division=0)),
        acc_6=float((y == p6).mean()),
        macroF1_4=float(f1_score(y4, p4, labels=[0, 1, 2, 3], average="macro", zero_division=0)),
        acc_4=float((y4 == p4).mean()),
        f1_4=[float(v) for v in f1_score(y4, p4, labels=[0, 1, 2, 3], average=None, zero_division=0)],
        cm_4=confusion_matrix(y4, p4, labels=[0, 1, 2, 3]).tolist(),
        macroF1_3=float(f1_score(m3(y4), m3(p4), labels=[0, 1, 2], average="macro", zero_division=0)),
        F1_any_damage=float(f1_score(y4 > 0, p4 > 0, zero_division=0)),
        F1_major_or_destroyed=float(f1_score(y4 >= 2, p4 >= 2, zero_division=0)),
    )
    return out
