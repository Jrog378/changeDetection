"""Calibration of the label probabilities on the held-out folds (CSI/CSS 671 addition, exploratory).
    /Users/justin/School/.venv/bin/python src/calibration.py   -> out/calibration.json, printed table
Reads only out/<arm>/fold_<area>/probs.json (the 1,077 development houses, each predicted by a model that did
not train on its area) and the lp_LB out-of-fold probabilities. Never reads all_dev/ or anything for DIRT.
Confidence = probability of the predicted class. ECE = expected calibration error, 10 equal-width bins.
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parents[1]
L = Path("/Users/justin/School/experiments/ian_dino_layers")
sys.path.insert(0, str(L))
from common import table, FOLDS  # noqa: E402

rows, y, area = table()
y = np.asarray(y); area = np.asarray(area)
ARMS = {"Gemma 12B + DINOv2 (B)": "vlmB_s1b", "Gemma 31B (C)": "vlm31_V"}
BINS = np.linspace(0, 1, 11)


def load(name):
    P = np.full((len(rows), 4), np.nan)
    for a in FOLDS:
        for k, v in json.load(open(HERE / f"out/{name}/fold_{a}/probs.json")).items():
            P[int(k)] = v
    return P


def stats(yy, p, boots=None):
    p = p / p.sum(1, keepdims=True)
    pred = p.argmax(1); conf = p.max(1); ok = pred == yy

    def ece(idx):
        c, o = conf[idx], ok[idx]
        b = np.clip(np.digitize(c, BINS[1:-1]), 0, 9)
        return float(sum((b == j).mean() * abs(o[b == j].mean() - c[b == j].mean()) for j in range(10) if (b == j).any()))

    all_ = np.arange(len(yy))
    out = dict(n=int(len(yy)), macroF1=round(float(f1_score(yy, pred, labels=[0, 1, 2, 3], average="macro", zero_division=0)), 3),
               acc=round(float(ok.mean()), 3), conf=round(float(conf.mean()), 3), gap=round(float(conf.mean() - ok.mean()), 3),
               ece=round(ece(all_), 3), conf_when_wrong=round(float(conf[~ok].mean()), 3),
               conf_when_right=round(float(conf[ok].mean()), 3),
               wrong_above_0p8=round(float((conf[~ok] > 0.8).mean()), 3),
               nll=round(float(-np.log(np.clip(p[all_, yy], 1e-6, 1)).mean()), 3))
    if boots is not None:
        e = [ece(s) for s in boots(len(yy))]
        out["ece_ci95"] = np.percentile(e, [2.5, 97.5]).round(3).tolist()
    return out


rng = np.random.default_rng(671)
boots = lambda n: [rng.choice(n, n) for _ in range(2000)]
probs = {k: load(v) for k, v in ARMS.items()}
probs["DINOv2 ViT-L + linear"] = np.nan_to_num(np.load(L / "out/lp_LB/oof.npy"))[:, :4]
dev = np.where(~np.isnan(probs["Gemma 31B (C)"]).any(1) & ~np.isnan(probs["Gemma 12B + DINOv2 (B)"]).any(1)
               & (y < 4) & np.isin(area, list(FOLDS)))[0]
assert len(dev) == 1077, len(dev)
rep = {}
for name, P in probs.items():
    rep[name] = {a: stats(y[dev][area[dev] == a], P[dev][area[dev] == a], boots) for a in FOLDS}
    rep[name]["All three"] = stats(y[dev], P[dev], boots)
    print(f"\n=== {name}")
    print(f"{'':10s} {'n':>5s} {'F1':>6s} {'acc':>6s} {'conf':>6s} {'gap':>7s} {'ECE':>6s} {'95% CI':>16s} {'conf|wrong':>10s} {'conf|right':>10s} {'wrong>0.8':>9s} {'NLL':>6s}")
    for a, s in rep[name].items():
        print(f"{a:10s} {s['n']:5d} {s['macroF1']:6.3f} {s['acc']:6.3f} {s['conf']:6.3f} {s['gap']:+7.3f} {s['ece']:6.3f} "
              f"{str(s['ece_ci95']):>16s} {s['conf_when_wrong']:10.3f} {s['conf_when_right']:10.3f} {s['wrong_above_0p8']:9.3f} {s['nll']:6.3f}")
json.dump(rep, open(HERE / "out/calibration.json", "w"), indent=1)
