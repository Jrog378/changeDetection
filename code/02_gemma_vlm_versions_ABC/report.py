"""Out-of-fold VLM probabilities vs the DINO models (PLAN.md 'Evaluation', Amendments 8 and 10).
    /Users/justin/School/.venv/bin/python src/report.py [arm ...]   -> out/report.json, printed tables
Arms default to vlmB_s1b. An arm with only some folds is reported on the areas it has, and lp_LB is
re-scored on exactly those houses so the comparison stays paired.
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score, confusion_matrix

HERE = Path(__file__).resolve().parents[1]
L = Path("/Users/justin/School/experiments/ian_dino_layers")
sys.path.insert(0, str(L))
from common import table, FOLDS  # noqa: E402

rows, y, area = table()
y = np.asarray(y); area = np.asarray(area)
f4 = lambda a, b: f1_score(a, b, labels=[0, 1, 2, 3], average="macro", zero_division=0)
REF = {k: np.nan_to_num(np.load(L / f"out/{k}/oof.npy"))[:, :4] for k in ("lp_LB", "ft_ES")}
AUCS = {  # name: (classes kept, positive classes, score)
    "damaged vs intact": ([0, 2, 3], [2, 3], lambda p: p[:, 2:].sum(1) / p[:, [0, 2, 3]].sum(1)),
    "any damage vs none": ([0, 1, 2, 3], [1, 2, 3], lambda p: 1 - p[:, 0] / p.sum(1)),
    "major vs minor": ([1, 2], [2], lambda p: p[:, 2] / (p[:, 1] + p[:, 2] + 1e-12)),
    "major+destroyed vs minor": ([1, 2, 3], [2, 3], lambda p: p[:, 2:].sum(1) / (p[:, 1:].sum(1) + 1e-12)),
    "destroyed vs major": ([2, 3], [3], lambda p: p[:, 3] / (p[:, 2:].sum(1) + 1e-12)),
}


def auc(name, yy, p):
    keep, pos, s = AUCS[name]
    m = np.isin(yy, keep)
    t = np.isin(yy[m], pos)
    return float("nan") if t.all() or not t.any() else roc_auc_score(t, s(p[m]))


def load(name):
    P = np.full((len(rows), 4), np.nan)
    got = []
    for a in FOLDS:
        f = HERE / f"out/{name}/fold_{a}/probs.json"
        if f.exists():
            got.append(a)
            for k, v in json.load(open(f)).items():
                P[int(k)] = v
    ids = np.where(~np.isnan(P).any(1) & (y < 4))[0]
    return P, ids, got


def summary(yy, p):
    pr = p.argmax(1)
    return dict(n=int(len(yy)), macroF1_4=round(f4(yy, pr), 4), acc=round(accuracy_score(yy, pr), 4),
                f1_by_class=f1_score(yy, pr, labels=[0, 1, 2, 3], average=None, zero_division=0).round(3).tolist(),
                auc={k: round(auc(k, yy, p), 3) for k in AUCS},
                confusion=confusion_matrix(yy, pr, labels=[0, 1, 2, 3]).tolist())


rep = {}
for name in (sys.argv[1:] or ["vlmB_s1b"]):
    P, ids, got = load(name)
    if not len(ids):
        print(name, "no folds scored yet"); continue
    yy, p = y[ids], P[ids]
    rng = np.random.default_rng(662)
    boots = [rng.choice(len(ids), len(ids)) for _ in range(2000)]
    r = dict(areas=got, pooled=summary(yy, p), by_area={a: summary(yy[area[ids] == a], p[area[ids] == a]) for a in got})
    r["pooled"]["ci95"] = np.percentile([f4(yy[s], p[s].argmax(1)) for s in boots], [2.5, 97.5]).round(4).tolist()
    for ref, R in REF.items():
        q = R[ids]
        r[ref] = dict(pooled=summary(yy, q), by_area={a: summary(yy[area[ids] == a], q[area[ids] == a]) for a in got})
        d = [f4(yy[s], p[s].argmax(1)) - f4(yy[s], q[s].argmax(1)) for s in boots]
        r[f"minus_{ref}"] = dict(diff=round(f4(yy, p.argmax(1)) - f4(yy, q.argmax(1)), 4),
                                 ci95=np.percentile(d, [2.5, 97.5]).round(4).tolist(), auc={})
        for k in AUCS:
            dd = [auc(k, yy[s], p[s]) - auc(k, yy[s], q[s]) for s in boots]
            r[f"minus_{ref}"]["auc"][k] = dict(diff=round(auc(k, yy, p) - auc(k, yy, q), 3),
                                               ci95=np.nanpercentile(dd, [2.5, 97.5]).round(3).tolist())
    rep[name] = r
    print(f"\n=== {name}  areas {got}  n {len(ids)}")
    print(f"{'':10s} {'n':>5s} {'macroF1':>8s} {'lp_LB':>7s} {'ft_ES':>7s}   F1 none/minor/major/destroyed")
    for a in got + ["pooled"]:
        s = r["pooled"] if a == "pooled" else r["by_area"][a]
        g = lambda ref: (r[ref]["pooled"] if a == "pooled" else r[ref]["by_area"][a])["macroF1_4"]
        print(f"{a:10s} {s['n']:5d} {s['macroF1_4']:8.3f} {g('lp_LB'):7.3f} {g('ft_ES'):7.3f}   {s['f1_by_class']}")
    print(f"pooled 95% CI {r['pooled']['ci95']}   minus lp_LB {r['minus_lp_LB']['diff']} {r['minus_lp_LB']['ci95']}"
          f"   minus ft_ES {r['minus_ft_ES']['diff']} {r['minus_ft_ES']['ci95']}")
    print(f"{'AUC (pooled)':26s} {name:>9s} {'lp_LB':>7s} {'diff':>7s}  95% CI")
    for k in AUCS:
        m = r["minus_lp_LB"]["auc"][k]
        print(f"{k:26s} {r['pooled']['auc'][k]:9.3f} {r['lp_LB']['pooled']['auc'][k]:7.3f} {m['diff']:7.3f}  {m['ci95']}")
    print("confusion (rows true, cols predicted)\n", np.array(r["pooled"]["confusion"]))
json.dump(rep, open(HERE / "out/report.json", "w"), indent=1)
