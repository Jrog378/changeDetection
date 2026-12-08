"""POST HOC (PLAN Amendment 14): the severity-test arms against lp_LB used directly. Main venv."""
import json, sys, numpy as np
sys.path.insert(0, "/Users/justin/School/experiments/ian_dino_layers")
from common import table, FOLDS
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, roc_auc_score
H = "/Users/justin/School/Fall2026/changeDetection/"
Q = ["q_roof_intact", "q_partial_collapse", "q_gone", "q_debris", "q_roof_changed"]
rows, y, area = table(); y = np.asarray(y); area = np.asarray(area)
G = {json.loads(l)["idx"]: json.loads(l) for l in open(H + "data/gemma_answers.jsonl")}
ids = np.array(sorted(G)); yy = y[ids]
raw = np.nan_to_num(np.load("/Users/justin/School/experiments/ian_dino_layers/out/lp_LB/oof.npy"))[ids, :4]; raw = raw / raw.sum(1, keepdims=True)
lp = np.log(np.clip(raw, 1e-6, 1)); gq = np.array([[G[i][k] for k in Q] for i in ids]); cls = np.array([G[i]["cls"] for i in ids]); gc = np.log(np.clip(cls, 1e-4, 1))


def fit(x):
    p = np.zeros((len(ids), 4))
    for a in FOLDS:
        te = area[ids] == a
        p[te] = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)).fit(x[~te], yy[~te]).predict_proba(x[te])
    return p


P = {"lp_LB direct": raw, "b DINO+Gemma": fit(np.hstack([lp, gq, gc])), "c Gemma only": fit(np.hstack([gq, gc])), "Gemma zero-shot class": cls / cls.sum(1, keepdims=True)}
f4 = lambda t, p: f1_score(t, p.argmax(1), labels=[0, 1, 2, 3], average="macro", zero_division=0)


def mm(t, p):
    m = np.isin(t, [1, 2]); return roc_auc_score(t[m] == 2, (p[m, 2] + p[m, 3]) / (p[m, 1:].sum(1) + 1e-9))


anyd = lambda t, p: roc_auc_score(t >= 1, 1 - p[:, 0])
MS = (("macroF1", f4), ("major_vs_minor", mm), ("any_vs_none", anyd))
rng = np.random.default_rng(662); B = [rng.choice(len(ids), len(ids)) for _ in range(2000)]
out = {}
for k, p in P.items():
    out[k] = {n: round(float(fn(yy, p)), 3) for n, fn in MS}
    print(f"{k:24s}", out[k], "pred", np.bincount(p.argmax(1), minlength=4))
for k in ("b DINO+Gemma", "c Gemma only"):
    for n, fn in MS:
        d = [fn(yy[b], P[k][b]) - fn(yy[b], raw[b]) for b in B]
        out[f"{k} minus lp_LB {n}"] = [round(float(fn(yy, P[k]) - fn(yy, raw)), 3)] + np.percentile(d, [2.5, 97.5]).round(3).tolist()
        print(f"  {k} minus lp_LB direct {n}: {out[f'{k} minus lp_LB {n}']}")
print("mean P(yes) by true class:", {q: [round(float(gq[yy == c, j].mean()), 2) for c in range(4)] for j, q in enumerate(Q)})
json.dump(out, open(H + "out/gemma_assist_posthoc.json", "w"), indent=1)
