"""Can Gemma assist DINO on severity? (PLAN Amendment 11)
    .venv-vlm/bin/python src/gemma_assist.py run       -> data/gemma_answers.jsonl (resumable)
    /Users/justin/School/.venv/bin/python src/gemma_assist.py score   -> out/gemma_assist.json
"""
import json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "data/gemma_answers.jsonl"
Q = {"q_roof_intact": "In the AFTER image, is the roof of the outlined building fully intact?",
     "q_partial_collapse": "In the AFTER image, is part of the roof or a wall of the outlined building collapsed or missing?",
     "q_gone": "In the AFTER image, is the outlined building gone or reduced to its foundation?",
     "q_debris": "Is there debris, sand, mud or water around the outlined building in the AFTER image that was not there BEFORE?",
     "q_roof_changed": "Did the colour or texture of the outlined building's roof change between BEFORE and AFTER?"}
HEAD = ("One satellite image of the same place at two times, 48 m across each: LEFT half = BEFORE Hurricane Ian (January 2022), "
        "RIGHT half = AFTER, two days after landfall at Fort Myers Beach, Florida (30 September 2022). The building of interest is outlined in yellow in both halves.\n")


def run():
    import mlx.core as mx
    sys.path.insert(0, str(HERE / "src"))
    import vlmA2 as A
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import prepare_inputs
    s = A.Setup(lora=False); s.model.eval()
    ids = sorted({i for f in (HERE / "data").glob("A2_fold_*/split.json") for i in json.load(open(f))["test"]})
    done = {json.loads(l)["idx"] for l in open(OUT)} if OUT.exists() else set()
    pre = '{"answer": "'
    base = s.tok.encode(pre, add_special_tokens=False)
    yn = [s.tok.encode(pre + w, add_special_tokens=False)[len(base)] for w in ("yes", "no")]
    cls_prompt = json.loads(open(HERE / "data/A2_fold_TFD/valid.jsonl").readline())["messages"]
    t0 = time.time()
    for n, i in enumerate([i for i in ids if i not in done]):
        img = [str(HERE / f"data/img48/{i}_pair.png")]
        rec = dict(idx=i)
        for k, q in Q.items():
            text = apply_chat_template(s.proc, s.model.config, HEAD + q + '\nReply with JSON only: {"answer": "<yes|no>"}', num_images=1) + pre
            inp = prepare_inputs(s.proc, images=img, prompts=text, add_special_tokens=s.special)
            z = np.array(s.logits(s.model, inp)[0, -1][mx.array(yn)].astype(mx.float32))
            rec[k] = round(float(1 / (1 + np.exp(z[1] - z[0]))), 4)
        rec["cls"] = s.probs(dict(images=img, messages=cls_prompt)).round(4).tolist()
        with open(OUT, "a") as f: f.write(json.dumps(rec) + "\n")
        if n % 25 == 0: print(f"{n + len(done)}/{len(ids)} {(time.time() - t0) / (n + 1):.1f}s/house", flush=True)
    print("RUN DONE", flush=True)


def score():
    sys.path.insert(0, "/Users/justin/School/experiments/ian_dino_layers")
    from common import table, FOLDS
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import f1_score, roc_auc_score
    rows, y, area = table(); y = np.asarray(y); area = np.asarray(area)
    G = {json.loads(l)["idx"]: json.loads(l) for l in open(OUT)}
    ids = np.array(sorted(G)); yy = y[ids]
    lp = np.log(np.clip(np.nan_to_num(np.load("/Users/justin/School/experiments/ian_dino_layers/out/lp_LB/oof.npy"))[ids, :4], 1e-6, 1))
    gq = np.array([[G[i][k] for k in Q] for i in ids]); gc = np.log(np.clip(np.array([G[i]["cls"] for i in ids]), 1e-4, 1))
    X = {"a_DINO": lp, "b_DINO+Gemma": np.hstack([lp, gq, gc]), "c_Gemma_only": np.hstack([gq, gc])}
    P = {}
    for k, x in X.items():
        p = np.zeros((len(ids), 4))
        for a in FOLDS:
            te = area[ids] == a
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)).fit(x[~te], yy[~te])
            p[te] = m.predict_proba(x[te])
        P[k] = p
    f4 = lambda t, p: f1_score(t, p.argmax(1), labels=[0, 1, 2, 3], average="macro", zero_division=0)

    def mm(t, p):                                              # major vs minor
        m = np.isin(t, [1, 2]); return roc_auc_score(t[m] == 2, (p[m, 2] + p[m, 3]) / (p[m, 1:].sum(1) + 1e-9))
    anyd = lambda t, p: roc_auc_score(t >= 1, 1 - p[:, 0])
    rng = np.random.default_rng(662); B = [rng.choice(len(ids), len(ids)) for _ in range(2000)]
    rep = dict(n=int(len(ids)), arms={}, diff_b_minus_a={}, question_auc={})
    for k, p in P.items():
        rep["arms"][k] = dict(macroF1=round(f4(yy, p), 4), f1_by_class=f1_score(yy, p.argmax(1), labels=[0, 1, 2, 3], average=None, zero_division=0).round(3).tolist(),
                              auc_major_vs_minor=round(mm(yy, p), 4), auc_any_vs_none=round(anyd(yy, p), 4))
    for name, fn in (("macroF1", f4), ("auc_major_vs_minor", mm), ("auc_any_vs_none", anyd)):
        d = []
        for b in B:
            try: d.append(fn(yy[b], P["b_DINO+Gemma"][b]) - fn(yy[b], P["a_DINO"][b]))
            except ValueError: pass
        rep["diff_b_minus_a"][name] = dict(diff=round(fn(yy, P["b_DINO+Gemma"]) - fn(yy, P["a_DINO"]), 4), ci95=np.percentile(d, [2.5, 97.5]).round(4).tolist())
    for j, k in enumerate(Q):
        m = np.isin(yy, [1, 2]); a1 = roc_auc_score(yy[m] == 2, gq[m, j]); a2 = roc_auc_score(yy >= 1, gq[:, j])
        rep["question_auc"][k] = dict(major_vs_minor=round(max(a1, 1 - a1), 3), any_vs_none=round(max(a2, 1 - a2), 3), mean_p_yes_by_class=[round(float(gq[yy == c, j].mean()), 2) for c in range(4)])
    json.dump(rep, open(HERE / "out/gemma_assist.json", "w"), indent=1); print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    {"run": run, "score": score}[sys.argv[1]]()
