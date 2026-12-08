"""Gemma 4 31B zero-shot damage classification (PLAN.md). Resumable: one JSON line per building.
    /Users/justin/School/.venv/bin/python vlm_zeroshot.py run     -> out/preds.jsonl
    /Users/justin/School/.venv/bin/python vlm_zeroshot.py score   -> out/report.json"""
import base64, json, re, sys, time
from pathlib import Path
import cv2, numpy as np, requests

HERE = Path(__file__).resolve().parent
L = Path("/Users/justin/School/experiments/ian_dino_layers")
sys.path.insert(0, str(L))
from common import table, FOLDS, D  # noqa: E402
OUT = HERE / "out"; PRED = OUT / "preds.jsonl"
CLASSES = ["no damage", "minor damage", "major damage", "destroyed"]
PROMPT = """You are shown two satellite images of the same place, 112 m across, at 0.5 m resolution. Image 1 was taken
before Hurricane Ian (January 2022); image 2 was taken two days after Hurricane Ian made landfall at Fort Myers Beach,
Florida (30 September 2022). The building of interest is outlined in yellow in both images.

Classify the damage to the outlined building using this scale:
- no damage: undisturbed; no sign of water, structural or roof damage.
- minor damage: building partially affected, e.g. roof elements missing, visible cracks, water or debris around it.
- major damage: partial wall or roof collapse, or the building surrounded by water / mud / debris with clear damage.
- destroyed: completely collapsed, washed away, or no longer present.

Reply with one JSON object only: {"label": "<no damage|minor damage|major damage|destroyed>", "reason": "<one sentence>"}"""


def img(c, mt, i):
    cnt, _ = cv2.findContours(np.ascontiguousarray(mt[i]), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    t = cv2.resize(np.ascontiguousarray(c[i][112:336, 112:336]), (448, 448), interpolation=cv2.INTER_CUBIC)
    cv2.drawContours(t, [x * 2 for x in cnt], -1, (255, 220, 0), 2)
    return base64.b64encode(cv2.imencode(".png", cv2.cvtColor(t, cv2.COLOR_RGB2BGR))[1].tobytes()).decode()


def ask(images, extra=None):
    msgs = [{"role": "user", "content": PROMPT, "images": images}] + (extra or [])
    r = requests.post("http://localhost:11434/api/chat", json=dict(model="gemma4:31b", messages=msgs, stream=False,
                      think=False, keep_alive="10m", options=dict(temperature=0, seed=662, num_predict=300, num_ctx=8192)),
                      timeout=600).json()
    return r["message"]["content"]


def parse(t):
    m = re.search(r"\{.*\}", t, re.S)
    try:
        d = json.loads(m.group(0))
        lab = d["label"].strip().lower()
        return (lab if lab in CLASSES else None), d.get("reason", "")
    except Exception:
        return None, ""


def run():
    rows, y, area = table()
    ids = [i for i in range(len(rows)) if area[i] in FOLDS and y[i] < 4]
    OUT.mkdir(exist_ok=True)
    done = {json.loads(l)["idx"] for l in open(PRED)} if PRED.exists() else set()
    cb, ca = (np.load(D / f"ctx_{d}.npy", mmap_mode="r") for d in ("before", "after"))
    mt = np.load(D / "mask_target.npy", mmap_mode="r")
    t0 = time.time()
    for n, i in enumerate([i for i in ids if i not in done]):
        ims = [img(cb, mt, i), img(ca, mt, i)]
        t = ask(ims)
        lab, why = parse(t)
        if lab is None:
            t = ask(ims, [{"role": "assistant", "content": t[:500]},
                          {"role": "user", "content": "Reply with the JSON object only, label from the four given."}])
            lab, why = parse(t)
        with open(PRED, "a") as f:
            f.write(json.dumps(dict(idx=i, label=lab or "unparsed", reason=why, raw=t[:400])) + "\n")
        if n % 25 == 0:
            print(f"{n + len(done)}/{len(ids)} {(time.time() - t0) / (n + 1):.1f}s/bldg", flush=True)
    print("RUN DONE", flush=True)


def score():
    from sklearn.metrics import f1_score, confusion_matrix, accuracy_score
    rows, y, area = table(); y = np.asarray(y)
    P = {json.loads(l)["idx"]: json.loads(l)["label"] for l in open(PRED)}
    idx = np.array(sorted(P))
    g = np.array([CLASSES.index(P[i]) if P[i] in CLASSES else -1 for i in idx])
    yy = y[idx]
    f4 = lambda a, b: f1_score(a, b, labels=[0, 1, 2, 3], average="macro", zero_division=0)
    rng = np.random.default_rng(662); boots = [rng.choice(len(idx), len(idx)) for _ in range(2000)]
    rep = dict(n=int(len(idx)), unparsed=int((g < 0).sum()), gemma=dict(
        macroF1_4=round(f4(yy, g), 4), ci95=np.percentile([f4(yy[s], g[s]) for s in boots], [2.5, 97.5]).round(4).tolist(),
        f1_by_class=f1_score(yy, g, labels=[0, 1, 2, 3], average=None, zero_division=0).round(3).tolist(),
        predicted_counts=np.bincount(g[g >= 0], minlength=4).tolist(), true_counts=np.bincount(yy, minlength=4).tolist(),
        confusion=confusion_matrix(yy, g, labels=[0, 1, 2, 3]).tolist()), vs={})
    others = {k: np.nan_to_num(np.load(L / f"out/{k}/oof.npy"))[idx, :4].argmax(1) for k in ("lp_LB", "ft_ES", "ft")}
    H = np.load("/Users/justin/School/experiments/ian_change/out/hot/pred.npz")
    others["HOT_default"] = H["cls"][idx]
    for k, p in others.items():
        d = [f4(yy[s], p[s]) - f4(yy[s], g[s]) for s in boots]
        rep["vs"][k] = dict(macroF1_4=round(f4(yy, p), 4), minus_gemma=round(f4(yy, p) - f4(yy, g), 4),
                            ci95=np.percentile(d, [2.5, 97.5]).round(4).tolist())
    b = np.isin(yy, [0, 2, 3])
    yb = (yy[b] >= 2).astype(int)
    rep["binary"] = dict(n=int(b.sum()), gemma_accuracy=round(accuracy_score(yb, (g[b] >= 2).astype(int)), 4),
                         gemma_recall=round(float((g[b] >= 2)[yb == 1].mean()), 4),
                         gemma_precision=round(float(yb[(g[b] >= 2)].mean()), 4) if (g[b] >= 2).any() else None,
                         lp_LB_accuracy=round(accuracy_score(yb, (others["lp_LB"][b] >= 2).astype(int)), 4))
    json.dump(rep, open(OUT / "report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    {"run": run, "score": score}[sys.argv[1]]()
