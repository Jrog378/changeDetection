"""Demo panels: before / after crops + true label + each model's out-of-fold prediction (held-out area only).
    /Users/justin/School/.venv/bin/python src/demo.py [--ids 12 40 ...] [--n 8]   -> figures/demo.png
Picks a mix by default: per true class, a building where the trained VLM is right and one where it is wrong."""
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[1]
L = Path("/Users/justin/School/experiments/ian_dino_layers")
sys.path.insert(0, str(L))
from common import table, FOLDS  # noqa: E402
SH = ["none", "minor", "major", "destroyed"]
rows, y, area = table(); y = np.asarray(y)


def probs(name):
    P = {}
    for a in FOLDS:
        f = HERE / f"out/{name}/fold_{a}/probs.json"
        if f.exists():
            P.update({int(k): np.array(v) for k, v in json.load(open(f)).items()})
    return P


ap = argparse.ArgumentParser(); ap.add_argument("--ids", nargs="*", type=int); ap.add_argument("--n", type=int, default=8)
a = ap.parse_args()
arms = {k: probs(k) for k in ("vlm0", "vlmA", "vlmB")}
arms = {k: v for k, v in arms.items() if v}
lp = np.nan_to_num(np.load(L / "out/lp_LB/oof.npy"))[:, :4]
arms["DINO lp_LB"] = {i: lp[i] for i in range(len(rows))}
main = "vlmA" if "vlmA" in arms else list(arms)[0]
ids = a.ids
if not ids:
    rng = np.random.default_rng(662); ids = []
    for c in range(4):
        cand = [i for i in arms[main] if y[i] == c]
        right = [i for i in cand if arms[main][i].argmax() == c]
        wrong = [i for i in cand if arms[main][i].argmax() != c]
        ids += [int(rng.choice(right))] if right else []
        ids += [int(rng.choice(wrong))] if wrong else []
    ids = ids[:a.n]
names = {"vlm0": "Gemma 12B zero-shot", "vlmA": "Gemma 12B fine-tuned", "vlmB": "DINO->Gemma", "DINO lp_LB": "DINOv2 probe"}
fig, ax = plt.subplots(len(ids), 3, figsize=(12, 4 * len(ids)), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
ax = np.atleast_2d(ax)
for r, i in enumerate(ids):
    for c, d in enumerate(("before", "after")):
        im = cv2.cvtColor(cv2.imread(str(HERE / f"data/img/{i}_{d}.png")), cv2.COLOR_BGR2RGB)
        ax[r, c].imshow(im); ax[r, c].axis("off")
        ax[r, c].set_title(f"#{i} ({area[i]}) {'before 2022-01-21' if c == 0 else 'after 2022-09-30'}", fontsize=9)
    txt = [f"TRUE: {SH[y[i]]}", ""]
    for k, P in arms.items():
        if i in P:
            p = P[i]; txt.append(f"{names[k]:22s} {SH[p.argmax()]:9s} ({p.max():.2f}) {'OK' if p.argmax() == y[i] else 'x'}")
    ax[r, 2].text(0, 0.5, "\n".join(txt), family="monospace", fontsize=9, va="center"); ax[r, 2].axis("off")
plt.tight_layout(); (HERE / "figures").mkdir(exist_ok=True)
plt.savefig(HERE / "figures/demo.png", dpi=90); print("figures/demo.png", ids)
