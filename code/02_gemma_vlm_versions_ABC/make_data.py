"""VLM training data: before/after 448 px crops (112 m, outline in yellow) + JSON label target.
Development areas only (Boone, LCSO, TFD); DIRT images are written for the single test read later, never labels.
Folds = leave-one-area-out. Training rows oversample rare classes (major x6, destroyed x3) so the LM sees them.
    /Users/justin/School/.venv/bin/python src/make_data.py
"""
import json, random, sys
from pathlib import Path
import cv2, numpy as np

HERE = Path(__file__).resolve().parents[1]
L = Path("/Users/justin/School/experiments/ian_dino_layers")
sys.path.insert(0, str(L))
from common import table, FOLDS, D  # noqa: E402

CLASSES = ["no damage", "minor damage", "major damage", "destroyed"]
PROMPT = """Two satellite images of the same place, 112 m across. Image 1: before Hurricane Ian (January 2022). Image 2: two days after landfall at Fort Myers Beach, Florida (30 September 2022). The building of interest is outlined in yellow.
Classify the damage to the outlined building: no damage, minor damage (roof elements missing, debris or water around it), major damage (partial wall or roof collapse, surrounded by water/mud/debris with clear damage), destroyed (collapsed, washed away, gone).
Reply with JSON only: {"label": "<class>"}"""
REP = {0: 1, 1: 1, 2: 6, 3: 3}
IMG = HERE / "data/img"


def crop(c, mt, i):
    cnt, _ = cv2.findContours(np.ascontiguousarray(mt[i]), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    t = cv2.resize(np.ascontiguousarray(c[i][112:336, 112:336]), (448, 448), interpolation=cv2.INTER_CUBIC)
    cv2.drawContours(t, [x * 2 for x in cnt], -1, (255, 220, 0), 2)
    return cv2.cvtColor(t, cv2.COLOR_RGB2BGR)


def row(i, lab):
    return dict(idx=int(i), images=[str(IMG / f"{i}_before.png"), str(IMG / f"{i}_after.png")],
                messages=[{"role": "user", "content": PROMPT},
                          {"role": "assistant", "content": json.dumps({"label": CLASSES[lab]})}])


def main():
    rows, y, area = table()
    y = np.asarray(y)
    IMG.mkdir(parents=True, exist_ok=True)
    cb, ca = (np.load(D / f"ctx_{d}.npy", mmap_mode="r") for d in ("before", "after"))
    mt = np.load(D / "mask_target.npy", mmap_mode="r")
    dev = [i for i in range(len(rows)) if area[i] in FOLDS and y[i] < 4]
    dirt = [i for i in range(len(rows)) if area[i] == "DIRT"]
    for i in dev + dirt:
        for nm, c in (("before", cb), ("after", ca)):
            p = IMG / f"{i}_{nm}.png"
            if not p.exists():
                cv2.imwrite(str(p), crop(c, mt, i))
    rnd = random.Random(662)

    def write(name, train_ids, test_ids):
        d = HERE / "data" / name
        d.mkdir(parents=True, exist_ok=True)
        tr = list(train_ids)
        rnd.shuffle(tr)
        nval = max(20, len(tr) // 20)
        val, tr = tr[:nval], tr[nval:]
        tr_rows = [row(i, y[i]) for i in tr for _ in range(REP[int(y[i])])]
        rnd.shuffle(tr_rows)
        for split, rs in (("train", tr_rows), ("valid", [row(i, y[i]) for i in val])):
            with open(d / f"{split}.jsonl", "w") as f:
                for r in rs:
                    f.write(json.dumps(r) + "\n")
        json.dump(dict(test=[int(i) for i in test_ids], val=[int(i) for i in val]), open(d / "split.json", "w"))
        print(name, "train rows", len(tr_rows), "val", len(val), "test", len(test_ids),
              "train class counts", np.bincount(y[tr], minlength=4).tolist())

    for a in FOLDS:
        write(f"fold_{a}", [i for i in dev if area[i] != a], [i for i in dev if area[i] == a])
    write("all_dev", dev, dirt)          # final model: all development data; DIRT = sealed test (images only)
    json.dump(dict(classes=CLASSES, prompt=PROMPT, oversample=REP), open(HERE / "data/meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
