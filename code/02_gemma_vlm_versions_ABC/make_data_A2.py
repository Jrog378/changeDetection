"""Version A retry data (PLAN Amendment 8, C4): 48 m crops around each house from the native 0.3 m Maxar tiles,
upsampled to 448 px, outline in yellow, before | after in one image. Same folds and training rows as Version A.
    /Users/justin/School/.venv/bin/python src/make_data_A2.py"""
import glob, json, csv
from pathlib import Path
import cv2, numpy as np, rasterio
from rasterio.windows import Window
from rasterio.warp import transform
from shapely import wkt
HERE = Path(__file__).resolve().parents[1]
L = Path("/Users/justin/School/experiments/ian_dino_layers")
OUT = HERE / "data/img48"; OUT.mkdir(exist_ok=True)
SIZE_M, PX = 48.0, 448
rows = list(csv.DictReader(open(L / "data/buildings.csv")))
polys = [wkt.loads(w) for w in json.load(open(L / "data/outlines.json"))["wkt"]]
need = sorted({int(p.name.split("_")[0]) for p in (HERE / "data/img").glob("*_pair.png")})
src = {t: [rasterio.open(f) for f in sorted(glob.glob(f"/Users/justin/School/data/Maxar/{t}/*.tif"))] for t in ("before", "after")}


def crop(tag, x, y):
    for s in src[tag]:
        xs, ys = transform("EPSG:32617", s.crs, [x - SIZE_M / 2, x + SIZE_M / 2], [y + SIZE_M / 2, y - SIZE_M / 2])
        if not (s.bounds.left < (xs[0] + xs[1]) / 2 < s.bounds.right and s.bounds.bottom < (ys[0] + ys[1]) / 2 < s.bounds.top): continue
        r0, c0 = s.index(xs[0], ys[0]); r1, c1 = s.index(xs[1], ys[1])
        a = s.read([1, 2, 3], window=Window(c0, r0, c1 - c0, r1 - r0), boundless=True)
        if a.max() == 0: continue
        return cv2.resize(np.moveaxis(a, 0, -1), (PX, PX), interpolation=cv2.INTER_CUBIC)
    return np.zeros((PX, PX, 3), np.uint8)


n = 0
for i in need:
    o = OUT / f"{i}_pair.png"
    if o.exists(): continue
    r = rows[i]; x, y = float(r["cx"]), float(r["cy"])
    pts = np.array([[(px_ - (x - SIZE_M / 2)) / SIZE_M * PX, ((y + SIZE_M / 2) - py_) / SIZE_M * PX] for px_, py_ in polys[i].exterior.coords], np.int32)
    ims = []
    for tag in ("before", "after"):
        im = np.ascontiguousarray(crop(tag, x, y))
        cv2.polylines(im, [pts], True, (255, 220, 0), 2)
        ims.append(im)
    cv2.imwrite(str(o), cv2.cvtColor(np.concatenate([ims[0], np.full((PX, 16, 3), 255, np.uint8), ims[1]], 1), cv2.COLOR_RGB2BGR)); n += 1
print("wrote", n, "images")
for d in (HERE / "data").glob("A_*"):
    o = HERE / "data" / d.name.replace("A_", "A2_"); o.mkdir(exist_ok=True)
    for f in d.glob("*.jsonl"):
        with open(o / f.name, "w") as g:
            for l in open(f):
                r = json.loads(l); r["images"] = [str(OUT / f"{r['idx']}_pair.png")]
                r["messages"][0]["content"] = r["messages"][0]["content"].replace("112 m across each", "48 m across each")
                g.write(json.dumps(r) + "\n")
    (o / "split.json").write_text((d / "split.json").read_text())
print(sorted(p.name for p in (HERE / "data").glob("A2_*")))
