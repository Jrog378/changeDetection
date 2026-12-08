"""Stage 0 build: one row per labelled building, image windows for both dates, building masks, road distances.
See PLAN.md (Addendum 1).

    cd /Users/justin/School/experiments/ian_dino_layers
    /Users/justin/School/.venv/bin/python build.py
      -> data/buildings.csv         one row per building (area, fold, labels, centre, road distances, imagery cover)
      -> data/ctx_after.npy         uint8 [N, 448, 448, 3]  Maxar 2022-09-30, 0.5 m, centred on the building (224 m)
      -> data/ctx_before.npy        uint8 [N, 448, 448, 3]  Maxar 2022-01-21, same window
      -> data/mask_target.npy       uint8 [N, 224, 224]     1 = this building (the central 224 px = model crop)
      -> data/mask_all.npy          uint8 [N, 224, 224]     1 = any building (B1: CRASAR + Microsoft fill)
"""
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.merge import merge
from rasterio.transform import from_origin
from shapely import transform as shp_transform
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree

ROOT = Path("/Users/justin/School")
sys.path.insert(0, str(ROOT / "Fall2026"))
import house_dataset  # noqa: E402  (labels + Microsoft fill, same rules as the house-detection set)

MAXAR = ROOT / "data/Maxar"
OUT = Path(__file__).resolve().parent / "data"
RES, CTX, CROP = 0.5, 448, 224          # m/px, context window px, model crop px
AREAS = ["Boone", "DIRT", "LCSO", "TFD"]
TEST_AREA = "DIRT"                       # damage test area (sealed)
DRIVE = {"Main road", "Residential street", "Service road"}


def polys(kind, crs):
    tf = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    out = {}
    for a in AREAS:
        f = glob.glob(str(MAXAR / f"labels/{kind}/*{a}.geo*.json"))[0]
        for b in json.load(open(f)):
            p = Polygon([(q["lon"], q["lat"]) for q in b["EPSG:4326"]])
            p = shp_transform(p, lambda xy: np.column_stack(tf.transform(xy[:, 0], xy[:, 1]))).buffer(0)
            out.setdefault(a, []).append((b["building_id"], b["label"], p))
    return out


def main():
    OUT.mkdir(exist_ok=True)
    files = {d: sorted(glob.glob(str(MAXAR / f"{d}/*.tif"))) for d in ("after", "before")}
    srcs = {d: [rasterio.open(f) for f in fs] for d, fs in files.items()}
    crs = srcs["after"][0].crs
    after, before = polys("after", crs), polys("before", crs)
    before_lab = {(a, i): l for a, bs in before.items() for i, l, _ in bs}

    # every building once; LCSO/TFD outline ~100 the same buildings: keep the first (LCSO) copy, note the other label
    rows, kept = [], []
    for a in AREAS:
        t = STRtree([r["poly"] for r in kept]) if kept else None
        for bid, lab, p in after[a]:
            if p.area <= 0:
                continue
            dup = None
            if t is not None:
                for k in t.query(p):
                    q = kept[k]
                    if q["poly"].intersection(p).area > 0.5 * min(p.area, q["poly"].area):
                        dup = q
                        break
            if dup is not None:
                dup["label_other"] = lab
                continue
            r = dict(area=a, building_id=bid, label=lab, label_other="", before_label=before_lab.get((a, bid), ""),
                     poly=p)
            kept.append(r)
    rows = kept
    print(f"{len(rows)} buildings;", {a: sum(r['area'] == a for r in rows) for a in AREAS},
          f"{sum(bool(r['label_other']) for r in rows)} duplicates,"
          f" {sum(bool(r['label_other']) and r['label_other'] != r['label'] for r in rows)} with disagreeing labels")

    # B1 = every building (CRASAR + Microsoft footprints not in CRASAR), as in the house-detection set
    _, _, _, _, crasar, ms = house_dataset.load()
    allp = crasar + ms
    atree = STRtree(allp)

    # roads
    tf = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    roads = json.load(open(ROOT / "Fall2026/datasets/osm/osm_roads_ian.geojson"))["features"]
    to_map = lambda g: shp_transform(shape(g), lambda xy: np.column_stack(tf.transform(xy[:, 0], xy[:, 1])))
    drive = unary_union([to_map(f["geometry"]) for f in roads if f["properties"]["class"] in DRIVE])
    main_r = unary_union([to_map(f["geometry"]) for f in roads if f["properties"]["class"] == "Main road"])

    N = len(rows)
    ctx = {d: np.lib.format.open_memmap(OUT / f"ctx_{d}.npy", "w+", np.uint8, (N, CTX, CTX, 3)) for d in srcs}
    m_t = np.lib.format.open_memmap(OUT / "mask_target.npy", "w+", np.uint8, (N, CROP, CROP))
    m_a = np.lib.format.open_memmap(OUT / "mask_all.npy", "w+", np.uint8, (N, CROP, CROP))
    half, o = CTX * RES / 2, (CTX - CROP) // 2
    for n, r in enumerate(rows):
        c = r["poly"].centroid
        x0, y1 = c.x - half, c.y + half
        for d, ss in srcs.items():
            img, _ = merge(ss, bounds=(x0, y1 - 2 * half, x0 + 2 * half, y1), res=RES, indexes=[1, 2, 3], nodata=0,
                           resampling=Resampling.bilinear)
            img = np.moveaxis(img, 0, -1)[:CTX, :CTX]
            ctx[d][n] = img
            r[f"valid_{d}"] = round(float((img[o:o + CROP, o:o + CROP].max(2) > 0).mean()), 4)
        tr = from_origin(x0 + o * RES, y1 - o * RES, RES, RES)
        m_t[n] = rasterize([(r["poly"], 1)], out_shape=(CROP, CROP), transform=tr, fill=0, dtype="uint8")
        win = r["poly"].centroid.buffer(CROP * RES)
        hits = [allp[k] for k in atree.query(win)]
        m_a[n] = rasterize([(p, 1) for p in hits] + [(r["poly"], 1)], out_shape=(CROP, CROP), transform=tr, fill=0,
                           dtype="uint8")
        r.update(idx=n, fold="test" if r["area"] == TEST_AREA else r["area"], cx=round(c.x, 2), cy=round(c.y, 2),
                 area_m2=round(r["poly"].area, 1), target_px=int(m_t[n].sum()),
                 road_m=round(r["poly"].distance(drive), 1), main_road_m=round(r["poly"].distance(main_r), 1))
        if n % 200 == 0:
            print(n, "/", N, flush=True)
    for a in (*ctx.values(), m_t, m_a):
        a.flush()
    cols = ["idx", "area", "fold", "building_id", "label", "label_other", "before_label", "cx", "cy", "area_m2",
            "target_px", "valid_after", "valid_before", "road_m", "main_road_m"]
    with open(OUT / "buildings.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    json.dump({"wkt": [r["poly"].wkt for r in rows], "crs": str(crs)}, open(OUT / "outlines.json", "w"))
    print("done")


if __name__ == "__main__":
    main()
