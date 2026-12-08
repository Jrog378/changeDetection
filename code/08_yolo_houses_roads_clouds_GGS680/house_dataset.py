"""House-detection dataset: every building labelled (CRASAR outlines + Microsoft footprints for the ones CRASAR left out),
full tiles with no masking, in two layouts built from the same tiles.

    /Users/justin/School/.venv/bin/python -I house_dataset.py
      -> data/house_masks/data/house_masks/<area>_<k>.tif (+ _ReferenceMask.tif)   HRC_WHU layout, 640 x 640, 0.305 m,
                                                                                   mask 255 = building (feature pipeline,
                                                                                   DINOv2 segmentation)
      -> data/house_masks/data/List of training and test data.txt                 training = all but TEST_AREA
      -> Fall2026/datasets/house_yolo/{images,labels}/{train,val}, houses.yaml     YOLO-seg; images are symlinks to the
                                                                                   tiles above; TEST_AREA not written
      -> Fall2026/datasets/house_yolo/tiles.csv                                    one row per tile: area, splits, counts

Labels
- CRASAR-U-DROIDs after outlines (all damage levels; destroyed houses keep their outline, as CRASAR draws them).
  LCSO and TFD overlap and outline ~100 buildings twice; the second copy is dropped (they would be two YOLO objects).
- Microsoft Global ML Building Footprints (2026-02-03 release, quadkeys 032023011 and 032023013, ODbL), kept only where
  they do not overlap a CRASAR outline (overlap > MS_OVERLAP of the footprint) - CRASAR wins wherever both exist.
  Microsoft traced older Bing imagery, so a footprint can mark a house Ian destroyed; that matches CRASAR's rule.

Extent and split (by area, so no tile borders a tile of another split)
- Each area = convex hull of its CRASAR buildings grown by MARGIN_M.
- TEST_AREA = Boone and VAL_AREA = DIRT are the two isolated areas (>= 1.2 km from any other); LCSO and TFD touch each
  other, so both train. (TFD as test would have cut most of LCSO away: 44 training tiles against 51 test tiles.)
- Tiles sit on one TILE grid for the whole scene, so where LCSO and TFD overlap a tile is written once (to the area
  whose buildings are nearest). A training tile is dropped if it comes within GAP_M of the val or test area; a val tile
  if it comes within GAP_M of the test area. A tile also needs MIN_VALID of its pixels to have imagery. Tiles with no
  building are kept: they are real background (water, beach, roads).
- The test tiles are written to the HRC layout only and stay sealed: read them once, when the user says go.
"""
import csv
import glob
import gzip
import json
import math
import shutil
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.merge import merge
from shapely import transform as shp_transform
from shapely.geometry import Point, Polygon, box, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree

ROOT = Path("/Users/justin/School")
MAXAR = ROOT / "data/Maxar"
MSB = ROOT / "data/msbuildings"
HRCLIKE = ROOT / "data/house_masks/data"
IMGS = HRCLIKE / "house_masks"
YOLO = ROOT / "Fall2026/datasets/house_yolo"
TILE = 640               # px; 195 m at 0.305 m (YOLO26 native size)
MARGIN_M = 250           # m around each CRASAR area
GAP_M = 100              # m kept between tiles of different splits
MIN_VALID = 0.95         # share of a tile that must have imagery
MS_OVERLAP = 0.2         # a Microsoft footprint overlapping CRASAR by more than this share is dropped
MIN_PART = 0.3           # YOLO: share of a building that must remain after clipping to the tile
TEST_AREA, VAL_AREA = "Boone", "DIRT"


def load():
    files = sorted(glob.glob(str(MAXAR / "after/*.tif")))
    with rasterio.open(files[0]) as s:
        crs, res = s.crs, s.res[0]
    tf = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    to_map = lambda g: shp_transform(g, lambda xy: np.column_stack(tf.transform(xy[:, 0], xy[:, 1])))
    areas = {}
    for f in sorted(glob.glob(str(MAXAR / "labels/after/*.json"))):
        name = Path(f).name.split(".geo")[0].split("Ft-Myers-Beach-")[-1]
        ps = [to_map(Polygon([(p["lon"], p["lat"]) for p in b["EPSG:4326"]])).buffer(0) for b in json.load(open(f))]
        areas[name] = [p for p in ps if p.area > 0]
    crasar = []                      # LCSO and TFD overlap and outline ~100 buildings twice: keep the first copy
    for ps in areas.values():
        t = STRtree(crasar) if crasar else None
        for p in ps:
            if t is None or not any(crasar[i].intersection(p).area > 0.5 * min(p.area, crasar[i].area)
                                    for i in t.query(p)):
                crasar.append(p)
    cover = unary_union([box(*rasterio.open(f).bounds) for f in files])
    ctree = STRtree(crasar)
    inv = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lon, lat = inv.transform([cover.bounds[0], cover.bounds[2]], [cover.bounds[1], cover.bounds[3]])
    ms = []
    for f in sorted(MSB.glob("*.geojsonl.gz")):
        for line in gzip.open(f, "rt"):
            g = json.loads(line)["geometry"]
            x, y = g["coordinates"][0][0][:2]
            if not (min(lon) - 0.01 < x < max(lon) + 0.01 and min(lat) - 0.01 < y < max(lat) + 0.01):
                continue
            p = to_map(shape(g)).buffer(0)
            if p.area <= 0 or not p.intersects(cover):
                continue
            if any(crasar[i].intersection(p).area > MS_OVERLAP * p.area for i in ctree.query(p)):
                continue
            ms.append(p)
    return files, res, cover, areas, crasar, ms


def main():
    files, res, cover, areas, crasar, ms = load()
    polys = crasar + ms
    src = ["crasar"] * len(crasar) + ["ms"] * len(ms)
    tree = STRtree(polys)
    hulls = {a: unary_union(ps).convex_hull for a, ps in areas.items()}
    grown = {a: h.buffer(MARGIN_M) for a, h in hulls.items()}
    near = lambda *names: unary_union([grown[n] for n in names]).buffer(GAP_M)
    keep_out = {a: near(TEST_AREA, VAL_AREA) for a in areas if a not in (TEST_AREA, VAL_AREA)}
    keep_out[VAL_AREA] = near(TEST_AREA)
    print(f"labels: {len(crasar)} CRASAR + {len(ms)} Microsoft (not in CRASAR) in the Maxar coverage")

    # one TILE grid for the whole scene: tile (i, j) has its top-left corner at (X0 + j*S, Y0 - i*S)
    S = TILE * res
    X0, Y0 = cover.bounds[0], cover.bounds[3]
    tiles = {}
    for name in sorted(grown, key=lambda a: (a in (TEST_AREA, VAL_AREA), a)):   # held-out areas claim shared tiles last
        x0, y0, x1, y1 = grown[name].bounds
        for i in range(math.floor((Y0 - y1) / S), math.ceil((Y0 - y0) / S)):
            for j in range(math.floor((x0 - X0) / S), math.ceil((x1 - X0) / S)):
                bx0, by1 = X0 + j * S, Y0 - i * S
                tb = box(bx0, by1 - S, bx0 + S, by1)
                c = tb.centroid
                if not grown[name].contains(c) or (name in keep_out and tb.intersects(keep_out[name])):
                    continue
                owner = min((a for a in grown if grown[a].contains(c)), key=lambda a: hulls[a].distance(c))
                if owner == name:
                    tiles[(i, j)] = (name, tb)

    for d in (IMGS, YOLO):
        if d.exists():
            shutil.rmtree(d)
    IMGS.mkdir(parents=True)
    for part in ("train", "val"):
        (YOLO / "images" / part).mkdir(parents=True)
        (YOLO / "labels" / part).mkdir(parents=True)
    rows, lists, count = [], {"train": [], "test": []}, {}

    for (i, j), (name, tb) in sorted(tiles.items(), key=lambda kv: (kv[1][0], kv[0])):
        bx0, by0, bx1, by1 = tb.bounds
        img, _ = merge(files, bounds=(bx0, by0, bx1, by1), res=res, indexes=[1, 2, 3], nodata=0)
        img = np.moveaxis(img, 0, -1)[:TILE, :TILE]
        if img.shape[:2] != (TILE, TILE) or (img.max(axis=2) > 0).mean() < MIN_VALID:
            continue
        count[name] = count.get(name, 0) + 1
        stem = f"{name}_{count[name]}"
        hits = [k for k in tree.query(tb) if polys[k].intersects(tb)]
        tile_tr = rasterio.transform.from_origin(bx0, by1, res, res)
        mask = rasterize([(polys[k], 255) for k in hits], out_shape=(TILE, TILE), transform=tile_tr,
                         fill=0, dtype="uint8") if hits else np.zeros((TILE, TILE), np.uint8)
        Image.fromarray(img).save(IMGS / f"{stem}.tif")
        Image.fromarray(mask).save(IMGS / f"{stem}_ReferenceMask.tif")
        is_test = name == TEST_AREA
        lists["test" if is_test else "train"].append(stem)
        ysplit = None if is_test else ("val" if name == VAL_AREA else "train")
        n_yolo = 0
        if ysplit:
            lines = []
            for k in hits:
                q = polys[k].intersection(tb)
                if q.area < MIN_PART * polys[k].area:
                    continue
                for g in getattr(q, "geoms", [q]):
                    if g.geom_type != "Polygon" or g.area <= 0:
                        continue
                    xy = np.array(g.exterior.coords)[:-1]
                    u = ((xy[:, 0] - bx0) / (bx1 - bx0)).clip(0, 1)
                    v = ((by1 - xy[:, 1]) / (by1 - by0)).clip(0, 1)
                    lines.append("0 " + " ".join(f"{a:.6f} {b:.6f}" for a, b in zip(u, v)))
            (YOLO / "images" / ysplit / f"{stem}.tif").symlink_to(IMGS / f"{stem}.tif")
            (YOLO / "labels" / ysplit / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            n_yolo = len(lines)
        rows.append(dict(tile=stem, area=name, grid_row=i, grid_col=j, hrc_split="test" if is_test else "train",
                         yolo_split=ysplit or "sealed", crasar=sum(src[k] == "crasar" for k in hits),
                         microsoft=sum(src[k] == "ms" for k in hits), yolo_outlines=n_yolo,
                         building_share=round(float((mask > 0).mean()), 4)))

    (HRCLIKE / "List of training and test data.txt").write_text(
        "Fort Myers Beach buildings (CRASAR-U-DROIDs + Microsoft footprints) on Maxar after image 2022-09-30, "
        "laid out like HRC_WHU\n\n"
        f"training data ({len(lists['train'])} images):\n" + "".join(f"{n}.tif\n" for n in lists["train"]) +
        f"\ntest data ({len(lists['test'])} images):\n" + "".join(f"{n}.tif\n" for n in lists["test"]))
    (YOLO / "houses.yaml").write_text(
        "# Fort Myers Beach buildings (CRASAR + Microsoft footprints), Maxar after 2022-09-30, 640 px tiles at 0.305 m\n"
        f"# val = {VAL_AREA}, train = the other areas; test area {TEST_AREA} is sealed (not in this dataset)\n"
        f"path: {YOLO}\ntrain: images/train\nval: images/val\nnames:\n  0: building\n")
    with open(YOLO / "tiles.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print({a: n for a, n in sorted(count.items())})
    for s in ("train", "val", "sealed"):
        rs = [r for r in rows if r["yolo_split"] == s]
        print(f"{s:6}: {len(rs)} tiles, {sum(r['crasar'] for r in rs)} CRASAR + {sum(r['microsoft'] for r in rs)} "
              f"Microsoft buildings touched, {sum(r['crasar'] + r['microsoft'] == 0 for r in rs)} tiles with none, "
              f"building share {np.mean([r['building_share'] for r in rs]):.3f}")


if __name__ == "__main__":
    main()
