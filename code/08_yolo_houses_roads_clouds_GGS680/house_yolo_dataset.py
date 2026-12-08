"""CRASAR-U-DROIDs building outlines on the Maxar after image -> an Ultralytics YOLO-seg dataset (one class: building).

    /Users/justin/School/.venv/bin/python -I house_yolo_dataset.py
      -> Fall2026/datasets/house_yolo/images/{train,val}/<area>_<row>_<col>.png   640 x 640 RGB crops, 0.305 m
      -> Fall2026/datasets/house_yolo/labels/{train,val}/<area>_<row>_<col>.txt   "0 x1 y1 x2 y2 ..." (0-1)
      -> Fall2026/datasets/house_yolo/houses.yaml                                 the data file for model.train(data=...)

- Imagery: Maxar Open Data after scene 10300100DB06A700 (2022-09-30), the visual tiles in data/Maxar/after, read at
  their native 0.305 m and mosaicked where an area crosses a tile edge.
- Labels: every CRASAR outline in data/Maxar/labels/after (all damage levels, obscured and un-classified too) is one
  "building". The EPSG:4326 coordinates are projected onto the tile grid; CRASAR's own `pixels` refer to a different
  geo.tif and are not used.
- Labelled region: CRASAR outlined only some buildings in each area - whole streets inside an area can be unlabelled -
  so only a halo of PAD_M around each labelled building is kept and everything else is blacked out; otherwise
  unlabelled houses would be taught as background. Crops with no labelled building are skipped.
- Crops: CROP px windows on a STRIDE grid over each area; a window is kept when at least MIN_INSIDE of it is inside
  the area. Outlines cut by a crop edge are clipped; pieces under MIN_PART of the building are dropped.
- Split by area: VAL_AREA is validation, the other three areas train. No crop of the validation area is in training.
"""
import glob
import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.merge import merge
from rasterio.warp import transform
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

ROOT = Path("/Users/justin/School")
MAXAR = ROOT / "data/Maxar"
OUT = ROOT / "Fall2026/datasets/house_yolo"
CROP, STRIDE = 640, 512             # px; 640 px = 195 m at 0.305 m (YOLO26 native size), 128 px overlap
PAD_M = 8                          # m of context kept around each labelled building (houses here are ~5-10 m apart)
MIN_INSIDE = 0.10                  # share of a crop that must lie inside the labelled area
MIN_PART = 0.3                     # share of a building that must remain after clipping
VAL_AREA = "TFD"


def areas():
    out = {}
    for f in sorted(glob.glob(str(MAXAR / "labels/after/*.json"))):
        name = Path(f).name.split(".geo")[0].split("Ft-Myers-Beach-")[-1]
        out[name] = [[(p["lon"], p["lat"]) for p in b["EPSG:4326"]] for b in json.load(open(f))]
    return out


def main():
    files = sorted(glob.glob(str(MAXAR / "after/*.tif")))
    with rasterio.open(files[0]) as s:
        crs, res = s.crs, s.res[0]
    stats = {"train": [0, 0], "val": [0, 0]}
    for part in stats:
        (OUT / "images" / part).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / part).mkdir(parents=True, exist_ok=True)
    for name, rings in areas().items():
        part = "val" if name == VAL_AREA else "train"
        polys = []
        for r in rings:
            x, y = transform("EPSG:4326", crs, [p[0] for p in r], [p[1] for p in r])
            p = Polygon(zip(x, y)).buffer(0)
            if p.area > 0:
                polys.append(p)
        region = unary_union([q.buffer(PAD_M) for q in polys])
        x0, y0, x1, y1 = region.bounds
        img, tr = merge(files, bounds=(x0, y0, x1, y1), res=res, indexes=[1, 2, 3], nodata=0)
        img = np.moveaxis(img, 0, -1)
        H, W = img.shape[:2]
        # rasterise the labelled region once, to black out everything outside it
        from rasterio.features import rasterize
        inside = rasterize([(region, 1)], out_shape=(H, W), transform=tr, fill=0, dtype="uint8").astype(bool)
        img = img * inside[..., None]
        rows = list(range(0, max(H - CROP, 0) + 1, STRIDE)) + ([H - CROP] if H > CROP and (H - CROP) % STRIDE else [])
        cols = list(range(0, max(W - CROP, 0) + 1, STRIDE)) + ([W - CROP] if W > CROP and (W - CROP) % STRIDE else [])
        for r0 in rows:
            for c0 in cols:
                if inside[r0:r0 + CROP, c0:c0 + CROP].mean() < MIN_INSIDE:
                    continue
                # crop box in map coordinates (north-up grid: y falls as rows grow)
                bx0, by1 = tr * (c0, r0)
                bx1, by0 = tr * (c0 + CROP, r0 + CROP)
                cbox = box(bx0, by0, bx1, by1)
                lines = []
                for p in polys:
                    if not p.intersects(cbox):
                        continue
                    q = p.intersection(cbox)
                    if q.area < MIN_PART * p.area:
                        continue
                    for g in getattr(q, "geoms", [q]):
                        if g.geom_type != "Polygon" or g.area <= 0:
                            continue
                        xy = np.array(g.exterior.coords)[:-1]
                        u = (xy[:, 0] - bx0) / (bx1 - bx0)
                        v = (by1 - xy[:, 1]) / (by1 - by0)
                        lines.append("0 " + " ".join(f"{a:.6f} {b:.6f}" for a, b in zip(u.clip(0, 1), v.clip(0, 1))))
                if not lines:
                    continue
                stem = f"{name}_{r0}_{c0}"
                Image.fromarray(img[r0:r0 + CROP, c0:c0 + CROP]).save(OUT / "images" / part / f"{stem}.png")
                (OUT / "labels" / part / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                stats[part][0] += 1
                stats[part][1] += len(lines)
        print(f"{name:6} -> {part}: {len(polys)} buildings, area {W}x{H} px")
    (OUT / "houses.yaml").write_text(
        "# CRASAR-U-DROIDs buildings on Maxar after image 2022-09-30 (Fort Myers Beach); "
        f"val area {VAL_AREA}, other areas train\npath: {OUT}\ntrain: images/train\nval: images/val\n"
        "names:\n  0: building\n")
    for part, (n, k) in stats.items():
        print(f"{part}: {n} crops, {k} outlines (overlapping crops repeat some buildings)")
    print(OUT / "houses.yaml")


if __name__ == "__main__":
    main()
