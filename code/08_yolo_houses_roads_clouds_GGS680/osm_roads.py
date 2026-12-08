"""OpenStreetMap road layer for the Hurricane Ian study area (Fort Myers Beach), replacing road detection.

    /Users/justin/School/.venv/bin/python -I osm_roads.py
      -> Fall2026/datasets/osm/osm_roads_ian.geojson   every OSM highway way inside the three Maxar tiles (EPSG:4326)
      -> Fall2026/datasets/osm/osm_roads_summary.csv   ways and km per road class
      -> Fall2026/plots/osm_roads_ian.{png,svg}        the roads over the after image, one panel per labelled area

Roads come from the Overpass API (one query for the tiles' bounding box); the GeoJSON is cached, so later runs
do not query again (delete it to refresh). OSM data (c) OpenStreetMap contributors, ODbL 1.0.
"""
import csv
import glob
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import requests
from rasterio.warp import transform, transform_bounds
from rasterio.merge import merge

ROOT = Path("/Users/justin/School")
MAXAR = ROOT / "data/Maxar"
OUT = ROOT / "Fall2026/datasets/osm"
PLOTS = ROOT / "Fall2026/plots"
OVERPASS = "https://overpass-api.de/api/interpreter"

# road classes, from OSM's highway=* values
CLASSES = {
    "Main road": {"motorway", "trunk", "primary", "secondary", "tertiary",
                  "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link"},
    "Residential street": {"residential", "unclassified", "living_street", "road"},
    "Service road": {"service"},
    "Footway / cycleway": {"footway", "path", "cycleway", "pedestrian", "steps", "track", "bridleway", "corridor"},
}
BLUE, ORANGE, YELLOW = "#2a78d6", "#eb6834", "#eda100"
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
STYLE = {"Main road": (BLUE, 2.4), "Residential street": (ORANGE, 1.6), "Service road": (YELLOW, 1.2),
         "Footway / cycleway": ("#ffffff", 0.8)}


def road_class(highway):
    for name, values in CLASSES.items():
        if highway in values:
            return name
    return "Other"


def tile_bbox():
    """(south, west, north, east) in degrees covering all after tiles."""
    boxes = []
    for f in sorted(glob.glob(str(MAXAR / "after/*.tif"))):
        with rasterio.open(f) as s:
            boxes.append(transform_bounds(s.crs, "EPSG:4326", *s.bounds))
    w, s_, e, n = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
    return s_, w, n, e


def length_km(coords):
    """Great-circle length of a lon/lat polyline (haversine)."""
    r, km = 6371.0088, 0.0
    for (lon1, lat1), (lon2, lat2) in zip(coords, coords[1:]):
        p1, p2 = math.radians(lat1), math.radians(lat2)
        a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
        km += 2 * r * math.asin(math.sqrt(a))
    return km


def fetch():
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "osm_roads_ian.geojson"
    if f.exists():
        return json.load(open(f))
    s, w, n, e = tile_bbox()
    q = f'[out:json][timeout:90];way["highway"]({s},{w},{n},{e});out tags geom;'
    r = requests.post(OVERPASS, data={"data": q}, headers={"User-Agent": "osm-roads-research-script"}, timeout=120)
    r.raise_for_status()
    feats = []
    for el in r.json()["elements"]:
        coords = [(p["lon"], p["lat"]) for p in el.get("geometry", [])]
        if len(coords) < 2:
            continue
        t = el.get("tags", {})
        feats.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": coords},
                      "properties": {"osm_id": el["id"], "highway": t.get("highway"), "name": t.get("name"),
                                     "class": road_class(t.get("highway")), "length_km": round(length_km(coords), 4)}})
    gj = {"type": "FeatureCollection", "bbox": [w, s, e, n],
          "attribution": "(c) OpenStreetMap contributors, ODbL 1.0", "features": feats}
    json.dump(gj, open(f, "w"))
    return gj


def summary(gj):
    rows = {}
    for ft in gj["features"]:
        c = ft["properties"]["class"]
        n, km = rows.get(c, (0, 0.0))
        rows[c] = (n + 1, km + ft["properties"]["length_km"])
    order = list(CLASSES) + ["Other"]
    with open(OUT / "osm_roads_summary.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["class", "ways", "km"])
        for c in order:
            if c in rows:
                wr.writerow([c, rows[c][0], round(rows[c][1], 1)])
        wr.writerow(["Total", sum(v[0] for v in rows.values()), round(sum(v[1] for v in rows.values()), 1)])
    return rows


def areas():
    """Each CRASAR-labelled area: name and the lon/lat box of its buildings, plus the building rings."""
    out = []
    for f in sorted(glob.glob(str(MAXAR / "labels/after/*.json"))):
        bld = json.load(open(f))
        name = Path(f).name.split(".geo")[0].split("Ft-Myers-Beach-")[-1]
        rings = [[(p["lon"], p["lat"]) for p in b["EPSG:4326"]] for b in bld]
        lon = [x for r in rings for x, _ in r]
        lat = [y for r in rings for _, y in r]
        out.append((name, (min(lon), min(lat), max(lon), max(lat)), rings))
    return out


def panel(ax, name, box, rings, gj, pad_m=60, max_px=1400):
    files = sorted(glob.glob(str(MAXAR / "after/*.tif")))
    with rasterio.open(files[0]) as s:
        crs = s.crs
    xs, ys = transform("EPSG:4326", crs, [box[0], box[2]], [box[1], box[3]])
    x0, x1, y0, y1 = min(xs) - pad_m, max(xs) + pad_m, min(ys) - pad_m, max(ys) + pad_m
    res = max(x1 - x0, y1 - y0) / max_px
    img, _ = merge(files, bounds=(x0, y0, x1, y1), res=res, indexes=[1, 2, 3], nodata=0)   # mosaic: areas span tiles
    ax.imshow(np.moveaxis(img, 0, -1), extent=(x0, x1, y0, y1))
    for r in rings:
        rx, ry = transform("EPSG:4326", crs, [p[0] for p in r], [p[1] for p in r])
        ax.plot(rx, ry, color="#ffffff", lw=0.5, alpha=0.7, zorder=2)
    for c in reversed(list(CLASSES)):
        col, lw = STYLE[c]
        for ft in gj["features"]:
            if ft["properties"]["class"] != c:
                continue
            lon, lat = zip(*ft["geometry"]["coordinates"])
            rx, ry = transform("EPSG:4326", crs, list(lon), list(lat))
            ax.plot(rx, ry, color=INK, lw=lw + 1.2, solid_capstyle="round", zorder=3)   # dark casing
            ax.plot(rx, ry, color=col, lw=lw, solid_capstyle="round", zorder=4)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_title(f"{name} ({len(rings)} buildings)", loc="left", fontsize=11, fontweight="bold", color=INK)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def figure(gj):
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK})
    fig, axes = plt.subplots(2, 2, figsize=(11, 11), facecolor=SURFACE)
    for ax, (name, box, rings) in zip(axes.flat, areas()):
        panel(ax, name, box, rings, gj)
    from matplotlib import patheffects as pe
    handles = [plt.Line2D([], [], color=STYLE[c][0], lw=STYLE[c][1] + 1,
                          path_effects=[pe.Stroke(linewidth=STYLE[c][1] + 2.5, foreground=INK), pe.Normal()])
               for c in CLASSES]
    handles.append(plt.Line2D([], [], marker="s", ms=8, mfc="none", mec=INK2, ls=""))
    fig.legend(handles, list(CLASSES) + ["CRASAR building outline"], loc="upper left", bbox_to_anchor=(0.04, 0.955),
               ncol=5, frameon=False, fontsize=9)
    fig.suptitle("OpenStreetMap road layer over the labelled areas (after image, 2022-09-30)",
                 x=0.04, y=0.985, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.04, 0.012, "Roads: (c) OpenStreetMap contributors, ODbL 1.0, downloaded 2026-11-27 (today's network, not the 2022 one). "
             "Imagery: Maxar Open Data, CC BY-NC 4.0. Buildings: CRASAR-U-DROIDs.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0.02, 0.025, 1, 0.94))
    PLOTS.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(PLOTS / f"osm_roads_ian.{ext}", dpi=160, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    gj = fetch()
    rows = summary(gj)
    print(len(gj["features"]), "ways;", {k: (v[0], round(v[1], 1)) for k, v in rows.items()})
    figure(gj)
    print(PLOTS / "osm_roads_ian.png")
