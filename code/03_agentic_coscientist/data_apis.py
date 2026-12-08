"""Open data APIs for the co-scientist's tools, fetched once per building and cached (PLAN.md, "Data API tools").
Only the development areas (Boone, LCSO, TFD); DIRT buildings are never sent anywhere or stored.
Only building centre coordinates leave this machine.

    /Users/justin/School/.venv/bin/python data_apis.py      # -> cache/api_vars.csv (+ cache/raw_*.json)
Columns: idx, lon, lat, elev_m (USGS 3DEP DEM ~3 m, NAVD88; the point service EPQS timed out), flood_zone, bfe_ft (FEMA NFHL), coast_m (distance to the
OSM coastline), water_m (distance to any OSM water: coastline, canals, rivers, water bodies).
High-water marks (USGS STN) block scripted access; if `cache/stn_hwm_ian.csv` (downloaded in a browser from the STN
Data Portal, event "2022 Ian") exists, hwm_* columns are added: nearest mark's elevation and distance, and
surge_depth_m = inverse-distance-weighted mark elevation (3 nearest) - ground elevation.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import requests
from pyproj import Transformer
from shapely import wkt as swkt
from shapely.geometry import LineString, Polygon, shape
from shapely.ops import unary_union

LAYERS = Path("/Users/justin/School/experiments/ian_dino_layers")
sys.path.insert(0, str(LAYERS))
from common import FOLDS, table  # noqa: E402

CACHE = Path(__file__).resolve().parent / "cache"
H = {"User-Agent": "research-client"}


def dev_buildings():
    rows, _, area = table()
    crs = json.load(open(LAYERS / "data/outlines.json"))["crs"]
    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    out = []
    for r, a in zip(rows, area):
        if a not in FOLDS:                                     # DIRT: sealed, never queried
            continue
        lon, lat = to_ll.transform(float(r["cx"]), float(r["cy"]))
        out.append(dict(idx=int(r["idx"]), lon=lon, lat=lat, x=float(r["cx"]), y=float(r["cy"])))
    return out, crs


def cached(name, keys, fetch):
    f = CACHE / f"raw_{name}.json"
    d = json.load(open(f)) if f.exists() else {}
    todo = [k for k in keys if str(k[0]) not in d]
    for n, k in enumerate(todo):
        for attempt in range(3):
            try:
                d[str(k[0])] = fetch(*k[1:])
                break
            except Exception as e:                             # retry, then record the failure
                if attempt == 2:
                    d[str(k[0])] = {"error": str(e)[:200]}
                time.sleep(2 * (attempt + 1))
        if n % 50 == 0:
            json.dump(d, open(f, "w"))
            print(name, n, "/", len(todo), flush=True)
        time.sleep(0.1)
    json.dump(d, open(f, "w"))
    return d


def epqs(lon, lat):
    j = requests.get("https://epqs.nationalmap.gov/v1/json", params=dict(x=lon, y=lat, units="Meters", wkid=4326),
                     headers=H, timeout=30).json()
    return {"elev_m": float(j["value"])}


def nfhl(lon, lat):
    j = requests.get("https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/28/query",
                     params=dict(geometry=f"{lon},{lat}", geometryType="esriGeometryPoint", inSR=4326,
                                 spatialRel="esriSpatialRelIntersects", outFields="FLD_ZONE,STATIC_BFE",
                                 returnGeometry="false", f="json"), headers=H, timeout=30).json()
    f = j.get("features", [])
    if not f:
        return {"flood_zone": "", "bfe_ft": None}
    a = f[0]["attributes"]
    bfe = a.get("STATIC_BFE")
    return {"flood_zone": a.get("FLD_ZONE") or "", "bfe_ft": None if bfe in (None, -9999) else float(bfe)}


def osm_water(bldgs, crs):
    f = CACHE / "raw_osm_water.json"
    lons, lats = [b["lon"] for b in bldgs], [b["lat"] for b in bldgs]
    s, w, n, e = min(lats) - 0.01, min(lons) - 0.01, max(lats) + 0.01, max(lons) + 0.01
    if not f.exists():
        q = f"""[out:json][timeout:120];
(way["natural"="coastline"]({s},{w},{n},{e});
 way["natural"="water"]({s},{w},{n},{e});
 way["waterway"]({s},{w},{n},{e});
 relation["natural"="water"]({s},{w},{n},{e}););
out geom;"""
        j = requests.post("https://overpass-api.de/api/interpreter", data={"data": q}, headers=H, timeout=180).json()
        json.dump(j, open(f, "w"))
    j = json.load(open(f))
    tf = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    coast, water = [], []
    for el in j["elements"]:
        geoms = [el["geometry"]] if "geometry" in el else [m["geometry"] for m in el.get("members", [])
                                                           if "geometry" in m]
        for g in geoms:
            pts = [tf.transform(p["lon"], p["lat"]) for p in g]
            if len(pts) < 2:
                continue
            line = LineString(pts)
            tags = el.get("tags", {})
            water.append(line)
            if tags.get("natural") == "coastline":
                coast.append(line)
    cu, wu = unary_union(coast) if coast else None, unary_union(water)
    from shapely.geometry import Point
    return {b["idx"]: dict(coast_m=round(Point(b["x"], b["y"]).distance(cu), 1) if cu else None,
                           water_m=round(Point(b["x"], b["y"]).distance(wu), 1)) for b in bldgs}


def hwm_vars(bldgs, crs, elev):
    f = CACHE / "stn_hwm_ian.csv"
    if not f.exists():
        return {}
    rows = list(csv.DictReader(open(f, encoding="utf-8-sig")))
    tf = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    pts, z = [], []
    for r in rows:                                             # STN: elev_ft in the survey datum (NAVD88 expected)
        try:
            lat, lon, e = float(r["latitude_dd"]), float(r["longitude_dd"]), float(r["elev_ft"])
        except (KeyError, ValueError):
            continue
        if r.get("verticalDatum", r.get("vdatum", "NAVD88")) not in ("NAVD88", "NAVD 88", ""):
            continue
        pts.append(tf.transform(lon, lat))
        z.append(e * 0.3048)
    pts, z = np.array(pts), np.array(z)
    out = {}
    for b in bldgs:
        d = np.hypot(pts[:, 0] - b["x"], pts[:, 1] - b["y"])
        k = np.argsort(d)[:3]
        w = 1 / np.maximum(d[k], 1)
        surge = float((w * z[k]).sum() / w.sum())
        ground = elev.get(b["idx"])
        out[b["idx"]] = dict(hwm_nearest_m=round(float(z[k[0]]), 2), hwm_dist_m=round(float(d[k[0]]), 1),
                             surge_m=round(surge, 2),
                             surge_depth_m=None if ground is None else round(surge - ground, 2))
    return out


def main():
    CACHE.mkdir(exist_ok=True)
    bldgs, crs = dev_buildings()
    keys = [(b["idx"], b["lon"], b["lat"]) for b in bldgs]
    print(len(bldgs), "development buildings", flush=True)
    import rasterio                                            # USGS 3DEP bare-earth DEM, ~3 m (exported once, see
    dem = rasterio.open(CACHE / "dem_3dep.tif")                # elevation.nationalmap.gov 3DEPElevation ImageServer)
    el = {str(b["idx"]): {"elev_m": round(float(v[0]), 3)}
          for b, v in zip(bldgs, dem.sample([(b["x"], b["y"]) for b in bldgs]))}
    fz = cached("nfhl", keys, nfhl)
    ow = osm_water(bldgs, crs)
    elev = {b["idx"]: el[str(b["idx"])].get("elev_m") for b in bldgs}
    hw = hwm_vars(bldgs, crs, elev)
    cols = ["idx", "lon", "lat", "elev_m", "flood_zone", "bfe_ft", "coast_m", "water_m"]
    if hw:
        cols += ["hwm_nearest_m", "hwm_dist_m", "surge_m", "surge_depth_m"]
    with open(CACHE / "api_vars.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for b in bldgs:
            i = b["idx"]
            w.writerow(dict(idx=i, lon=round(b["lon"], 6), lat=round(b["lat"], 6), **el[str(i)], **fz[str(i)],
                            **ow[i], **hw.get(i, {})))
    bad = {"nfhl": sum("error" in v for v in fz.values())}
    print("done; failed lookups", bad, "; high-water marks", "yes" if hw else "not available (no CSV)")


if __name__ == "__main__":
    main()
