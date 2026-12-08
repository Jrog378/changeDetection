"""Layer S: per-building Sentinel-1 backscatter summaries (PLAN Addendum 6).

Source: Microsoft Planetary Computer `sentinel-1-rtc` (gamma0, linear power, 10 m, EPSG:32617), clipped in
data/SAR/sentinel1_rtc/. Before / after are paired within one relative orbit (same viewing geometry):
    track 48 : before 08-15, 08-27, 09-20  | after 10-02 (4 days after landfall)
    track 121: before 08-20, 09-01, 09-13, 09-25 | after 10-07
Per building: the outline buffered by 10 m (one pixel; most outlines are smaller than a few pixels), all touched
pixels; dB of the mean linear power over those pixels. Before = mean of the track's before dates (less speckle).
Columns (data/sar.csv, one row per idx):
    sar_dvv_48, sar_dvh_48, sar_dvv_121, sar_dvh_121   after - before (dB)
    sar_vv_pre, sar_vh_pre                             before level (dB, both tracks' before dates)
Computed for every building (DIRT included, never scored here).

    /Users/justin/School/.venv/bin/python sar.py
"""
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from shapely import wkt

D = Path(__file__).resolve().parent / "data"
SAR = Path("/Users/justin/School/data/SAR/sentinel1_rtc")
TRACKS = {48: (["2022-08-15", "2022-08-27", "2022-09-20"], "2022-10-02"),
          121: (["2022-08-20", "2022-09-01", "2022-09-13", "2022-09-25"], "2022-10-07")}
BUF = 10.0


def read(date, track, pol):
    with rasterio.open(SAR / f"S1A_{date}_rel{track}_{pol}.tif") as s:
        a = s.read(1).astype(np.float64)
        bad = (a == s.nodata) | ~np.isfinite(a) | (a <= 0)
        a[bad] = np.nan
        return a, s.transform, s.shape


def main():
    polys = [wkt.loads(w).buffer(BUF) for w in json.load(open(D / "outlines.json"))["wkt"]]
    _, tr, shape = read("2022-10-02", 48, "vv")
    # one label raster per building would be large; rasterize each small polygon into its own window
    masks = []
    for p in polys:
        minx, miny, maxx, maxy = p.bounds
        c0, r0 = ~tr * (minx, maxy)
        c1, r1 = ~tr * (maxx, miny)
        r0, c0 = max(int(np.floor(r0)), 0), max(int(np.floor(c0)), 0)
        r1, c1 = min(int(np.ceil(r1)) + 1, shape[0]), min(int(np.ceil(c1)) + 1, shape[1])
        wt = tr * rasterio.Affine.translation(c0, r0)
        m = rasterize([p], out_shape=(r1 - r0, c1 - c0), transform=wt, all_touched=True).astype(bool)
        masks.append((r0, r1, c0, c1, m))

    def per_bldg(a):
        out = np.full(len(masks), np.nan)
        for i, (r0, r1, c0, c1, m) in enumerate(masks):
            v = a[r0:r1, c0:c1][m]
            v = v[np.isfinite(v)]
            if len(v):
                out[i] = 10 * np.log10(v.mean())
        return out

    cols = {}
    pre_all = {"vv": [], "vh": []}
    for t, (pre, post) in TRACKS.items():
        for pol in ("vv", "vh"):
            stack = [read(d, t, pol)[0] for d in pre]
            pre_all[pol] += stack
            b = per_bldg(np.nanmean(stack, 0))
            a = per_bldg(read(post, t, pol)[0])
            cols[f"sar_d{pol}_{t}"] = a - b
    for pol in ("vv", "vh"):
        cols[f"sar_{pol}_pre"] = per_bldg(np.nanmean(pre_all[pol], 0))
    names = list(cols)
    with open(D / "sar.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx"] + names)
        for i in range(len(polys)):
            w.writerow([i] + [f"{cols[k][i]:.4f}" for k in names])
    rows = list(csv.DictReader(open(D / "buildings.csv")))
    lab = np.array([r["label"] for r in rows])
    dev = np.array([r["area"] != "DIRT" for r in rows])
    print("buildings", len(polys), "missing", {k: int(np.isnan(v).sum()) for k, v in cols.items()})
    for k in names:
        print(f"{k:14s}", {c: round(float(np.nanmedian(cols[k][dev & (lab == c)])), 2)
                           for c in ("no damage", "minor damage", "major damage", "destroyed")})


if __name__ == "__main__":
    main()
