"""Layer D: per-building NASA ARIA damage proxy map values (PLAN Addendum 8).

    /Users/justin/School/.venv/bin/python dpm.py   -> data/dpm.csv (idx, dpm_mean, dpm_max, dpm_frac)
"""
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.windows import from_bounds
from shapely import wkt
from shapely.ops import transform as shp_transform

D = Path(__file__).resolve().parent / "data"
SRC = Path("/Users/justin/School/data/SAR/aria_dpm/ARIA_DPM_Sentinel-1_T048.tif")
BUF = 15.0


def main():
    with rasterio.open(SRC) as s:
        w = from_bounds(-81.98, 26.37, -81.82, 26.52, s.transform).round_offsets().round_lengths()
        r, g, _, a = s.read(window=w).astype(np.int32)
        tr = s.window_transform(w)
    inten = np.where(a > 0, (1 + (255 - g) + (255 - r)) / 383.0, 0.0)
    to_ll = Transformer.from_crs("EPSG:32617", "EPSG:4326", always_xy=True).transform
    polys = [shp_transform(to_ll, wkt.loads(x).buffer(BUF)) for x in json.load(open(D / "outlines.json"))["wkt"]]
    rows = []
    for i, p in enumerate(polys):
        x0, y0, x1, y1 = p.bounds
        c0, r0 = ~tr * (x0, y1)
        c1, r1 = ~tr * (x1, y0)
        r0, c0 = max(int(r0), 0), max(int(c0), 0)
        r1, c1 = min(int(np.ceil(r1)) + 1, inten.shape[0]), min(int(np.ceil(c1)) + 1, inten.shape[1])
        m = rasterize([p], out_shape=(r1 - r0, c1 - c0), transform=tr * rasterio.Affine.translation(c0, r0),
                      all_touched=True).astype(bool)
        v = inten[r0:r1, c0:c1][m]
        rows.append((i, v.mean(), v.max(), (v > 0).mean(), m.sum()))
    with open(D / "dpm.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["idx", "dpm_mean", "dpm_max", "dpm_frac"])
        for i, mn, mx, fr, _ in rows:
            wr.writerow([i, f"{mn:.4f}", f"{mx:.4f}", f"{fr:.4f}"])
    print("pixels per building: median", int(np.median([x[4] for x in rows])), "| flagged share of buildings",
          round(float(np.mean([x[3] > 0 for x in rows])), 3))


if __name__ == "__main__":
    main()
