"""E-layer SAR channels on the RGB crop grid (PLAN Addendum 9): SAR interpolated UP to 0.5 m; RGB untouched.

    /Users/justin/School/.venv/bin/python sar_channels.py
      -> data/sar_before.npy, data/sar_after.npy  float16 [N, 2, 224, 224]  (VV, VH; (dB + 25) / 25)
      -> data/dpm_after.npy                        float16 [N, 224, 224]     ARIA DPM intensity 0-1
"""
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from shapely import wkt

import sar as S
import sar_explore as SE

D = Path(__file__).resolve().parent / "data"
RES, CTX, CROP = 0.5, 448, 224
UTM = CRS.from_epsg(32617)


def main():
    polys = [wkt.loads(w) for w in json.load(open(D / "outlines.json"))["wkt"]]
    _, tr, _ = S.read("2022-10-02", 48, "vh")
    stacks = {d: np.stack([10 * np.log10(SE.mean_power(dates, p)) for p in ("vv", "vh")]).astype(np.float32)
              for d, dates in (("before", SE.PRE), ("after", SE.POST))}
    with rasterio.open("/Users/justin/School/data/SAR/aria_dpm/ARIA_DPM_Sentinel-1_T048.tif") as s:
        r, g, _, a = s.read().astype(np.int32)
        dpm = np.where(a > 0, (1 + (255 - g) + (255 - r)) / 383.0, 0.0).astype(np.float32)
        dtr, dcrs = s.transform, s.crs
    out = {d: np.lib.format.open_memmap(D / f"sar_{d}.npy", "w+", np.float16, (len(polys), 2, CROP, CROP))
           for d in stacks}
    dout = np.lib.format.open_memmap(D / "dpm_after.npy", "w+", np.float16, (len(polys), CROP, CROP))
    half, o = CTX * RES / 2, (CTX - CROP) // 2
    for n, p in enumerate(polys):
        c = p.centroid                                   # same window as build.py's model crop
        ctr = from_origin(c.x - half + o * RES, c.y + half - o * RES, RES, RES)
        for d, st in stacks.items():
            dst = np.zeros((2, CROP, CROP), np.float32)
            reproject(st, dst, src_transform=tr, src_crs=UTM, dst_transform=ctr, dst_crs=UTM,
                      resampling=Resampling.bilinear)
            out[d][n] = np.clip((dst + 25) / 25, -0.5, 1.5)
        dd = np.zeros((CROP, CROP), np.float32)
        reproject(dpm, dd, src_transform=dtr, src_crs=dcrs, dst_transform=ctr, dst_crs=UTM,
                  resampling=Resampling.bilinear)
        dout[n] = dd
        if n % 300 == 0:
            print(n, flush=True)
    for a in (*out.values(), dout):
        a.flush()
    print("done; channel means", {d: np.asarray(out[d][:200]).astype(np.float32).mean((0, 2, 3)).round(3).tolist()
                                  for d in out}, "dpm", float(np.asarray(dout[:200]).astype(np.float32).mean()))


if __name__ == "__main__":
    main()
