"""Layer K: object-based InSAR coherence per building from NASA OPERA CSLC-S1 (PLAN Addendum 12).

gamma = |sum s1 conj(s2)| / sqrt(sum |s1|^2 * sum |s2|^2) over the CSLC pixels (5 m x 10 m) inside each outline + 10 m.
    /Users/justin/School/.venv/bin/python coherence.py   -> data/coh.csv
"""
import csv
import glob
import json
import re
from pathlib import Path

import h5py
import numpy as np
import rasterio
from rasterio.features import rasterize
from shapely import wkt

D = Path(__file__).resolve().parent / "data"
SRC = Path("/Users/justin/School/data/SAR/opera_cslc")
PAIRS = {
    48: dict(pre=[("20220803", "20220815"), ("20220815", "20220827"), ("20220827", "20220920")],
             co=("20220920", "20221002")),
    121: dict(pre=[("20220808", "20220820"), ("20220820", "20220901"), ("20220901", "20220913"),
                   ("20220913", "20220925")], co=("20220925", "20221007"), post=("20221007", "20221019")),
}


def files():
    out = {}
    for f in glob.glob(str(SRC / "*.h5")):
        m = re.search(r"T(\d{3})-(\d{6})-IW\d_(\d{8})T", Path(f).name)
        out[(int(m.group(1)), m.group(2), m.group(3))] = f
    return out


def main():
    polys = [wkt.loads(w).buffer(10.0) for w in json.load(open(D / "outlines.json"))["wkt"]]
    xs = np.array([p.centroid.x for p in polys])
    ys = np.array([p.centroid.y for p in polys])
    F = files()
    bursts = sorted({(t, b) for t, b, _ in F})
    res = {}                                         # (track, burst) -> {pair: gamma array}, coverage
    for t, b in bursts:
        dates = sorted(d for tt, bb, d in F if (tt, bb) == (t, b))
        with h5py.File(F[(t, b, dates[0])]) as h:
            xc, yc = h["data/x_coordinates"][()], h["data/y_coordinates"][()]
        c0, c1 = np.searchsorted(xc, xs.min() - 300), np.searchsorted(xc, xs.max() + 300)
        r0, r1 = np.searchsorted(-yc, -(ys.max() + 300)), np.searchsorted(-yc, -(ys.min() - 300))
        if c1 <= c0 or r1 <= r0:
            continue
        slc = {}
        for d in dates:
            with h5py.File(F[(t, b, d)]) as h:
                slc[d] = h["data/VV"][r0:r1, c0:c1]
        tr = rasterio.Affine(xc[1] - xc[0], 0, xc[c0] - (xc[1] - xc[0]) / 2, 0, yc[1] - yc[0], yc[r0] - (yc[1] - yc[0]) / 2)
        shape = (r1 - r0, c1 - c0)
        valid = np.all([np.isfinite(s) & (np.abs(s) > 0) for s in slc.values()], 0)
        masks, cover = [], np.zeros(len(polys))
        for i, p in enumerate(polys):
            m = rasterize([p], out_shape=shape, transform=tr, all_touched=True).astype(bool)
            masks.append(np.where(m & valid))
            cover[i] = (m & valid).sum() / max(m.sum(), 1)
        pairs = PAIRS[t]["pre"] + [PAIRS[t]["co"]] + ([PAIRS[t]["post"]] if "post" in PAIRS[t] else [])
        g = {}
        for a, c in pairs:
            if a not in slc or c not in slc:
                continue
            s1, s2 = slc[a], slc[c]
            num, p1, p2 = s1 * np.conj(s2), np.abs(s1) ** 2, np.abs(s2) ** 2
            g[(a, c)] = np.array([np.abs(num[ix].sum()) / np.sqrt(p1[ix].sum() * p2[ix].sum()) if len(ix[0]) else np.nan
                                  for ix in masks])
        res[(t, b)] = (g, cover)
        print("track", t, "burst", b, "dates", len(dates), "pairs", len(g), "buildings covered", int((cover > 0.9).sum()),
              flush=True)
    cols = {}
    for t in PAIRS:
        cand = [(b, res[(tt, b)]) for tt, b in res if tt == t]
        best = np.argmax(np.stack([c for _, (_, c) in cand]), 0)       # per building, the burst that covers it best
        pick = lambda pair: np.array([cand[best[i]][1][0].get(pair, np.full(len(polys), np.nan))[i] for i in range(len(polys))])
        pre = np.nanmean(np.stack([pick(pr) for pr in PAIRS[t]["pre"]]), 0)
        co = pick(PAIRS[t]["co"])
        cols[f"coh_pre_{t}"], cols[f"coh_co_{t}"], cols[f"dcoh_{t}"] = pre, co, pre - co
        if "post" in PAIRS[t]:
            cols[f"coh_post_{t}"] = pick(PAIRS[t]["post"])
    names = list(cols)
    with open(D / "coh.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx"] + names)
        for i in range(len(polys)):
            w.writerow([i] + [f"{cols[k][i]:.4f}" for k in names])
    print("missing per column", {k: int(np.isnan(v).sum()) for k, v in cols.items()})


if __name__ == "__main__":
    main()
