"""Layer K2: object-based coherence with a long pre-storm baseline (PLAN Addendum 13). Reuses coherence.py.
    /Users/justin/School/.venv/bin/python coherence2.py   -> data/coh2.csv"""
import csv, json
from pathlib import Path
import h5py, numpy as np, rasterio
from rasterio.features import rasterize
from shapely import wkt
from coherence import files, D

LAST_PRE = {48: "20220920", 121: "20220925"}
CO = {48: ("20220920", "20221002"), 121: ("20220925", "20221007")}
BURST = {48: "101107", 121: "257903"}


def main():
    polys = [wkt.loads(w).buffer(10.0) for w in json.load(open(D / "outlines.json"))["wkt"]]
    xs = np.array([p.centroid.x for p in polys]); ys = np.array([p.centroid.y for p in polys])
    F = files()
    cols = {}
    for t, b in BURST.items():
        dates = sorted(d for tt, bb, d in F if (tt, bb) == (t, b))
        pre = [d for d in dates if d <= LAST_PRE[t]]
        with h5py.File(F[(t, b, dates[0])]) as h:
            xc, yc = h["data/x_coordinates"][()], h["data/y_coordinates"][()]
        c0, c1 = np.searchsorted(xc, xs.min() - 300), np.searchsorted(xc, xs.max() + 300)
        r0, r1 = np.searchsorted(-yc, -(ys.max() + 300)), np.searchsorted(-yc, -(ys.min() - 300))
        tr = rasterio.Affine(xc[1] - xc[0], 0, xc[c0] - (xc[1] - xc[0]) / 2, 0, yc[1] - yc[0], yc[r0] - (yc[1] - yc[0]) / 2)
        load = lambda d: h5py.File(F[(t, b, d)])["data/VV"][r0:r1, c0:c1]
        masks = [np.where(rasterize([p], out_shape=(r1 - r0, c1 - c0), transform=tr, all_touched=True).astype(bool))
                 for p in polys]

        def gamma(s1, s2):
            num, p1, p2 = s1 * np.conj(s2), np.abs(s1) ** 2, np.abs(s2) ** 2
            return np.array([np.abs(np.nansum(num[ix])) / np.sqrt(np.nansum(p1[ix]) * np.nansum(p2[ix])) for ix in masks])

        g_pre, prev = [], load(pre[0])
        for d in pre[1:]:
            cur = load(d)
            g_pre.append(gamma(prev, cur))
            prev = cur
        g_pre = np.stack(g_pre)
        co = gamma(load(CO[t][0]), load(CO[t][1]))
        m, s = np.nanmean(g_pre, 0), np.nanstd(g_pre, 0)
        cols[f"dcoh2_{t}"], cols[f"zcoh_{t}"], cols[f"coh_co_{t}"] = m - co, (m - co) / (s + 0.05), co
        print(f"track {t}: {len(pre)} pre-storm dates ({pre[0]}..{pre[-1]}), {len(g_pre)} pre pairs", flush=True)
    names = list(cols)
    with open(D / "coh2.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["idx"] + names)
        for i in range(len(polys)):
            w.writerow([i] + [f"{cols[k][i]:.4f}" for k in names])
    print("missing", {k: int(np.isnan(v).sum()) for k, v in cols.items()})


if __name__ == "__main__":
    main()
