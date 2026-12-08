"""Figure: Maxar after image next to Sentinel-1 VH change and the NASA ARIA damage proxy map, same 2 m grid.
    -> experiments/figures/sar_vs_after.png (+ _zoom.png on the hardest-hit streets)"""
import glob
import numpy as np, rasterio
from rasterio.merge import merge
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
from rasterio.crs import CRS
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sar as S, sar_explore as SE

UTM = CRS.from_epsg(32617)
OUT = "/Users/justin/School/experiments/figures/sar_vs_after"


def panel(bounds, res, name):
    x0, y0, x1, y1 = bounds
    rgb, tr = merge(sorted(glob.glob("/Users/justin/School/data/Maxar/after/*.tif")), bounds=bounds, res=res,
                    indexes=[1, 2, 3], resampling=Resampling.average)
    rgb = np.moveaxis(rgb, 0, -1)
    H, W = rgb.shape[:2]
    _, str_, _ = S.read("2022-10-02", 48, "vh")
    dvh = (10 * np.log10(SE.mean_power(SE.POST, "vh")) - 10 * np.log10(SE.mean_power(SE.PRE, "vh"))).astype(np.float32)
    d1 = np.full((H, W), np.nan, np.float32)
    reproject(dvh, d1, src_transform=str_, src_crs=UTM, dst_transform=tr, dst_crs=UTM, resampling=Resampling.nearest)
    with rasterio.open("/Users/justin/School/data/SAR/aria_dpm/ARIA_DPM_Sentinel-1_T048.tif") as s:
        r, g, _, a = s.read().astype(np.int32)
        dpm = np.where(a > 0, (1 + (255 - g) + (255 - r)) / 383.0, np.nan).astype(np.float32)
        d2 = np.full((H, W), np.nan, np.float32)
        reproject(dpm, d2, src_transform=s.transform, src_crs=s.crs, dst_transform=tr, dst_crs=UTM,
                  resampling=Resampling.nearest)
    ext = (x0, x0 + W * res, y1 - H * res, y1)
    fig, ax = plt.subplots(1, 3, figsize=(21, 7.4))
    ax[0].imshow(rgb, extent=ext); ax[0].set_title("Maxar after (2022-09-30), 0.3 m shown at %g m" % res)
    h1 = ax[1].imshow(d1, extent=ext, cmap="RdBu_r", vmin=-6, vmax=6, interpolation="nearest")
    ax[1].set_title("Sentinel-1 VH change, 7 pre -> 3 post dates (10 m)\nblue = darker after (e.g. slab left), red = brighter")
    ax[2].imshow(rgb, extent=ext)
    h2 = ax[2].imshow(d2, extent=ext, cmap="YlOrRd", vmin=0, vmax=1, alpha=0.75, interpolation="nearest")
    ax[2].set_title("NASA ARIA damage proxy map (coherence loss, 30 m)\nover the after image; transparent = no change")
    for a_ in ax:
        a_.set_xticks([]); a_.set_yticks([])
    plt.colorbar(h1, ax=ax[1], shrink=0.75, label="dB"); plt.colorbar(h2, ax=ax[2], shrink=0.75, label="DPM intensity (0-1)")
    plt.suptitle("Fort Myers Beach after Hurricane Ian: optical vs radar" + (" (zoom)" if "zoom" in name else ""), fontsize=14)
    plt.tight_layout(); plt.savefig(OUT + name + ".png", dpi=110); plt.close()
    print("saved", OUT + name + ".png")


import json
from shapely import wkt
P = [wkt.loads(w) for w in json.load(open("data/outlines.json"))["wkt"]]
xs, ys = [p.centroid.x for p in P], [p.centroid.y for p in P]
panel((min(xs) - 300, min(ys) - 300, max(xs) + 300, max(ys) + 300), 2.0, "")
# zoom: around the Gulf-side / Dakota-Jefferson area = densest destroyed cluster
import csv
R = list(csv.DictReader(open("data/buildings.csv")))
d = [(float(r["cx"]), float(r["cy"])) for r in R if r["label"] == "destroyed" and r["area"] in ("LCSO", "TFD")]
cx, cy = np.median([p[0] for p in d]), np.median([p[1] for p in d])
panel((cx - 450, cy - 450, cx + 450, cy + 450), 0.6, "_zoom")
