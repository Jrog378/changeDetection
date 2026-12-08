"""Figure: Maxar after RGB next to the post-storm Sentinel-1 image itself (no change products), same grid.
    -> experiments/figures/sar_rgb.png and sar_rgb_zoom.png"""
import glob, json, csv
import numpy as np
from rasterio.merge import merge
from rasterio.warp import reproject, Resampling
from rasterio.crs import CRS
from shapely import wkt
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sar as S, sar_explore as SE

UTM = CRS.from_epsg(32617)
OUT = "/Users/justin/School/experiments/figures/sar_rgb"
_, STR, _ = S.read("2022-10-02", 48, "vh")
POST = {p: 10 * np.log10(SE.mean_power(SE.POST, p)).astype(np.float32) for p in ("vv", "vh")}


def stretch(x, lo, hi):
    return np.clip((x - lo) / (hi - lo), 0, 1)


def panel(bounds, res, name):
    rgb, tr = merge(sorted(glob.glob("/Users/justin/School/data/Maxar/after/*.tif")), bounds=bounds, res=res,
                    indexes=[1, 2, 3], resampling=Resampling.average)
    rgb = np.moveaxis(rgb, 0, -1)
    H, W = rgb.shape[:2]
    sar = {}
    for p, a in POST.items():
        d = np.full((H, W), np.nan, np.float32)
        reproject(a, d, src_transform=STR, src_crs=UTM, dst_transform=tr, dst_crs=UTM, resampling=Resampling.nearest)
        sar[p] = d
    comp = np.dstack([stretch(sar["vv"], -20, 2), stretch(sar["vh"], -27, -5), stretch(sar["vv"] - sar["vh"], 2, 14)])
    comp = np.nan_to_num(comp)
    x0, y1 = bounds[0], bounds[3]
    ext = (x0, x0 + W * res, y1 - H * res, y1)
    fig, ax = plt.subplots(1, 3, figsize=(21, 7.6))
    ax[0].imshow(rgb, extent=ext)
    ax[0].set_title("Maxar optical, after (2022-09-30)")
    ax[1].imshow(comp, extent=ext, interpolation="nearest")
    ax[1].set_title("Sentinel-1 radar, after (mean of 10-02, 10-07, 10-19), 10 m\nR = VV, G = VH, B = VV/VH")
    h = ax[2].imshow(sar["vv"], extent=ext, cmap="gray", vmin=-20, vmax=2, interpolation="nearest")
    ax[2].set_title("Sentinel-1 VV backscatter, after (dB), 10 m")
    plt.colorbar(h, ax=ax[2], shrink=0.75, label="dB")
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    plt.suptitle("Fort Myers Beach after Hurricane Ian: optical vs radar image" + (" (zoom)" if name else ""), fontsize=14)
    plt.tight_layout(rect=(0, 0, 1, 0.93)); plt.savefig(OUT + name + ".png", dpi=110, bbox_inches="tight"); plt.close()
    print("saved", OUT + name + ".png")


P = [wkt.loads(w) for w in json.load(open("data/outlines.json"))["wkt"]]
xs, ys = [p.centroid.x for p in P], [p.centroid.y for p in P]
panel((min(xs) - 300, min(ys) - 300, max(xs) + 300, max(ys) + 300), 2.0, "")
R = list(csv.DictReader(open("data/buildings.csv")))
d = [(float(r["cx"]), float(r["cy"])) for r in R if r["label"] == "destroyed" and r["area"] in ("LCSO", "TFD")]
cx, cy = np.median([p[0] for p in d]), np.median([p[1] for p in d])
panel((cx - 450, cy - 450, cx + 450, cy + 450), 0.6, "_zoom")
