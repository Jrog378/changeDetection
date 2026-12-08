"""POST HOC check (2026-11-30): are the building outlines / Maxar grid aligned with the Sentinel-1 RTC grid?
Cross-correlate at 2 m steps (SAR bilinearly up-sampled from 10 m) over shifts of +-60 m:
  (a) Microsoft building footprints (all buildings) rasterised as building share vs SAR VV / VH pre-storm stack,
  (b) OSM water (coastline + water polygons + canals) vs -VV (water is dark), as an independent check.
Shift convention: (dx east, dy north) to ADD to the vectors so they best match the SAR.
    -> out/sar/alignment.json, out/sar/alignment.png"""
import gzip, json
from pathlib import Path
import numpy as np, rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
from rasterio.crs import CRS
from pyproj import Transformer
from shapely.geometry import shape, box, LineString, Polygon
from shapely.ops import transform as T
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sar_explore as SE, sar as S

UTM = CRS.from_epsg(32617); OUT = Path("out/sar")
to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32617", always_xy=True).transform
outl = [__import__("shapely").wkt.loads(w) for w in json.load(open("data/outlines.json"))["wkt"]]
xs = [p.centroid.x for p in outl]; ys = [p.centroid.y for p in outl]
X0, X1, Y0, Y1 = min(xs) - 400, max(xs) + 400, min(ys) - 400, max(ys) + 400
R = 2.0
W, H = int((X1 - X0) / R), int((Y1 - Y0) / R)
gtr = from_origin(X0, Y1, R, R)
aoi_ll = box(*Transformer.from_crs("EPSG:32617", "EPSG:4326", always_xy=True).transform_bounds(X0, Y0, X1, Y1))

# SAR pre-storm stack on the 2 m grid
_, str_, _ = S.read("2022-10-02", 48, "vh")
sar = {}
for p in ("vv", "vh"):
    a = 10 * np.log10(SE.mean_power(SE.PRE, p)).astype(np.float32)
    d = np.zeros((H, W), np.float32)
    reproject(a, d, src_transform=str_, src_crs=UTM, dst_transform=gtr, dst_crs=UTM, resampling=Resampling.bilinear)
    sar[p] = d

# (a) Microsoft footprints
geoms = []
for f in Path("/Users/justin/School/data/msbuildings").glob("*.geojsonl.gz"):
    for line in gzip.open(f, "rt"):
        g = shape(json.loads(line)["geometry"])
        if g.intersects(aoi_ll):
            geoms.append(T(to_utm, g))
bmask = rasterize(geoms, out_shape=(H, W), transform=gtr).astype(np.float32)
# (b) OSM water
osm = json.load(open("../ian_agent/cache/raw_osm_water.json"))
wgeo = []
nodes = {e["id"]: (e["lon"], e["lat"]) for e in osm.get("elements", []) if e["type"] == "node"}
def lines(e):
    if e["type"] == "way" and "geometry" in e:
        yield e.get("tags", {}), [to_utm(q["lon"], q["lat"]) for q in e["geometry"]]
    elif e["type"] == "relation":
        for m in e.get("members", []):
            if "geometry" in m:
                yield e.get("tags", {}), [to_utm(q["lon"], q["lat"]) for q in m["geometry"]]
for e in osm.get("elements", []):
    for tags, pts in lines(e):
        if len(pts) < 2: continue
        if pts[0] == pts[-1] and len(pts) > 3 and tags.get("natural") != "coastline":
            wgeo.append(Polygon(pts).buffer(0))
        else:
            wgeo.append(LineString(pts).buffer(6 if tags.get("waterway") else 4))   # coastline / canals as bands
wmask = rasterize([g for g in wgeo if g.is_valid], out_shape=(H, W), transform=gtr).astype(np.float32)
print("building px", int(bmask.sum()), "water px", int(wmask.sum()), "osm ways", len(wgeo))

def ncc_map(ref, mov, maxs=30):
    """normalised correlation of ref with mov shifted by (sx, sy) pixels; centre crop to avoid edges"""
    m = maxs + 2
    r = ref[m:-m, m:-m]; r = (r - r.mean()) / r.std()
    out = np.zeros((2 * maxs + 1, 2 * maxs + 1))
    for iy, sy in enumerate(range(-maxs, maxs + 1)):
        for ix, sx in enumerate(range(-maxs, maxs + 1)):
            v = np.roll(np.roll(mov, -sy, 0), sx, 1)[m:-m, m:-m]   # vectors moved east by sx px, north by sy px
            v = (v - v.mean()) / v.std()
            out[iy, ix] = (r * v).mean()
    return out

res = {}
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
for a, (nm, ref, mov) in zip(ax, (("buildings vs VV", sar["vv"], bmask), ("buildings vs VH", sar["vh"], bmask), ("water vs -VV", -sar["vv"], wmask))):
    c = ncc_map(ref, mov)
    iy, ix = np.unravel_index(c.argmax(), c.shape)
    sx, sy = (ix - 30) * R, (iy - 30) * R
    res[nm] = dict(shift_east_m=sx, shift_north_m=sy, ncc_peak=round(float(c.max()), 4), ncc_at_zero=round(float(c[30, 30]), 4))
    print(nm, res[nm])
    h = a.imshow(c, extent=(-60 - R/2, 60 + R/2, -60 - R/2, 60 + R/2), origin="lower", cmap="viridis")
    a.plot(sx, sy, "r+", ms=14, mew=2); a.axhline(0, c="w", lw=.5); a.axvline(0, c="w", lw=.5)
    a.set_title(f"{nm}: peak ({sx:+.0f} E, {sy:+.0f} N) m", fontsize=10); a.set_xlabel("shift east (m)"); a.set_ylabel("shift north (m)")
    plt.colorbar(h, ax=a, shrink=.8)
plt.tight_layout(); plt.savefig(OUT / "alignment.png", dpi=90); plt.close()
json.dump(res, open(OUT / "alignment.json", "w"), indent=1)

# visual overlay at native resolution on a condo / canal area
fig, ax = plt.subplots(1, 2, figsize=(13, 6.5))
cx, cy = np.median(xs), np.median(ys)
for a, p in zip(ax, ("vv", "vh")):
    a.imshow(sar[p], extent=(X0, X1, Y0, Y1), cmap="gray", vmin=np.percentile(sar[p], 2), vmax=np.percentile(sar[p], 98), interpolation="nearest")
    for g in geoms:
        for poly in getattr(g, "geoms", [g]):
            xx, yy = poly.exterior.xy; a.plot(xx, yy, "y", lw=.4)
    for g in wgeo:
        if g.geom_type == "Polygon":
            xx, yy = g.exterior.xy; a.plot(xx, yy, "c", lw=.4)
    a.set_xlim(cx - 400, cx + 400); a.set_ylim(cy - 400, cy + 400); a.set_title(f"Sentinel-1 {p.upper()} pre-storm (10 m, nearest) + MS footprints (yellow) + OSM water (cyan)", fontsize=8)
    a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig(OUT / "alignment_overlay.png", dpi=100)
