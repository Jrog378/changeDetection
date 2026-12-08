"""POST HOC exploration of the Sentinel-1 layer (PLAN Addendum 6 correction). Descriptive only; no model is fitted and
DIRT labels are never read (DIRT buildings are drawn grey, unlabelled).

1. Stacked change: before = mean linear power of all 7 pre-storm dates (both tracks), after = mean of 10-02, 10-07,
   10-19; per building (outline + 10 m buffer) VV / VH change in dB. Noise floor: the same statistic between two
   disjoint halves of the pre-storm dates. AUCs (sign-free, reported as max(AUC, 1-AUC) with the sign) for
   damaged vs intact, destroyed vs rest, major vs minor.
2. Map: 10 m stacked VH change over the study extent with development-area outlines coloured by class.
3. Boone's damaged buildings: Maxar before / after crops next to SAR VH before / after chips.

    /Users/justin/School/.venv/bin/python sar_explore.py   -> out/sar/*.png, out/sar/stacked.csv, out/sar/report.json
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from rasterio.features import rasterize  # noqa: E402
from shapely import wkt  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import sar as S  # noqa: E402

D = Path(__file__).resolve().parent / "data"
OUT = Path(__file__).resolve().parent / "out" / "sar"
PRE = [(48, d) for d in ("2022-08-15", "2022-08-27", "2022-09-20")] + \
      [(121, d) for d in ("2022-08-20", "2022-09-01", "2022-09-13", "2022-09-25")]
POST = [(48, "2022-10-02"), (121, "2022-10-07"), (121, "2022-10-19")]
HALF_A = [PRE[0], PRE[2], PRE[4], PRE[6]]          # disjoint halves of the pre dates, both tracks in each
HALF_B = [PRE[1], PRE[3], PRE[5]]
DEV = ("Boone", "LCSO", "TFD")
COL = {"no damage": "#2b8a3e", "minor damage": "#f59f00", "major damage": "#e8590c", "destroyed": "#c92a2a"}


def mean_power(dates, pol):
    return np.nanmean([S.read(d, t, pol)[0] for t, d in dates], 0)


def db(a):
    return 10 * np.log10(a)


def auc(y, x):
    a = roc_auc_score(y, x)
    return round(max(a, 1 - a), 3), ("+" if a >= 0.5 else "-")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(D / "buildings.csv")))
    area = np.array([r["area"] for r in rows])
    lab = np.array([r["label"] for r in rows])
    dev = np.isin(area, DEV)
    polys = [wkt.loads(w) for w in json.load(open(D / "outlines.json"))["wkt"]]
    _, tr, shape = S.read("2022-10-02", 48, "vh")
    masks = []
    for p in polys:
        q = p.buffer(S.BUF)
        x0, y0, x1, y1 = q.bounds
        c0, r0 = ~tr * (x0, y1)
        c1, r1 = ~tr * (x1, y0)
        r0, c0 = max(int(r0), 0), max(int(c0), 0)
        r1, c1 = min(int(np.ceil(r1)) + 1, shape[0]), min(int(np.ceil(c1)) + 1, shape[1])
        m = rasterize([q], out_shape=(r1 - r0, c1 - c0), transform=tr * rasterio.Affine.translation(c0, r0),
                      all_touched=True).astype(bool)
        masks.append((r0, r1, c0, c1, m))

    def per_b(a):
        return np.array([db(np.nanmean(a[r0:r1, c0:c1][m])) for r0, r1, c0, c1, m in masks])

    img, val = {}, {}
    for pol in ("vh", "vv"):
        pre, post = mean_power(PRE, pol), mean_power(POST, pol)
        img[pol] = (pre, post)
        val[f"d{pol}"] = per_b(post) - per_b(pre)
        val[f"noise_{pol}"] = per_b(mean_power(HALF_A, pol)) - per_b(mean_power(HALF_B, pol))
        val[f"{pol}_pre"] = per_b(pre)
    with open(OUT / "stacked.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx"] + list(val))
        for i in range(len(rows)):
            w.writerow([i] + [f"{val[k][i]:.4f}" for k in val])

    # 1. separability
    tasks = {
        "damaged_vs_intact": (dev & np.isin(lab, ["no damage", "major damage", "destroyed"]),
                              np.isin(lab, ["major damage", "destroyed"])),
        "destroyed_vs_rest": (dev & np.isin(lab, list(COL)), lab == "destroyed"),
        "major_vs_minor": (dev & np.isin(lab, ["minor damage", "major damage"]), lab == "major damage"),
    }
    rep = {"noise_floor_median_abs_dB": {p: round(float(np.median(abs(val[f"noise_{p}"][dev]))), 3) for p in ("vh", "vv")},
           "storm_median_abs_dB": {p: {c: round(float(np.median(abs(val[f"d{p}"][dev & (lab == c)]))), 3) for c in COL}
                                   for p in ("vh", "vv")},
           "median_change_dB": {p: {a: {c: round(float(np.median(val[f"d{p}"][(area == a) & (lab == c)])), 2)
                                        for c in COL if ((area == a) & (lab == c)).sum() > 2} for a in DEV}
                                for p in ("vh", "vv")},
           "auc": {}}
    for t, (m, y) in tasks.items():
        rep["auc"][t] = {k: dict(all=auc(y[m], val[k][m]),
                                 LCSO_TFD=auc(y[m & (area != "Boone")], val[k][m & (area != "Boone")]))
                         for k in ("dvh", "dvv", "noise_vh", "noise_vv")}
    json.dump(rep, open(OUT / "report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))

    # 2. map
    d_vh = db(img["vh"][1]) - db(img["vh"][0])
    ext = (tr.c, tr.c + tr.a * shape[1], tr.f + tr.e * shape[0], tr.f)
    xs = [p.centroid.x for i, p in enumerate(polys)]
    ys = [p.centroid.y for i, p in enumerate(polys)]
    sel = np.array([True] * len(polys))
    bx = np.array(xs)[sel]
    by = np.array(ys)[sel]
    pad = 250
    win = (bx.min() - pad, bx.max() + pad, by.min() - pad, by.max() + pad)
    fig, ax = plt.subplots(1, 2, figsize=(16, 8))
    for a, title, show in zip(ax, ["Sentinel-1 VH change (7 pre-storm dates -> 3 post-storm dates), dB",
                                   "Same, with development-area building outlines by class"], [False, True]):
        h = a.imshow(d_vh, extent=ext, cmap="RdBu_r", vmin=-6, vmax=6, interpolation="nearest")
        if show:
            for i, p in enumerate(polys):
                if not dev[i]:
                    xx, yy = p.exterior.xy
                    a.plot(xx, yy, color="#868e96", lw=0.5)
                elif lab[i] in COL:
                    xx, yy = p.exterior.xy
                    a.fill(xx, yy, color=COL[lab[i]], alpha=0.9, lw=0)
            for c, col in COL.items():
                a.plot([], [], "s", color=col, label=c)
            a.plot([], [], "s", color="#868e96", label="sealed test area (unlabelled)")
            a.legend(loc="lower left", fontsize=8)
        a.set_xlim(win[0], win[1])
        a.set_ylim(win[2], win[3])
        a.set_title(title, fontsize=10)
        a.set_xticks([])
        a.set_yticks([])
    plt.colorbar(h, ax=ax, shrink=0.6, label="dB (red = brighter after, blue = darker after)")
    plt.savefig(OUT / "map_vh_change.png", dpi=110, bbox_inches="tight")
    plt.close()

    # 3. Boone damaged buildings
    ids = np.where((area == "Boone") & np.isin(lab, ["major damage", "destroyed"]))[0]
    cb = np.load(D / "ctx_before.npy", mmap_mode="r")
    ca = np.load(D / "ctx_after.npy", mmap_mode="r")
    fig, ax = plt.subplots(len(ids), 4, figsize=(12, 3 * len(ids)))
    for r, i in enumerate(ids):
        p = polys[i]
        cxy = p.centroid
        for c, (im, t) in enumerate([(cb[i], "Maxar before 2022-01-21"), (ca[i], "Maxar after 2022-09-30")]):
            ax[r, c].imshow(im[112:336, 112:336])           # central 112 m
            ax[r, c].set_title(f"#{i} {lab[i]}: {t}" if c == 0 else t, fontsize=8)
        for c, (pw, t) in enumerate([(img["vh"][0], "S1 VH pre (mean 7)"), (img["vh"][1], "S1 VH post (mean 3)")]):
            col, row = ~tr * (cxy.x, cxy.y)
            col, row = int(col), int(row)
            chip = db(pw[max(row - 6, 0):row + 6, max(col - 6, 0):col + 6])
            ax[r, 2 + c].imshow(chip, cmap="gray", vmin=-22, vmax=-4, interpolation="nearest",
                                extent=(-60, 60, -60, 60))
            xx, yy = p.exterior.xy
            ax[r, 2 + c].plot(np.array(xx) - (tr.c + (col - 6 if col >= 6 else 0) * tr.a) - 60,
                              np.array(yy) - (tr.f + (row - 6 if row >= 6 else 0) * tr.e) + 60, "y", lw=1)
            ax[r, 2 + c].set_title(f"{t} | bldg {val['vh_pre'][i]:.1f} dB" if c == 0 else
                                   f"{t} | change {val['dvh'][i]:+.1f} dB", fontsize=8)
        for a in ax[r]:
            a.axis("off")
    plt.tight_layout()
    plt.savefig(OUT / "boone_damaged.png", dpi=90)
    print("figures in", OUT)


if __name__ == "__main__":
    main()
