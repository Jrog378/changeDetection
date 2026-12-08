"""Gemma summarises where the damage was (requested 2026-11-30). Development areas only (DIRT sealed); ground-truth
CRASAR labels, not model predictions; Gemma does not label anything, it only reads a code-built table.

Neighbourhood = nearest named OSM street within 120 m (Estero / San Carlos Boulevard used only if nothing else is
near); side = Gulf side vs bay side of Estero Boulevard. Every number Gemma writes is checked against the table.

    /Users/justin/School/.venv/bin/python summarize_damage.py   -> out/damage_by_street.csv, transcripts/damage_summary.md
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from pyproj import Transformer
from shapely.geometry import shape, Point
from shapely.ops import transform as T
from shapely.strtree import STRtree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agent as A  # noqa: E402

L = Path("/Users/justin/School/experiments/ian_dino_layers")
rows = list(csv.DictReader(open(L / "data/buildings.csv")))
dev = [r for r in rows if r["area"] in ("Boone", "LCSO", "TFD") and r["label"] in
       ("no damage", "minor damage", "major damage", "destroyed")]
api = {int(r["idx"]): r for r in csv.DictReader(open(HERE / "cache/api_vars.csv"))}
dpm = {int(r["idx"]): float(r["dpm_mean"]) for r in csv.DictReader(open(L / "data/dpm.csv"))}

to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32617", always_xy=True).transform
feats = json.load(open("/Users/justin/School/Fall2026/datasets/osm/osm_roads_ian.geojson"))["features"]
named = [(f["properties"]["name"], T(to_utm, shape(f["geometry"]))) for f in feats if f["properties"].get("name")]
MAIN = {"Estero Boulevard", "San Carlos Boulevard"}
minor_roads = [(n, g) for n, g in named if n not in MAIN]
tree = STRtree([g for _, g in minor_roads])
estero = [g for n, g in named if n == "Estero Boulevard"]


def street(p):
    i = tree.nearest(p)
    n, g = minor_roads[i]
    if g.distance(p) <= 120:
        return n
    return min(((n, g.distance(p)) for n, g in named if n in MAIN), key=lambda t: t[1])[0]


def side(p):
    g = min(estero, key=lambda e: e.distance(p))
    q = g.interpolate(g.project(p))
    v = np.array([p.x - q.x, p.y - q.y])
    return "Gulf side" if v @ np.array([-0.6, -0.8]) > 0 else "bay side"   # island runs NW-SE, Gulf to the SW


recs = []
for r in dev:
    i = int(r["idx"])
    p = Point(float(r["cx"]), float(r["cy"]))
    a = api.get(i, {})
    recs.append(dict(idx=i, street=street(p), side=side(p), label=r["label"], area_m2=float(r["area_m2"]),
                     coast_m=float(a.get("coast_m") or "nan"), elev_m=float(a.get("elev_m") or "nan"),
                     zone=a.get("flood_zone", ""), dpm=dpm[i]))


def agg(group):
    lab = np.array([x["label"] for x in group])
    return dict(n=len(group), destroyed_pct=round(100 * np.mean(lab == "destroyed")),
                major_or_destroyed_pct=round(100 * np.mean(np.isin(lab, ["major damage", "destroyed"]))),
                any_damage_pct=round(100 * np.mean(lab != "no damage")),
                median_coast_m=round(float(np.nanmedian([x["coast_m"] for x in group]))),
                median_elev_m=round(float(np.nanmedian([x["elev_m"] for x in group])), 1),
                VE_zone_pct=round(100 * np.mean([x["zone"] == "VE" for x in group])),
                median_dpm=round(float(np.median([x["dpm"] for x in group])), 2),
                median_area_m2=round(float(np.median([x["area_m2"] for x in group]))))


by_street = {}
for x in recs:
    by_street.setdefault(x["street"], []).append(x)
table = sorted(((s, agg(g)) for s, g in by_street.items() if len(g) >= 8),
               key=lambda t: (-t[1]["major_or_destroyed_pct"], -t[1]["n"]))
sides = {s: agg([x for x in recs if x["side"] == s]) for s in ("Gulf side", "bay side")}
overall = agg(recs)
(HERE / "out").mkdir(exist_ok=True)
with open(HERE / "out/damage_by_street.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["street"] + list(overall))
    for s, a in table:
        w.writerow([s] + list(a.values()))

# the 12 destroyed buildings furthest from the coast (unusual) and the 12 intact closest to it (survivors)
far_destroyed = sorted([x for x in recs if x["label"] == "destroyed"], key=lambda x: -x["coast_m"])[:8]
near_intact = sorted([x for x in recs if x["label"] == "no damage"], key=lambda x: x["coast_m"])[:8]
fmt = lambda xs: [dict(id=x["idx"], street=x["street"], side=x["side"], coast_m=round(x["coast_m"]),
                       elev_m=round(x["elev_m"], 1), zone=x["zone"], area_m2=round(x["area_m2"]), dpm=round(x["dpm"], 2))
                  for x in xs]

payload = dict(overall=overall, by_side=sides, by_street=[dict(street=s, **a) for s, a in table],
               destroyed_far_from_coast=fmt(far_destroyed), intact_closest_to_coast=fmt(near_intact))
prompt = f"""You are a geospatial scientist writing a short damage summary for Hurricane Ian at Fort Myers Beach,
Florida (landfall 2022-09-28; storm surge and wind). The table below was computed by code from ground-truth damage
labels (CRASAR-U-DROIDs, made by people from imagery) for {overall['n']} buildings in three surveyed areas of the
island (a fourth area is withheld). Columns: share destroyed, share major-or-destroyed, share with any damage, median
distance to the coast, median ground elevation (USGS 3DEP), share in FEMA VE (wave-action) flood zone, median NASA ARIA
radar damage-proxy value (0-1), median footprint area.

Write about 250 words: (1) which streets / neighbourhoods were hit hardest and which were spared, (2) Gulf side vs bay
side, (3) what physical factors appear to go with the damage, (4) what the unusual cases (destroyed far from the
coast, intact right at the coast) suggest, (5) one caution about what the table cannot show. Quote only numbers that
are in the table, exactly as written. Do not invent street names or places.

{json.dumps(payload, indent=1)}"""
text = A.chat([{"role": "user", "content": prompt}])["content"]
nums_ok = set()
for v in re.findall(r"-?\d+(?:\.\d+)?", json.dumps(payload)):
    nums_ok.add(v)
quoted = re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", text)
bad = sorted({q for q in quoted if q not in nums_ok and q not in {"1", "2", "3", "4", "5", "2022", "28", "09"}})
out = (f"# Gemma damage summary (development areas, ground-truth labels)\n\n{text}\n\n---\nNumber check: "
       f"{len(quoted)} numbers quoted; not found in the table: {bad or 'none'}\n\nTable: out/damage_by_street.csv\n")
(HERE / "transcripts").mkdir(exist_ok=True)
open(HERE / "transcripts/damage_summary.md", "w").write(out)
print(json.dumps(dict(overall=overall, by_side=sides), indent=1))
for s, a in table[:12]:
    print(f"{s:28s} {a}")
print("\n" + out)
