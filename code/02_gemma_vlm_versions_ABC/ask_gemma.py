"""Gemma answers questions about the damage by its own investigation (GGS 662: discovery by the agent).
Gemma 4 31B (Ollama, tool calling) gets general instruments only; no summaries, no place names, no answer tables:
    describe_data()            what table exists (one row per house: coordinates + Version B's damage reading)
    python(code)               its own pandas / numpy analysis of that table (restricted sandbox, no files, no network)
    geocode(ids)               US Census geocoder for the houses it chooses (only coordinates are sent); adds columns
    map_features(ids)          nearest named OpenStreetMap road for the houses it chooses; adds a column
    look(ids)                  before / after images of up to 3 houses
Every tool call and result is saved to out/ask/<time>.json; numbers in the final answer are checked against tool output.
    /Users/justin/School/.venv/bin/python src/ask_gemma.py "Which neighbourhood was hit hardest?"
"""
import base64, contextlib, csv, io, json, re, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, requests
from pyproj import Transformer

HERE = Path(__file__).resolve().parents[1]
L = Path("/Users/justin/School/experiments/ian_dino_layers")
URL, MODEL = "http://localhost:11434/api/chat", "gemma4:31b"
CLASSES = ["no damage", "minor damage", "major damage", "destroyed"]
ARM = "vlmB_s1b"
SYSTEM = ("You are a geospatial analyst investigating building damage from Hurricane Ian (landfall 28 September 2022). "
          "Answer the user's question by investigating with the tools. You start with no tables, summaries or place names: "
          "find out what you need. Damage readings come from a vision-language model, not from a ground survey, so say so. "
          "When you have enough evidence, give a short final answer that quotes only numbers the tools returned.")


def load():
    rows = list(csv.DictReader(open(L / "data/buildings.csv")))
    t = Transformer.from_crs("EPSG:32617", "EPSG:4326", always_xy=True).transform
    P = {}
    for f in (HERE / "out" / ARM).glob("fold_*/probs.json"):
        P.update({int(k): v for k, v in json.load(open(f)).items()})
    recs = []
    for r in rows:
        i = int(r["idx"])
        if i not in P: continue
        lon, lat = t(float(r["cx"]), float(r["cy"]))
        p = np.array(P[i])
        recs.append(dict(house=i, lat=round(lat, 6), lon=round(lon, 6), footprint_m2=round(float(r["area_m2"])),
                         reading=CLASSES[int(p.argmax())], confidence=round(float(p.max()), 2),
                         p_none=round(float(p[0]), 2), p_minor=round(float(p[1]), 2), p_major=round(float(p[2]), 2), p_destroyed=round(float(p[3]), 2)))
    return pd.DataFrame(recs)


DF = load()
SEEN = []                                       # every tool result as text, for the number check
CACHE = HERE / "data/geocode_cache.json"
GEO = json.load(open(CACHE)) if CACHE.exists() else {}


def describe_data():
    return dict(rows=len(DF), columns={c: str(DF[c].dtype) for c in DF.columns}, sample=DF.head(3).to_dict("records"),
                note="reading = damage class chosen by the vision-language model (Version B) for that house; p_* are its probabilities. "
                     "Each house was read by a model that never trained on its survey area. Use python(code) with the DataFrame `df`.")


def python(code):
    banned = re.search(r"\b(import|open|exec|eval|__\w+__|os\.|sys\.|subprocess|requests|urllib|to_csv|to_pickle|read_)\b", code)
    if banned:
        return dict(error=f"not allowed in the sandbox: {banned.group(0)}")
    env = {"df": DF, "pd": pd, "np": np, "__builtins__": {k: __builtins__.__dict__[k] for k in
           ("len", "range", "sum", "min", "max", "sorted", "round", "print", "list", "dict", "set", "str", "int", "float", "zip", "enumerate", "abs", "any", "all", "tuple", "bool")}}
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), pd.option_context("display.max_rows", 60, "display.width", 200):
            try:
                v = eval(compile(code, "<gemma>", "eval"), env)
                if v is not None: print(v)
            except SyntaxError:
                exec(compile(code, "<gemma>", "exec"), env)
    except Exception as e:
        return dict(error=f"{type(e).__name__}: {e}", output=buf.getvalue()[-1500:])
    return dict(output=buf.getvalue()[-5000:] or "(no output; print something or end with an expression)")


def _ids(ids):
    if ids in (None, "all", ["all"]): return list(DF.house)
    return [int(i) for i in (ids if isinstance(ids, list) else [ids]) if int(i) in set(DF.house)]


def _census(lat, lon):
    key = f"{lat:.5f},{lon:.5f}"
    if key in GEO: return GEO[key]
    q = urllib.parse.urlencode(dict(x=round(lon, 5), y=round(lat, 5), benchmark="Public_AR_Current", vintage="Current_Current", layers="all", format="json"))
    out = {}
    for _ in range(3):
        try:
            g = json.load(urllib.request.urlopen("https://geocoding.geo.census.gov/geocoder/geographies/coordinates?" + q, timeout=40))["result"]["geographies"]
            for layer, v in g.items():
                if v: out[layer] = v[0].get("NAME") or v[0].get("BASENAME")
            break
        except Exception:
            time.sleep(1.5)
    GEO[key] = out
    return out


def geocode(ids="all"):
    ids = _ids(ids)
    sub = DF[DF.house.isin(ids)]
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda r: _census(r[0], r[1]), zip(sub.lat, sub.lon)))
    json.dump(GEO, open(CACHE, "w"))
    layers = sorted({k for r in res for k in r})
    for k in layers:
        col = "census_" + re.sub(r"\W+", "_", k.lower()).strip("_")
        DF.loc[sub.index, col] = [r.get(k) for r in res]
    return dict(houses_geocoded=len(ids), source="US Census Bureau geocoder (geographies by coordinates)",
                new_columns=[c for c in DF.columns if c.startswith("census_")], unresolved=int(sum(1 for r in res if not r)),
                note="columns were added to df; analyse them with python(code)")


_OSM = []


def map_features(ids="all"):
    from shapely.geometry import shape, Point
    from shapely.strtree import STRtree
    if not _OSM:
        feats = json.load(open("/Users/justin/School/Fall2026/datasets/osm/osm_roads_ian.geojson"))["features"]
        named = [(f["properties"]["name"], shape(f["geometry"])) for f in feats if f["properties"].get("name")]
        _OSM.extend([named, STRtree([g for _, g in named])])
    named, tree = _OSM
    ids = _ids(ids)
    sub = DF[DF.house.isin(ids)]
    DF.loc[sub.index, "osm_nearest_named_road"] = [named[tree.nearest(Point(lo, la))][0] for la, lo in zip(sub.lat, sub.lon)]
    return dict(houses=len(ids), source="OpenStreetMap roads (downloaded 2026-11-27)", new_columns=["osm_nearest_named_road"],
                note="column was added to df; analyse it with python(code)")


def look(ids):
    out = []
    for i in _ids(ids)[:3]:
        out.append(base64.b64encode(open(HERE / f"data/img/{i}_pair.png", "rb").read()).decode())
    return out


TOOLS = [("describe_data", "What data you have: the table of houses and its columns.", {}),
         ("python", "Run your own Python (pandas as pd, numpy as np) on the DataFrame `df`. Print or end with an expression.", {"code": "string"}),
         ("geocode", "Look up US Census geographies for houses by their coordinates; adds census_* columns to df. ids: list of house ids, or 'all'.", {"ids": "array"}),
         ("map_features", "Find the nearest named OpenStreetMap road for houses; adds a column to df. ids: list of house ids, or 'all'.", {"ids": "array"}),
         ("look", "See the before | after satellite image of up to 3 houses (left = before, right = after, house outlined in yellow).", {"ids": "array"})]
DEFS = [{"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": {
    k: ({"type": "array", "items": {"type": "integer"}} if t == "array" else {"type": t}) for k, t in p.items()}, "required": list(p) if n in ("python", "look") else []}}}
    for n, d, p in TOOLS]
FN = dict(describe_data=describe_data, python=python, geocode=geocode, map_features=map_features, look=look)


def ask(question, max_steps=14):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    log = dict(question=question, model=MODEL, arm=ARM, houses=len(DF), steps=[], started=time.strftime("%Y-%m-%d %H:%M:%S"))
    answer = ""
    for step in range(max_steps):
        r = requests.post(URL, json=dict(model=MODEL, messages=msgs, tools=DEFS, stream=False, keep_alive="10m",
                                         options=dict(temperature=0, seed=662, num_ctx=32768, num_predict=1500)), timeout=900).json()
        m = r["message"]
        msgs.append(m)
        calls = m.get("tool_calls") or []
        if not calls:
            answer = m.get("content", "")
            break
        for cl in calls:
            name, args = cl["function"]["name"], cl["function"].get("arguments") or {}
            print(f"  Gemma calls {name}({json.dumps(args)[:300]})", flush=True)
            try:
                res = FN[name](**args) if name in FN else dict(error="unknown tool")
            except Exception as e:
                res = dict(error=f"{type(e).__name__}: {e}")
            if name == "look" and isinstance(res, list):
                msgs.append({"role": "tool", "tool_name": name, "content": f"{len(res)} image(s) attached in the next message."})
                msgs.append({"role": "user", "content": "Images you asked for.", "images": res})
                txt = f"{len(res)} images"
            else:
                txt = json.dumps(res, default=str)[:6000]
                msgs.append({"role": "tool", "tool_name": name, "content": txt})
            SEEN.append(txt)
            log["steps"].append(dict(tool=name, args=args, result=txt[:3000]))
            print("    ->", txt[:400].replace("\\n", " | "), flush=True)
    seen = set(re.findall(r"\d+(?:\.\d+)?", " ".join(SEEN) + " " + question))
    quoted = re.findall(r"(?<![\w.])\d+(?:\.\d+)?", answer.replace(",", ""))
    ok = lambda q: q in seen or any(abs(float(q) - float(s) * k) < 0.06 for s in seen for k in (1, 100) if len(s) < 12)
    bad = sorted({q for q in quoted if not ok(q) and q not in {"28", "2022", "1", "2", "3", "4"}})
    log.update(answer=answer, numbers_quoted=len(quoted), numbers_not_found_in_tool_output=bad)
    (HERE / "out/ask").mkdir(parents=True, exist_ok=True)
    json.dump(log, open(HERE / f"out/ask/{time.strftime('%Y%m%d_%H%M%S')}.json", "w"), indent=1)
    print("\nGEMMA'S ANSWER\n" + answer + f"\n\nNumber check: {len(quoted)} quoted, not found in tool output: {bad or 'none'}")
    return log


if __name__ == "__main__":
    if sys.argv[1] == "--selftest":
        print(describe_data()["rows"], python("df.reading.value_counts()"), python("import os"), map_features([int(DF.house.iloc[0])]), geocode([int(DF.house.iloc[0])]))
    else:
        ask(" ".join(sys.argv[1:]))
