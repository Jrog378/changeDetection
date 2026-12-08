"""Gemma 4 co-scientist loop (PLAN.md). One cycle = propose (observe with tools -> hypothesis -> critic -> revise once
-> pre-register) -> HUMAN approves -> run (screen) -> evaluate (code verdict + agent's own verdict, numbers checked)
-> the next propose sees every earlier cycle.

    cd /Users/justin/School/experiments/ian_agent
    /Users/justin/School/.venv/bin/python agent.py propose          # -> pending hypothesis H<n>, waits for approval
    /Users/justin/School/.venv/bin/python agent.py approve H1 [note] # human gate (or: reject H1 reason)
    /Users/justin/School/.venv/bin/python agent.py run H1           # test + verdicts
    /Users/justin/School/.venv/bin/python agent.py status
Log: hypotheses.jsonl (one record per hypothesis, every state change), transcripts/H<n>_*.json (full messages).
"""
import ast
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import requests

import tools as T

HERE = Path(__file__).resolve().parent
LAYERS = Path("/Users/justin/School/experiments/ian_dino_layers")
LOG, TR = HERE / "hypotheses.jsonl", HERE / "transcripts"
MODEL = "gemma4:31b"
URL = "http://localhost:11434/api/chat"
OPTS = dict(temperature=0.4, num_ctx=32768, seed=662, num_predict=4096)   # cap each reply (no runaway thinking)
MAX_TOOL_STEPS = 12
MAX_VIEWS = 3                                     # image calls per cycle (each image costs context)
CALL_TIMEOUT = 900                                # seconds per Gemma call
METRICS = ["macroF1_4", "f1_none", "f1_minor", "f1_major", "f1_destroyed"]

PROPOSER = """You are a geospatial scientist studying why a satellite-image model misclassifies hurricane building
damage. Study area: Fort Myers Beach, Florida, Hurricane Ian (landfall 2022-09-28, major storm surge and wind).
Data: Maxar before (2022-01-21, partly cloudy) and after (2022-09-30) images at 0.5 m; CRASAR-U-DROIDs damage labels
(no damage / minor / major / destroyed) made by people looking at imagery. The model: frozen DINOv2 features of each
building (before, after, after - before) + building size, logistic regression, scored leave-one-area-out over three
areas (Boone, LCSO, TFD). A fourth area is a sealed test set you cannot access.
Extra per-building variables from other sources: elev_m (USGS 3DEP ground elevation), flood zone (zone_VE / zone_AE /
zone_X, bfe_ft, FEMA), coast_m / water_m (OpenStreetMap distance to coast / water), and Sentinel-1 radar (10 m pixels,
larger than most buildings; sees through cloud): sar_dvv_48 / sar_dvh_48 = change in VV / VH backscatter (dB, after
minus before) on track 48 (after = 2022-10-02), sar_dvv_121 / sar_dvh_121 the same on track 121 (after = 2022-10-07),
sar_vv_pre / sar_vh_pre = the pre-storm level (dB).

Your job is SCIENTIFIC: find a pattern in the model's errors, explain it with a physical or data mechanism, and
propose ONE falsifiable hypothesis that can be tested with a per-building variable. Use the tools to look at the
evidence (numbers AND images) before you hypothesise. Prefer mechanisms about the hurricane, the buildings, the
imagery or the labels over generic ML tuning. Every number you state must come from a tool result. Do not repeat a
hypothesis that earlier cycles or the pre-agent experiments already tested; build on their results. Evidence must
cover the error group, not a few examples: report how many of the group's errors share the feature (e.g. with
describe) and compare with the correctly classified buildings. min_effect must be larger than the noise stated
with the earlier results."""

CRITIC = """You are a strict scientific reviewer. Score the hypothesis 1-5 on: importance (would the answer matter
for satellite damage assessment), falsifiability (a clear result would refute it), feasibility (the variables and
test can really measure it with the available data), evidence (the observation cites real tool results), and
novelty versus earlier cycles AND the pre-agent experiments listed (a variable already tested there is not novel).
Score evidence <= 2 if the pattern is shown in only a few cited examples without the share of the error group that
has it, and feasibility <= 2 if min_effect is inside the stated noise or the refutation rule does not match the
test (adding the variable(s) to the base model). PASS only if every score is >= 3. Otherwise REVISE with concrete reasons. Also check
it does not touch the sealed test area."""

HYP_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "observation": {"type": "string", "description": "what in the tool results prompted it (cite ids/numbers)"},
        "mechanism": {"type": "string"},
        "variables": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "expr": {"type": "string", "description":
                "an existing variable name, or an arithmetic expression of existing variables (+ - * / log exp abs "
                "minimum maximum, numbers)"}}, "required": ["name", "expr"]}},
        "metric": {"type": "string", "enum": METRICS},
        "direction": {"type": "string", "enum": ["increase", "decrease"]},
        "min_effect": {"type": "number", "description": "smallest change in the metric that would count as support"},
        "refuted_if": {"type": "string"},
    },
    "required": ["title", "observation", "mechanism", "variables", "metric", "direction", "min_effect", "refuted_if"],
}
CRITIC_SCHEMA = {
    "type": "object",
    "properties": {k: {"type": "integer"} for k in ("importance", "falsifiability", "feasibility", "evidence",
                                                     "novelty")} | {
        "decision": {"type": "string", "enum": ["PASS", "REVISE"]}, "reasons": {"type": "string"}},
    "required": ["importance", "falsifiability", "feasibility", "evidence", "novelty", "decision", "reasons"],
}
VERDICT_SCHEMA = {
    "type": "object",
    "properties": {"verdict": {"type": "string", "enum": ["supported", "refuted", "inconclusive"]},
                   "reasoning": {"type": "string"}, "next_question": {"type": "string"}},
    "required": ["verdict", "reasoning", "next_question"],
}

TOOL_SPECS = [
    ("summary", "The base model's scores and confusion matrix.", {}),
    ("variables", "Per-building variables available (name -> number of buildings with a value).", {}),
    ("errors", "Misclassified buildings, optional filter by true / pred class (none, minor, major, destroyed).",
     {"true": "string", "pred": "string", "limit": "integer"}),
    ("clusters", "k-means clusters of the misclassified buildings in DINO embedding space.",
     {"k": "integer", "true": "string"}),
    ("neighbours", "Nearest buildings to one building in DINO embedding space.", {"id": "integer", "n": "integer"}),
    ("describe", "Distribution of a variable by true class, correct vs misclassified.", {"var": "string"}),
    ("view", "Look at before/after images of up to 4 buildings (ids).", {"ids": "array"}),
]


def tool_defs():
    out = []
    for name, desc, params in TOOL_SPECS:
        props = {k: ({"type": t, "items": {"type": "integer"}} if t == "array" else {"type": t})
                 for k, t in params.items()}
        out.append({"type": "function", "function": {"name": name, "description": desc, "parameters": {
            "type": "object", "properties": props, "required": [k for k in params if k in ("id", "ids", "var")]}}})
    return out


def norm_vars(vs):
    """Accept variables as plain names ("coast_m"), {name, expr} objects, or {name: expr} maps (H2 attempt 3 gave
    plain names); always return [{name, expr}]. Content is not changed, only the form."""
    if isinstance(vs, (str, dict)):
        vs = [vs]
    out = []
    for v in vs:
        if isinstance(v, str):
            out.append(dict(name=v.strip(), expr=v.strip()))
        elif isinstance(v, dict) and ("name" in v or "expr" in v):
            nm = str(v.get("name") or v.get("expr")).strip()
            out.append(dict(name=nm, expr=str(v.get("expr") or nm).strip()))
        elif isinstance(v, dict) and len(v) == 1:
            (nm, ex), = v.items()
            out.append(dict(name=str(nm).strip(), expr=str(ex).strip()))
        else:
            raise ValueError(f"unreadable variable {v!r}")
    return out


def chat_json(messages, schema):
    """JSON reply without Ollama's constrained mode (it sometimes emits endless blank lines): plain reply, the first
    {...} block is parsed and its required fields checked; one retry."""
    for attempt in range(2):
        m = chat(messages, conv=True)
        c = m["content"]
        a, b = c.find("{"), c.rfind("}")
        try:
            blob = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', c[a:b + 1])   # stray backslashes (e.g. LaTeX $\pm$)
            d = json.loads(blob)
            miss = [k for k in schema["required"] if k not in d]
            if miss:
                raise ValueError(f"missing fields {miss}")
            if "variables" in d:
                d["variables"] = norm_vars(d["variables"])
            return d
        except (json.JSONDecodeError, ValueError) as e:
            print(f"  JSON parse failed ({str(e)[:80]}); retry {attempt + 1}", flush=True)
            messages = messages + [{"role": "assistant", "content": c[:2000]},
                                   {"role": "user", "content": "That was not valid JSON with every field. Reply with "
                                                               "one compact JSON object only."}]
    raise RuntimeError("Gemma did not return valid JSON twice")


DRAFTS = []                                       # plain-text answers of the current cycle (saved with the transcript)


def structured(messages, instruction, schema):
    """Reason in the full conversation (free text, thinking allowed), then convert that text to JSON in a short,
    separate call. Returns (json, text)."""
    msgs = messages + [{"role": "user", "content": instruction + " Write it in plain text, covering every field: "
                                                                  + ", ".join(schema["required"]) + "."}]
    text = chat(msgs)["content"]
    DRAFTS.append(dict(instruction=instruction, text=text))
    (HERE / "transcripts").mkdir(exist_ok=True)
    json.dump(DRAFTS, open(HERE / "transcripts" / "drafts_current.json", "w"), indent=1)
    conv = [{"role": "user", "content": "Convert the text below into one compact JSON object with exactly these "
                                       f"fields: {', '.join(schema['required'])}. Field types: "
                                       f"{json.dumps({k: v.get('type') for k, v in schema['properties'].items()})}. "
                                       "Copy the content faithfully; do not add or change anything. Reply with the "
                                       f"JSON object only.\n\n{text}"}]
    return chat_json(conv, schema), text


def chat(messages, tools=None, fmt=None, conv=False):
    if not conv and not any(m.get("role") == "system" and m["content"].startswith("# Permanent study context")
                            for m in messages):
        messages = [{"role": "system", "content": context()}] + list(messages)
    opts = dict(OPTS, num_predict=1500, repeat_penalty=1.1, temperature=0.0) if conv else OPTS
    body = dict(model=MODEL, messages=messages, stream=False, options=opts, keep_alive="2m")
    if conv:
        body["think"] = False
    if tools:
        body["tools"] = tools
    if fmt:
        body["format"] = fmt
        body["think"] = False                     # structured output: answer directly (reasoning happened earlier)
    t0 = time.time()
    r = requests.post(URL, json=body, timeout=CALL_TIMEOUT)
    r.raise_for_status()
    j = r.json()
    print(f"  gemma: {time.time() - t0:.0f}s, prompt {j.get('prompt_eval_count')} tok, reply {j.get('eval_count')} tok, "
          f"done={j.get('done_reason')}", flush=True)
    if j.get("prompt_eval_count", 0) > 0.9 * OPTS["num_ctx"]:
        print("  WARNING: context nearly full", flush=True)
    return j["message"]


# ---------------------------------------------------------------- log
def records():
    return [json.loads(l) for l in open(LOG)] if LOG.exists() else []


def latest():
    d = {}
    for r in records():
        d[r["id"]] = r
    return d


def write(rec):
    rec["time"] = datetime.now().isoformat(timespec="seconds")
    with open(LOG, "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def history_text():
    lines = []
    for h in latest().values():
        s = f"{h['id']} [{h['state']}] {h['hyp']['title']} (metric {h['hyp']['metric']} {h['hyp']['direction']})"
        if "result" in h:
            m = h["result"]["metric_value"]
            s += f" -> diff {m['diff']} CI {m['ci95']}, code verdict {h['code_verdict']}"
        if h.get("human_note"):
            s += f"; human: {h['human_note']}"
        lines.append(s)
    return ("\n".join(lines) or "none yet") + "\n\n" + prior_arms()


PRIOR = ["lp", "lp_LB", "lp_LC", "lp_LR", "lp_LBC", "lp_LBCR", "lp_PC", "lp_PB",
         "lp_LBS", "lp_LS", "lp_Sonly", "lp_LBS2", "lp_LBS2_noscale", "lp_LBSG", "lp_LBD"]
CONTEXT = HERE / "context" / "study.md"


def context():
    """Permanent context, prepended to EVERY Gemma call: the human-curated study file (context/study.md) + the
    pre-agent arm table + every earlier cycle with its result and the human's note. Saved as
    context/CONTEXT_current.md so the exact text Gemma saw is on record."""
    txt = (CONTEXT.read_text() if CONTEXT.exists() else "") + "\n\n## Cycle record (generated)\n" + history_text()
    (HERE / "context").mkdir(exist_ok=True)
    (HERE / "context" / "CONTEXT_current.md").write_text(txt)
    return txt


def prior_arms():
    """Experiments run before the agent (ian_dino_layers): same folds, so the agent does not re-propose them."""
    out = ["Already tested before the agent (frozen DINOv2 LP, same folds; macro-F1 4-class / major F1; noise: paired "
           "95% CIs of macro-F1 differences are about +-0.03 to 0.05, of major F1 wider):"]
    for r in PRIOR:
        f = LAYERS / "out" / r / "report.json"
        if f.exists():
            d = json.load(open(f))
            out.append(f"- {r}: extra {d['extra'] or 'none'}{', pooling ' + d['pool'] if d['pool'] else ''} -> "
                       f"{d['pooled']['macroF1_4']:.3f} / {d['pooled']['f1_4'][2]:.3f}")
    return "\n".join(out)


# ---------------------------------------------------------------- derived variables (safe arithmetic only)
FUNCS = {"log": np.log, "exp": np.exp, "abs": np.abs, "minimum": np.minimum, "maximum": np.maximum,
         "log1p": np.log1p, "sqrt": np.sqrt}


def derive(expr):
    V = T._vars()
    tree = ast.parse(expr, mode="eval")
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id not in V and n.id not in FUNCS:
            raise ValueError(f"unknown name {n.id}")
        if not isinstance(n, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Name, ast.Load, ast.Constant, ast.Call,
                              ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub)):
            raise ValueError(f"not allowed: {type(n).__name__}")
    with np.errstate(all="ignore"):
        x = eval(compile(tree, "<expr>", "eval"), {"__builtins__": {}}, {**FUNCS, **V})
    return np.where(np.isfinite(x), x, np.nan).astype(float)


# ---------------------------------------------------------------- phases
def observe_and_hypothesise(n):
    msgs = [{"role": "system", "content": PROPOSER},
            {"role": "user", "content": f"Earlier cycles:\n{history_text()}\n\nInvestigate the base model's errors "
                                        "with the tools, then say DONE when ready to state a hypothesis."}]
    steps, views = 0, 0
    while steps < MAX_TOOL_STEPS:
        m = chat(msgs, tools=tool_defs())
        msgs.append(m)
        calls = m.get("tool_calls") or []
        if not calls:
            break
        for c in calls:
            name, args = c["function"]["name"], c["function"].get("arguments") or {}
            steps += 1
            print(f"  tool {steps}: {name} {json.dumps(args)}", flush=True)
            if name == "view":
                views += 1
                if views > MAX_VIEWS:
                    msgs.append({"role": "tool", "tool_name": name,
                                 "content": json.dumps({"error": f"view limit ({MAX_VIEWS}) reached this cycle"})})
                    continue
                args["ids"] = list(args.get("ids", []))[:2]           # 2 buildings per view call
            try:
                res = T.TOOLS[name](**args)
            except Exception as e:                            # SealedError included: reported back to the agent
                res = {"error": f"{type(e).__name__}: {e}"}
            if name == "view" and "images" in res:
                imgs = res.pop("images")
                msgs.append({"role": "tool", "tool_name": name, "content": json.dumps(res, default=str)})
                msgs.append({"role": "user", "content": "Images for the view call above (left before, right after).",
                             "images": imgs})
            else:
                msgs.append({"role": "tool", "tool_name": name, "content": json.dumps(res, default=str)[:6000]})
    hyp, text = structured(msgs, "State your hypothesis now. Variables must be existing variable names or arithmetic "
                                 f"expressions of them: {sorted(T._vars())}. Remember the base model already contains "
                                 "log_area_m2 and built_share.", HYP_SCHEMA)
    msgs.append({"role": "assistant", "content": text})
    return hyp, msgs, steps


def critique(hyp, evidence_msgs):
    ev = "\n".join(m["content"][:1500] for m in evidence_msgs if m["role"] == "tool")[:20000]
    msgs = [{"role": "system", "content": CRITIC},
            {"role": "user", "content": f"Earlier cycles:\n{history_text()}\n\nTool results the proposer saw:\n{ev}\n\n"
                                        f"Hypothesis:\n{json.dumps(hyp, indent=1)}"}]
    return structured(msgs, "Review it.", CRITIC_SCHEMA)[0]


def validate(hyp):
    errs = []
    for v in hyp["variables"]:
        try:
            x = derive(v["expr"])
            if np.isfinite(x).sum() < 100:
                errs.append(f"{v['name']}: fewer than 100 buildings have a value")
        except Exception as e:
            errs.append(f"{v['name']}: {e}")
    return errs


def propose():
    n = len(latest()) + 1
    hid = f"H{n}"
    TR.mkdir(exist_ok=True)
    t0 = time.time()
    hyp, msgs, steps = observe_and_hypothesise(n)
    crit = critique(hyp, msgs)
    errs = validate(hyp)
    rounds = [dict(hyp=hyp, critic=crit, variable_errors=errs)]
    if crit["decision"] == "REVISE" or errs:
        msgs.append({"role": "user", "content": f"Reviewer: {json.dumps(crit)}. Variable check: {errs or 'ok'}."})
        hyp, text = structured(msgs, "Revise the hypothesis.", HYP_SCHEMA)
        msgs.append({"role": "assistant", "content": text})
        crit = critique(hyp, msgs)
        errs = validate(hyp)
        rounds.append(dict(hyp=hyp, critic=crit, variable_errors=errs))
    state = "pending_approval" if crit["decision"] == "PASS" and not errs else "critic_rejected"
    json.dump(dict(messages=[{k: v for k, v in m.items() if k != "images"} for m in msgs], rounds=rounds, drafts=DRAFTS),
              open(TR / f"{hid}_propose.json", "w"), indent=1, default=str)
    write(dict(id=hid, state=state, hyp=hyp, critic=crit, rounds=len(rounds), tool_steps=steps,
               minutes=round((time.time() - t0) / 60, 1), base=T.BASE))
    if state == "pending_approval":
        with open(HERE / "PLAN.md", "a") as f:
            f.write(f"\n## {hid} (pre-registered by the agent {datetime.now():%Y-%m-%d %H:%M}, awaiting approval)\n"
                    f"- {hyp['title']}\n- Mechanism: {hyp['mechanism']}\n- Variables: "
                    f"{', '.join(v['name'] + ' = ' + v['expr'] for v in hyp['variables'])}\n- Prediction: "
                    f"{hyp['metric']} {hyp['direction']}s by >= {hyp['min_effect']}; refuted if: {hyp['refuted_if']}\n")
    print(json.dumps(dict(id=hid, state=state, hyp=hyp, critic=crit, variable_errors=errs), indent=1))


def gate(hid, ok, note=""):
    h = latest()[hid]
    assert h["state"] == "pending_approval", h["state"]
    h.update(state="approved" if ok else "human_rejected", human_note=note)
    write(h)
    print(hid, h["state"])


def reopen(hid, note=""):
    """Human policy change (2026-11-30): a rejected hypothesis is re-opened and run as a replication test; the
    original rejection stays in the log (earlier records are never edited)."""
    h = latest()[hid]
    assert h["state"] == "human_rejected", h["state"]
    h.update(state="approved", replication=True, rejected_note=h.get("human_note"), human_note=note)
    write(h)
    print(hid, "re-opened as replication")


def code_verdict(hyp, mv):
    lo, hi = mv["ci95"]
    sign = 1 if hyp["direction"] == "increase" else -1
    lo, hi = sorted((sign * lo, sign * hi))
    if lo > 0 and sign * mv["diff"] >= hyp["min_effect"]:
        return "supported"
    if hi < hyp["min_effect"]:
        return "refuted"                                        # the claimed effect size is outside the CI
    return "inconclusive"


def check_numbers(text, result):
    """Every number the agent writes must appear in the result (to 3 decimals) or in the hypothesis."""
    allowed = set()

    def walk(x):
        if isinstance(x, dict):
            [walk(v) for v in x.values()]
        elif isinstance(x, list):
            [walk(v) for v in x]
        elif isinstance(x, (int, float)):
            allowed.update({f"{x:.3f}", f"{x:.2f}", f"{x:.1f}", f"{x:g}", str(x)})
    walk(result)
    bad = []
    for s in re.findall(r"-?\d+\.\d+", text):
        if s not in allowed and f"{float(s):.3f}" not in allowed:
            bad.append(s)
    return bad


def run(hid):
    h = latest()[hid]
    assert h["state"] == "approved", h["state"]
    hyp = h["hyp"]
    V = T._vars.__wrapped__()                                   # fresh copy, then add the derived variables
    names = []
    for v in hyp["variables"]:
        nm = f"{hid}_{re.sub(r'[^A-Za-z0-9_]', '_', v['name'])}"
        V[nm] = derive(v["expr"])
        names.append(nm)
    T._vars.cache_clear()
    base_vars = T._vars()
    base_vars.update({k: V[k] for k in names})
    res = T.screen(names, name=hid)
    key = hyp["metric"]
    mv = res["macroF1_4"] if key == "macroF1_4" else res["f1_by_class"][key.split("_", 1)[1]]
    cv = code_verdict(hyp, mv)
    msgs = [{"role": "system", "content": PROPOSER},
            {"role": "user", "content": f"Earlier cycles (do not propose a next question they already tested):\n"
                                        f"{history_text()}\n\nYour pre-registered hypothesis:\n{json.dumps(hyp, indent=1)}\n\nTest result "
                                        f"(paired bootstrap 95% CIs vs the base model):\n{json.dumps(res, indent=1)}\n\n"
                                        "Judge it against YOUR OWN prediction and refutation rule. Quote only numbers "
                                        "from the result. Then give the next question worth testing."}]
    ver, _ = structured(msgs, "Give your verdict.", VERDICT_SCHEMA)
    bad = check_numbers(ver["reasoning"], dict(res=res, hyp=hyp))
    h.update(state="tested", result=dict(full=res, metric_value=mv), code_verdict=cv, agent_verdict=ver,
             unverified_numbers=bad)
    write(h)
    with open(HERE / "PLAN.md", "a") as f:
        f.write(f"- {hid} result: {key} {mv['base']} -> {mv['new']} (diff {mv['diff']}, 95% CI {mv['ci95']}); code "
                f"verdict {cv}; agent verdict {ver['verdict']}; unverified numbers {bad or 'none'}\n")
    print(json.dumps(dict(id=hid, metric=key, value=mv, code_verdict=cv, agent=ver, unverified_numbers=bad), indent=1))


def status():
    for h in latest().values():
        print(h["id"], h["state"], "|", h["hyp"]["title"], "|", h.get("code_verdict", ""),
              h.get("agent_verdict", {}).get("verdict", ""))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "propose":
        propose()
    elif cmd == "approve":
        gate(sys.argv[2], True, " ".join(sys.argv[3:]))
    elif cmd == "reject":
        gate(sys.argv[2], False, " ".join(sys.argv[3:]))
    elif cmd == "reopen":
        reopen(sys.argv[2], " ".join(sys.argv[3:]))
    elif cmd == "run":
        run(sys.argv[2])
    else:
        status()
