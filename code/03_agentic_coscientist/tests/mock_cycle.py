"""End-to-end dry run of agent.py with a scripted stand-in for Gemma (no model needed). Uses a throwaway log."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agent as A
tmp = Path(__file__).resolve().parent / "mock_out"; tmp.mkdir(exist_ok=True)
A.LOG, A.TR, A.HERE = tmp / "hypotheses.jsonl", tmp / "transcripts", tmp
(tmp / "PLAN.md").write_text("# mock\n")
if A.LOG.exists(): A.LOG.unlink()
tool_script = iter([[{"function": {"name": "summary", "arguments": {}}}, {"function": {"name": "clusters", "arguments": {"k": 4}}}],
                    [{"function": {"name": "view", "arguments": {"ids": [17, 20, 38]}}}, {"function": {"name": "view", "arguments": {"ids": [300]}}}],
                    []])
HYP = dict(title="Cloud in the before image hides the pre-storm roof", observation="cluster 0 has cloud_bldg_before 0.372",
           mechanism="no clean before view", variables=[dict(name="cloud_x_size", expr="cloud_bldg_before * log_area_m2")],
           metric="f1_major", direction="increase", min_effect=0.02, refuted_if="CI includes 0")
CRIT = dict(importance=4, falsifiability=4, feasibility=4, evidence=4, novelty=4, decision="PASS", reasons="ok")
VER = dict(verdict="inconclusive", reasoning="f1_major changed by 0.123 which I made up", next_question="?")
calls = []
def fake_chat(messages, tools=None, fmt=None, conv=False):
    calls.append("tools" if tools else ("conv" if conv else "text"))
    if tools:
        tc = next(tool_script)
        return {"role": "assistant", "content": "" if tc else "DONE", "tool_calls": tc}
    if conv:
        q = messages[0]["content"]
        return {"role": "assistant", "content": "Here it is: " + json.dumps(HYP if "title" in q else CRIT if "decision" in q else VER)}
    return {"role": "assistant", "content": "plain-text answer"}
A.chat = fake_chat
A.propose(); A.gate("H1", True, "mock approval"); A.run("H1"); A.status()
print(calls)
recs = [json.loads(l) for l in open(A.LOG)]
print("states", [r["state"] for r in recs], "unverified", recs[-1]["unverified_numbers"])
