"""Every epoch of one run: val metrics, change vs previous, best so far, lr factor; replot every 5 epochs; stall/crash/done."""
import json, math, os, re, subprocess, sys, time
os.chdir("/Users/justin/School/experiments/hrc_dinov2/out")
f, epochs, warm, spe = sys.argv[1], 50, int(sys.argv[2]), 200
lrf = lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (epochs * spe - warm)))
rows0 = [json.loads(l) for l in open(f) if l.startswith("{")]
resume = len(sys.argv) > 3 and sys.argv[3] == "resume"  # skip epochs already reported
seen, warned = (len(rows0) if resume else 0), False
best = max([d["val_IoU"] for d in rows0], default=-1.0) if resume else -1.0
prev = rows0[-1]["val_IoU"] if resume and rows0 else None
while True:
    lines = open(f).read().splitlines()
    rows = [json.loads(l) for l in lines if l.startswith("{")]
    for d in rows[seen:]:
        nb = d["val_IoU"] > best
        best = max(best, d["val_IoU"])
        dlt = "" if prev is None else f" ({d['val_IoU'] - prev:+.4f})"
        print(f"{f[:-4]} ep {d['epoch']}/50 IoU={d['val_IoU']:.4f}{dlt} F1={d['val_F1']:.4f} "
              f"P={d['val_precision']:.4f} R={d['val_recall']:.4f} | best {best:.4f}{' NEW' if nb else ''} | "
              f"lr {lrf(d['epoch'] * spe):.0%} of peak", flush=True)
        prev = d["val_IoU"]
        if d["epoch"] % 5 == 0:
            subprocess.run(["/Users/justin/School/.venv/bin/python", "-I", "../plot_training.py"], capture_output=True)
    seen = len(rows)
    txt = "\n".join(lines)
    if re.search(r"Traceback|Error", txt):
        print("CRASH:", [l for l in lines if "Error" in l][-1:], flush=True); sys.exit(1)
    if "best val" in txt:
        print("DONE:", [l for l in lines if "best val" in l][-1], flush=True); break
    age = time.time() - os.path.getmtime(f)
    if age > 420 and not warned:
        print(f"STALL: log not updated for {age:.0f}s", flush=True); warned = True
    elif age < 420:
        warned = False
    time.sleep(20)
