"""Print new-best epochs, every 5th epoch, finish, crash or stall for each log in turn (Monitor event stream)."""
import json, os, re, sys, time
os.chdir("/Users/justin/School/experiments/hrc_dinov2/out")
for f in sys.argv[1:]:
    while not os.path.exists(f):
        time.sleep(10)
    rows0 = [json.loads(l) for l in open(f) if l.startswith("{")]
    seen, best, warned = len(rows0), max([d["val_IoU"] for d in rows0], default=-1.0), False
    while True:
        lines = open(f).read().splitlines()
        rows = [json.loads(l) for l in lines if l.startswith("{")]
        for d in rows[seen:]:
            nb = d["val_IoU"] > best
            if nb or d["epoch"] % 5 == 0:
                print(f[:-4], "ep", d["epoch"], ("NEW BEST " if nb else "") +
                      f"IoU={d['val_IoU']:.4f} F1={d['val_F1']:.4f} P={d['val_precision']:.4f} R={d['val_recall']:.4f}",
                      flush=True)
            best = max(best, d["val_IoU"])
        seen = len(rows)
        txt = "\n".join(lines)
        if re.search(r"Traceback|Error", txt):
            print(f[:-4], "CRASH:", [l for l in lines if "Error" in l][-1:], flush=True); sys.exit(1)
        if "best val" in txt:
            print(f[:-4], "DONE:", [l for l in lines if "best val" in l][-1], flush=True); break
        age = time.time() - os.path.getmtime(f)
        if age > 420 and not warned:
            print(f[:-4], f"STALL: log not updated for {age:.0f}s", flush=True); warned = True
        elif age < 420:
            warned = False
        time.sleep(20)
