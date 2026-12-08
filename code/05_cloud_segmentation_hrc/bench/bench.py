import sys, time, torch
sys.path.insert(0, "/Users/justin/School/experiments/hrc_dinov2")
import hrc_dino as h
from timm.layers import use_fused_attn
print("timm fused attention:", use_fused_attn())
m = h.Seg().to(h.DEV)
x = torch.randn(4, 3, 448, 448, device=h.DEV); y = torch.rand(4, 448, 448, device=h.DEV)
F = torch.nn.functional
def run(mode, dtype, n=6):
    if mode == "ft":
        for p in m.vit.parameters(): p.requires_grad = True
        opt = torch.optim.AdamW(m.parameters(), 1e-6)
    else:
        for p in m.vit.parameters(): p.requires_grad = False
        opt = torch.optim.AdamW(m.head.parameters(), 1e-6)
    ts = []
    for i in range(n):
        t = time.time()
        with torch.autocast("mps", dtype=dtype, enabled=dtype is not None):
            out = m(x)
        loss = F.binary_cross_entropy_with_logits(out[:, 0].float(), y)
        opt.zero_grad(); loss.backward(); opt.step(); torch.mps.synchronize()
        ts.append(time.time() - t)
    torch.mps.empty_cache()
    return sum(ts[2:]) / len(ts[2:])
for mode in ("lp", "ft"):
    for name, dt in (("fp32", None), ("bf16", torch.bfloat16), ("fp16", torch.float16)):
        try: print(f"{mode} {name}: {run(mode, dt):.3f} s/step", flush=True)
        except Exception as e: print(f"{mode} {name}: FAILED {type(e).__name__}: {str(e)[:120]}", flush=True)
m.eval()
for bs in (4, 16):
    xb = torch.randn(bs, 3, 448, 448, device=h.DEV)
    for name, dt in (("fp32", None), ("bf16", torch.bfloat16)):
        with torch.no_grad(), torch.autocast("mps", dtype=dt or torch.float16, enabled=dt is not None):
            m(xb); torch.mps.synchronize(); t = time.time()
            for _ in range(3): m(xb)
            torch.mps.synchronize()
        print(f"inference bs{bs} {name}: {(time.time()-t)/3/bs*1000:.0f} ms/tile", flush=True)
