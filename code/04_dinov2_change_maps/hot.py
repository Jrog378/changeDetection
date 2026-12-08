"""HOT OSM damage model (hotosm/earthquake-damage-assessment-model: frozen DINOv3-SAT ViT-L/16 + UperNet decoder
trained on xBD, Joint Damage Scale 4 classes) on the same development buildings as our models (PLAN.md Addendum 2).
Preprocessing copied from GeoAI-Descriptions `hot_damage.py` (each choice sourced there from HOT's dda code /
config): RGB resampled to 0.55 m, pre co-registered to post by one global shift (phase correlation), 2-98 percentile
stretch per channel over the area, x/255 ImageNet normalisation, 512 px windows at stride 384 with Gaussian
blending, softmax(logits / 1.1719); per building the 80th percentile of expected severity -> class, and
p_damage = P(major) + P(destroyed) (80th percentile) for the binary task. DIRT is never read.

    /Users/justin/School/.venv/bin/python hot.py run        # CPU (onnxruntime), ~5 min per area
    /Users/justin/School/.venv/bin/python hot.py compare    # vs our models, paired tests
      -> out/hot/pred.npz, out/hot/report.json
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.merge import merge
from rasterio.transform import from_origin
from shapely import wkt as swkt

LAYERS = Path("/Users/justin/School/experiments/ian_dino_layers")
sys.path.insert(0, str(LAYERS))
from common import FOLDS, table  # noqa: E402

ROOT = Path("/Users/justin/School")
MODEL = ROOT / "models/hotosm"
OUT = Path(__file__).resolve().parent / "out/hot"
GSD, HALO = 0.55, 140.0
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)


def read(d, bounds):
    srcs = [rasterio.open(f) for f in sorted(glob.glob(str(ROOT / f"data/Maxar/{d}/*.tif")))]
    img, _ = merge(srcs, bounds=bounds, res=GSD, indexes=[1, 2, 3], nodata=0, resampling=Resampling.bilinear)
    return np.ascontiguousarray(np.moveaxis(img, 0, -1))


def phase_corr(a, b):
    a = (a - a.mean()) * np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    b = (b - b.mean()) * np.outer(np.hanning(b.shape[0]), np.hanning(b.shape[1]))
    F = np.fft.fft2(a) * np.conj(np.fft.fft2(b))
    r = np.fft.ifft2(F / (np.abs(F) + 1e-9)).real
    k = np.unravel_index(r.argmax(), r.shape)
    dy, dx = [int(v) if v <= s // 2 else int(v - s) for v, s in zip(k, r.shape)]
    return dy, dx


def drift(post, pre):
    a, b = post.astype(np.float32).mean(2), pre.astype(np.float32).mean(2)
    ok = (a > 0) & (b > 0)
    a, b = np.where(ok, a, a[ok].mean()), np.where(ok, b, b[ok].mean())
    dy, dx = phase_corr(a, b)
    return dx * GSD, -dy * GSD


def stretch(img):
    valid = img.any(2)
    out = np.zeros_like(img)
    for c in range(3):
        lo, hi = np.percentile(img[..., c][valid], [2, 98])
        out[..., c] = np.clip((img[..., c].astype(np.float32) - lo) / max(hi - lo, 1e-6) * 255, 0, 255)
    return out.astype(np.uint8)


def gauss(n, frac=0.125):
    x = np.arange(n) - (n - 1) / 2
    w = np.exp(-0.5 * (x / (frac * n)) ** 2)
    k = np.outer(w, w)
    return (k / k.max()).astype(np.float32)


def to_in(t):
    return ((t.astype(np.float32).transpose(2, 0, 1)[None] / 255 - MEAN) / STD).astype(np.float32)


def sliding(sess, post, pre, win=512, stride=384, T=1.1719):
    h, w = post.shape[:2]
    acc, wacc, k = np.zeros((4, h, w), np.float32), np.zeros((h, w), np.float32), gauss(win)
    rows = list(range(0, max(1, h - win + 1), stride))
    cols = list(range(0, max(1, w - win + 1), stride))
    if rows[-1] + win < h:
        rows.append(h - win)
    if cols[-1] + win < w:
        cols.append(w - win)

    def pad(t):
        p = np.zeros((win, win, 3), np.uint8)
        p[:t.shape[0], :t.shape[1]] = t
        return p
    for r in rows:
        for c in cols:
            lg = sess.run(None, {"post": to_in(pad(post[r:r + win, c:c + win])),
                                 "pre": to_in(pad(pre[r:r + win, c:c + win]))})[0][0] / T
            e = np.exp(lg - lg.max(0, keepdims=True))
            p = e / e.sum(0, keepdims=True)
            hh, ww = min(win, h - r), min(win, w - c)
            acc[:, r:r + hh, c:c + ww] += p[:, :hh, :ww] * k[:hh, :ww]
            wacc[r:r + hh, c:c + ww] += k[:hh, :ww]
    return acc / np.maximum(wacc, 1e-6), len(rows) * len(cols)


def run():
    import time
    import onnxruntime as ort
    sess = ort.InferenceSession(str(MODEL / "model.onnx"), providers=["CPUExecutionProvider"])
    rows, y, area = table()
    outl = json.load(open(LAYERS / "data/outlines.json"))["wkt"]
    n = len(rows)
    probs, sev, pdmg, cls = np.full((n, 4), np.nan), np.full(n, np.nan), np.full(n, np.nan), np.full(n, -1)
    meta = {}
    for a in FOLDS:
        t0 = time.time()
        idx = np.where(area == a)[0]
        xs, ys = [float(rows[i]["cx"]) for i in idx], [float(rows[i]["cy"]) for i in idx]
        b = (min(xs) - HALO, min(ys) - HALO, max(xs) + HALO, max(ys) + HALO)
        post = read("after", b)
        pre = read("before", b)
        e, nn = drift(post, pre)
        pre = read("before", (b[0] - e, b[1] - nn, b[2] - e, b[3] - nn))
        h, w = min(post.shape[0], pre.shape[0]), min(post.shape[1], pre.shape[1])
        post, pre = post[:h, :w], pre[:h, :w]
        prob, tiles = sliding(sess, stretch(post), stretch(pre))
        tf = from_origin(b[0], b[3], GSD, GSD)
        lab = rasterize([(swkt.loads(outl[i]), int(i) + 1) for i in idx], out_shape=(h, w), transform=tf, fill=0,
                        dtype="int32")
        flat = lab.ravel()
        order = np.argsort(flat, kind="stable")
        bounds = np.searchsorted(flat[order], np.arange(n + 2))
        P = prob.reshape(4, -1)
        for i in idx:
            pix = order[bounds[i + 1]:bounds[i + 2]]
            if len(pix) == 0:
                continue
            q = P[:, pix]
            s = (np.arange(4)[:, None] * q).sum(0)
            sev[i] = np.percentile(s, 80)
            cls[i] = int(np.clip(round(sev[i]), 0, 3))
            probs[i] = q.mean(1)
            pdmg[i] = np.percentile(q[2] + q[3], 80)
        meta[a] = dict(drift_east_m=round(e, 2), drift_north_m=round(nn, 2), tiles=tiles,
                       buildings=int(len(idx)), scored=int((cls[idx] >= 0).sum()), sec=round(time.time() - t0))
        print(a, meta[a], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "pred.npz", probs=probs, severity=sev, p_damage=pdmg, cls=cls)
    json.dump(meta, open(OUT / "run.json", "w"), indent=1)


def compare():
    from scipy.stats import binomtest
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from binary import task, fold_auc
    rows, y6, area = table()
    _, yb, _, block, fold = task()
    H = np.load(OUT / "pred.npz")
    rng = np.random.default_rng(662)
    rep = {}

    def block_boot(idx, stat, n=2000):
        bl = np.unique(block[idx])
        mem = {b: idx[block[idx] == b] for b in bl}
        return [stat(np.concatenate([mem[b] for b in rng.choice(bl, len(bl))])) for _ in range(n)]

    # 4-class (no / minor / major / destroyed), development buildings HOT scored
    ours4 = {"lp": "lp", "lp_LB": "lp_LB", "ft": "ft", "ft_S4_noXC": "ft_S4_noXC", "lp_v3": "lp_v3",
             "lp_LB_v3": "lp_LB_v3"}
    m4 = np.isin(area, FOLDS) & (y6 < 4) & (H["cls"] >= 0)
    i4 = np.where(m4)[0]
    f4 = lambda pred, ii: f1_score(y6[ii], pred[ii], labels=[0, 1, 2, 3], average="macro", zero_division=0)
    hot4 = H["cls"]
    rep["four_class"] = dict(n=int(len(i4)), hot=dict(macroF1_4=round(f4(hot4, i4), 3), f1_by_class=[
        round(v, 3) for v in f1_score(y6[i4], hot4[i4], labels=[0, 1, 2, 3], average=None, zero_division=0)]))
    for name, run_ in ours4.items():
        f = LAYERS / f"out/{run_}/oof.npy"
        if not f.exists():
            continue
        pred = np.nan_to_num(np.load(f))[:, :4].argmax(1)
        d = block_boot(i4, lambda s: f4(pred, s) - f4(hot4, s))
        rep["four_class"][name] = dict(macroF1_4=round(f4(pred, i4), 3), diff_vs_hot=round(f4(pred, i4) - f4(hot4, i4), 3),
                                       ci95=np.percentile(d, [2.5, 97.5]).round(3).tolist())
    # binary damaged (major / destroyed) vs intact (no damage), the GGS 662 task
    mb = (yb >= 0) & (H["cls"] >= 0)
    ib = np.where(mb)[0]
    hot_b = (H["cls"] >= 2).astype(int)
    rep["binary"] = dict(n=int(len(ib)), hot=dict(accuracy=round(accuracy_score(yb[ib], hot_b[ib]), 3),
                                                   AUC_pooled=round(roc_auc_score(yb[ib], H["p_damage"][ib]), 3),
                                                   AUC_fold_mean=round(fold_auc(yb, H["p_damage"], fold, ib)[0], 3),
                                                   recall=round(float(hot_b[ib][yb[ib] == 1].mean()), 3),
                                                   precision=round(float(yb[ib][hot_b[ib] == 1].mean()), 3)
                                                   if hot_b[ib].sum() else None))
    for name in ("bin_lp", "bin_ft", "bin_lp_v3", "bin_ft_v3"):
        f = Path(__file__).resolve().parent / f"out/{name}/oof.npy"
        if not f.exists():
            continue
        p = np.load(f)
        h = (p >= 0.5).astype(int)
        a_ok, h_ok = h[ib] == yb[ib], hot_b[ib] == yb[ib]
        b01, b10 = int((a_ok & ~h_ok).sum()), int((~a_ok & h_ok).sum())
        mc = binomtest(min(b01, b10), b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
        dacc = block_boot(ib, lambda s: accuracy_score(yb[s], h[s]) - accuracy_score(yb[s], hot_b[s]))
        dauc = block_boot(ib, lambda s: fold_auc(yb[s], p[s], fold[s], np.arange(len(s)))[0]
                          - fold_auc(yb[s], H["p_damage"][s], fold[s], np.arange(len(s)))[0])     # per-fold mean AUC
        rep["binary"][name] = dict(accuracy=round(accuracy_score(yb[ib], h[ib]), 3),
                                   AUC_pooled=round(roc_auc_score(yb[ib], p[ib]), 3),
                                   AUC_fold_mean=round(fold_auc(yb, p, fold, ib)[0], 3),
                                   auc_diff_vs_hot=round(fold_auc(yb, p, fold, ib)[0] - fold_auc(yb, H["p_damage"], fold, ib)[0], 3),
                                   acc_diff_vs_hot=round(accuracy_score(yb[ib], h[ib]) - accuracy_score(yb[ib], hot_b[ib]), 3),
                                   acc_ci95=np.percentile(dacc, [2.5, 97.5]).round(3).tolist(),
                                   auc_ci95=np.percentile(dauc, [2.5, 97.5]).round(3).tolist(),
                                   mcnemar=dict(ours_only_right=b01, hot_only_right=b10, p=round(float(mc), 4)))
    json.dump(rep, open(OUT / "report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


def cutoff():
    """PLAN Addendum 3: HOT with cut-offs chosen on training folds / areas only."""
    from itertools import combinations
    from scipy.stats import binomtest
    from sklearn.metrics import accuracy_score, f1_score
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from binary import task
    rows, y6, area = table()
    _, yb, _, block, fold = task()
    H = np.load(OUT / "pred.npz")
    p, sev = H["p_damage"], H["severity"]
    rng = np.random.default_rng(662)
    rep = {}
    # binary
    ib = np.where((yb >= 0) & (H["cls"] >= 0))[0]
    hb = np.zeros(len(yb), int)
    thr = {}
    for k in range(5):
        tr, te = ib[fold[ib] != k], ib[fold[ib] == k]
        cands = np.unique(p[tr])
        best = max(cands, key=lambda t: accuracy_score(yb[tr], p[tr] >= t))
        thr[k] = float(best)
        hb[te] = p[te] >= best
    bl = np.unique(block[ib]); mem = {b: ib[block[ib] == b] for b in bl}
    boot = lambda stat: [stat(np.concatenate([mem[b] for b in rng.choice(bl, len(bl))])) for _ in range(2000)]
    rep["binary"] = dict(thresholds=thr, hot_tuned=dict(accuracy=round(accuracy_score(yb[ib], hb[ib]), 3),
                         recall=round(float(hb[ib][yb[ib] == 1].mean()), 3),
                         precision=round(float(yb[ib][hb[ib] == 1].mean()), 3)))
    for name in ("bin_lp", "bin_ft", "bin_lp_v3", "bin_ft_v3"):
        h = (np.load(Path(__file__).resolve().parent / f"out/{name}/oof.npy") >= 0.5).astype(int)
        a_ok, h_ok = h[ib] == yb[ib], hb[ib] == yb[ib]
        b01, b10 = int((a_ok & ~h_ok).sum()), int((~a_ok & h_ok).sum())
        d = boot(lambda s: accuracy_score(yb[s], h[s]) - accuracy_score(yb[s], hb[s]))
        rep["binary"][name] = dict(accuracy=round(accuracy_score(yb[ib], h[ib]), 3),
                                   diff=round(accuracy_score(yb[ib], h[ib]) - accuracy_score(yb[ib], hb[ib]), 3),
                                   ci95=np.percentile(d, [2.5, 97.5]).round(3).tolist(),
                                   mcnemar_p=round(float(binomtest(min(b01, b10), b01 + b10, 0.5).pvalue) if b01 + b10 else 1.0, 4))
    # 4-class
    m4 = np.isin(area, FOLDS) & (y6 < 4) & (H["cls"] >= 0)
    f4 = lambda yy, pp: f1_score(yy, pp, labels=[0, 1, 2, 3], average="macro", zero_division=0)
    h4 = np.full(len(y6), -1)
    cuts = {}
    for held in FOLDS:
        tr, te = m4 & (area != held), m4 & (area == held)
        q = np.unique(np.quantile(sev[tr], np.linspace(0.02, 0.98, 49)))
        best, bc = -1, None
        for c in combinations(q, 3):
            f = f4(y6[tr], np.digitize(sev[tr], c))
            if f > best:
                best, bc = f, c
        cuts[held] = [round(float(v), 4) for v in bc]
        h4[te] = np.digitize(sev[te], bc)
    i4 = np.where(m4)[0]
    rep["four_class"] = dict(cuts=cuts, hot_tuned=round(f4(y6[i4], h4[i4]), 3), hot_default=round(f4(y6[i4], H["cls"][i4]), 3))
    for run_ in ("lp_LB", "ft_S4_noXC", "ft_ES"):
        pr = np.nan_to_num(np.load(LAYERS / f"out/{run_}/oof.npy"))[:, :4].argmax(1)
        d = [f4(y6[s], pr[s]) - f4(y6[s], h4[s]) for s in (rng.choice(i4, len(i4)) for _ in range(2000))]
        rep["four_class"][run_] = dict(macroF1=round(f4(y6[i4], pr[i4]), 3), diff=round(f4(y6[i4], pr[i4]) - f4(y6[i4], h4[i4]), 3),
                                       ci95=np.percentile(d, [2.5, 97.5]).round(3).tolist())
    json.dump(rep, open(OUT / "cutoff_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    {"run": run, "compare": compare, "cutoff": cutoff}[sys.argv[1]]()
