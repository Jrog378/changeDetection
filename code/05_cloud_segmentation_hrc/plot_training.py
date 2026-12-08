"""Validation F1, precision, recall and overall accuracy per epoch (HRC_WHU, 20 val images).

    python -I plot_training.py
      -> Fall2026/plots/hrc_dinov2_val_metrics.{png,svg}       fine-tune vs linear probe (15 epochs each)
      -> Fall2026/plots/hrc_dinov2_lpft_val_metrics.{png,svg}  LP-FT: stage 1 (probe) and stage 2 (fine-tune), with FT
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("/Users/justin/School/experiments/hrc_dinov2/out")
PLOTS = Path("/Users/justin/School/Fall2026/plots")
MSCFF = {"F1": 0.949, "precision": 0.9543, "recall": 0.9441, "OA": 0.9599}  # Li et al. 2019, Table 4 (test set)
METRICS = [("F1", "F1"), ("precision", "Precision"), ("recall", "Recall"), ("OA", "Overall accuracy")]
# colour follows the method: fine-tune = slot 1, linear probe = slot 2, LP-FT = slot 3
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
FOOT = ("Validation = 20 of the authors' 120 training images (4 per land cover); pixels pooled, threshold 0.5.\n"
        "MSCFF line is its score on the 30 test images (Li et al. 2019, Table 4), shown for reference only.")

plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})


def figure(series, title, fname, note=""):
    """series: list of (run dir, label, colour). Rings mark each run's saved (best val IoU) epoch."""
    logs = {run: json.load(open(OUT / run / "log.json")) for run, _, _ in series}
    n_ep = max(len(v) for v in logs.values())
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), facecolor=SURFACE)
    for ax, (key, name) in zip(axes.flat, METRICS):
        ax.set_facecolor(SURFACE)
        ends = []
        for run, label, col in series:
            ep = [r["epoch"] for r in logs[run]]
            v = [r[f"val_{key}"] for r in logs[run]]
            ax.plot(ep, v, color=col, lw=2, marker="o" if n_ep <= 20 else None, ms=4, mec=SURFACE, mew=1,
                    label=label, zorder=3)
            b = max(logs[run], key=lambda r: r["val_IoU"])["epoch"]
            ax.plot(b, v[b - 1], marker="o", ms=10, mfc="none", mec=col, mew=2, zorder=4)
            ends.append((v[-1], ep[-1], col))
        lo_, hi_ = ax.get_ylim()
        gap, placed = (hi_ - lo_) * 0.045, []  # nudge end labels apart so close values don't overprint
        for val, x, col in sorted(ends):
            y = max(val, placed[-1] + gap) if placed else val
            placed.append(y)
            ax.annotate(f"{val:.3f}", (x, val), xytext=(x + n_ep * 0.012, y), textcoords="data",
                        va="center", fontsize=9, color=INK2)
        ax.axhline(MSCFF[key], color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=2)
        ax.annotate(f"MSCFF {MSCFF[key]:.3f}", (n_ep * 0.8, MSCFF[key]), xytext=(0, 5), textcoords="offset points",
                    ha="right", fontsize=8.5, color=INK2)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, max(hi, MSCFF[key]) + (hi - lo) * 0.12)
        ax.set_title(name, loc="left", fontsize=11, fontweight="bold", color=INK)
        ax.set_xlim(0.5, n_ep * 1.09 + 0.5)
        step = 2 if n_ep <= 20 else 10
        ax.set_xticks([1] + list(range(step, n_ep + 1, step)) if step == 10 else range(1, n_ep + 1, step))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    best = {label: max(logs[run], key=lambda r: r["val_IoU"])["epoch"] for run, label, _ in series}
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=MUTED, lw=1.5, ls=(0, (4, 3))))
    labels.append("MSCFF, paper's test score")
    handles.append(plt.Line2D([], [], marker="o", ms=10, mfc="none", mec=INK2, mew=2, ls=""))
    labels.append("Saved epoch (best val IoU): " + ", ".join(f"{k} {v}" for k, v in best.items())
                  if len(series) == 2 and sum(len(l) for _, l, _ in series) < 30 else "Ring = saved epoch (best val IoU): " + ", ".join(str(v) for v in best.values()))
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.06, 0.95), ncol=2 if len(series) > 2 or sum(len(l) for l in labels) > 110 else 4,
               frameon=False, fontsize=9)
    fig.suptitle(title, x=0.06, y=0.985, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.06, 0.008, FOOT + note, fontsize=8, color=INK2)
    fig.tight_layout(rect=(0.03, 0.05, 1, 0.9 if len(series) > 2 else 0.92))
    PLOTS.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(PLOTS / f"{fname}.{ext}", dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(PLOTS / f"{fname}.png")


figure([("ft", "Fine-tune", BLUE), ("lp", "Linear probe", ORANGE)],
       "DINOv2 ViT-L/14 on HRC_WHU: validation metrics per epoch", "hrc_dinov2_val_metrics")


def full(run, n=50):
    """True when the run exists and reached n epochs."""
    f = OUT / run / "log.json"
    return f.exists() and len(json.load(open(f))) >= n


# runs that reached 50 epochs only (the 15-epoch fine-tune and probe are left out)
FIFTY = [r for r in [("lpft_lp", "LP-FT stage 1: linear probe", ORANGE),
                     ("lpft", "LP-FT stage 2: original rates", AQUA),
                     ("lpft_lowlr", "LP-FT stage 2: low LR + layer decay", YELLOW),
                     ("dec_ft", "Decoder LP-FT: pixel decoder + EMA", MAGENTA)] if full(r[0])]
if FIFTY:
    figure(FIFTY, "50-epoch runs on HRC_WHU: validation metrics per epoch", "hrc_dinov2_lpft_val_metrics",
           "\nStage 2 starts from stage 1's saved head; every run shown trained 50 epochs (cosine schedule over 50).")
if full("lpft_lowlr"):
    figure([("lpft_lowlr", "LP-FT stage 2: low LR + layer decay", YELLOW)],
           "Low-LR LP-FT on HRC_WHU: validation metrics per epoch", "hrc_dinov2_lowlr_val_metrics",
           "\nBackbone lr 1e-5, head lr 1e-4, layer decay 0.75, 1-epoch warmup, cosine over 50 epochs, bf16; starts from the LP-FT stage-1 probe head.")
if full("dec_ft"):
    figure([("lpft_lowlr", "Linear patch head (low LR LP-FT)", YELLOW), ("dec_ft", "Pixel decoder + EMA (LP-FT)", MAGENTA)],
           "Decoder vs linear head on HRC_WHU: validation metrics per epoch", "hrc_dinov2_decoder_val_metrics",
           "\nBoth 50 epochs, backbone lr 1e-5, head lr 1e-4, bf16. Decoder run: layer decay 0.9, EMA 0.999 (scored on EMA weights).")
