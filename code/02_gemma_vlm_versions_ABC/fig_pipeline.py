"""Figure 1 for the CSI/CSS 671 copy: pipeline box diagram in the style of the original flowchart.
    /Users/justin/School/.venv/bin/python src/fig_pipeline.py  -> figures/paper/fig_pipeline.png
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib import font_manager

HERE = Path(__file__).resolve().parents[1]
have = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = next(f for f in ("Noto Sans", "Open Sans", "Verdana", "Helvetica Neue", "DejaVu Sans") if f in have)
GREEN, YELLOW, BLUE, PALE = "#ABEEC6", "#FFDD4B", "#C5D8FB", "#FFF4A9"
EDGE, INK, GRID = "#2B2B2B", "#1F1F1F", "#DCDCDC"
W, H = 18.0, 12.9
fig = plt.figure(figsize=(W * 0.72, H * 0.72), dpi=300)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
ax.add_patch(Rectangle((0.03, 0.03), W - 0.06, H - 0.06, fc="white", ec=GRID, lw=0.8))
BH = 0.95


def box(x, y, w, text, color, h=BH, fs=11.5):
    ax.add_patch(FancyBboxPatch((x - w / 2 + 0.12, y - h / 2 + 0.12), w - 0.24, h - 0.24, boxstyle="round,pad=0.12,rounding_size=0.14",
                                fc=color, ec=EDGE, lw=0.9, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK, zorder=4, linespacing=1.25)


def line(pts, arrow=True):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=EDGE, lw=0.8, solid_capstyle="butt", solid_joinstyle="miter", zorder=2)
    if arrow:
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        ax.annotate("", xy=(x1, y1), xytext=(x0 + (x1 - x0) * 0.5, y0 + (y1 - y0) * 0.5),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.38,head_width=0.2", color=EDGE, lw=0.8, shrinkA=0, shrinkB=0), zorder=2)


top, bot = lambda y: y + BH / 2, lambda y: y - BH / 2
Y_IN, Y_CROP, Y_MOD, Y_EVAL, Y_LOOP = 12.15, 10.75, 9.25, 7.75, 6.25
MX = [2.35, 6.35, 10.35, 14.6]          # model centres
MW = 3.75
# inputs
box(3.6, Y_IN, 4.6, "Maxar Before and After Imagery", BLUE)
box(9.1, Y_IN, 5.2, "CRASAR-U-DROIDs Footprints and Labels", BLUE)
box(14.6, Y_IN, 4.6, "Added Layers\n(OSM Roads, Clouds, SAR)", BLUE, fs=10.5)
box(6.35, Y_CROP, 5.4, "Per-House Crops (Before, After)", YELLOW)
line([(3.6, bot(Y_IN)), (3.6, 11.45), (5.6, 11.45), (5.6, top(Y_CROP))])
line([(9.1, bot(Y_IN)), (9.1, 11.45), (7.1, 11.45), (7.1, top(Y_CROP))])
# models
for x, t in zip(MX, ["Gemma 12B\nRaw Pixels (A)", "DINOv2 + Projector\n+ Gemma 12B (B)", "Gemma 31B\nVision Encoder (C)", "DINOv2 +\nLinear Classifier"]):
    box(x, Y_MOD, MW, t, GREEN, h=1.15, fs=10.8)
MT, MB = Y_MOD + 1.15 / 2, Y_MOD - 1.15 / 2
bus = 10.05
line([(6.35, bot(Y_CROP)), (6.35, bus)], arrow=False)
line([(MX[0], bus), (MX[3] - 0.7, bus)], arrow=False)
for x in MX[:3]:
    line([(x, bus), (x, MT)])
line([(MX[3] - 0.7, bus), (MX[3] - 0.7, MT)])
line([(14.6 + 0.7, bot(Y_IN)), (14.6 + 0.7, MT)])
# evaluation and output
box(6.35, Y_EVAL, 6.4, "Leave-One-Area-Out Evaluation\n(Boone, LCSO, TFD)", PALE, h=1.15, fs=10.8)
box(14.2, Y_EVAL, 5.4, "Damage Class per House,\nScores and Maps", BLUE, h=1.15, fs=10.8)
ET, EB = Y_EVAL + 1.15 / 2, Y_EVAL - 1.15 / 2
bus2 = 8.5
line([(MX[0], bus2), (MX[3], bus2)], arrow=False)
for x in MX:
    line([(x, MB), (x, bus2)], arrow=False)
line([(6.35, bus2), (6.35, ET)])
line([(6.35 + 3.2, Y_EVAL), (14.2 - 2.7, Y_EVAL)])
# co-scientist loop
LX = [1.85, 5.35, 8.85, 12.35, 15.95]; LW = 3.1
for x, t, c in zip(LX, ["Observe Errors", "Gemma Hypothesis", "Gemma Critic", "Human Approval", "Code Test"],
                   [GREEN, YELLOW, YELLOW, BLUE, GREEN]):
    box(x, Y_LOOP, LW, t, c, fs=10.8)
for a, b in zip(LX[:-1], LX[1:]):
    line([(a + LW / 2, Y_LOOP), (b - LW / 2, Y_LOOP)])
line([(4.2, EB), (4.2, 6.98), (1.85, 6.98), (1.85, top(Y_LOOP))])
line([(15.95, bot(Y_LOOP)), (15.95, 5.5), (1.85, 5.5), (1.85, bot(Y_LOOP))])
ax.text(8.9, 5.42, "Agentic Co-Scientist Loop (Gemma 4 31B, six cycles)", ha="center", va="top", fontsize=9.5, color=INK)

# table
rows = [("Feature", "Methodology"),
        ("Inputs", "Maxar imagery, CRASAR-U-DROIDs footprints and labels,\nwith road, cloud and SAR layers."),
        ("Models", "Three Gemma versions (A, B, C) and DINOv2 with a linear\nclassifier assign one of four damage classes."),
        ("Evaluation", "Each area is predicted by a model trained on the other two,\nwith bootstrap intervals."),
        ("Co-Scientist", "Gemma proposes hypotheses about the classifier's errors,\nand code tests them after human approval.")]
x0, x1, xm = 0.25, W - 0.25, 5.2
ytop, hh, rh = 4.9, 0.8, 0.97
ys = [ytop, ytop - hh] + [ytop - hh - rh * (i + 1) for i in range(4)]
for y in ys: ax.plot([x0, x1], [y, y], color=GRID, lw=0.9)
for x in (x0, xm, x1): ax.plot([x, x], [ys[-1], ys[0]], color=GRID, lw=0.9)
for i, (a, b) in enumerate(rows):
    yc = (ys[i] + ys[i + 1]) / 2
    if i == 0:
        ax.text((x0 + xm) / 2, yc, a, ha="center", va="center", fontsize=16, color=INK)
        ax.text((xm + x1) / 2, yc, b, ha="center", va="center", fontsize=16, color=INK)
    else:
        ax.text(x0 + 0.12, yc, a, ha="left", va="center", fontsize=15, color=INK)
        ax.text(xm + 0.12, yc, b, ha="left", va="center", fontsize=12.5, color=INK, linespacing=1.3)
out = HERE / "figures/paper/fig_pipeline.png"
fig.savefig(out, dpi=300, facecolor="white"); print(out, plt.rcParams["font.family"])
