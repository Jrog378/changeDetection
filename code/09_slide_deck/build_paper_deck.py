"""'Swipe' deck, reorganised by paper section (Abstract ... References); Swipe_DRAFT is kept as it was.
'Swipe' deck.  Colour comes from the project's own pixels: hue angles measured on the Maxar imagery of Fort Myers
Beach (Gulf water before h~160, surge-stained water after h~55, storm-laid sand h~80), chroma and lightness then set
for projection contrast (WCAG ratios in presentation/THEME.md).  Accent = the yellow of the building outline that is
in every image.  Colour script: BEFORE (Gulf green) -> STORM (surge brown) -> AFTER (sand) -> back to the Gulf.
Every background is the real imagery of that coast reduced to two tones of the slide colour (before image behind the
Gulf slides, after image behind the storm and result slides).
The swipe bar at the foot of each slide is the before/after slider, pulled further across with every slide.
    /Users/justin/School/.venv/bin/python presentation/build_paper_deck.py  -> Swipe_PAPER.pptx + .pdf
"""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.dml import MSO_LINE
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor

HERE = Path(__file__).resolve().parent
IMG, PIM = HERE.parent / "data/img", HERE / "img"
GULF, GULF2, TEAL, TEALPALE = "16362A", "244E3E", "4A9175", "CBE2D7"
SURGE, RUST, MAROON = "52311E", "A56138", "592421"
SAND, SAND2, INK, YELLOW, GOLD = "F4E9DC", "E4D5C1", "241E1B", "FFDC00", "CDB45C"
DMG = [TEAL, GOLD, RUST, MAROON]                      # no damage -> destroyed: Gulf hue to surge hue, light to dark
CL = ["No damage", "Minor damage", "Major damage", "Destroyed"]
FONTS = {"head": ("Avenir Next Condensed Heavy", False, "/System/Library/Fonts/Avenir Next Condensed.ttc", 8),
         "body": ("Avenir Next", False, "/System/Library/Fonts/Avenir Next.ttc", 7),
         "bold": ("Avenir Next Demi Bold", False, "/System/Library/Fonts/Avenir Next.ttc", 2),
         "ital": ("Charter Italic", False, "/System/Library/Fonts/Supplemental/Charter.ttc", 1)}
for k, (_, _, fp, i) in FONTS.items():
    pdfmetrics.registerFont(TTFont(k, fp, subfontIndex=i))
W = lambda t, f, pt: pdfmetrics.stringWidth(t, f, pt * 2)
px = lambda v: Inches(v / 144)
rgb = lambda h: RGBColor.from_string(h)
prs = Presentation()
prs.slide_width, prs.slide_height = px(1920), px(1080)
OPS, CUR, TOTAL = [], [None], 19
FG = [SAND]                                           # current text colour


def T(x, y, w, h, txt, pt=18, f="body", color=None, align="l", mid=False, track=0, lead=1.12):
    color = color or FG[0]
    paras = txt if isinstance(txt, list) else [txt]
    OPS[-1].append(("text", x, y, w, h, paras, pt, f, color, align, mid, lead))
    tb = CUR[0].shapes.add_textbox(px(x), px(y), px(w), px(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE if mid else MSO_ANCHOR.TOP
    for k, para in enumerate(paras):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        p.line_spacing = lead * 0.92
        r = p.add_run(); r.text = para
        r.font.name, r.font.bold, r.font.size = FONTS[f][0], FONTS[f][1], Pt(pt)
        r.font.italic = (f == "ital")
        if f == "ital": r.font.name = "Charter"
        r.font.color.rgb = rgb(color)
        if track: r._r.get_or_add_rPr().set("spc", str(track * 100))


def R(x, y, w, h, fill=None, line=None, lw=1.0, dash=False):
    OPS[-1].append(("rect", x, y, w, h, fill, line, lw, dash))
    sh = CUR[0].shapes.add_shape(MSO_SHAPE.RECTANGLE, px(x), px(y), px(w), px(h))
    sh.shadow.inherit = False
    if fill: sh.fill.solid(); sh.fill.fore_color.rgb = rgb(fill)
    else: sh.fill.background()
    if line:
        sh.line.color.rgb = rgb(line); sh.line.width = Pt(lw)
        if dash: sh.line.dash_style = MSO_LINE.DASH
    else: sh.line.fill.background()


def L(x1, y1, x2, y2, color=None, lw=1.0):
    color = color or FG[0]
    OPS[-1].append(("line", x1, y1, x2, y2, color, lw))
    c = CUR[0].shapes.add_connector(MSO_CONNECTOR.STRAIGHT, px(x1), px(y1), px(x2), px(y2))
    c.line.color.rgb = rgb(color); c.line.width = Pt(lw)


def O(x, y, d, fill):
    OPS[-1].append(("oval", x, y, d, fill))
    sh = CUR[0].shapes.add_shape(MSO_SHAPE.OVAL, px(x), px(y), px(d), px(d))
    sh.shadow.inherit = False
    sh.fill.solid(); sh.fill.fore_color.rgb = rgb(fill); sh.line.fill.background()


def PIC(path, x, y, w, h):
    OPS[-1].append(("img", str(path), x, y, w, h))
    CUR[0].shapes.add_picture(str(path), px(x), px(y), px(w), px(h))


def _duotone(src, dark, light, out):
    """Real imagery reduced to two tones of the slide colour (narrow lightness range so text stays readable)."""
    import cv2, numpy as np
    g = cv2.cvtColor(cv2.imread(str(PIM / src)), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    g = cv2.GaussianBlur(g, (0, 0), 1.5)
    lo, hi = np.percentile(g, [2, 98]); g = np.clip((g - lo) / (hi - lo), 0, 1)[..., None]
    d = np.array([int(dark[i:i + 2], 16) for i in (0, 2, 4)], np.float32); l = np.array([int(light[i:i + 2], 16) for i in (0, 2, 4)], np.float32)
    cv2.imwrite(str(PIM / out), cv2.cvtColor((d + (l - d) * g).astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


# background textures: Gulf slides sit on the BEFORE image, storm and result slides on the AFTER image
TEX = {GULF: ("bg_before.jpg", "112B21", "24493A", "tex_gulf.jpg"), SURGE: ("bg_after.jpg", "44281A", "653F29", "tex_surge.jpg"),
       SAND: ("bg_after.jpg", "E9DCCB", "F7EEE3", "tex_sand.jpg")}
for _src, _d, _l, _out in TEX.values():
    _duotone(_src, _d, _l, _out)


def slide(bg, fg, notes="", bar=True, tex=True):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    CUR[0] = s; OPS.append([("bg", bg)]); FG[0] = fg
    s.background.fill.solid(); s.background.fill.fore_color.rgb = rgb(bg)
    if tex and bar:
        PIC(PIM / TEX[bg][3], 0, 0, 1920, 1080)
    n = len(OPS)
    if bar:                                            # the swipe bar: after (rust) pulled across before (teal)
        xs = 96 + (1920 - 192) * n / TOTAL
        R(96, 1022, xs - 96, 6, fill=RUST); R(xs, 1022, 1824 - xs, 6, fill=TEAL)
        R(xs - 3, 1008, 6, 34, fill=YELLOW); O(xs - 13, 1012, 26, YELLOW)
        T(96, 976, 400, 30, f"{n:02d} / {TOTAL}", pt=12, f="bold", track=1)
    if notes: s.notes_slide.notes_text_frame.text = notes
    return s


def kicker(t, x=96, y=84, color=YELLOW):
    T(x, y, 1400, 36, t.upper(), pt=14, f="bold", color=color, track=2)


def head(t, x=96, y=130, w=1500, pt=46):
    T(x, y, w, 300, t.upper(), pt=pt, f="head", lead=1.0)


def outline(x, y, w, h, lw=3.0, color=YELLOW, dash=False):
    """The building-of-interest outline, reused to mark the one thing to look at."""
    R(x, y, w, h, line=color, lw=lw, dash=dash)


def pending(x, y, w, h, t):
    outline(x, y, w, h, lw=2.0, dash=True)
    T(x + 24, y + 18, w - 48, h - 36, ["PENDING"] + (t if isinstance(t, list) else [t]), pt=14, f="bold", color=(YELLOW if FG[0] == SAND else RUST), track=1, lead=1.3)


def block(x, y, w, name, sub, trained=False):
    if trained: R(x, y, w, 120, fill=YELLOW)
    else: R(x, y, w, 120, line=SAND, lw=1.75)
    T(x + 22, y + 20, w - 44, 50, name.upper(), pt=20, f="head", color=(INK if trained else SAND))
    T(x + 22, y + 70, w - 44, 40, sub, pt=13, f="bold", color=(INK if trained else SAND2))


def swipe(x, y, size, idx, gap=6):
    PIC(IMG / f"{idx}_before.png", x, y, size, size); PIC(IMG / f"{idx}_after.png", x + size + gap, y, size, size)
    R(x + size, y - 14, gap, size + 28, fill=YELLOW); O(x + size + gap / 2 - 16, y + size / 2 - 16, 32, YELLOW)


SECTIONS = ["Abstract", "Introduction", "Literature", "Data", "Methods", "Results", "Discussion", "Conclusion", "References"]


def S(bg, fg, sec, topic, notes="", kick=True):
    """A slide that belongs to one paper section: kicker 'SECTION · topic', tracker of all sections at the foot."""
    s = slide(bg, fg, notes=notes)
    on, off = (RUST, "7A6A5C") if bg == SAND else (YELLOW, SAND2)
    x = 1824
    for name in reversed(SECTIONS):
        t = name.upper(); w = W(t, "bold", 11) + 14
        x -= w
        T(x, 978, w, 30, t, pt=11, f="bold", color=(on if name == sec else off), track=1)
        x -= 22
    if kick: kicker(f"{sec} · {topic}" if topic else sec, color=on)
    return s


def table5(cols, rows, y0, hl=None, rh=82):
    """Results table on sand: model name + sub-label, then value columns."""
    for nm, x, w, al in cols:
        T(x, y0 - 44, w, 40, nm, pt=12, f="bold", align=al, track=1, lead=1.1)
    L(96, y0, 1824, y0, INK, 2.0)
    for r_, row in enumerate(rows):
        y = y0 + 8 + r_ * rh
        if r_ == hl: R(96, y, 1728, rh - 4, fill=SAND2)
        T(112, y + 8, 560, 36, row[0], pt=19, f="bold")
        T(112, y + 44, 560, 30, row[1], pt=12, f="ital")
        for (nm, x, w, al), v in zip(cols[1:], row[2:]):
            T(x, y, w, rh - 4, v, pt=(22 if len(v) < 8 else 15), f="head", align="c", mid=True)
        L(96, y + rh - 2, 1824, y + rh - 2, SAND2, 1.5)


# 1 title ------------------------------------------------------------------------------------------------------------
slide(GULF, SAND, bar=False, notes="Title. Left is Fort Myers Beach in January 2022, right is the same coast two days after Hurricane Ian. The deck follows the paper: abstract, introduction, literature, data, methods, results, discussion, conclusion, references.")
PIC(PIM / "cover_before.jpg", 0, 0, 960, 1080); PIC(PIM / "cover_after.jpg", 960, 0, 960, 1080)
R(957, 0, 6, 1080, fill=YELLOW); O(936, 500, 48, YELLOW)
R(0, 610, 900, 470, fill=GULF)
kicker("GGS 662 · Agentic GeoAI", x=72, y=646)
T(72, 694, 820, 120, "READING THE STORM", pt=41, f="head", lead=1.0)
T(72, 816, 780, 160, "Teaching a language model to read hurricane building damage from before and after satellite images", pt=18, f="ital", lead=1.2)
T(72, 1000, 800, 40, "Justin Rogers · George Mason University · December 2026", pt=13, f="bold", track=1)
R(72, 40, 380, 50, fill=GULF); T(72, 40, 380, 50, "BEFORE · 2022-01-21", pt=12, f="bold", align="c", mid=True, track=1)
R(1468, 40, 380, 50, fill=SURGE); T(1468, 40, 380, 50, "AFTER · 2022-09-30", pt=12, f="bold", align="c", mid=True, track=1)

# 2 abstract ---------------------------------------------------------------------------------------------------------
S(GULF, SAND, "Abstract", "", notes="The whole talk on one slide. Numbers are four-class macro-F1 on held-out areas. TFD is one area of 282 houses; all three areas are 1,077 houses.")
head("The whole study in five lines.")
ABS = [("Question", "Can a vision-language model learn to classify hurricane building damage from before and after satellite images as well as DINOv2 features + a linear classifier?"),
       ("Data", "1,077 surveyed houses on Fort Myers Beach after Hurricane Ian: CRASAR-U-DROIDs labels on Maxar imagery, four damage classes, three areas held out in turn."),
       ("Methods", "DINOv2 ViT-L and ViT-g, frozen and fine-tuned. Gemma 4 12B on raw pixels (A) or DINOv2 features (B). Gemma 4 31B with its own vision encoder (C). A Gemma co-scientist agent."),
       ("Results", "Untrained Gemma: 0.05 macro-F1. Trained Gemma 31B: 0.683 on one area, 0.388 on all three. DINOv2 features + a linear classifier: 0.652 on that area, 0.636 on all three."),
       ("Conclusion", "Language models can learn to read damage, but not yet reliably in a new area.")]
for k, (lab, txt) in enumerate(ABS):
    y = 280 + k * 132
    T(96, y + 4, 300, 40, lab.upper(), pt=15, f="bold", color=YELLOW, track=2)
    T(400, y, 1420, 120, txt, pt=16, lead=1.2)
    if k < 4: L(96, y + 118, 1824, y + 118, GULF2, 2.0)

# 3 introduction -----------------------------------------------------------------------------------------------------
S(GULF, SAND, "Introduction", "the question", notes="The task. Two images of one house, the model answers with one of four words. We judge it only on houses from an area it never trained on, against DINOv2 features + a linear classifier.")
PIC(PIM / "tall_before.jpg", 1200, 0, 720, 1080)
R(1200, 960, 720, 120, fill=GULF)
for _op in [o for o in OPS[-1] if o[0] == "text" and o[2] == 978]: OPS[-1].append(_op)
for _sh in [s_ for s_ in CUR[0].shapes if s_.top == px(978)]: CUR[0].shapes._spTree.append(_sh._element)   # tracker above the photo in the .pptx too
outline(1200 + 250, 380, 210, 150)
head("Can a language model learn to read hurricane damage from two images?", w=1060, pt=38)
T(96, 440, 1000, 40, "It must answer with one of four words:", pt=20)
for k, c in enumerate(CL):
    R(96, 516 + k * 78, 46, 46, fill=DMG[k], line=SAND, lw=1.0)
    T(166, 510 + k * 78, 600, 60, c.upper(), pt=30, f="head")
T(620, 522, 520, 300, ["Judged only on houses from an area it never trained on.", "", "Compared with DINOv2 features + a linear classifier, same houses.", "", "Untrained, then trained."], pt=17, f="ital", lead=1.25)

# 4 literature -------------------------------------------------------------------------------------------------------
S(GULF, SAND, "Literature", "what is known", notes="Five strands. Damage mapping: the Joint Damage Scale from xBD, and the known problem that models trained on one disaster fall short on a new one. Foundation encoders: DINOv2 and DINOv3 features work frozen. Vision-language models for Earth observation: GeoChat and TEOChat are instruction-tuned; GPT-4V does poorly on xBD damage classes. How VLMs see: LLaVA trains the projector first; Cambrian-1 shows the vision encoder matters; EVE shows encoder-free models need vast data. Agents for science: the AI Scientist and Co-Scientist. Full review in literature_review.pdf.")
head("What is known, and what we test.")
LIT = [("Damage mapping", "Four-level Joint Damage Scale. Models trained on one disaster often fall short on the next.", "Gupta et al. 2019 · Benson & Ecker 2020"),
       ("Foundation encoders", "Self-supervised DINOv2 and DINOv3 features work frozen, with only a linear layer.", "Oquab et al. 2023 · Siméoni et al. 2025"),
       ("VLMs in remote sensing", "Instruction-tuned remote-sensing VLMs exist; GPT-4V does poorly on damage classes.", "Kuckreja et al. 2023 · Irvin et al. 2024 · Zhang & Wang 2024"),
       ("How VLMs see", "Projector first; the vision encoder matters; encoder-free models need vast data.", "Liu et al. 2023a · Tong et al. 2024b · Diao et al. 2024"),
       ("Agents for science", "Language-model agents that propose and test hypotheses.", "Lu et al. 2024 · Gottweis et al. 2026")]
for k, (a_, b_, c_) in enumerate(LIT):
    y = 290 + k * 104
    T(96, y, 520, 90, a_.upper(), pt=21, f="head", lead=1.05)
    T(640, y + 2, 720, 90, b_, pt=16, lead=1.2)
    T(1400, y + 4, 424, 90, c_, pt=13, f="ital", color=TEALPALE, lead=1.2)
    L(96, y + 94, 1824, y + 94, GULF2, 2.0)
outline(96, 828, 1728, 96, lw=2.5)
T(124, 828, 1680, 96, "WE TEST: open VLMs, untrained and trained three ways, against DINOv2 features + a linear classifier on the same houses and the same held-out areas.", pt=16, f="bold", color=YELLOW, mid=True, lead=1.2)

# 5 data -------------------------------------------------------------------------------------------------------------
S(GULF, SAND, "Data", "study area and labels", notes="About a thousand labelled houses and only 34 show major damage. Bars are to scale. Three areas rotate as train and test; the fourth, DIRT, is sealed and read once at the end.")
head("Maxar imagery (0.3 m GSD) and CRASAR-U-DROIDs labels", w=1500)
cnt = [603, 352, 34, 88]
for k, c in enumerate(CL):
    y = 420 + k * 104
    T(96, y + 8, 330, 60, c.upper(), pt=22, f="head")
    wbar = cnt[k] / 603 * 900
    R(440, y, wbar, 64, fill=DMG[k], line=SAND, lw=0.75)
    T(440 + wbar + 22, y - 2, 300, 70, f"{cnt[k]}", pt=34, f="head", color=(YELLOW if k == 2 else SAND))
outline(424, 420 + 2 * 104 - 14, 250, 92)
T(1500, 420, 330, 400, ["BOONE", "LCSO", "TFD"], pt=27, f="head", lead=1.1)
T(1500, 650, 330, 120, "Train on two areas, test on the third, rotate.", pt=16, f="ital", lead=1.2)
T(1500, 762, 330, 60, "DIRT", pt=27, f="head", color=TEAL)
T(1500, 826, 330, 120, "439 houses, sealed. Opened once, at the end.", pt=16, f="ital", lead=1.2)
T(96, 870, 1350, 70, "Labels: CRASAR-U-DROIDs (Manzini et al. 2024). Imagery: Maxar Open Data, 21 January and 30 September 2022. Fort Myers Beach, 1,077 houses in three areas.", pt=14, lead=1.2)

# 7 methods: DINOv2 --------------------------------------------------------------------------------------------------
S(SURGE, SAND, "Methods", "DINOv2 + linear classifier", notes="How the DINOv2 classifier detects change. The same DINOv2 reads the before and the after image. Its patch features inside the building outline are averaged, one vector per date; the change is after minus before. The three vectors go into a linear layer. Two encoder sizes: ViT-L/14, 303 million parameters, and ViT-g/14, 1.13 billion. Two ways to train: frozen with only the linear layer (linear probe), or the linear layer first and then the whole encoder (LP-FT). Extra input layers were tested as additions: building counts, Sentinel-1 SAR, roads and clouds. DINOv2 outputs features, not labels; the linear layer is what answers.")
head("DINOv2 reads both dates. The change is after minus before.", w=1720, pt=44)
swipe(96, 400, 150, 1500)
T(96, 566, 306, 30, "BEFORE | AFTER", pt=11, f="bold", track=1)
xs_ = [(452, 290, "DINOv2", "both dates", 0), (774, 290, "Pool", "inside the outline", 0), (1096, 330, "3 vectors", "before · after · change", 0), (1458, 366, "Linear layer", "trained: gives the label", 1)]
L(406, 475, 448, 475, YELLOW, 3.0)
for k, (x, w, nm, sub, tr) in enumerate(xs_):
    block(x, 415, w, nm, sub, bool(tr))
    if k < 3: L(x + w + 4, 475, x + w + 28, 475, YELLOW, 3.0)
T(1458, 552, 366, 30, "YELLOW = TRAINED", pt=12, f="bold", color=YELLOW, track=1)
T(96, 640, 1720, 230, ["Encoders: ViT-L/14 (303 million parameters) and ViT-g/14 (1.1 billion).", "Training: linear probe (encoder frozen), or LP-FT (probe first, then the whole encoder).", "Added inputs tested: building counts, SAR, roads, clouds."], pt=18, lead=1.35)
T(96, 890, 1720, 40, "DINOv2 outputs features, not labels: the linear layer is what answers. DINOv3 ViT-L was run the same way for comparison.", pt=15, f="ital")

# 8 methods: three versions ------------------------------------------------------------------------------------------
S(SURGE, SAND, "Methods", "three language-model versions", notes="Version A: Gemma 4 12B reads raw image patches through its own patch projection; the trained run trains only that projection. Version B: DINOv2 does the seeing, a 37 million parameter projector translates its features into Gemma's input, Gemma stays frozen. Version C: Gemma 4 31B reads the images through its own 27-layer vision encoder; LoRA adapters are trained on the vision side, the language model is frozen. Untrained means the same pipeline before any training. The answer is the class word Gemma rates most likely after {\"label\": \". The language model stays frozen in every version.")
head("Three ways to give Gemma eyes.")
LANES = (("A", 340, 372, [("Image pair", "before | after", 0), ("Projection", "its own · trained", 1), ("Gemma 4 12B", "frozen", 0), ("Answer", "one of four words", 0)]),
         ("B", 510, 290, [("Image pair", "before | after", 0), ("DINOv2", "ViT-L/14 · frozen", 0), ("Projector", "37 M · trained", 1), ("Gemma 4 12B", "frozen", 0), ("Answer", "one of four words", 0)]),
         ("C", 680, 372, [("Image pair", "before | after", 0), ("Vision encoder", "Gemma 31B’s own · LoRA", 1), ("Gemma 4 31B", "frozen · 4-bit", 0), ("Answer", "one of four words", 0)]))
for lane, y, wv, bl in LANES:
    T(96, y + 36, 100, 60, lane, pt=32, f="head", color=YELLOW)
    x = 220
    for k, (nm, sub, tr) in enumerate(bl):
        block(x, y, wv, nm, sub, bool(tr))
        if k < len(bl) - 1: L(x + wv + 4, y + 60, x + wv + 28, y + 60, YELLOW, 3.0)
        x += wv + 32
T(220, 840, 1600, 110, "YELLOW = TRAINED. Untrained = the same pipeline before training. Gemma’s language model stays frozen in every version. Gemma 4: Gemma Team 2026. LoRA: Hu et al. 2021.", pt=15, f="ital", lead=1.25)

# 9 methods: evaluation ----------------------------------------------------------------------------------------------
S(SURGE, SAND, "Methods", "evaluation", notes="Leave one area out: every house is scored by a model that never saw its area. Two scores: four-class macro-F1, where each class counts equally so the rare major class matters, and damaged versus not damaged. Intervals: paired bootstrap over houses, 2,000 resamples, seed 662, on the difference from the DINOv2 ViT-L probe. Every run was logged in the plan before it ran; comparisons added afterwards are marked post hoc. DIRT stays sealed.")
head("Every house is judged by a model that never saw its area.", w=1720, pt=44)
EV = [("Leave one area out", "Train on two of Boone, LCSO and TFD; test on the third; rotate. 1,077 held-out predictions."),
      ("Two scores", "Four-class macro-F1: each class counts equally. And damaged (minor, major, destroyed) versus not damaged."),
      ("Paired bootstrap", "2,000 resamples of houses: a 95% interval on each model’s difference from the DINOv2 probe."),
      ("Plan first, test sealed", "Each run logged in the plan before it ran; later comparisons marked post hoc. DIRT (439 houses) is read once.")]
for k, (a_, b_) in enumerate(EV):
    x, y = 96 + (k % 2) * 880, 370 + (k // 2) * 270
    outline(x, y, 830, 230, lw=2.0, color=(YELLOW if k == 0 else SAND2))
    T(x + 32, y + 26, 770, 50, a_.upper(), pt=26, f="head", color=(YELLOW if k == 0 else SAND))
    T(x + 32, y + 90, 770, 130, b_, pt=16, lead=1.25)

# 10 results: four classes -------------------------------------------------------------------------------------------
S(SAND, INK, "Results", "four damage classes", notes="Four-class macro-F1. For DINOv2, untrained means the frozen encoder with a trained linear layer: it cannot answer without one. Untrained Gemma calls nearly every house destroyed, about 0.05. Trained, Gemma 31B (Version C) scores 0.683 on TFD, a tie with the DINOv2 arms, but 0.388 across all three areas, significantly below the probe. Version B scores 0.510 across all areas. ViT-g, 3.7 times the size of ViT-L, scores the same. Last column: trained model minus the DINOv2 ViT-L probe (0.636), all 1,077 houses, paired bootstrap 95% interval. Version A was run on TFD only.")
head("Trained, Gemma 31B ties DINOv2 + a classifier on TFD and scores lower pooled.", w=1720, pt=40)
T(660, 358, 360, 30, "ONE AREA · TFD · 282", pt=11, f="bold", color=RUST, align="c", track=1)
T(1020, 358, 360, 30, "ALL AREAS · 1,077", pt=11, f="bold", color=RUST, align="c", track=1)
cols = [("MODEL", 96, 560, "l"), ("UNTRAINED", 660, 180, "c"), ("TRAINED", 840, 180, "c"), ("UNTRAINED", 1020, 180, "c"), ("TRAINED", 1200, 180, "c"), ("TRAINED MINUS PROBE, ALL", 1400, 424, "c")]
rows = [("DINOv2 ViT-L + classifier", "frozen + building counts, then LP-FT with SAR", "0.652", "0.671", "0.636", "0.634", "−0.002 [−0.054, +0.050]"),
        ("DINOv2 ViT-g + classifier", "frozen + building counts, then LP-FT", "0.625", "0.650", "0.637", "0.628", "−0.008 [−0.058, +0.039]"),
        ("A · Gemma 4 12B, raw pixels", "trained: patch projection only", "0.047", "0.235", "–", "–", "one area"),
        ("B · Gemma 4 12B + DINOv2", "trained: projector", "0.047", "0.570", "–", "0.510", "−0.126 [−0.179, −0.073]"),
        ("C · Gemma 4 31B", "trained: LoRA on its vision encoder", "0.065", "0.683", "0.045", "0.388", "−0.248 [−0.300, −0.198]")]
table5(cols, rows, 436, hl=4)
T(96, 870, 1728, 70, "Four-class macro-F1. DINOv2 “untrained” = frozen encoder + trained linear layer: it cannot answer without one. – = not run. 95% interval: paired bootstrap, 2,000 resamples.", pt=13, f="ital", lead=1.2)

# 11 results: damaged vs not -----------------------------------------------------------------------------------------
S(SAND, INK, "Results", "damaged versus not damaged", notes="Macro-F1 over two classes: damaged (minor, major or destroyed) and not damaged. Untrained Gemma calls every house damaged, which scores 0 on the not-damaged class, so 0.35. AUC: does the model give damaged houses higher damage probability, all 1,077 houses. Frozen ViT-g ranks damaged houses better than the ViT-L probe: 0.828 against 0.787, difference +0.040 [+0.022, +0.058]. This binary comparison was added after the plan, so it is exploratory.")
head("Damaged or not: Gemma 31B scores highest on TFD, ViT-g on all three.", w=1720, pt=40)
T(660, 358, 360, 30, "ONE AREA · TFD · 282", pt=11, f="bold", color=RUST, align="c", track=1)
T(1020, 358, 360, 30, "ALL AREAS · 1,077", pt=11, f="bold", color=RUST, align="c", track=1)
cols = [("MODEL", 96, 560, "l"), ("UNTRAINED", 660, 180, "c"), ("TRAINED", 840, 180, "c"), ("UNTRAINED", 1020, 180, "c"), ("TRAINED", 1200, 180, "c"), ("AUC, ALL: UNTRAINED / TRAINED", 1400, 424, "c")]
rows = [("DINOv2 ViT-L + classifier", "frozen + building counts, then LP-FT with SAR", "0.734", "0.727", "0.715", "0.720", "0.787 / 0.797"),
        ("DINOv2 ViT-g + classifier", "frozen + building counts, then LP-FT", "0.748", "0.737", "0.733", "0.728", "0.828 / 0.812"),
        ("A · Gemma 4 12B, raw pixels", "trained: patch projection only", "0.347", "0.438", "–", "–", "one area"),
        ("B · Gemma 4 12B + DINOv2", "trained: projector", "0.347", "0.713", "–", "0.642", "– / 0.726"),
        ("C · Gemma 4 31B", "trained: LoRA on its vision encoder", "0.347", "0.776", "0.306", "0.671", "0.690 / 0.745")]
table5(cols, rows, 436, hl=1)
T(96, 870, 1728, 70, "Two-class macro-F1; damaged = minor, major or destroyed. Untrained Gemma calls every house damaged (0.347). ViT-g AUC 0.828 vs ViT-L 0.787: +0.040 [+0.022, +0.058]. Added after the plan: exploratory.", pt=13, f="ital", lead=1.2)

# 12 results: Version C by area --------------------------------------------------------------------------------------
S(SAND, INK, "Results", "Version C by area", notes="Version C trained, confusion matrices. Rows: what the survey says; columns: what Version C answered. On TFD it reads every class, 200 of 282 right. On LCSO it never answers minor and finds 11 of 55 destroyed houses. LCSO's fold had the smallest training set (687 rows) and its training was unstable early. Boone: 0.533. DINOv2 probe by area: Boone 0.411, LCSO 0.623, TFD 0.652. One seed; why LCSO scored lower is not yet established.")
head("Version C reads TFD well. On LCSO it never says minor.", w=1720, pt=44)


def matrix(x, y, cell, M_, title, who):
    T(x, y - 126, 4 * cell + 200, 36, title, pt=15, f="head")
    T(x + 190, y - 82, 4 * cell, 30, who, pt=11, f="bold", color=RUST, align="c", track=1)
    T(x, y - 44, 190, 36, "SURVEY SAYS", pt=10, f="bold", color=RUST, track=1)
    RAMP = ["F4E9DC", "CBE2D7", "8FC0AC", "4A9175", "244E3E"]
    for k, c in enumerate(("NONE", "MINOR", "MAJOR", "DESTR.")):
        T(x + 190 + k * cell, y - 44, cell, 36, c, pt=12, f="bold", align="c", track=1)
        R(x + 190 + k * cell + 8, y - 8, cell - 16, 6, fill=DMG[k])
        T(x, y + k * cell, 150, cell, c, pt=12, f="bold", mid=True, track=1)
        R(x + 168, y + k * cell + 8, 6, cell - 16, fill=DMG[k])
    for i in range(4):
        for j in range(4):
            cx, cy = x + 190 + j * cell, y + i * cell
            v = M_[i][j]; frac = v / max(M_[i])
            lvl = 0 if v == 0 else 1 + min(3, int(frac * 3.999))
            R(cx + 3, cy + 3, cell - 6, cell - 6, fill=RAMP[lvl])
            T(cx, cy, cell, cell, str(v), pt=24, f="head", color=(SAND if lvl >= 3 else INK), align="c", mid=True)
            if i == j: outline(cx + 3, cy + 3, cell - 6, cell - 6, lw=2.5, color=YELLOW)


matrix(96, 500, 100, [[104, 25, 3, 0], [34, 64, 9, 0], [1, 4, 8, 1], [0, 3, 2, 24]], "TFD · 282 HOUSES · MACRO-F1 0.683", "VERSION C ANSWERED")
matrix(1020, 500, 100, [[123, 0, 88, 26], [88, 0, 88, 24], [8, 0, 4, 5], [20, 0, 24, 11]], "LCSO · 509 HOUSES · MACRO-F1 0.184", "VERSION C ANSWERED")
T(96, 912, 1728, 40, "Yellow outline = correct. Boone: 0.533. DINOv2 probe: Boone 0.411, LCSO 0.623, TFD 0.652. One seed.", pt=14, f="ital")

# 6 data: classes ----------------------------------------------------------------------------------------------------
S(GULF, SAND, "Results", "why the classes get confused", notes="Back to the four classes, now that we have seen where the models confuse them. The four classes are the Joint Damage Scale from xBD (Gupta et al. 2019), which CRASAR-U-DROIDs uses. Each pair is before on the left, after on the right. The example houses were picked by a rule, not by eye: for each class, the development house the DINOv2 probe is most confident about. Minor is the hard one at 0.3 m per pixel.")
head("Neighbouring classes look alike.", w=1720, pt=44)
DEF = ["Undisturbed. No sign of water, structural or roof damage.", "Roof elements missing, visible cracks, or water around the structure.", "Partial wall or roof collapse, or surrounded by water or mud.", "Completely collapsed, covered by water or mud, or no longer there."]
for k, (c, idx_, n_) in enumerate(zip(CL, (182, 194, 899, 1500), (603, 352, 34, 88))):
    x = 96 + k * 440
    R(x, 330, 408, 62, fill=DMG[k])
    T(x + 16, 330, 380, 62, c.upper(), pt=22, f="head", color=(INK if k == 1 else SAND), mid=True)
    swipe(x, 416, 201, idx_)
    T(x, 640, 408, 150, DEF[k], pt=15, lead=1.25)
T(96, 912, 1720, 36, "Joint Damage Scale (Gupta et al. 2019), as labelled in CRASAR-U-DROIDs. Each pair: before, then after.", pt=14, f="ital")

# 14 results: one house ----------------------------------------------------------------------------------------------
S(SAND, INK, "Results", "one held-out house", notes="One held-out house, number 1306 in TFD. The ground survey says destroyed; Version B says destroyed with probability 0.96. Below it, house 1398, chosen by a rule fixed in advance: the minor-damage house Version B is most confident is undamaged. The DINOv2 probe makes the same call with the same confidence. The labels were made from drone imagery, so some minor damage may not be visible at 0.3 m.")
head("House 1306: the survey says destroyed. So does Version B.", w=1700, pt=42)
swipe(96, 400, 440, 1306)
T(96, 856, 440, 36, "BEFORE · 2022-01-21", pt=12, f="bold", track=1); T(542, 856, 440, 36, "AFTER · 2022-09-30", pt=12, f="bold", track=1)
T(1080, 400, 740, 36, "VERSION B’S ANSWER (PROBABILITY)", pt=12, f="bold", track=1)
for k, (c, p_) in enumerate(zip(CL, (0.01, 0.00, 0.03, 0.96))):
    y = 452 + k * 84
    T(1080, y + 6, 300, 50, c.upper(), pt=20, f="head")
    R(1380, y, 440, 56, line=SAND2, lw=1.5); R(1380, y, max(4, p_ * 440), 56, fill=DMG[k])
    T(1380, y, (p_ * 440 - 14 if p_ > 0.5 else 432), 56, f"{p_:.2f}", pt=18, f="bold", color=(SAND if p_ > 0.5 else INK), align="r", mid=True)
outline(1064, 452 + 3 * 84 - 12, 772, 80, lw=3.0, color=RUST)
swipe(1080, 800, 140, 1398, gap=4)
T(1390, 796, 440, 36, "HOUSE 1398 · A MISS", pt=12, f="bold", color=RUST, track=1)
T(1390, 834, 440, 110, ["Survey: minor damage.", "Version B: no damage, 0.97.", "DINOv2 probe: no damage, 0.97."], pt=14, lead=1.25)
T(96, 898, 960, 36, "Severe vs no damage AUC, 1,077 houses: Version B 0.935, DINOv2 + classifier 0.954.", pt=13, f="ital")

# 15 results: agent --------------------------------------------------------------------------------------------------
S(GULF, SAND, "Results", "the co-scientist agent", notes="A Gemma 31B agent studies the DINOv2 model's errors, proposes a hypothesis, a critic pass challenges it, I approve or reject, and code runs the test and checks every number Gemma quotes. Six cycles. The critic passed all six; I rejected three, later rerun as replications. No hypothesis gave a significant gain. Zero quoted numbers failed the check.")
head("Gemma proposes why DINOv2 + a classifier makes errors. Code checks it.", w=1720, pt=42)
steps = [("Observe", "the classifier’s errors", 1), ("Propose", "Gemma’s hypothesis", 1), ("Critique", "Gemma objects", 1), ("Gate", "human approves", 0), ("Test", "code refits", 0), ("Check", "numbers verified", 0)]
for k, (nm, sub, g) in enumerate(steps):
    x = 96 + k * 292
    if g: R(x, 400, 264, 120, fill=YELLOW)
    else: R(x, 400, 264, 120, line=SAND, lw=1.75)
    T(x + 20, 416, 230, 50, nm.upper(), pt=24, f="head", color=(INK if g else SAND))
    T(x + 20, 470, 236, 40, sub, pt=12, f="bold", color=(INK if g else SAND2))
    if k < 5: L(x + 266, 460, x + 290, 460, YELLOW, 3.0)
T(96, 536, 600, 30, "YELLOW = DONE BY GEMMA", pt=12, f="bold", color=YELLOW, track=1)
T(96, 620, 1720, 260, ["Hypothesis cycles: 6, on building size, clouds, flood zone, elevation and SAR.", "Significant gains: none. The best was +0.048 macro-F1, inside the noise.", "Numbers Gemma quoted that failed the code check: none."], pt=18, lead=1.35)

# 16 results: asking Gemma -------------------------------------------------------------------------------------------
S(GULF, SAND, "Results", "asking the agent", notes="Three questions put to Gemma 31B, with its answers shortened but every number as it gave it. Gemma gets general tools only: a table of Version B's readings, a Python sandbox, the Census geocoder, OpenStreetMap roads and the images. Code checked every number it quoted against its own tool output: 30 numbers over these three answers, none missing. These are Version B's readings on the 1,077 surveyed houses, not survey labels. The north-south answer is a null result and Gemma reported it as one.")
head("We ask in plain words. Gemma picks the tools and does the analysis.", w=1700, pt=42)
QA = [("Which streets have the highest share of houses read as major damage or destroyed?",
       ["Dakota Ave: 6 of 11 (55%)", "Estero Blvd: 57 of 121 (47%)", "Jefferson St: 10 of 25 (40%)"], "4 TOOL CALLS · 14 NUMBERS CHECKED"),
      ("Are larger houses more or less likely to be read as major damage or destroyed?",
       ["Smaller houses, more often.", "Under 171 m²: 59 (22.3%)", "171–285 m²: 47 (8.6%)", "Over 285 m²: 31 (11.7%)"], "6 TOOL CALLS · 10 NUMBERS CHECKED"),
      ("Is the share read as destroyed higher at the north end or the south end?",
       ["Almost identical.", "North: 46 of 538 (8.55%)", "South: 46 of 539 (8.53%)"], "3 TOOL CALLS · 6 NUMBERS CHECKED")]
for k, (q, ans, foot_) in enumerate(QA):
    x = 96 + k * 590
    T(x, 392, 540, 30, "WE ASKED", pt=12, f="bold", color=YELLOW, track=1)
    T(x, 428, 530, 130, q, pt=15, f="ital", lead=1.2)
    R(x, 566, 540, 300, fill=YELLOW)
    T(x + 24, 582, 500, 30, "GEMMA 31B ANSWERED", pt=12, f="bold", color=INK, track=1)
    T(x + 24, 620, 500, 190, ans, pt=15, f="bold", color=INK, lead=1.25)
    T(x + 24, 822, 500, 30, foot_, pt=11, f="bold", color=INK, track=1)
T(96, 890, 1720, 40, "Answers shortened; every number is Gemma’s. Readings are Version B’s on 1,077 surveyed houses, not survey labels.", pt=15, f="ital")

# 17 discussion ------------------------------------------------------------------------------------------------------
S(GULF, SAND, "Discussion", "how this fits what is known", notes="Each result has a precedent. Zhang and Wang: GPT-4V does poorly on damage classes in xBD. EVE: encoder-free models converge slowly and needed tens of millions of samples. Benson and Ecker: in-distribution scores do not predict performance on a new disaster, as with Version C on LCSO. Tong et al.: vision-only self-supervised features such as DINOv2 keep detail that CLIP-style encoders miss.")
head("Each result has a precedent.")
lit = [("Untrained Gemma calls everything damaged", "GPT-4V does poorly on xBD damage classes", "Zhang & Wang 2024"),
       ("Raw-pixel Gemma 12B learned little (0.235)", "Encoder-free models converge slowly; one needed ~35 M samples", "Diao et al. 2024 · EVE"),
       ("Version C scores lower on LCSO", "Scores on one disaster do not predict the next", "Benson & Ecker 2020"),
       ("DINOv2 + a linear classifier was steadiest across areas", "Self-supervised vision features keep detail CLIP-style encoders miss", "Tong et al. 2024a")]
T(96, 300, 500, 36, "WE SAW", pt=12, f="bold", color=YELLOW, track=1); T(760, 300, 600, 36, "THE LITERATURE REPORTS", pt=12, f="bold", color=YELLOW, track=1)
for k, (a_, b_, c_) in enumerate(lit):
    y = 350 + k * 112
    T(96, y, 620, 100, a_.upper(), pt=21, f="head", lead=1.05)
    T(760, y + 2, 640, 100, b_, pt=17, lead=1.2)
    T(1440, y + 4, 384, 80, c_, pt=14, f="ital", color=TEALPALE)
    L(96, y + 100, 1824, y + 100, GULF2, 2.0)

# 18 discussion: limits and future work ------------------------------------------------------------------------------
S(GULF, SAND, "Discussion", "limits and future work", kick=False, notes="What is not yet known. DIRT is read once, after the arms are final. Why Version C scores lower on LCSO is open: more seeds and more training houses would separate unstable training from a real area shift. Version B on the ViT-g features is ready to run. GRPO is reinforcement learning with the class as a checkable reward, so Gemma learns its own reasoning. Labels were made on drone imagery, so some labelled damage may not be visible at satellite resolution.")
PIC(PIM / "wide_after.jpg", 0, 0, 1920, 300)
R(0, 300, 1920, 8, fill=YELLOW)
kicker("Discussion · limits and future work", y=340)
head("Limitations and future work", y=382, w=1720, pt=38)
_dy = -76
T(96, 596 + _dy, 500, 36, "FUTURE WORK", pt=12, f="bold", color=YELLOW, track=1)
for k, t in enumerate(["One read of the sealed DIRT area", "Improve Version C on LCSO: more seeds", "Version B on ViT-g features", "GRPO: reward the right class"]):
    outline(96, 646 + _dy + k * 64, 34, 34, lw=2.5)
    T(150, 640 + _dy + k * 64, 800, 50, t, pt=17)
T(1000, 596 + _dy, 500, 36, "LIMITS", pt=12, f="bold", color=YELLOW, track=1)
T(1000, 640 + _dy, 824, 320, ["One storm, one island, 34 major-damage houses.", "Drone-made labels: some damage invisible at 0.3 m.", "One seed per Gemma run; 4-bit Gemma on one Mac.", "Damaged vs not damaged comparisons added post hoc."], pt=16, lead=1.3)

# 19 conclusion ------------------------------------------------------------------------------------------------------
S(GULF, SAND, "Conclusion", "", notes="Five findings. Untrained, Gemma does not read damage. Trained, Gemma 31B learns on one area and ties DINOv2 + a linear classifier there. Across areas it is uneven: it beats DINOv2 + a linear classifier on Boone and TFD but scores lower on LCSO, so its pooled score is lower. Bigger encoders do not change the four-class score; ViT-g ranks damaged houses somewhat better. The agent's numbers can be trusted because code checks them, but none of its six hypotheses gave a significant gain.")
head("What we found.")
CON = [("Untrained, Gemma reads no damage: it calls nearly every house destroyed (macro-F1 0.05).", 0),
       ("Trained, Gemma 31B learns: 0.683 on TFD, tied with DINOv2 + a linear classifier.", 1),
       ("It is uneven across areas: Boone 0.533 and TFD 0.683, but LCSO 0.184; pooled 0.388 against 0.636 for DINOv2 + a linear classifier.", 1),
       ("Bigger encoders add nothing on four classes (ViT-g 0.637, DINOv3 0.631); ViT-g ranks damaged houses better.", 0),
       ("The agent’s numbers are all checked by code; none of its six hypotheses gave a significant gain.", 0)]
for k, (t, em) in enumerate(CON):
    y = 286 + k * 128
    T(150, y + 4, 60, 50, f"{k + 1}.", pt=19, f="bold")
    T(230, y + 4, 1590, 100, t, pt=19, f=("bold" if em else "body"), lead=1.15)
    if k < 4: L(230, y + 114, 1824, y + 114, GULF2, 2.0)

# 20 references ------------------------------------------------------------------------------------------------------
S(GULF, SAND, "References", "", notes="References cited on the slides, shortened with et al. Full APA entries, with arXiv links, in literature_review.pdf.")
head("References.")
REFS = ["Benson, V., & Ecker, A. (2020). Assessing out-of-domain generalization for robust building damage detection. arXiv:2011.10328.",
        "Diao, H., et al. (2024). Unveiling encoder-free vision-language models. arXiv:2406.11832.",
        "Gemma Team. (2026). Gemma 4 technical report. arXiv:2607.02770.",
        "Gottweis, J., et al. (2026). Accelerating scientific discovery with Co-Scientist. Nature, 655(8122), 487–496.",
        "Gupta, R., et al. (2019). xBD: A dataset for assessing building damage from satellite imagery. arXiv:1911.09296.",
        "Hu, E. J., et al. (2021). LoRA: Low-rank adaptation of large language models. arXiv:2106.09685.",
        "Irvin, J. A., et al. (2024). TEOChat: A large vision-language assistant for temporal Earth observation data. arXiv:2410.06234.",
        "Kuckreja, K., et al. (2023). GeoChat: Grounded large vision-language model for remote sensing. arXiv:2311.15826.",
        "Liu, H., Li, C., Wu, Q., & Lee, Y. J. (2023a). Visual instruction tuning. arXiv:2304.08485.",
        "Lu, C., et al. (2024). The AI Scientist: Towards fully automated open-ended scientific discovery. arXiv:2408.06292.",
        "Manzini, T., et al. (2024). CRASAR-U-DROIDs: A large scale benchmark dataset for building alignment and damage assessment in georectified sUAS imagery. arXiv:2407.17673.",
        "Oquab, M., et al. (2023). DINOv2: Learning robust visual features without supervision. arXiv:2304.07193.",
        "Siméoni, O., et al. (2025). DINOv3. arXiv:2508.10104.",
        "Tong, S., et al. (2024a). Eyes wide shut? Exploring the visual shortcomings of multimodal LLMs. arXiv:2401.06209.",
        "Tong, S., et al. (2024b). Cambrian-1: A fully open, vision-centric exploration of multimodal LLMs. arXiv:2406.16860.",
        "Zhang, C., & Wang, S. (2024). Good at captioning, bad at counting: Benchmarking GPT-4V on Earth observation data. arXiv:2401.17600."]
def _nlines(t, w, fs):
    n, cur = 1, ""
    for wd in t.split(" "):
        s_ = (cur + " " + wd).strip()
        if cur and pdfmetrics.stringWidth(s_, "body", fs) > w: n += 1; cur = wd
        else: cur = s_
    return n


ys = {0: 270, 8: 270}
for k, r in enumerate(REFS):
    col = 0 if k < 8 else 8; x = 96 if col == 0 else 980
    h_ = _nlines(r, 844, 24) * 24 * 1.2 * 1.15
    T(x, ys[col], 844, h_, r, pt=12, lead=1.15)
    ys[col] += h_ + 16
T(96, 940, 1700, 30, "Full APA entries with links: literature_review.pdf", pt=12, f="ital", color=TEALPALE)

assert len(OPS) == TOTAL, len(OPS)
prs.save(HERE / "Swipe_PAPER.pptx")
c = canvas.Canvas(str(HERE / "Swipe_PAPER.pdf"), pagesize=(1920, 1080))
Y = lambda v: 1080 - v
for ops in OPS:
    for op in ops:
        if op[0] == "bg":
            c.setFillColor(HexColor("#" + op[1])); c.rect(0, 0, 1920, 1080, stroke=0, fill=1)
        elif op[0] == "rect":
            _, x, y, w, h, fill, line, lw, dash = op
            c.setDash([12, 8] if dash else [])
            if fill: c.setFillColor(HexColor("#" + fill))
            if line: c.setStrokeColor(HexColor("#" + line)); c.setLineWidth(lw * 2)
            c.rect(x, Y(y + h), w, h, stroke=int(bool(line)), fill=int(bool(fill))); c.setDash([])
        elif op[0] == "oval":
            _, x, y, d, fill = op
            c.setFillColor(HexColor("#" + fill)); c.circle(x + d / 2, Y(y + d / 2), d / 2, stroke=0, fill=1)
        elif op[0] == "line":
            _, x1, y1, x2, y2, col, lw = op
            c.setStrokeColor(HexColor("#" + col)); c.setLineWidth(lw * 2); c.line(x1, Y(y1), x2, Y(y2))
        elif op[0] == "img":
            _, f, x, y, w, h = op
            c.drawImage(f, x, Y(y + h), w, h)
        else:
            _, x, y, w, h, paras, pt, f, color, align, mid, lead = op
            fs = pt * 2
            lines = []
            for para in paras:
                cur = ""
                for wd in para.split(" "):
                    t = (cur + " " + wd).strip()
                    if cur and pdfmetrics.stringWidth(t, f, fs) > w: lines.append(cur); cur = wd
                    else: cur = t
                lines.append(cur)
            lh = fs * 1.2 * lead
            ty = y + (max(0, (h - lh * len(lines)) / 2) if mid else 0)
            c.setFillColor(HexColor("#" + color)); c.setFont(f, fs)
            for k, ln in enumerate(lines):
                tw = pdfmetrics.stringWidth(ln, f, fs)
                tx = x + ((w - tw) / 2 if align == "c" else (w - tw) if align == "r" else 0)
                c.drawString(tx, Y(ty + k * lh + fs * 0.92), ln)
    c.showPage()
c.save()
print("saved Swipe_PAPER.pptx / .pdf,", len(OPS), "slides")
