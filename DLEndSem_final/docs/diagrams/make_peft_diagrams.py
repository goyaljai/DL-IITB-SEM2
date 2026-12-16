"""PEFT technique diagrams in the style of QLoRA paper Figure 1, for the FLAN-T5-small project.

Every coordinate is in inches.  Row labels on the left, one column per technique,
optimizer state on top, trainable parameters in the middle, base model at the bottom.
"""
import os, sys, textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

plt.rcParams.update({"font.family": "Liberation Sans", "svg.fonttype": "none", "text.color": "#171717"})

BLACK = "#171717"
BLUE = "#3673A1"
GREEN = "#509E40"
PINK = "#AB4375"
GREY = "#8C8C8C"
SUBGREY = "#8A8A8A"
DIV = "#CFCFCF"
FLOW = "#6E6E6E"
FROZEN_FC = "#F2F2F2"
FROZEN_EC = "#8A8A8A"
TRAIN_FC = "#D9E8F6"
NOTE = "#3A3A3A"

OUT = sys.argv[1] if len(sys.argv) > 1 else "/workspace/deliverables/peft-diagrams"

# ------------------------------------------------------------------ primitives
def rbox(ax, x, y, w, h, text=None, fc="white", ec=BLACK, lw=1.6, ls="-", fs=8.5,
         tc=BLACK, weight="normal", r=0.08, z=3, style="normal"):
    ax.add_patch(FancyBboxPatch((x + r, y + r), max(w - 2 * r, 0.01), max(h - 2 * r, 0.01),
                                boxstyle=f"round,pad={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
                fontweight=weight, zorder=z + 2, linespacing=1.25, fontstyle=style)

def arrow(ax, x1, y1, x2, y2, color, lw=2.0, ms=11, z=4, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms,
                                 color=color, lw=lw, zorder=z, shrinkA=0, shrinkB=0, linestyle=ls))

def line(ax, xs, ys, color=BLACK, lw=1.0, ls="-", z=2):
    ax.add_line(Line2D(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="round"))

def txt(ax, x, y, s, fs=8, color=BLACK, ha="center", va="center", weight="normal",
        style="normal", z=6, rot=0):
    return ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va, fontweight=weight,
                   fontstyle=style, zorder=z, linespacing=1.25, rotation=rot)

def frozen(ax, x, y, w, h, label="", fs=8, tc="#333333"):
    rbox(ax, x, y, w, h, label, fc=FROZEN_FC, ec=FROZEN_EC, lw=1.2, fs=fs, tc=tc, r=0.06)

def train(ax, x, y, w, h, label="", fs=8, weight="bold"):
    rbox(ax, x, y, w, h, label, fc=TRAIN_FC, ec=BLACK, lw=1.4, fs=fs, weight=weight, r=0.06)

def flow(ax, x, y_from, y_to):
    """thin grey data-flow arrow (upwards)."""
    arrow(ax, x, y_from, x, y_to, FLOW, lw=1.0, ms=8, z=2)

def dashed_link(ax, pts):
    xs, ys = zip(*pts)
    line(ax, xs, ys, "#9A9A9A", lw=0.9, ls=(0, (2.5, 2)), z=2)

# ------------------------------------------------------------------ geometry (inches)
PW = 4.9
TITLE_Y, SUB_Y = 10.62, 10.20
OPT_TOP, OPT_BOT = 9.62, 8.22
ADP_TOP, ADP_BOT = 7.40, 6.42
BASE_TOP, BASE_BOT = 5.92, 0.80
Y_OPT = (OPT_TOP + OPT_BOT) / 2
Y_ADP = (ADP_TOP + ADP_BOT) / 2

R_OUT = 5.14
R_SLOT = 4.36     # after-FFN slot, height 0.56
R_FFN = 3.46      # height 0.58
R_ATT = 1.86      # height 1.28
R_IN = 1.40
BW = 2.40
HEAD_Y = BASE_TOP - 0.40
# adapter panels: same base box, layer stack unchanged; the adapter block gets the space
# between the FFN and the (raised) layer-output label
A_BOT, A_TOP = 4.24, 4.80        # adapter container
Y_BRANCH = 4.12                 # adapter input = FFN output h; the skip branches off here
Y_PLUS, R_PLUS = 5.08, 0.14     # '+' where adapter output and skip are added
A_OUT = 5.36                    # 'layer output  h' label in adapter panels   # italic header inside the base box, below where the green arrows start

def cx_of(x0):
    return x0 + PW / 2 - 0.62

def slot_left(x0):
    return x0 + PW - 0.32 - 1.12

# ------------------------------------------------------------------ panel chrome
def panel_titles(ax, m, x0):
    cx = x0 + PW / 2
    txt(ax, cx, TITLE_Y, m["title"], fs=13, weight="bold")
    txt(ax, cx, SUB_Y, m["sub"], fs=10, color=SUBGREY, weight="bold")

def opt_row(ax, m, x0, xs_adp):
    cx = x0 + PW / 2
    if m["opt"] == "big":
        w, h = 3.1, 1.4
        rbox(ax, cx - w / 2, Y_OPT - h / 2, w, h, lw=2.0, r=0.12)
        txt(ax, cx, Y_OPT, "for all 77M weights", fs=8.5, color=GREY)
        return [cx]
    s = 0.62
    for x in xs_adp:
        rbox(ax, x - s / 2, Y_OPT - s / 2, s, s, lw=1.8, r=0.09)
    return list(xs_adp)

def adp_row(ax, m, x0):
    boxes = m["adp"]
    n = len(boxes)
    cx = x0 + PW / 2
    h = ADP_TOP - ADP_BOT
    if n == 0:
        return []
    w = {1: 1.7, 2: 1.55, 3: 1.22, 4: 0.98}[n]
    gap = 0.35 if n <= 3 else 0.16
    total = n * w + (n - 1) * gap
    xs = [cx - total / 2 + w / 2 + i * (w + gap) for i in range(n)]
    for x, b in zip(xs, boxes):
        train(ax, x - w / 2, ADP_BOT, w, h, b["label"], fs=b.get("fs", 8.2))
    return xs

def row_arrows(ax, m, xs_opt, xs_adp):
    if m["opt"] == "big":
        for dx in (-0.95, 0.0, 0.95):
            x = xs_opt[0] + dx
            arrow(ax, x - 0.13, OPT_BOT, x - 0.13, BASE_TOP + 0.02, BLUE)
            arrow(ax, x + 0.13, BASE_TOP - 0.26, x + 0.13, OPT_BOT - 0.02, GREEN)
        return
    for x in xs_adp:
        arrow(ax, x, OPT_BOT, x, ADP_TOP + 0.02, BLUE)
    if m.get("fan_grad"):
        y_split = BASE_TOP + 0.27
        c = sum(xs_adp) / len(xs_adp)
        line(ax, [c, c], [BASE_TOP, y_split], GREEN, lw=2.0, z=4)
        line(ax, [min(xs_adp), max(xs_adp)], [y_split, y_split], GREEN, lw=2.0, z=4)
        for xa in xs_adp:
            arrow(ax, xa, y_split, xa, ADP_BOT - 0.02, GREEN)
    else:
        for xa in xs_adp:
            arrow(ax, xa, BASE_TOP, xa, ADP_BOT - 0.02, GREEN)

# ------------------------------------------------------------------ base model pieces
def base_shell(ax, x0, m):
    bx0, bx1 = x0 + 0.22, x0 + PW - 0.22
    rbox(ax, bx0, BASE_BOT, bx1 - bx0, BASE_TOP - BASE_BOT, lw=2.0, r=0.14, z=1)
    lab = m.get("base_label") or ("4-bit Transformer (NF4)" if m.get("quant") else "FLAN-T5-small (fp32)")
    txt(ax, (bx0 + bx1) / 2, BASE_BOT - 0.27, lab, fs=8.5, color="#333333")
    return bx0, bx1

def header(ax, bx0, s):
    txt(ax, bx0 + 0.16, HEAD_Y, s, fs=7.0, color=GREY, ha="left", style="italic")

def attn_block(ax, cx, marks=(), label="Self-attention (frozen)", prefix=None, ia3=()):
    frozen(ax, cx - BW / 2, R_ATT, BW, 1.28)
    txt(ax, cx, R_ATT + 1.28 - 0.19, label, fs=7.8, color="#333333")
    names = ["q", "k", "v", "o"]
    w, h, gap = 0.46, 0.42, 0.09
    total = 4 * w + 3 * gap
    x = cx - total / 2
    centers = {}
    chip_y = R_ATT + (0.40 if prefix else 0.36)
    for n in names:
        lab = n
        if n in ia3:
            lab = {"k": "k ×ℓk", "v": "v ×ℓv"}[n]
        if n in marks or n in ia3:
            train(ax, x, chip_y, w, h, lab, fs=8.5 if n not in ia3 else 7.0)
        else:
            rbox(ax, x, chip_y, w, h, lab, fc="white", ec=FROZEN_EC, lw=1.0, fs=8.5, r=0.05, tc="#333333")
        centers[n] = (x, x + w, chip_y + h / 2)
        x += w + gap
    if prefix:
        train(ax, cx - total / 2, R_ATT + 0.08, total, 0.24, prefix, fs=6.3)
    return centers

def ffn_block(ax, cx, wo_scaled=False):
    frozen(ax, cx - BW / 2, R_FFN, BW, 0.58)
    if wo_scaled:
        txt(ax, cx - BW / 2 + 0.12, R_FFN + 0.29, "FFN (frozen)", fs=7.6, color="#333333", ha="left")
        train(ax, cx + BW / 2 - 0.86, R_FFN + 0.09, 0.76, 0.40, "wo × ℓff", fs=7.2)
    else:
        txt(ax, cx, R_FFN + 0.29, "Feed-forward (FFN), frozen", fs=7.8, color="#333333")

def adapter_block(ax, cx, out_y):
    """Bottleneck adapter after the FFN, with a residual skip that joins a '+' above the adapter.

    Main path (vertical, centre cx):  FFN output h -> adapter [down 512->32 -> ReLU -> up 32->512]
    -> '+' -> layer output.   Skip: branches off the adapter input, goes around the left side and
    enters the left of the '+'.
    """
    x_l = cx - BW / 2
    x_r = cx + BW / 2
    train(ax, x_l, A_BOT, BW, A_TOP - A_BOT)
    iw, ih = 0.66, 0.42
    ys = A_BOT + 0.07
    xs = [x_l + 0.07, x_l + 0.87, x_l + 1.67]
    labs = ["down\n512→32", "ReLU", "up\n32→512"]
    for x, l in zip(xs, labs):
        rbox(ax, x, ys, iw, ih, l, fc="white", ec=BLACK, lw=0.9, fs=6.8, r=0.04)
    for a_, b_ in zip(xs[:-1], xs[1:]):
        arrow(ax, a_ + iw, ys + ih / 2, b_, ys + ih / 2, FLOW, lw=0.8, ms=6, z=5)
    arrow(ax, cx, Y_BRANCH, cx, A_BOT - 0.005, FLOW, lw=1.0, ms=8, z=3)
    arrow(ax, cx, A_TOP, cx, Y_PLUS - R_PLUS - 0.005, FLOW, lw=1.0, ms=8, z=3)
    x_skip = x_l - 0.24
    line(ax, [cx, x_skip], [Y_BRANCH, Y_BRANCH], FLOW, lw=1.0, z=3)
    line(ax, [x_skip, x_skip], [Y_BRANCH, Y_PLUS], FLOW, lw=1.0, z=3)
    arrow(ax, x_skip, Y_PLUS, cx - R_PLUS - 0.005, Y_PLUS, FLOW, lw=1.0, ms=8, z=3)
    ax.add_patch(plt.Circle((cx, Y_BRANCH), 0.035, fc=FLOW, ec=FLOW, zorder=4))
    ax.add_patch(plt.Circle((cx, Y_PLUS), R_PLUS, fc="white", ec=BLACK, lw=1.2, zorder=4))
    txt(ax, cx, Y_PLUS, "+", fs=11, color=BLACK, weight="bold", z=5)
    arrow(ax, cx, Y_PLUS + R_PLUS, cx, out_y, FLOW, lw=1.0, ms=8, z=3)
    txt(ax, x_skip + 0.10, Y_PLUS + 0.06, "skip (residual)", fs=7.0, color=NOTE, ha="left", va="bottom")
    txt(ax, cx + R_PLUS + 0.12, Y_PLUS, "h + Up(ReLU(Down(h)))", fs=7.0, color=NOTE, ha="left")

def footnote(ax, x0, s, fs=7.0):
    txt(ax, x0 + PW / 2, 1.04, s, fs=fs, color=NOTE)

def detail_frame(ax, x0, y, h, title=None):
    sx = slot_left(x0)
    rbox(ax, sx, y, 1.12, h, fc="white", ec="#B5B5B5", lw=0.9, ls=(0, (3, 2)), r=0.06, z=2)
    if title:
        txt(ax, sx + 0.56, y + h - 0.15, title, fs=6.6, color="#444444", weight="bold")
    return sx

# ------------------------------------------------------------------ bases
def base_full(ax, x0, m):
    bx0, bx1 = base_shell(ax, x0, m)
    header(ax, bx0, "every encoder / decoder layer")
    c = x0 + PW / 2
    w = 2.9
    txt(ax, c, R_IN, "layer input  x", fs=8)
    txt(ax, c, R_OUT, "layer output  h", fs=8)
    train(ax, c - w / 2, R_ATT, w, 1.10)
    txt(ax, c, R_ATT + 0.88, "Self-attention, trainable", fs=8)
    for i, n in enumerate(["q", "k", "v", "o"]):
        x = c - 1.14 + i * 0.60
        rbox(ax, x, R_ATT + 0.12, 0.48, 0.44, n, fc="white", ec=BLACK, lw=1.0, fs=8.5, r=0.05)
    train(ax, c - w / 2, R_FFN + 0.12, w, 0.62, "Feed-forward (FFN), trainable", fs=8)
    txt(ax, c + w / 2 + 0.12, R_FFN + 0.95, "layer norms\nand token\nembeddings\nare trainable\ntoo", fs=6.8, color=NOTE, style="italic", ha="left")
    flow(ax, c, R_IN + 0.14, R_ATT - 0.02)
    flow(ax, c, R_ATT + 1.10, R_FFN + 0.10)
    flow(ax, c, R_FFN + 0.74, R_OUT - 0.14)
    footnote(ax, x0, "every weight is updated: 76,961,152 trainable (100%)")

def base_layer(ax, x0, m):
    bx0, bx1 = base_shell(ax, x0, m)
    header(ax, bx0, m.get("stack_header", "one encoder / decoder layer"))
    cx = cx_of(x0)
    centers = attn_block(ax, cx, marks=set(m.get("marks", ())),
                         label=m.get("attn_label", "Self-attention (frozen)"),
                         prefix=m.get("prefix"), ia3=set(m.get("ia3", ())))
    ffn_block(ax, cx, wo_scaled=m.get("wo_scaled", False))
    has_adapter = m.get("adapter", False)
    txt(ax, cx, R_IN, "layer input  x", fs=8)
    txt(ax, cx, A_OUT if has_adapter else R_OUT, "layer output  h", fs=8)
    flow(ax, cx, R_IN + 0.14, R_ATT - 0.02)
    flow(ax, cx, R_ATT + 1.28, R_FFN - 0.02)
    if has_adapter:
        line(ax, [cx, cx], [R_FFN + 0.58, Y_BRANCH], FLOW, lw=1.0, z=3)
        adapter_block(ax, cx, A_OUT - 0.14)
    else:
        if not m.get("slot_note") is None:
            txt(ax, cx, R_SLOT + 0.28, m["slot_note"], fs=6.8, color=GREY, style="italic")
        flow(ax, cx, R_FFN + 0.58, R_OUT - 0.14)
    if m.get("footnote"):
        footnote(ax, x0, m["footnote"], fs=m.get("footnote_fs", 7.0))
    if "detail" in m:
        m["detail"](ax, x0, centers, cx)
    return centers

# ---- side details -----------------------------------------------------------
DY0, DY1 = 1.86, 4.10   # detail box vertical extent

def detail_lora(ax, x0, centers, cx, simplex=False, dora=False):
    sx = detail_frame(ax, x0, DY0, DY1 - DY0)
    c = sx + 0.56
    if dora:
        txt(ax, c, 3.93, "DoRA on q and v", fs=6.6, color="#444444", weight="bold")
        frozen(ax, sx + 0.10, 3.40, 0.92, 0.32, "W   frozen", fs=6.6)
        txt(ax, c, 3.24, "split into", fs=6.0, color=NOTE)
        train(ax, sx + 0.07, 2.80, 0.46, 0.32, "m", fs=7.5)
        rbox(ax, sx + 0.59, 2.80, 0.46, 0.32, "dir.", fc=FROZEN_FC, ec=FROZEN_EC, lw=1.0, fs=6.4, r=0.05)
        txt(ax, sx + 0.30, 2.66, "magnitude\n(trained)", fs=5.6, color=NOTE)
        txt(ax, sx + 1.07, 2.96, "direction", fs=5.4, color=NOTE, rot=90)
        train(ax, sx + 0.59, 2.16, 0.46, 0.28, "B·A", fs=6.6)
        arrow(ax, sx + 0.82, 2.44, sx + 0.82, 2.79, FLOW, lw=0.8, ms=6, z=5)
        txt(ax, c, 1.99, "LoRA updates the\ndirection only", fs=5.8, color=NOTE)
    elif simplex:
        txt(ax, c, 3.93, "SimplexLoRA", fs=6.6, color="#444444", weight="bold")
        txt(ax, c, 3.70, "y = Wx + ω·(α/r)·BAx", fs=6.0)
        base_y = 2.84
        for i, (lab, hh) in enumerate((("r=11", 0.60), ("r=6", 0.40), ("r=3", 0.22))):
            x = sx + 0.14 + i * 0.31
            train(ax, x, base_y, 0.22, hh, "", fs=6)
            txt(ax, x + 0.11, base_y - 0.11, lab, fs=5.8, color=NOTE)
        txt(ax, c, 2.50, "ω on the simplex:\nω ≥ 0,   Σω = 48", fs=6.0, color=NOTE)
        txt(ax, c, 2.12, "rank = floor(8·ω)\nper adapter", fs=6.0, color=NOTE)
    else:
        txt(ax, c, 3.93, "LoRA on q and v", fs=6.6, color="#444444", weight="bold")
        frozen(ax, sx + 0.10, 3.36, 0.92, 0.34, "W   frozen", fs=6.8)
        txt(ax, sx + 0.16, 2.88, "x", fs=7.5)
        train(ax, sx + 0.34, 2.98, 0.62, 0.28, "A  (r×512)", fs=5.8)
        train(ax, sx + 0.34, 2.58, 0.62, 0.28, "B  (384×r)", fs=5.8)
        arrow(ax, sx + 0.26, 2.88, sx + 0.33, 3.06, FLOW, lw=0.8, ms=6, z=5)
        arrow(ax, sx + 0.65, 2.98, sx + 0.65, 2.87, FLOW, lw=0.8, ms=6, z=5)
        txt(ax, sx + 0.80, 2.44, "× α/r", fs=6.0, color=NOTE)
        txt(ax, c, 2.10, "h = Wx + (α/r)·BAx\nr = 8,   α = 16", fs=6.0, color=NOTE)
    dashed_link(ax, [(cx + BW / 2, centers["v"][2] - 0.1), (sx, 3.0)])

def detail_ia3(ax, x0, centers, cx):
    sx = detail_frame(ax, x0, DY0, DY1 - DY0)
    c = sx + 0.56
    txt(ax, c, 3.93, "(IA)³ vectors", fs=6.6, color="#444444", weight="bold")
    train(ax, sx + 0.08, 3.34, 0.96, 0.38, "ℓk  scales keys", fs=6.0)
    train(ax, sx + 0.08, 2.86, 0.96, 0.38, "ℓv  scales values", fs=6.0)
    train(ax, sx + 0.08, 2.32, 0.96, 0.44, "ℓff  scales the FFN\nactivation (wo in)", fs=5.8)
    txt(ax, c, 2.06, "one learned scale\nper feature", fs=5.8, color=NOTE)
    dashed_link(ax, [(cx + BW / 2, centers["v"][2]), (sx, 3.0)])

def detail_prefix(ax, x0, centers, cx):
    sx = detail_frame(ax, x0, DY0, DY1 - DY0)
    c = sx + 0.56
    txt(ax, c, 3.93, "Prefix", fs=6.6, color="#444444", weight="bold")
    train(ax, sx + 0.10, 3.30, 0.92, 0.40, "prefix\nembedding", fs=6.0)
    train(ax, sx + 0.10, 2.68, 0.92, 0.40, "MLP\n(reparam.)", fs=6.0)
    arrow(ax, c, 3.30, c, 3.09, FLOW, lw=0.8, ms=6, z=5)
    train(ax, sx + 0.10, 2.06, 0.92, 0.40, "prefix\nkeys, values", fs=6.0)
    arrow(ax, c, 2.68, c, 2.47, FLOW, lw=0.8, ms=6, z=5)
    dashed_link(ax, [(cx + BW / 2, R_ATT + 0.20), (sx, 2.26)])

def detail_adapter(ax, x0, centers, cx):
    mid = (A_BOT + A_TOP) / 2
    sx = detail_frame(ax, x0, mid - 0.40, 0.80)
    c = sx + 0.56
    txt(ax, c, mid, "after the FFN\nin each of the\n16 layers", fs=6.8, color=NOTE)
    dashed_link(ax, [(cx + BW / 2, mid), (sx, mid)])

def base_input(ax, x0, m):
    """prompt tuning / p-tuning: soft prompt at the encoder input."""
    bx0, bx1 = base_shell(ax, x0, m)
    header(ax, bx0, "model input (encoder side)")
    c = x0 + PW / 2
    kind = m["base"]
    toks_y = 4.36
    tw, th, gap = 0.50, 0.46, 0.08
    soft = ["p1", "p2", "\u2026", "p20"]
    real = ["w1", "w2", "\u2026", "wn"]
    total = 8 * tw + 7 * gap + 0.16
    x = c - total / 2
    s0 = x
    for l in soft:
        train(ax, x, toks_y, tw, th, l, fs=8)
        x += tw + gap
    s1 = x - gap
    x += 0.16
    r0 = x
    for l in real:
        frozen(ax, x, toks_y, tw, th, l, fs=8)
        x += tw + gap
    r1 = x - gap
    sc = (s0 + s1) / 2
    txt(ax, sc, toks_y + th + 0.18, "soft prompt (20 tokens)", fs=6.8)
    txt(ax, (r0 + r1) / 2, toks_y + th + 0.18, "input sentence", fs=6.8, color="#444444")

    # source of the soft prompt, centred inside the base box, with an elbow arrow up into the prompt
    bc = (bx0 + bx1) / 2
    if kind == "prompt":
        train(ax, bc - 1.05, 3.22, 2.10, 0.54, "prompt embeddings\n20 \u00d7 512, trained directly", fs=6.6)
        top = 3.76
    else:
        train(ax, bc - 1.10, 3.30, 2.20, 0.52, "prompt encoder (MLP)\n512 \u2192 256 \u2192 256 \u2192 512", fs=6.6)
        train(ax, bc - 1.10, 2.62, 2.20, 0.40, "20 virtual-token embeddings (trained)", fs=6.2)
        arrow(ax, bc, 3.02, bc, 3.29, FLOW, lw=0.9, ms=7, z=3)
        top = 3.82
    y_mid = toks_y - 0.34
    line(ax, [bc, bc], [top, y_mid], FLOW, lw=0.9)
    line(ax, [bc, sc], [y_mid, y_mid], FLOW, lw=0.9)
    arrow(ax, sc, y_mid, sc, toks_y - 0.01, FLOW, lw=0.9, ms=7, z=3)

    # the whole input sequence goes into the frozen model: collect below the tokens,
    # route down the right side (inside the box), into the top of the model box
    model_top = 2.30
    frozen(ax, c - 1.75, model_top - 0.78, 3.5, 0.78, "FLAN-T5-small encoder + decoder\nall weights frozen", fs=7.6)
    xr = bx1 - 0.14
    y_collect = toks_y - 0.16
    line(ax, [s0 + 0.05, xr], [y_collect, y_collect], FLOW, lw=1.0)
    line(ax, [xr, xr], [y_collect, model_top + 0.22], FLOW, lw=1.0)
    line(ax, [xr, c], [model_top + 0.22, model_top + 0.22], FLOW, lw=1.0)
    arrow(ax, c, model_top + 0.22, c, model_top + 0.01, FLOW, lw=1.0, ms=8, z=3)
    txt(ax, c, 1.22, "output", fs=8)
    flow(ax, c, model_top - 0.78, 1.36)
    footnote(ax, x0, m["footnote"], fs=6.9)

# ------------------------------------------------------------------ methods
ADP3 = [dict(label="A, B\nq"), dict(label="A, B\nv"), dict(label="A, B\n…")]
METHODS = [
    dict(key="full_ft", file="01_full_finetuning", title="Full Fine-tuning", sub="(No Adapters)",
         opt="big", adp=[], base="full", count="76,961,152 trainable (100%)",
         caption="Full fine-tuning of FLAN-T5-small. Every weight of the base model is trainable and has its own optimizer state, so the optimizer-state block is large. No adapters are added."),
    dict(key="lora", file="02_lora", title="LoRA", sub="(Low-Rank Adaptation)",
         opt="small", adp=ADP3, base="layer", marks=("q", "v"), detail=detail_lora,
         footnote="48 q/v matrices: 8 encoder + 8 decoder self-attn\n+ 8 decoder cross-attn;  r = 8, α = 16",
         count="344,064 trainable (0.45%)",
         caption="LoRA on FLAN-T5-small. The base model is frozen and small trainable matrices A and B are added beside the query and value projections of every attention block (r = 8, α = 16), so only the adapters need optimizer state."),
    dict(key="qlora", file="03_qlora", title="QLoRA", sub="(4-bit Base + LoRA)",
         opt="small", adp=ADP3, base="layer", marks=("q", "v"), detail=detail_lora, quant=True, fan_grad=True,
         footnote="same LoRA adapters as LoRA (q and v, r = 8, α = 16);\nfrozen weights stored in 4-bit NF4",
         count="344,064 trainable (0.45%)",
         caption="QLoRA on FLAN-T5-small. The same LoRA adapters as LoRA are trained, while the frozen base weights are stored in 4-bit NF4 (double quantization, fp32 compute). This project trains with AdamW on the GPU and does not use paged optimizers, so no paging is drawn."),
    dict(key="dora", file="04_dora", title="DoRA", sub="(Weight-Decomposed LoRA)",
         opt="small", adp=[dict(label="A, B\nq, v"), dict(label="magnitude\nm (q, v)")],
         base="layer", marks=("q", "v"), detail=lambda a, x0, c, cx: detail_lora(a, x0, c, cx, dora=True),
         footnote="W split into magnitude m and direction;\nLoRA (r = 8, α = 16) updates the direction of q and v",
         count="362,496 trainable (0.47%)",
         caption="DoRA on FLAN-T5-small. Each adapted q and v weight is split into a magnitude vector m and a direction. LoRA updates the direction and m is trained directly, which adds 48 × 384 = 18,432 weights to LoRA."),
    dict(key="adapter", file="05_bottleneck_adapter", title="Bottleneck Adapter", sub="(AdapterHub SeqBn)",
         opt="small", adp=[dict(label="down\n512→32"), dict(label="ReLU"), dict(label="up\n32→512")],
         base="layer", adapter=True, detail=detail_adapter,
         footnote="reduction 16 (512 → 32), residual around the adapter;\n16 layers × 33,312 weights",
         count="532,992 trainable (0.69%)",
         caption="Bottleneck adapter on FLAN-T5-small. A small trainable module (down-projection 512 → 32, ReLU, up-projection 32 → 512, plus a residual connection) is inserted after the feed-forward block of each of the 16 layers; the base model stays frozen."),
    dict(key="lora_adapter", file="06_lora_plus_adapter", title="LoRA + Adapter", sub="(AdapterHub ConfigUnion)",
         opt="small", adp=[dict(label="LoRA\nA, B on q", fs=7.6), dict(label="LoRA\nA, B on v", fs=7.6),
                           dict(label="Bottleneck\nadapter", fs=7.6)],
         base="layer", marks=("q", "v"), adapter=True,
         footnote="both trained together: LoRA on q and v (344,064)\n+ bottleneck adapter after the FFN (532,992)",
         count="877,056 trainable (1.13%)",
         caption="LoRA + Adapter on FLAN-T5-small. Two trainable add-ons are combined: LoRA matrices A and B on the query and value projections, and the bottleneck adapter after the feed-forward block. Together they train 344,064 + 532,992 = 877,056 weights (1.13%)."),
    dict(key="ia3", file="07_ia3", title="(IA)³", sub="(Infused Adapter by Inhibiting and Amplifying)",
         opt="small", adp=[dict(label="ℓk\nkeys"), dict(label="ℓv\nvalues"), dict(label="ℓff\nFFN")],
         base="layer", ia3=("k", "v"), wo_scaled=True, detail=detail_ia3,
         footnote="learned scaling vectors multiply keys, values\nand the FFN activation (input of wo)",
         count="34,816 trainable (0.045%)",
         caption="(IA)³ on FLAN-T5-small. Learned scaling vectors multiply the keys and values in attention and the feed-forward activation (the input of wo). Only 34,816 weights are trained."),
    dict(key="prefix", file="08_prefix_tuning", title="Prefix-Tuning", sub="(PEFT, Decoder Only)",
         opt="small", adp=[dict(label="prefix\nembedding"), dict(label="reparam.\nMLP")],
         base="layer", prefix="prefix keys & values prepended", detail=detail_prefix,
         stack_header="one decoder layer (PEFT prefix is decoder-only)",
         attn_label="Decoder self- / cross-attention (frozen)",
         footnote="20 prefix tokens per decoder attention layer;\nthe MLP is used only during training",
         count="3,356,672 trainable while training (4.18%)",
         caption="Prefix-Tuning on FLAN-T5-small (PEFT). Trainable prefix keys and values are prepended in the decoder's self- and cross-attention layers. During training the prefixes are produced by a reparameterization MLP, which is why 3,356,672 weights are counted; only the prefixes are kept afterwards. With PEFT the prefix does not reach the encoder."),
    dict(key="prompt", file="09_prompt_tuning", title="Prompt-Tuning", sub="(Soft Prompt at Input)",
         opt="small", adp=[dict(label="soft prompt\n20 × 512")],
         base="prompt", footnote="20 learned vectors prepended to the input embeddings only;\ninitialised from the task instruction text",
         count="10,240 trainable (0.013%)",
         caption="Prompt-Tuning on FLAN-T5-small. Twenty trainable soft-prompt embeddings are prepended to the input embeddings of the encoder; nothing is added inside the layers and the whole model stays frozen."),
    dict(key="ptuning", file="10_p_tuning", title="P-Tuning", sub="(Prompt Encoder MLP)",
         opt="small", adp=[dict(label="prompt\nencoder MLP"), dict(label="virtual-token\nembeddings", fs=7.4)],
         base="ptuning", footnote="an MLP prompt encoder turns 20 virtual-token embeddings\ninto the soft prompt prepended to the input",
         count="338,944 trainable (0.44%)",
         caption="P-Tuning on FLAN-T5-small. A small MLP prompt encoder (512 → 256 → 256 → 512) produces the 20 soft-prompt vectors that are prepended to the input. The prompt encoder and the virtual-token embeddings are trained (338,944 weights)."),
    dict(key="lora_prefix", file="11_lora_plus_prefix", title="LoRA + Prefix", sub="(AdapterHub ConfigUnion)",
         opt="small", adp=[dict(label="LoRA\nA, B on q, v", fs=7.6), dict(label="prefix +\nreparam. MLP", fs=7.6)],
         base="layer", marks=("q", "v"), prefix="prefix keys & values prepended",
         stack_header="one encoder / decoder layer (AdapterHub prefix)",
         footnote="LoRA on q and v (344,064) + AdapterHub prefix in encoder,\ndecoder self- and cross-attention (10,274,304)",
         footnote_fs=6.8,
         count="10,618,368 trainable while training (12.1%)",
         caption="LoRA + Prefix on FLAN-T5-small (AdapterHub). LoRA on the query and value projections is combined with prefix keys and values prepended in attention. Unlike the PEFT prefix, the AdapterHub prefix also reaches the encoder. The count includes the prefix reparameterization MLP used during training."),
    dict(key="simplexlora", file="12_simplexlora", title="SimplexLoRA", sub="(Simplex Rank Allocation)",
         opt="small", adp=[dict(label="A, B\nr = 11", fs=7.6), dict(label="A, B\nr = 6", fs=7.6), dict(label="A, B\nr = 3", fs=7.6)],
         base="layer", marks=("q", "v"), detail=lambda a, x0, c, cx: detail_lora(a, x0, c, cx, simplex=True),
         footnote="importance weights ω ≥ 0 with Σω = 48 set each adapter's\nrank to floor(8·ω); ranks shown are illustrative",
         count="≤ 344,064 trainable; 318,080 on SEntFiN",
         caption="SimplexLoRA on FLAN-T5-small. LoRA on q and v whose adapters carry importance weights ω constrained to a simplex (ω ≥ 0, Σω = 48). A short rank search sets each adapter's rank to floor(8·ω), so ranks differ between matrices while the total stays within LoRA's budget. The ranks drawn are illustrative; after the search, SEntFiN trained 318,080 weights."),
]

# ------------------------------------------------------------------ figures
def caption_block(fig, W, H, y, bold, rest, fs=10.5, x=0.35):
    width_in = W - x - 0.3
    chars = int(width_in / (fs * 0.0062))
    lines = textwrap.wrap(bold + "  " + rest, chars)
    for i, ln in enumerate(lines):
        yy = y - i * fs * 0.0195
        if i == 0:
            t = fig.text(x / W, yy / H, bold + "  ", fontsize=fs, weight="bold", ha="left", va="top")
            fig.canvas.draw()
            x2 = t.get_window_extent().x1 / fig.dpi
            fig.text(x2 / W, yy / H, ln[len(bold):].strip(), fontsize=fs, ha="left", va="top")
        else:
            fig.text(x / W, yy / H, ln, fontsize=fs, ha="left", va="top")
    return len(lines)

def make_axes(W, H, y0):
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(-y0, H - y0); ax.axis("off")
    return fig, ax

PANEL_TOP = TITLE_Y + 0.30
PANEL_BOTTOM = -0.12

def draw_labels(ax, xl, xr):
    rows = [(Y_OPT, "Optimizer\nState", "(32 bit)"),
            (Y_ADP, "Adapters /\ntrainable params", "(fp32)"),
            ((BASE_TOP + BASE_BOT) / 2, "Base\nModel", "")]
    for y, a, b in rows:
        txt(ax, (xl + xr) / 2, y + (0.14 if b else 0), a, fs=10.5, weight="bold")
        if b:
            txt(ax, (xl + xr) / 2, y - 0.32, b, fs=9.5, weight="bold")

def legend(ax, x, y, paging=False):
    """x = left end of the arrow / swatch."""
    items = [("Parameter Updates", BLUE), ("Gradient Flow", GREEN)]
    if paging:
        items.append(("Paging Flow", PINK))
    items += [("Trainable", None), ("Frozen", None)]
    for i, (lab, col) in enumerate(items):
        yy = y - i * 0.32
        if col:
            arrow(ax, x, yy, x + 0.42, yy, col, lw=2.0, ms=10)
        elif lab == "Trainable":
            train(ax, x, yy - 0.10, 0.42, 0.20)
        else:
            frozen(ax, x, yy - 0.10, 0.42, 0.20)
        txt(ax, x + 0.52, yy, lab, fs=8, ha="left", color="#333333")

def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, facecolor="white")
    plt.close(fig)

def draw_panel(ax, m, x0):
    panel_titles(ax, m, x0)
    xs_adp = adp_row(ax, m, x0)
    xs_opt = opt_row(ax, m, x0, xs_adp)
    row_arrows(ax, m, xs_opt, xs_adp)
    if m["base"] == "full":
        base_full(ax, x0, m)
    elif m["base"] in ("prompt", "ptuning"):
        base_input(ax, x0, m)
    else:
        base_layer(ax, x0, m)
    if m.get("count"):
        txt(ax, x0 + PW / 2, 0.12, m["count"], fs=9, weight="bold")

class _Shift:
    def __init__(self, ax, tr):
        self.ax, self.tr = ax, tr
    def add_patch(self, p):
        p.set_transform(self.tr); self.ax.add_patch(p)
    def add_line(self, l):
        l.set_transform(self.tr); self.ax.add_line(l)
    def text(self, x, y, s, **kw):
        kw["transform"] = self.tr
        return self.ax.text(x, y, s, **kw)
    def __getattr__(self, k):
        return getattr(self.ax, k)

def render_single(m):
    LW, LEGW = 1.65, 1.95
    W = LW + PW + LEGW
    cap_h = 1.35
    H = 0.2 + (PANEL_TOP - PANEL_BOTTOM) + cap_h
    y0 = cap_h - PANEL_BOTTOM
    fig, ax = make_axes(W, H, y0)
    draw_labels(ax, 0.05, LW)
    draw_panel(ax, m, LW)
    legend(ax, LW + PW + 0.12, 2.9)
    n = int(m["file"].split("_")[0])
    caption_block(fig, W, H, cap_h - 0.22, f"Figure {n}:", m["caption"])
    save(fig, m["file"])

def render_grid(methods, ncol, name, caption_bold, caption_rest, legend=True, note=None):
    LW = 1.65
    nrow = (len(methods) + ncol - 1) // ncol
    LEGW = 1.95 if legend else 0.1
    W = LW + ncol * PW + LEGW
    row_h = PANEL_TOP - PANEL_BOTTOM
    gap = 0.40
    cap_h = 1.35
    H = 0.2 + nrow * row_h + (nrow - 1) * gap + cap_h
    y0 = H - PANEL_TOP - 0.2   # top of the first row sits 0.2 in below the figure top
    fig, ax = make_axes(W, H, y0)
    for r in range(nrow):
        dy = -(r * (row_h + gap))
        tr = matplotlib.transforms.Affine2D().translate(0, dy) + ax.transData
        sub = _Shift(ax, tr)
        draw_labels(sub, 0.05, LW)
        for c in range(ncol):
            i = r * ncol + c
            x0 = LW + c * PW
            if c > 0:
                line(sub, [x0, x0], [PANEL_BOTTOM + 0.1, OPT_TOP + 0.1], DIV, lw=1.0, z=0)
            if i >= len(methods):
                continue
            draw_panel(sub, methods[i], x0)
        if legend and r == nrow - 1:
            globals()["legend"](sub, LW + ncol * PW + 0.12, 2.9)
        if r < nrow - 1:
            yy = PANEL_BOTTOM - gap / 2 + dy
            line(ax, [0.1, W - 0.1], [yy, yy], DIV, lw=1.0, z=0)
    caption_block(fig, W, H, cap_h - 0.22, caption_bold, caption_rest, fs=12)
    save(fig, name)

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for m in METHODS:
        render_single(m)
    by = {m["key"]: m for m in METHODS}
    render_grid(METHODS, 4, "peft_all_techniques", "Figure 13:",
                "Twelve fine-tuning methods on FLAN-T5-small, drawn in the style of QLoRA Figure 1. Blue arrows are parameter updates, green arrows are gradient flow; blue-tinted boxes are trainable and grey boxes are frozen. Each base-model box shows where the trainable parts sit in one layer (or at the input for Prompt-Tuning and P-Tuning). Trainable-parameter counts are from the project's results tables.")
    render_grid([by["lora"], by["lora_adapter"], by["adapter"]], 3, "peft_lora_vs_lora_adapter_vs_adapter", "Figure 14:",
                "LoRA, LoRA + Adapter and the bottleneck adapter on FLAN-T5-small. LoRA trains A and B beside the frozen q and v projections (344,064 weights). The bottleneck adapter trains a down/up module after the feed-forward block (532,992). LoRA + Adapter trains both at once (877,056 weights, 1.13%).")
    print("rendered")
