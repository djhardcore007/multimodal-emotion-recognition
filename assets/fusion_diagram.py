"""Diagram: how the voice and the words are fused (gated voice override).

Two lanes run left to right. The voice goes through a speech emotion model
(7 categories); the words go through the text reader (53 feeling words) and
the wording gate (g in [0, 1]). The fusion card mixes them:

    p = s * voice + (1 - s) * late_fusion,   s = trust * g,
    late_fusion = words^0.75 * voice^0.25

The numbers are real outputs of the released checkpoints (refitted gate,
trust 1.0) on the model card's two examples, with a laughing voice
{happy: 0.8, neutral: 0.2}.

    python assets/fusion_diagram.py   (needs matplotlib, numpy)
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Wedge

OUT = Path(__file__).with_name("fusion_diagram.png")

# Every colour comes from the feeling wheel (feeling_wheel.py, same folder).
from feeling_wheel import FAMILY_COLOR, ORDER, luminance, shade  # noqa: E402

SAFFRON = FAMILY_COLOR["positive"]
GREEN = FAMILY_COLOR["settled"]
ULTRA = FAMILY_COLOR["low"]
MAGENTA = FAMILY_COLOR["uneasy"]
RED = FAMILY_COLOR["heated"]
INK = "#1D1B19"
GREY = "#6E655A"
FAINT = "#A39886"
LINE = "#DDD6C9"
BG = "#FFFFFF"
FONT = "Avenir Next"

# A voice category takes the colour of its band on the wheel.
CATEGORY_FAMILY = {
    "neutral": "settled",
    "surprise": "settled",
    "happy": "positive",
    "angry": "heated",
    "disgust": "heated",
    "sad": "low",
    "fear": "uneasy",
}
CATEGORY_COLOR = {c: shade(FAMILY_COLOR[f], 0.55) for c, f in CATEGORY_FAMILY.items()}


def petal(word: str) -> str:
    """The exact petal colour of a word on the wheel."""
    for fam, names in ORDER.items():
        if word in names:
            idx, n = names.index(word), len(names)
            return shade(FAMILY_COLOR[fam], 0.18 + 0.66 * idx / max(n - 1, 1))
    raise KeyError(word)


def on(color: str) -> str:
    """Text colour that reads on a fill, as on the wheel."""
    return "white" if luminance(color) < 0.6 else INK


# Real outputs (see module docstring).
VOICE = {
    "neutral": 0.2,
    "happy": 0.8,
    "angry": 0.0,
    "sad": 0.0,
    "fear": 0.0,
    "disgust": 0.0,
    "surprise": 0.0,
}
EXAMPLES = [
    # text, words-alone top word (family, p), gate, fused word (family)
    ("shut up", ("angry", "heated", 0.81), 0.96, ("playful", "positive")),
    ("my aunt died last night", ("down", "low", 0.71), 0.05, ("grieving", "low")),
]
WORDS_TOP = [("angry", "heated", 0.805), ("irritated", "heated", 0.164), ("calm", "settled", 0.009)]


def blob(cx: float, cy: float, rx: float, ry: float, seed: int, wobble: float = 0.07):
    """An organic cut-paper shape (Matisse cut-out) around a centre."""
    rng = np.random.default_rng(seed)
    phases = rng.uniform(0, 2 * math.pi, 4)
    amps = wobble * np.array([1.0, 0.6, 0.35, 0.2])
    pts = []
    for t in np.linspace(0, 2 * math.pi, 240, endpoint=False):
        r = 1 + sum(a * math.sin((k + 2) * t + p) for k, (a, p) in enumerate(zip(amps, phases)))
        pts.append((cx + rx * r * math.cos(t), cy + ry * r * math.sin(t)))
    return pts


def box(ax, x, y, w, h, fc, ec="none", lw=0.0, r=2.2, z=2):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z
        )
    )


def text(
    ax, x, y, s, size=11, color=INK, weight="normal", ha="center", va="center", style="normal", z=6
):
    ax.text(
        x,
        y,
        s,
        fontsize=size,
        color=color,
        fontweight=weight,
        ha=ha,
        va=va,
        fontfamily=FONT,
        style=style,
        zorder=z,
    )


def arrow(ax, p0, p1, color=INK, lw=1.8, rad=0.0, z=3):
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            arrowstyle="-|>,head_length=7,head_width=4",
            connectionstyle=f"arc3,rad={rad}",
            color=color,
            lw=lw,
            shrinkA=0,
            shrinkB=0,
            zorder=z,
        )
    )


def step_card(ax, x, y, w, h, title, sub, color):
    """A model step: white card with a coloured tab on the left."""
    box(ax, x, y, w, h, BG, ec=LINE, lw=1.2)
    box(ax, x, y, 1.6, h, color, r=0.8, z=2.5)
    text(ax, x + 3.4, y + h * 0.63, title, size=12.5, weight="demibold", ha="left")
    text(ax, x + 3.4, y + h * 0.3, sub, size=8.8, color=GREY, ha="left")


def gauge(ax, cx, cy, r, g, color):
    """Semicircle dial: left = the words decide, right = the voice decides."""
    ax.add_patch(
        Wedge((cx, cy), r, 0, 180, width=r * 0.32, fc=shade(color, 0.0), ec="none", zorder=3)
    )
    ax.add_patch(
        Wedge((cx, cy), r, 180 - 180 * g, 180, width=r * 0.32, fc=color, ec="none", zorder=3.1)
    )
    a = math.pi * (1 - g)
    ax.plot(
        [cx, cx + r * 0.78 * math.cos(a)],
        [cy, cy + r * 0.78 * math.sin(a)],
        color=INK,
        lw=2.2,
        solid_capstyle="round",
        zorder=4,
    )
    ax.add_patch(Circle((cx, cy), r * 0.08, fc=INK, zorder=4.1))


def encoder(ax, x, y, w, h, color, layers=(6, 5, 4, 3)):
    """A neural-network encoder: layers of neurons narrowing toward the output."""
    xs = np.linspace(x + 4.5, x + w - 4.5, len(layers))
    cols = []
    for li, n in enumerate(layers):
        ys = (np.arange(n) - (n - 1) / 2) * 2.7 + y + h / 2
        cols.append([(xs[li], yy) for yy in ys])
    for a, b in zip(cols, cols[1:]):
        for p in a:
            for q in b:
                ax.plot([p[0], q[0]], [p[1], q[1]], color=LINE, lw=0.5, zorder=2.6)
    for li, col in enumerate(cols):
        fc = shade(color, 0.25 + 0.75 * li / (len(cols) - 1))
        for p in col:
            ax.add_patch(Circle(p, 0.95, fc=fc, ec=BG, lw=0.9, zorder=3))
    return cols


def neuron(ax, p, fc, r=1.15, ec=BG, lw=1.0, z=4):
    ax.add_patch(Circle(p, r, fc=fc, ec=ec, lw=lw, zorder=z))


def link(ax, p, q, color, lw, alpha=1.0, rad=0.0, ls="-", z=2.8):
    ax.add_patch(
        FancyArrowPatch(
            p,
            q,
            arrowstyle="-",
            connectionstyle=f"arc3,rad={rad}",
            color=color,
            lw=lw,
            alpha=alpha,
            linestyle=ls,
            shrinkA=0,
            shrinkB=0,
            zorder=z,
        )
    )


def main() -> None:
    fig, ax = plt.subplots(figsize=(17, 14.2), dpi=200)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 174)
    ax.set_ylim(6, 132)
    ax.set_aspect("equal")
    ax.axis("off")

    Y_VOICE, Y_WORDS, Y_GATE = 108, 80, 57
    g = EXAMPLES[0][2]

    # ---- inputs: cut-paper shapes -------------------------------------------------------
    ax.add_patch(Polygon(blob(14, Y_VOICE, 11, 7.5, 3), closed=True, fc=ULTRA, ec="none", zorder=2))
    for i, hgt in enumerate([1.5, 3.2, 5.0, 2.4, 4.4, 6.0, 3.0, 4.8, 2.0, 3.6, 1.4]):
        ax.add_patch(
            FancyBboxPatch(
                (6.6 + i * 1.5, Y_VOICE - hgt / 2 + 0.6),
                0.75,
                hgt,
                boxstyle="round,pad=0,rounding_size=0.35",
                fc="white",
                ec="none",
                zorder=3,
            )
        )
    text(ax, 14, Y_VOICE - 4.6, "voice", size=11.5, color="white", weight="demibold")
    text(ax, 14, Y_VOICE - 10.4, "a laughing voice", size=9.5, color=GREY, style="italic")
    ax.add_patch(
        Polygon(blob(14, Y_WORDS, 11, 7.5, 11), closed=True, fc=SAFFRON, ec="none", zorder=2)
    )
    text(ax, 14, Y_WORDS + 1.0, "\u201cshut up\u201d", size=15, weight="demibold")
    text(ax, 14, Y_WORDS - 3.6, "words", size=11.5, weight="demibold")
    text(ax, 14, Y_WORDS - 10.4, "the transcript", size=9.5, color=GREY, style="italic")

    # ---- encoders (neural networks) and the gate -----------------------------------------------
    cx, cw, ch = 30, 32, 18
    for yy, title, sub, color in (
        (Y_VOICE, "Speech emotion model", "encoder, e.g. emotion2vec+", ULTRA),
        (Y_WORDS, "Text reader", "encoder, DistilRoBERTa", SAFFRON),
    ):
        box(ax, cx, yy - ch / 2, cw, ch, BG, ec=LINE, lw=1.2)
        encoder(ax, cx, yy - ch / 2, cw, ch, color)
        text(ax, cx + cw / 2, yy + ch / 2 + 2.6, title, size=12.5, weight="demibold")
        text(ax, cx + cw / 2, yy - ch / 2 - 2.4, sub, size=8.8, color=GREY)
    step_card(
        ax, cx, Y_GATE - 5.5, cw, 11, "Wording gate", "word lexicon + logistic regression", GREEN
    )
    arrow(ax, (25.5, Y_VOICE), (cx, Y_VOICE))
    arrow(ax, (25.5, Y_WORDS), (cx, Y_WORDS))
    ax.plot([21, 21], [Y_WORDS - 7.6, Y_GATE], color=INK, lw=1.8, zorder=3, solid_capstyle="round")
    arrow(ax, (21, Y_GATE), (cx, Y_GATE))

    # ---- what each step outputs -----------------------------------------------------------
    x0 = 68
    for i, (cat, p) in enumerate(VOICE.items()):
        x = x0 + i * 3.6
        ax.add_patch(
            FancyBboxPatch(
                (x, Y_VOICE - 4.5),
                2.6,
                0.4 + 9.5 * p,
                boxstyle="round,pad=0,rounding_size=0.5",
                fc=CATEGORY_COLOR[cat] if p > 0 else LINE,
                ec="none",
                zorder=3,
            )
        )
        text(ax, x + 1.3, Y_VOICE - 6.2, cat[:3], size=7.4, color=GREY)
    text(ax, x0 + 12.4, Y_VOICE + 8.6, "7 categories", size=9.5, color=GREY)
    arrow(ax, (cx + cw, Y_VOICE), (x0 - 1, Y_VOICE))

    for i, (w, _fam, p) in enumerate(WORDS_TOP):
        y = Y_WORDS + 3.6 - i * 3.6
        ax.add_patch(
            FancyBboxPatch(
                (x0 + 9, y - 1.1),
                max(0.6, 15 * p),
                2.2,
                boxstyle="round,pad=0,rounding_size=0.6",
                fc=petal(w),
                ec="none",
                zorder=3,
            )
        )
        text(ax, x0 + 8, y, w, size=9.2, ha="right")
        text(ax, x0 + 9.6 + max(0.6, 15 * p), y, f"{p:.2f}", size=8.4, color=GREY, ha="left")
    text(ax, x0 + 12.4, Y_WORDS + 8.6, "top of 53 words", size=9.5, color=GREY)
    arrow(ax, (cx + cw, Y_WORDS), (x0 - 1, Y_WORDS))

    gauge(ax, x0 + 12.4, Y_GATE - 3.2, 8.0, g, GREEN)
    text(ax, x0 + 12.4, Y_GATE - 6.6, f"g = {g:.2f}", size=12, weight="demibold", color=GREEN)
    text(ax, x0 + 2.6, Y_GATE - 6.0, "words\ndecide", size=7.6, color=GREY)
    text(ax, x0 + 22.2, Y_GATE - 6.0, "voice\ndecides", size=7.6, color=GREY)
    arrow(ax, (cx + cw, Y_GATE), (x0 - 1, Y_GATE))

    # ---- fusion as a neuron chart -------------------------------------------------------------
    fx, fy, fw, fh = 99, 44, 46, 82
    box(ax, fx, fy, fw, fh, BG, ec=LINE, lw=1.2, r=3)
    text(ax, fx + fw / 2, fy + fh - 4.2, "Fusion", size=15, weight="demibold")
    text(
        ax, fx + fw / 2, fy + fh - 8.2, "gated voice override", size=9.5, color=GREY, style="italic"
    )
    ca, cb, cc, cg = fx + 6, fx + 19, fx + 39, fx + 34
    voice_n = [(ca, Y_VOICE + d) for d in (3.4, 0, -3.4)]
    words_n = [(ca, Y_WORDS + d) for d in (3.4, 0, -3.4)]
    late_n = [(cb, 94 + d) for d in (3.4, 0, -3.4)]
    out_n = [(cc, 94 + d) for d in (3.8, 0, -3.8)]
    gate_n = (cg, Y_GATE)

    for p in voice_n:  # voice and words both feed late fusion (thin)
        for q in late_n:
            link(ax, p, q, ULTRA, 0.6, alpha=0.45)
    for p in words_n:
        for q in late_n:
            link(ax, p, q, SAFFRON, 0.9, alpha=0.8)
    for p in late_n:  # late fusion's share (1 - s): faint
        for q in out_n:
            link(ax, p, q, GREY, 0.5 + 3.0 * (1 - g), alpha=0.55)
    for p, q in zip(voice_n, out_n):  # the voice's own answer, share s: thick
        link(ax, p, q, ULTRA, 0.8 + 3.2 * g, alpha=0.9, rad=-0.18, z=2.9)
    # the gate sets s on the voice path
    mark = (cg, 106.2)
    link(ax, gate_n, (cg, mark[1] - 1.4), GREEN, 1.6, ls=(0, (3, 2.4)), z=3.2)
    ax.add_patch(Circle(mark, 1.5, fc=BG, ec=GREEN, lw=1.6, zorder=4.5))
    text(ax, mark[0], mark[1], "\u00d7", size=11, color=GREEN, weight="demibold", z=7)
    text(
        ax,
        mark[0] + 2.2,
        mark[1] + 2.4,
        f"s = {g:.2f}",
        size=9.2,
        color=GREEN,
        weight="demibold",
        ha="left",
    )

    for p in voice_n:
        neuron(ax, p, ULTRA)
    for p in words_n:
        neuron(ax, p, SAFFRON)
    for p in late_n:
        neuron(ax, p, BG, ec=GREY, lw=1.3)
    for i, p in enumerate(out_n):
        neuron(
            ax,
            p,
            petal("playful") if i == 0 else shade(SAFFRON, 0.0),
            r=1.5 if i == 0 else 1.1,
            ec=BG if i == 0 else LINE,
        )
    neuron(ax, gate_n, GREEN, r=1.5)

    text(ax, ca, Y_VOICE + 6.4, "voice", size=8.6, color=GREY)
    text(ax, ca, Y_WORDS - 6.6, "words", size=8.6, color=GREY)
    text(ax, cb + 4, 87.6, "late fusion", size=9, color=INK, weight="demibold")
    text(ax, cb + 4, 84.3, r"words$^{0.75}$ $\cdot$ voice$^{0.25}$", size=8.4, color=GREY)
    text(ax, cb + 4, 81.2, f"share 1 \u2212 s = {1 - g:.2f}", size=8.2, color=GREY)
    text(ax, cc, 88.6, "output", size=9, color=INK, weight="demibold")
    text(ax, cg, Y_GATE - 3.6, "gate g", size=8.6, color=GREEN, weight="demibold")
    text(ax, fx + 22, 113.9, "the voice\u2019s own answer", size=8.6, color=ULTRA)
    text(
        ax,
        fx + fw / 2,
        fy + 5.4,
        "p = s \u00b7 voice + (1 \u2212 s) \u00b7 late fusion",
        size=10.5,
        weight="demibold",
    )
    text(ax, fx + fw / 2, fy + 2.2, "s = trust \u00d7 g  (trust 1.0)", size=8.8, color=GREY)

    arrow(ax, (95, Y_VOICE), (fx, Y_VOICE))
    arrow(ax, (95, Y_WORDS), (fx, Y_WORDS))
    arrow(ax, (x0 + 27, Y_GATE - 3.2), (fx, Y_GATE - 3.2))

    # ---- output -----------------------------------------------------------------------------
    ox, oy = 159, 94
    arrow(ax, (fx + fw, oy), (ox - 9.6, oy))
    ax.add_patch(
        Polygon(
            blob(ox, oy, 9.6, 8.0, 21, 0.06), closed=True, fc=petal("playful"), ec="none", zorder=2
        )
    )
    text(ax, ox, oy + 1.4, "playful", size=16, weight="demibold", color=on(petal("playful")))
    text(ax, ox, oy - 3.4, "positive", size=10, color=on(petal("playful")))
    text(ax, ox, oy + 12.2, "one of 53 feelings", size=9.5, color=GREY)
    text(
        ax,
        ox,
        oy - 12.4,
        "late fusion alone:\nstill \u201cangry\u201d",
        size=9.2,
        color=GREY,
        style="italic",
    )

    # ---- bottom strip: same voice, different words --------------------------------------------
    ax.plot([8, 166], [38.5, 38.5], color=LINE, lw=1.0, zorder=1)
    text(ax, 8, 34, "Same laughing voice, different words", size=13, weight="demibold", ha="left")
    cols = {"words": 66, "gate": 100, "result": 142}
    text(ax, cols["words"], 34, "words alone", size=9.2, color=GREY)
    text(ax, cols["gate"], 34, "wording gate", size=9.2, color=GREY)
    text(ax, cols["result"], 34, "fused reading", size=9.2, color=GREY)
    for row, (line, alone, gv, fused) in enumerate(EXAMPLES):
        y = 25 - row * 10.5
        text(ax, 8, y, f"\u201c{line}\u201d", size=12.5, ha="left", weight="medium")
        w, _fam, p = alone
        box(ax, cols["words"] - 10, y - 2.6, 20, 5.2, petal(w), r=2.6)
        text(ax, cols["words"], y, f"{w}  {p:.2f}", size=10.5, color=on(petal(w)))
        gx0, gw = cols["gate"] - 12, 24
        box(ax, gx0, y - 1.2, gw, 2.4, shade(GREEN, 0.0), r=1.2, z=3)
        box(ax, gx0, y - 1.2, max(gw * gv, 1.2), 2.4, GREEN, r=1.2, z=3.1)
        text(
            ax, gx0 + gw + 1.5, y, f"{gv:.2f}", size=10.5, color=GREEN, weight="demibold", ha="left"
        )
        verdict = "the voice decides" if gv > 0.5 else "the words decide"
        text(ax, cols["gate"], y - 3.8, verdict, size=8.4, color=GREY, style="italic")
        arrow(ax, (cols["gate"] + 20, y), (cols["result"] - 11, y), color=FAINT, lw=1.3)
        fw2, ffam = fused
        box(ax, cols["result"] - 10, y - 2.8, 20, 5.6, petal(fw2), r=2.8)
        text(ax, cols["result"], y, fw2, size=11.5, weight="demibold", color=on(petal(fw2)))
        text(ax, cols["result"] + 11.5, y, ffam, size=9.2, color=GREY, ha="left")

    fig.savefig(OUT, facecolor=BG, bbox_inches="tight", pad_inches=0.3)
    print(OUT)


if __name__ == "__main__":
    main()
