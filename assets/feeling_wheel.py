"""Draw the feeling wheel: the 53 feeling words the emotion model can name.

Rings, inside out: the 5 families, the 7 voice categories, and one petal per
feeling word (53). Families run clockwise around a valence/arousal circle:
positive at the top, settled (calm, pleasant), low (quiet, unpleasant),
uneasy and heated (aroused, unpleasant) back up to the top.

Needs matplotlib and numpy (pip install matplotlib numpy).

    python assets/feeling_wheel.py
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_hex, to_rgb
from matplotlib.patches import Circle, Polygon
from swdv.vocab import VOCABULARY_ID
from swdv.vocab import WORD_TABLE as FEELING_WORDS

OUT = Path(__file__).with_name("feeling_wheel.png")
HF_URL = "huggingface.co/florencejiang/multimodal-emotion-recognition"
GITHUB_URL = "github.com/djhardcore007/multimodal-emotion-recognition"

# Clockwise from 12 o'clock. Words in each family go from quiet to intense, and
# each voice category stays in one contiguous run.
ORDER: dict[str, list[str]] = {
    "positive": [
        "content",
        "relieved",
        "grateful",
        "warm",
        "affectionate",
        "hopeful",
        "impressed",
        "proud",
        "upbeat",
        "amused",
        "playful",
        "eager",
        "excited",
    ],
    "settled": ["calm", "receptive", "thoughtful", "focused", "confident", "curious", "surprised"],
    "low": [
        "tired",
        "flat",
        "withdrawn",
        "resigned",
        "lonely",
        "wistful",
        "regretful",
        "down",
        "disappointed",
        "discouraged",
        "hurt",
        "grieving",
    ],
    "uneasy": [
        "guarded",
        "unsure",
        "confused",
        "embarrassed",
        "guilty",
        "nervous",
        "anxious",
        "overwhelmed",
        "afraid",
    ],
    "heated": [
        "tense",
        "impatient",
        "irritated",
        "defensive",
        "critical",
        "frustrated",
        "jealous",
        "resentful",
        "angry",
        "dismissive",
        "sarcastic",
        "disgusted",
    ],
}
FAMILY_COLOR = {
    # Matisse cut-out gouache: saffron, leaf green, ultramarine, magenta, cadmium red.
    "positive": "#F2B01E",
    "settled": "#2E8B57",
    "low": "#1F3FAA",
    "uneasy": "#C93C86",
    "heated": "#E4432D",
}
FAMILY_BLURB = {
    "positive": "good feelings,\nlight to lively",
    "settled": "steady, open,\nengaged",
    "low": "sad, flat,\nlet down",
    "uneasy": "worried, unsure,\nself-conscious",
    "heated": "annoyed, angry,\ncontemptuous",
}
CATEGORY_LABEL = {
    "neutral": "neutral",
    "surprise": "surprise",
    "happy": "happy",
    "sad": "sad",
    "fear": "fear",
    "angry": "angry",
    "disgust": "disgust",
}

INK = "#1D1B19"
BG = "#F6EFE1"  # warm paper
PAPER_TINT = "#FBF4E4"
FONT = "Avenir Next"

R_HUB, R_FAM, R_CAT, R_BASE, R_SHOULDER, R_TIP = 0.20, 0.42, 0.53, 0.535, 0.95, 1.07
GAP = math.radians(0.55)  # white seam between petals


def shade(hex_color: str, t: float) -> str:
    """t=0: pale tint of the family colour; t=1: the full colour, slightly deeper."""
    # Paler tints are the colour thinned toward the paper, as with diluted gouache.
    paper = np.array(to_rgb(PAPER_TINT))
    full = np.array(to_rgb(hex_color))
    k = min(max(t, 0.0), 1.0)
    return to_hex(paper + (full - paper) * (0.22 + 0.78 * k))


def polar(r: float, a: float) -> tuple[float, float]:
    """Compass angle a (radians, 0 = 12 o'clock, clockwise) to x, y."""
    return r * math.sin(a), r * math.cos(a)


def arc(r: float, a0: float, a1: float, n: int = 40) -> list[tuple[float, float]]:
    """Points along a circle of radius r from angle a0 to a1."""
    return [polar(r, a0 + (a1 - a0) * i / n) for i in range(n + 1)]


def annulus(r0: float, r1: float, a0: float, a1: float) -> list[tuple[float, float]]:
    """Outline of a ring segment between radii r0 and r1."""
    return arc(r1, a0, a1) + arc(r0, a1, a0)


def petal(a0: float, a1: float) -> list[tuple[float, float]]:
    """Straight-sided wedge up to the shoulder, then a curved point (Plutchik-like)."""
    mid = (a0 + a1) / 2
    pts = arc(R_BASE, a1, a0, 8)
    pts += [polar(R_SHOULDER, a0)]
    for i in range(1, 12):  # left flank curving into the tip
        u = i / 12
        r = R_SHOULDER + (R_TIP - R_SHOULDER) * math.sin(u * math.pi / 2)
        pts.append(polar(r, a0 + (mid - a0) * u**1.6))
    pts.append(polar(R_TIP, mid))
    for i in range(11, 0, -1):
        u = i / 12
        r = R_SHOULDER + (R_TIP - R_SHOULDER) * math.sin(u * math.pi / 2)
        pts.append(polar(r, a1 - (a1 - mid) * u**1.6))
    pts.append(polar(R_SHOULDER, a1))
    return pts


def luminance(hex_color: str) -> float:
    """Perceived brightness, used to pick white or dark text."""
    r, g, b = to_rgb(hex_color)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def radial_rotation(a: float) -> tuple[float, str]:
    """Text rotation that reads outward on the right half and stays upright on the left."""
    deg = 90 - math.degrees(a)
    if math.cos(math.radians(deg)) < 0:
        return deg + 180, "right"
    return deg, "left"


def tangential_rotation(a: float) -> float:
    """Text rotation that follows the ring and stays upright."""
    deg = -math.degrees(a)
    return deg + 180 if math.cos(a) < 0 else deg


def main() -> None:
    """Draw the wheel and save it next to this script."""
    by_word = {w.word: w for w in FEELING_WORDS}
    words = [by_word[name] for fam in ORDER for name in ORDER[fam]]
    assert len(words) == len(FEELING_WORDS) == len(set(w.word for w in words)), "ORDER drifted"
    for fam, names in ORDER.items():
        assert all(by_word[n].family == fam for n in names), fam

    step = 2 * math.pi / len(words)
    start = -len(ORDER["positive"]) * step / 2  # centre the positive family on 12 o'clock

    fig, ax = plt.subplots(figsize=(15, 16.2), dpi=220)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-1.32, 1.32)
    ax.set_ylim(-1.48, 1.30)

    # A soft shadow under the flower and a warm halo around it.

    i = 0
    for fam, names in ORDER.items():
        color = FAMILY_COLOR[fam]
        f0 = start + i * step
        f1 = f0 + len(names) * step

        # Family ring.
        ring = annulus(R_HUB, R_FAM, f0 + GAP, f1 - GAP)
        ax.add_patch(Polygon(ring, closed=True, fc=shade(color, 1.0), ec=BG, lw=2.6, zorder=3.2))
        mid = (f0 + f1) / 2
        x, y = polar((R_HUB + R_FAM) / 2 + 0.012, mid)
        ax.text(
            x,
            y,
            fam,
            rotation=tangential_rotation(mid),
            ha="center",
            va="center",
            fontsize=18,
            fontfamily=FONT,
            fontweight="demibold",
            color="white",
            zorder=6,
        )

        # Voice-category band: contiguous runs inside the family.
        j = 0
        while j < len(names):
            cat = by_word[names[j]].category
            k = j
            while k < len(names) and by_word[names[k]].category == cat:
                k += 1
            c0, c1 = f0 + j * step, f0 + k * step
            ax.add_patch(
                Polygon(
                    annulus(R_FAM + 0.010, R_CAT, c0 + GAP, c1 - GAP),
                    closed=True,
                    fc=shade(color, 0.55),
                    ec=BG,
                    lw=1.6,
                    zorder=3,
                )
            )
            cm = (c0 + c1) / 2
            x, y = polar((R_FAM + R_CAT) / 2 + 0.004, cm)
            narrow = k - j < 3  # too narrow to run along the band: read it radially
            rot = radial_rotation(cm)[0] if narrow else tangential_rotation(cm)
            ax.text(
                x,
                y,
                CATEGORY_LABEL[cat].upper(),
                rotation=rot,
                rotation_mode="anchor",
                ha="center",
                va="center",
                fontsize=5.6 if narrow else 7,
                fontfamily=FONT,
                fontweight="demibold",
                color="white" if luminance(shade(color, 0.55)) < 0.6 else INK,
                zorder=6,
            )
            j = k

        # Word petals, pale (quiet) to deep (intense).
        n = len(names)
        for idx, name in enumerate(names):
            a0 = f0 + idx * step + GAP / 2
            a1 = f0 + (idx + 1) * step - GAP / 2
            t = 0.18 + 0.66 * idx / max(n - 1, 1)
            fill = shade(color, t)
            verts = petal(a0, a1)
            ax.add_patch(Polygon(verts, closed=True, fc=fill, ec=BG, lw=1.3, zorder=2.2))
            am = (a0 + a1) / 2
            rot, ha = radial_rotation(am)
            x, y = polar(R_BASE + 0.035, am)
            txt = "white" if luminance(fill) < 0.6 else INK
            ax.text(
                x,
                y,
                name,
                rotation=rot,
                rotation_mode="anchor",
                ha=ha,
                va="center",
                fontsize=11.2,
                fontfamily=FONT,
                fontweight="medium",
                color=txt,
                zorder=6,
            )

        # Family blurb outside the wheel.
        x, y = polar(1.13, mid)
        side = math.sin(mid)  # captions hang outward from the flower on the left and right
        ha = "center" if abs(side) < 0.35 else ("left" if side > 0 else "right")
        if ha == "center":
            y += 0.07 * (1 if y > 0 else -1)
        ax.text(
            x,
            y + 0.028,
            fam.upper(),
            ha=ha,
            va="center",
            fontsize=9.5,
            fontfamily=FONT,
            fontweight="bold",
            color=shade(color, 1.0),
            zorder=6,
        )
        ax.text(
            x,
            y - 0.02,
            FAMILY_BLURB[fam].replace("\n", " "),
            ha=ha,
            va="center",
            fontsize=10,
            fontfamily=FONT,
            color="#6E655A",
            style="italic",
            zorder=6,
        )
        i += n

    # Hub.
    ax.add_patch(Circle((0, 0), R_HUB - 0.014, fc="#FBF6EA", ec="none", zorder=4))
    ax.add_patch(Circle((0, 0), R_HUB - 0.032, fc="none", ec="#E8DCC4", lw=1.0, zorder=4.1))
    ax.text(
        0,
        0.045,
        "53",
        ha="center",
        va="center",
        fontsize=40,
        fontfamily=FONT,
        fontweight="demibold",
        color=INK,
        zorder=6,
    )
    ax.text(
        0,
        -0.055,
        "feelings",
        ha="center",
        va="center",
        fontsize=13,
        fontfamily=FONT,
        color="#5E554A",
        zorder=6,
    )
    ax.text(
        0,
        -0.105,
        VOCABULARY_ID,
        ha="center",
        va="center",
        fontsize=8,
        fontfamily=FONT,
        color="#A39886",
        zorder=6,
    )

    # Key and links.
    ax.text(
        0,
        -1.24,
        "inner ring: family    middle band: voice category    petals: feeling words, "
        "lighter = quieter, deeper = stronger",
        ha="center",
        va="center",
        fontsize=10,
        fontfamily=FONT,
        color="#8A7F70",
    )
    pill = dict(boxstyle="round,pad=0.55,rounding_size=0.95", fc="#FBF6EA", ec="#D9CBB0", lw=1.0)
    for y, label, value in ((-1.33, "MODEL", HF_URL), (-1.42, "CODE ", GITHUB_URL)):
        ax.text(
            0,
            y,
            f"{label}   {value}",
            ha="center",
            va="center",
            fontsize=10,
            fontfamily=FONT,
            color="#3E372F",
            bbox=pill,
            zorder=6,
        )

    fig.savefig(OUT, facecolor=BG, bbox_inches="tight", pad_inches=0.35)
    print(OUT)


if __name__ == "__main__":
    main()
