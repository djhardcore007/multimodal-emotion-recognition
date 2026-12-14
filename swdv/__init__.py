"""Same Words, Different Voice: text readers, a wording gate, and three fusion rules.

    from swdv import load, read

    models = load("checkpoints")
    r = read(models, "shut up", tone={"happy": 0.8, "neutral": 0.2})
    print(r.word, r.family, r.gate)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from swdv import fusion
from swdv.gate import WordingGate
from swdv.reader import Reader, load_reader
from swdv.vocab import CATEGORIES, WORDS, family_of
from swdv.voice import E2V_CLASSES, E2V_TO_CATEGORY

__all__ = ["Models", "Reading", "load", "read"]

SYSTEMS = ("override", "conditioned", "late_fusion", "words")
GATES = ("refit", "first", "none")

_TONE_KEYS = {**{c: c for c in CATEGORIES}, **E2V_TO_CATEGORY}
"""Accepted tone keys (lower-cased) → category: the seven categories and emotion2vec+'s labels."""

_DROPPED_KEYS = frozenset(E2V_CLASSES) - set(E2V_TO_CATEGORY)
"""emotion2vec+ labels with no category (``other``, ``unk``): ignored, as in ``categories_from_e2v``."""

_SELECTED = {
    "override": {"refit": 1.0, "first": 0.9, "none": 0.2},
    "conditioned": {"refit": 0.8, "first": 0.5, "none": 0.1},
}
"""Trust chosen on the paper's development data, by system and gate."""


@dataclass
class Models:
    """Everything in ``checkpoints/``."""

    baseline: Reader
    conditioned: Reader
    gate_first: WordingGate
    gate_refit: WordingGate


@dataclass
class Reading:
    """One answer."""

    word: str
    family: str
    category: str
    words: dict[str, float]
    """The eight most likely words."""
    categories: dict[str, float]
    intensity: float
    gate: float | None
    """The wording gate's score for the line (``None`` when no gate was used)."""
    delivery: str
    """The delivery that led a conditioned read (``""`` otherwise)."""
    dist: np.ndarray
    """The full distribution over :data:`swdv.vocab.WORDS`."""


def load(checkpoints: str | Path = "checkpoints", *, verify: bool = True) -> Models:
    """Load both readers and both gates from a ``checkpoints`` directory."""
    root = Path(checkpoints)
    return Models(
        baseline=load_reader(root / "baseline-reader", verify=verify),
        conditioned=load_reader(root / "conditioned-reader", verify=verify),
        gate_first=WordingGate.load(root / "gates/gate_first.json"),
        gate_refit=WordingGate.load(root / "gates/gate_refit.json"),
    )


def _categories(tone: Mapping[str, float] | None) -> dict[str, float]:
    """``tone`` keyed by category: keys lower-cased, emotion2vec+ labels mapped (``other`` and
    ``unk`` dropped), repeats added."""
    out: dict[str, float] = {}
    unknown = []
    for key, p in (tone or {}).items():
        # FunASR labels look like "开心/happy" or "<unk>"; keep the English half
        name = str(key).split("/")[-1].strip().lower().strip("<>")
        if name in _DROPPED_KEYS:
            continue
        cat = _TONE_KEYS.get(name)
        if cat is None:
            unknown.append(key)
        else:
            out[cat] = out.get(cat, 0.0) + float(p)
    if unknown:
        raise ValueError(
            f"tone has unknown categories {unknown}; expected keys from {CATEGORIES}"
            " (for full emotion2vec+ output, use swdv.voice.categories_from_e2v)"
        )
    return out


def read(
    models: Models,
    text: str,
    tone: Mapping[str, float] | None = None,
    *,
    system: str = "override",
    trust: float | None = None,
    gate: str = "refit",
    words_weight: float = 0.75,
    context: Sequence[tuple[str, str]] = (),
    speaker: str = "",
) -> Reading:
    """Read one line, optionally with a voice.

    Args:
        models: From :func:`load`.
        text: The words.
        tone: The voice model's probabilities over :data:`swdv.vocab.CATEGORIES`
            (any positive scale). Keys are case-insensitive, and emotion2vec+'s
            labels (``"fearful"``, ``"surprised"``, ``"disgusted"``, also in FunASR's
            ``"开心/happy"`` form) are taken as their categories; its ``"other"`` and
            ``"unk"`` are ignored; keys naming the same category are added.
            ``None`` or empty reads the words alone.
        system: ``"override"`` (gated voice override on the conditioned reader's
            untagged read), ``"conditioned"`` (gated delivery-conditioned read),
            ``"late_fusion"`` (baseline reader, no gate) or ``"words"`` (baseline
            reader, the voice ignored).
        trust: Share of a fully tone-dependent line given to the voice. ``None``
            takes the paper's setting for the system and gate (see below).
        gate: ``"refit"``, ``"first"`` or ``"none"``.
        words_weight: Late-fusion exponent on the words.
        context: Earlier ``(speaker label, text)`` lines, oldest first.
        speaker: The label of the person being read, as it appears in ``context``.

    Raises:
        ValueError: ``system`` or ``gate`` is not one of the names above, or a
            ``tone`` key is neither a category nor an emotion2vec+ label.

    The defaults are the settings the paper selected on its development data:
    late fusion ``words_weight=0.75``; override trust 1.0 (refitted gate), 0.9
    (first gate), 0.2 (no gate); conditioned trust 0.8, 0.5, 0.1.
    """
    if system not in SYSTEMS:
        raise ValueError(f"system must be one of {SYSTEMS}")
    if gate not in GATES:
        raise ValueError(f"gate must be one of {GATES}")
    tone = _categories(tone)
    g: float | None = None
    lead = ""
    if system == "words" or not tone:
        out = models.baseline.read(text, context, speaker)
    elif system == "late_fusion":
        out = fusion.late_fusion(models.baseline.read(text, context, speaker), tone, words_weight)
    else:
        scorer = {"refit": models.gate_refit, "first": models.gate_first, "none": None}[gate]
        g = 1.0 if scorer is None else float(scorer(text))
        if trust is None:
            trust = _SELECTED[system][gate]
        if system == "override":
            alone = models.conditioned.read(text, context, speaker)
            out = fusion.override(alone, tone, trust, g, fusion.DEFAULT_WORDS_WEIGHT)
        else:
            out, lead = fusion.conditioned(
                models.conditioned, text, tone, trust, g, context, speaker,
                fusion.DEFAULT_WORDS_WEIGHT,
            )  # fmt: skip
    dist, intensity, cats = out
    order = np.argsort(-dist)
    top = WORDS[int(order[0])]
    return Reading(
        word=top,
        family=family_of(top),
        category=max(CATEGORIES, key=lambda c: cats[c]),
        words={WORDS[int(i)]: round(float(dist[i]), 4) for i in order[:8]},
        categories={c: round(float(v), 4) for c, v in cats.items()},
        intensity=float(intensity),
        gate=g,
        delivery=lead,
        dist=np.asarray(dist),
    )
