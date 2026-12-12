"""How a read of the words and a voice model's output become one reading.

The voice arrives as probabilities over the seven categories
(:data:`swdv.vocab.CATEGORIES`), from any speech emotion model. Three rules,
the ones compared in the paper:

- :func:`late_fusion`: ``p ∝ words^w · voice^(1-w)``. The voice votes for a
  family next to the words and cannot overturn confident words.
- :func:`override`: a share ``trust · gate`` of the reading is the voice's own
  answer; the rest is late fusion.
- :func:`conditioned`: a share ``trust · gate`` goes through the conditioned
  reader's reads of the same words under the deliveries the voice heard
  (:func:`mix_deliveries`, :func:`blend`); the rest is late fusion.

``gate`` is the wording gate's score for the line (:class:`swdv.gate.WordingGate`):
how much of the line's feeling its wording leaves to the voice.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from swdv.reader import Read
from swdv.textfmt import DELIVERIES
from swdv.vocab import CATEGORIES, WORD_TABLE

__all__ = [
    "DEFAULT_WORDS_WEIGHT",
    "MAX_TONES",
    "TONE_FLOOR",
    "blend",
    "conditioned",
    "late_fusion",
    "mix_deliveries",
    "override",
    "voice_prior",
]

DEFAULT_WORDS_WEIGHT = 0.75
"""Exponent on the words in late fusion."""

TONE_FLOOR = 0.12
"""A delivery is read only when the voice gives it at least this much…"""

MAX_TONES = 3
"""…and at most this many deliveries are read per line."""

_CATEGORY_INDEX = np.array([CATEGORIES.index(w.category) for w in WORD_TABLE])
_CATEGORY_COUNT = np.bincount(_CATEGORY_INDEX, minlength=len(CATEGORIES))


def _normalised(tone: Mapping[str, float]) -> np.ndarray | None:
    v = np.array([max(float(tone.get(c, 0.0)), 0.0) for c in CATEGORIES])
    return v / v.sum() if v.sum() > 0 else None


def voice_prior(tone: Mapping[str, float]) -> np.ndarray:
    """The voice as a distribution over the 53 words: each word takes its category's share."""
    out = np.array([max(tone.get(w.category, 0.0), 1e-4) for w in WORD_TABLE], dtype=np.float64)
    out = out / _CATEGORY_COUNT[_CATEGORY_INDEX]
    return np.asarray(out / out.sum())


def _loglinear(words: np.ndarray, voice: np.ndarray, w: float, eps: float) -> np.ndarray:
    log = w * np.log(words + eps) + (1.0 - w) * np.log(voice + eps)
    p = np.exp(log - log.max())
    return np.asarray(p / p.sum())


def late_fusion(alone: Read, tone: Mapping[str, float], words_weight: float = DEFAULT_WORDS_WEIGHT) -> Read:
    """``words^w · voice^(1-w)`` over the words and over the categories.

    An empty or all-zero ``tone`` returns ``alone`` unchanged.
    """
    v = _normalised(tone)
    if v is None:
        return alone
    cats = dict(zip(CATEGORIES, v, strict=True))
    dist = _loglinear(alone[0], voice_prior(cats), words_weight, 1e-6)
    mine = np.array([alone[2][c] for c in CATEGORIES])
    fused = _loglinear(mine, v, words_weight, 1e-4)
    return dist, alone[1], dict(zip(CATEGORIES, (float(x) for x in fused), strict=True))


def override(
    alone: Read,
    tone: Mapping[str, float],
    trust: float,
    gate: float = 1.0,
    words_weight: float = DEFAULT_WORDS_WEIGHT,
) -> Read:
    """A share ``trust · gate`` is the voice's own answer; the rest is late fusion."""
    v = _normalised(tone)
    if v is None:
        return alone
    share = trust * gate
    rest = late_fusion(alone, tone, words_weight)
    if share <= 0.0:
        return rest
    cats = dict(zip(CATEGORIES, v, strict=True))
    dist = share * voice_prior(cats) + (1.0 - share) * rest[0]
    out_cats = {c: share * cats[c] + (1.0 - share) * rest[2][c] for c in CATEGORIES}
    return np.asarray(dist), alone[1], out_cats


def mix_deliveries(
    tone: Mapping[str, float], trust: float, gate: float = 1.0
) -> tuple[dict[str, float], str]:
    """The weights of a delivery-conditioned read, and the delivery that leads.

    Returns ``({delivery or "": weight}, leading delivery)``. A delivery the
    voice gives probability ``p`` gets ``trust · gate · p``; ``""``, the read of
    the words without a delivery, gets the rest. Deliveries under
    :data:`TONE_FLOOR` are not read and only the strongest :data:`MAX_TONES` are
    kept. An empty or all-zero ``tone`` gives ``({"": 1.0}, "")``.
    """
    ranked = sorted(((d, float(tone.get(d, 0.0))) for d in DELIVERIES), key=lambda kv: -kv[1])
    total = sum(max(p, 0.0) for _, p in ranked)
    share = trust * gate
    if total <= 0.0 or share <= 0.0:
        return {"": 1.0}, ""
    kept = [(d, p / total) for d, p in ranked[:MAX_TONES] if p / total >= TONE_FLOOR]
    if not kept:
        return {"": 1.0}, ""
    weights = {d: share * p for d, p in kept}
    weights[""] = 1.0 - sum(weights.values())
    return weights, kept[0][0]


def blend(
    reads: Mapping[str, Read],
    weights: Mapping[str, float],
    tone: Mapping[str, float] | None = None,
    words_weight: float = DEFAULT_WORDS_WEIGHT,
) -> Read:
    """Combine the reads :func:`mix_deliveries` asked for into one.

    Args:
        reads: The turn read under ``""`` (no delivery) and each delivery in ``weights``.
        weights: From :func:`mix_deliveries`.
        tone: When given, the share that stays with the words is late fusion with
            this voice; ``None`` leaves that share to the words alone.
        words_weight: The late-fusion exponent.
    """
    rest = reads[""]
    if tone:
        rest = late_fusion(rest, tone, words_weight)
    total = sum(weights.values())
    dist = weights[""] * rest[0]
    intensity = weights[""] * reads[""][1]
    cats = {c: weights[""] * rest[2][c] for c in CATEGORIES}
    for d, w in weights.items():
        if not d:
            continue
        dist = dist + w * reads[d][0]
        intensity += w * reads[d][1]
        for c in CATEGORIES:
            cats[c] += w * reads[d][2].get(c, 0.0)
    return np.asarray(dist / total), float(intensity / total), {c: v / total for c, v in cats.items()}


def conditioned(
    reader,
    text: str,
    tone: Mapping[str, float],
    trust: float,
    gate: float = 1.0,
    context=(),
    speaker: str = "",
    words_weight: float = DEFAULT_WORDS_WEIGHT,
) -> tuple[Read, str]:
    """The delivery-conditioned reading of one line, and the delivery that led.

    ``reader`` must be the conditioned reader (:attr:`swdv.reader.Reader.deliveries`).
    """
    weights, lead = mix_deliveries(tone, trust, gate)
    order = list(weights)
    reads = dict(zip(order, reader.read_many(text, context, speaker, order), strict=True))
    return blend(reads, weights, tone, words_weight), lead
