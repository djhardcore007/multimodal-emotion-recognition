"""The voice side: any speech emotion model's output, as the seven categories.

The paper's voice model is emotion2vec+ base (Ma et al., 2024), which reports
nine classes. Its weights are not part of this repository; get them from the
authors (https://github.com/ddlBoJack/emotion2vec, ``iic/emotion2vec_plus_base``).
:func:`categories_from_e2v` turns its nine probabilities into the seven
categories the fusion rules take.
"""

from __future__ import annotations

import numpy as np

from swdv.vocab import CATEGORIES

__all__ = ["E2V_CLASSES", "E2V_TO_CATEGORY", "categories_from_e2v"]

E2V_CLASSES: tuple[str, ...] = (
    "angry", "disgusted", "fearful", "happy", "neutral", "other", "sad", "surprised", "unk",
)  # fmt: skip
"""emotion2vec+ output order (its ``tokens.txt``)."""

E2V_TO_CATEGORY: dict[str, str] = {
    "angry": "angry",
    "disgusted": "disgust",
    "fearful": "fear",
    "happy": "happy",
    "neutral": "neutral",
    "sad": "sad",
    "surprised": "surprise",
}
"""Seven of the nine classes are used; ``other`` and ``unk`` are dropped."""


def categories_from_e2v(probs, labels: tuple[str, ...] = E2V_CLASSES) -> dict[str, float]:
    """Nine model probabilities → the seven categories, renormalised (uniform if empty)."""
    out = dict.fromkeys(CATEGORIES, 0.0)
    for name, p in zip(labels, np.asarray(probs, dtype=np.float64).reshape(-1), strict=True):
        cat = E2V_TO_CATEGORY.get(name)
        if cat is not None:
            out[cat] += float(p)
    total = sum(out.values())
    if total <= 0.0:
        return dict.fromkeys(CATEGORIES, 1.0 / len(CATEGORIES))
    return {c: v / total for c, v in out.items()}
