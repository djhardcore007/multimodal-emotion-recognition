"""The wording gate: how much of a line's feeling its words leave to the voice.

"Shut up", "oh great", "you idiot" can be play or attack; the voice decides.
"My dad died last night" cannot; the voice only colours it. :class:`WordingGate`
scores a line between the two, from its wording alone: a lexicon of 1- and
2-grams induced with the log-odds-ratio with an informative Dirichlet prior,
weighted by logistic regression (Jurafsky & Martin, SLP3, the chapter on
lexicons for sentiment, affect and connotation). The fusion rules multiply the
voice's say over a reading by this score (:func:`swdv.fusion.mix_deliveries`,
:func:`swdv.fusion.override`).

No dependencies beyond numpy and the standard library.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

__all__ = ["EXTRA", "WordingGate", "ngrams"]

EXTRA = 3
"""Length features after the lexicon entries: ``log(1 + words)``, ``≤ 4 words``, ``≤ 8 words``."""

_TOKEN = re.compile(r"[a-z']+")


def ngrams(text: str) -> list[str]:
    """The lower-cased 1- and 2-grams of a line."""
    toks = _TOKEN.findall(text.lower())
    return toks + [f"{a} {b}" for a, b in zip(toks, toks[1:], strict=False)]


class WordingGate:
    """``g(line)`` in ``[0, 1]``: 1 = the voice decides the feeling, 0 = the words do."""

    def __init__(self, vocab: Sequence[str], coef: np.ndarray, intercept: float) -> None:
        """Bind the lexicon and its weights.

        Raises:
            ValueError: ``coef`` is not one weight per entry plus :data:`EXTRA`.
        """
        if len(coef) != len(vocab) + EXTRA:
            raise ValueError(f"wording gate has {len(coef)} weights for {len(vocab)} entries")
        self._index = {w: i for i, w in enumerate(vocab)}
        self._coef = np.asarray(coef, dtype=np.float64)
        self._intercept = float(intercept)

    @classmethod
    def load(cls, path: str | Path) -> WordingGate:
        """Read a gate file (``vocab``, ``coef``, ``intercept``)."""
        raw = json.loads(Path(path).read_text())
        return cls(raw["vocab"], np.asarray(raw["coef"]), raw["intercept"])

    def features(self, text: str) -> np.ndarray:
        """Presence of each lexicon entry, then the length features."""
        x = np.zeros(len(self._index) + EXTRA)
        for gram in set(ngrams(text)):
            i = self._index.get(gram)
            if i is not None:
                x[i] = 1.0
        n = len(_TOKEN.findall(text.lower()))
        x[-3], x[-2], x[-1] = math.log1p(n), float(n <= 4), float(n <= 8)
        return x

    def __call__(self, text: str) -> float:
        """The share of this line's feeling that its words leave to the voice."""
        z = float(self.features(text) @ self._coef + self._intercept)
        return 1.0 / (1.0 + math.exp(-max(min(z, 30.0), -30.0)))
