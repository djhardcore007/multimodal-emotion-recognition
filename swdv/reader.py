"""The text readers: a turn and its context → a distribution over the 53 words.

Two checkpoints share this code:

- ``baseline-reader``: reads the words (and up to six earlier lines) alone;
- ``conditioned-reader``: additionally trained on the same line under each of
  seven deliveries, so it also answers ``p(word | words, context, delivery)``
  when the turn carries a stage direction (:mod:`swdv.textfmt`).

Both are distilroberta-base fine-tuned, exported to ONNX and quantised to int8.
Each returns the word distribution, an intensity in ``[0, 1]`` and its own
seven-category distribution.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from swdv.textfmt import MAX_TOKENS, format_turn
from swdv.vocab import CATEGORIES, WORDS

__all__ = ["MANIFEST", "Read", "Reader", "load_reader"]

MANIFEST = "manifest.json"

Read = tuple[np.ndarray, float, dict[str, float]]
"""One read: ``(probabilities over WORDS, intensity, probabilities over CATEGORIES)``."""

THREADS_ENV = "SWDV_THREADS"
"""Intra-op threads of the ONNX session (default: two, or one on a one-core host)."""


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / max(temperature, 1e-6)
    z = z - z.max()
    p = np.exp(z)
    return np.asarray(p / p.sum())


class Reader:
    """A fine-tuned text encoder: a turn and its context → words, intensity, categories."""

    def __init__(
        self,
        model_path: Path,
        tokenizer_path: Path,
        *,
        temperature: float = 1.0,
        max_tokens: int = MAX_TOKENS,
        threads: int | None = None,
        deliveries: bool = False,
    ) -> None:
        """Load the graph and its tokenizer.

        ``deliveries`` says the graph was trained on delivery-tagged lines; only
        then may :meth:`read_many` be asked for a delivery.

        Raises:
            FileNotFoundError: A file is missing.
            ValueError: The graph's output is not one logit per vocabulary word.
        """
        for path in (model_path, tokenizer_path):
            if not path.is_file():
                raise FileNotFoundError(f"reader file not found: {path}")
        import onnxruntime as ort
        from tokenizers import Tokenizer

        if threads is None:
            raw = os.environ.get(THREADS_ENV, "").strip()
            threads = int(raw) if raw else max(1, min(2, os.cpu_count() or 1))
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._session: Any = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._tokenizer: Any = Tokenizer.from_file(str(tokenizer_path))
        self._tokenizer.enable_truncation(max_length=max_tokens, strategy="longest_first")
        self._tokenizer.no_padding()
        self._temperature = temperature
        self.deliveries = deliveries
        self._pad = self._tokenizer.token_to_id("<pad>") or 0
        width = self._session.get_outputs()[0].shape[-1]
        if width != len(WORDS):
            raise ValueError(f"text graph has {width} outputs; the vocabulary has {len(WORDS)}")

    def read(self, text: str, context: Sequence[tuple[str, str]] = (), speaker: str = "") -> Read:
        """One turn, the words alone."""
        return self.read_many(text, context, speaker, ("",))[0]

    def read_many(
        self,
        text: str,
        context: Sequence[tuple[str, str]],
        speaker: str,
        deliveries: Sequence[str],
    ) -> list[Read]:
        """The same turn under each of ``deliveries`` (``""`` = the words alone), one batch.

        Args:
            text: The words being read.
            context: Earlier ``(speaker label, text)`` lines, oldest first.
            speaker: The label of the person being read, as it appears in ``context``.
            deliveries: Members of :data:`swdv.textfmt.DELIVERIES`, or ``""``.

        Raises:
            ValueError: A delivery was asked of a graph not trained on them.
        """
        if any(deliveries) and not self.deliveries:
            raise ValueError("this reader was not trained on deliveries")
        encs = [self._tokenizer.encode(*format_turn(text, context, speaker, d)) for d in deliveries]
        width = max(len(e.ids) for e in encs)
        ids = np.full((len(encs), width), self._pad, dtype=np.int64)
        mask = np.zeros((len(encs), width), dtype=np.int64)
        for row, e in enumerate(encs):
            ids[row, : len(e.ids)] = e.ids
            mask[row, : len(e.ids)] = e.attention_mask
        logits, intensity, cats = self._session.run(
            ["logits", "intensity", "categories"], {"input_ids": ids, "attention_mask": mask}
        )
        intensity = np.reshape(intensity, -1)
        out: list[Read] = []
        for row in range(len(encs)):
            categories = {
                c: float(p) for c, p in zip(CATEGORIES, _softmax(cats[row]), strict=True)
            }
            out.append((_softmax(logits[row], self._temperature), float(intensity[row]), categories))
        return out


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_reader(directory: str | Path, *, verify: bool = True) -> Reader:
    """Load a reader from a checkpoint directory (``manifest.json`` and the files it names).

    Raises:
        FileNotFoundError: The manifest or a file it names is missing.
        ValueError: The manifest's word list is not :data:`swdv.vocab.WORDS`, or a
            file does not match its recorded sha256 (``verify``).
    """
    root = Path(directory)
    manifest_path = root / MANIFEST
    if not manifest_path.is_file():
        raise FileNotFoundError(f"no {MANIFEST} in {root}")
    manifest = json.loads(manifest_path.read_text())
    if list(manifest.get("words", [])) != list(WORDS):
        raise ValueError(f"checkpoint in {root} was trained on another word table")
    t = manifest["text"]
    digests: dict[str, str] = manifest.get("sha256", {})
    paths = []
    for name in (t["model"], t["tokenizer"]):
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"{name} (named by {manifest_path}) not found")
        if verify and digests.get(name) and _sha256(path) != digests[name]:
            raise ValueError(f"{path} does not match the manifest's sha256")
        paths.append(path)
    return Reader(
        paths[0],
        paths[1],
        temperature=float(t.get("temperature", 1.0)),
        max_tokens=int(t.get("max_tokens", MAX_TOKENS)),
        deliveries=bool(t.get("deliveries", False)),
    )
