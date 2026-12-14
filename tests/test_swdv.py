"""Checks that need only the checkpoints: `python -m pytest tests` or `python tests/test_swdv.py`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import swdv  # noqa: E402
from swdv import fusion  # noqa: E402
from swdv.vocab import CATEGORIES, WORDS  # noqa: E402

MODELS = swdv.load(ROOT / "checkpoints")
LAUGH = {"happy": 0.8, "neutral": 0.2}
ANGRY = {"angry": 0.9, "neutral": 0.1}


def test_checkpoints_load_and_verify():
    assert len(WORDS) == 53 and len(CATEGORIES) == 7
    assert MODELS.conditioned.deliveries and not MODELS.baseline.deliveries


def test_reads_are_distributions():
    for reader in (MODELS.baseline, MODELS.conditioned):
        dist, intensity, cats = reader.read("I got the job")
        assert abs(dist.sum() - 1) < 1e-6 and 0 <= intensity <= 1
        assert abs(sum(cats.values()) - 1) < 1e-6


def test_gate_separates_the_papers_examples():
    assert MODELS.gate_refit("shut up") > 0.8
    assert MODELS.gate_refit("my dad died last night") < 0.2


def test_tone_dependent_line_follows_the_voice():
    for system in ("override", "conditioned"):
        assert swdv.read(MODELS, "shut up", LAUGH, system=system).family == "positive"
        assert swdv.read(MODELS, "shut up", ANGRY, system=system).family == "heated"


def test_explicit_line_stays_with_the_words():
    for system in ("override", "conditioned"):
        assert swdv.read(MODELS, "my dad died last night", LAUGH, system=system).family == "low"


def test_zero_trust_is_late_fusion():
    alone = MODELS.conditioned.read("oh great")
    a = fusion.override(alone, LAUGH, 0.0)[0]
    b = fusion.late_fusion(alone, LAUGH)[0]
    assert np.allclose(a, b)


def test_baseline_refuses_deliveries():
    try:
        MODELS.baseline.read_many("shut up", (), "", ("happy",))
    except ValueError:
        return
    raise AssertionError("baseline reader accepted a delivery")


def test_read_accepts_capitalised_and_emotion2vec_keys():
    # these keys used to be dropped silently, losing the voice
    expected = swdv.read(MODELS, "shut up", LAUGH)
    capitalised = swdv.read(MODELS, "shut up", {"Happy": 0.8, "Neutral": 0.2})
    assert capitalised.word == expected.word and np.allclose(capitalised.dist, expected.dist)
    fear = swdv.read(MODELS, "shut up", {"fear": 0.9, "neutral": 0.1})
    fearful = swdv.read(MODELS, "shut up", {"fearful": 0.9, "neutral": 0.1})
    assert np.allclose(fear.dist, fearful.dist)


def test_read_takes_full_emotion2vec_output():
    # other/unk are dropped as in categories_from_e2v; FunASR's "中文/english" labels are read
    expected = swdv.read(MODELS, "shut up", LAUGH)
    full = swdv.read(MODELS, "shut up", {"happy": 0.8, "neutral": 0.2, "other": 0.05, "unk": 0.05})
    assert np.allclose(full.dist, expected.dist)
    raw = swdv.read(MODELS, "shut up", {"开心/happy": 0.8, "中立/neutral": 0.2, "<unk>": 0.1})
    assert np.allclose(raw.dist, expected.dist)


def test_read_rejects_unknown_tone_keys():
    for tone in ({"happiness": 0.8}, {"happy": 0.5, "joy": 0.5}):
        try:
            swdv.read(MODELS, "shut up", tone)
        except ValueError:
            continue
        raise AssertionError(f"read accepted tone {tone}")


def test_read_rejects_unknown_gate():
    try:
        swdv.read(MODELS, "shut up", LAUGH, gate="refitted")
    except ValueError:
        return
    raise AssertionError("read accepted gate='refitted'")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
