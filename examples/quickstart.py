"""Read one line under three voices, with each system.

    python examples/quickstart.py
    python examples/quickstart.py "oh great"

The voice is given here as probabilities over the seven categories. To get them
from audio, see examples/voice_from_audio.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import swdv  # noqa: E402

VOICES = {
    "laughing": {"happy": 0.8, "neutral": 0.2},
    "angry": {"angry": 0.9, "neutral": 0.1},
    "sad": {"sad": 0.8, "neutral": 0.2},
}


def main() -> None:
    lines = sys.argv[1:] or ["shut up", "my dad died last night"]
    models = swdv.load(Path(__file__).resolve().parents[1] / "checkpoints")
    for line in lines:
        alone = swdv.read(models, line, system="words")
        gate = models.gate_refit(line)
        print(f'\n"{line}"   words alone: {alone.word} ({alone.family})   gate: {gate:.2f}')
        for voice, tone in VOICES.items():
            row = []
            for system in ("late_fusion", "override", "conditioned"):
                r = swdv.read(models, line, tone, system=system)
                row.append(f"{system}: {r.word} ({r.family})")
            print(f"  {voice:9} " + "   ".join(row))


if __name__ == "__main__":
    main()
