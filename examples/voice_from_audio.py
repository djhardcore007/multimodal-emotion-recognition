"""Read a line with the voice taken from an audio file, using emotion2vec+ base.

    pip install -e ".[voice]"
    python examples/voice_from_audio.py clip.wav "shut up"

emotion2vec+ is not part of this repository. FunASR downloads it from its
authors' release (``iic/emotion2vec_plus_base``) on first use; it has its own
licence. The paper used an 8-bit ONNX export of the same checkpoint, so the
probabilities here can differ slightly from the ones behind the paper's numbers.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import swdv  # noqa: E402
from swdv.voice import E2V_CLASSES, categories_from_e2v  # noqa: E402


def voice_categories(wav: str) -> dict[str, float]:
    """The seven categories for one audio file (16 kHz mono works best)."""
    from funasr import AutoModel

    model = AutoModel(model="iic/emotion2vec_plus_base", disable_update=True)
    res = model.generate(wav, granularity="utterance", extract_embedding=False)[0]
    # labels look like "生气/angry"; keep the English half and put the scores in E2V_CLASSES order
    by_name = {
        lab.split("/")[-1].strip().lower().replace("<unk>", "unk"): float(s)
        for lab, s in zip(res["labels"], res["scores"], strict=True)
    }
    return categories_from_e2v([by_name.get(c, 0.0) for c in E2V_CLASSES])


def main() -> None:
    wav, line = sys.argv[1], sys.argv[2]
    tone = voice_categories(wav)
    models = swdv.load(Path(__file__).resolve().parents[1] / "checkpoints")
    print("voice:", {k: round(v, 3) for k, v in tone.items()})
    for system in ("words", "late_fusion", "override", "conditioned"):
        r = swdv.read(models, line, tone, system=system)
        print(f"{system:12} {r.word:12} {r.family:9} {r.words}")


if __name__ == "__main__":
    main()
