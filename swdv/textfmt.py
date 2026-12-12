"""How a turn and its context become the text model's two input segments.

One function, so the model is always asked the question it was trained on.
Segment A is the turn being read; segment B is the conversation
before it, **newest line first**, each line marked ``S:`` (the same speaker) or
``O:`` (the other person). Newest-first because the tokenizer truncates the end
of the longer segment (``longest_first``, both segments always present, B empty
without context): what falls off a long context is its oldest lines.

For the conditioned reader the turn may carry how it was *said*: a short stage
direction in front of the words, ``(laughing voice) shut up``. That reader was
trained on the same line under every delivery, so with the tag it answers ``p(word | words, context, delivery)``; without one it
reads the words alone, as the baseline reader does. The tags are ordinary English on purpose: the
pretrained encoder already knows what a stage direction is.
"""

from __future__ import annotations

from collections.abc import Sequence

__all__ = ["CONTEXT_LINES", "DELIVERIES", "DELIVERY_TAGS", "MAX_TOKENS", "format_turn"]

CONTEXT_LINES = 6
"""Earlier lines kept as context (both speakers)."""

MAX_TOKENS = 160
"""Token budget for both segments together."""

DELIVERY_TAGS: dict[str, str] = {
    "neutral": "(plain voice)",
    "happy": "(laughing voice)",
    "angry": "(angry voice)",
    "sad": "(sad voice)",
    "fear": "(shaky voice)",
    "disgust": "(sneering voice)",
    "surprise": "(startled voice)",
}
"""Voice class → the stage direction put in front of the words. The keys are the
seven categories the voice model reports (:data:`swdv.vocab.CATEGORIES`)."""

DELIVERIES: tuple[str, ...] = tuple(DELIVERY_TAGS)
"""The deliveries a turn can be read under."""


def format_turn(
    text: str,
    context: Sequence[tuple[str, str]] = (),
    speaker: str = "",
    delivery: str = "",
) -> tuple[str, str]:
    """``(segment A, segment B)`` for one read.

    Args:
        text: The words being read.
        context: Earlier ``(speaker label, text)`` lines, oldest first.
        speaker: The label of the person being read, as it appears in ``context``.
        delivery: How the words were said, one of :data:`DELIVERIES`; ``""``
            reads the words alone.

    Returns:
        The turn, and the context rendered newest-first (``""`` without context).

    Raises:
        KeyError: ``delivery`` is not a known delivery.
    """
    lines = []
    for who, said in reversed(list(context)[-CONTEXT_LINES:]):
        said = " ".join(str(said).split())
        if said:
            lines.append(f"{'S' if who == speaker else 'O'}: {said}")
    turn = " ".join(text.split())
    if delivery:
        turn = f"{DELIVERY_TAGS[delivery]} {turn}"
    return turn, " | ".join(lines)
