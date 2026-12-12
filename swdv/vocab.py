"""The output vocabulary: 53 feeling words, each with a family and a coarse category.

Three levels, coarse to fine:

- **category** (7: Ekman's six plus neutral): what the voice model reports;
- **family** (5: settled, positive, uneasy, heated, low): what the constructed tests score;
- **word** (53): what the text readers answer over. The order below is the readers' output order.
"""

from __future__ import annotations

from typing import NamedTuple

__all__ = ["CATEGORIES", "FAMILIES", "VOCABULARY_ID", "WORDS", "WORD_TABLE", "Word", "family_of"]

VOCABULARY_ID = "feel-53/1"

CATEGORIES: tuple[str, ...] = ('neutral', 'happy', 'angry', 'sad', 'fear', 'disgust', 'surprise')


class Word(NamedTuple):
    """One vocabulary entry."""

    word: str
    family: str
    category: str
    gloss: str


WORD_TABLE: tuple[Word, ...] = (
    Word('calm', 'settled', 'neutral', 'settled, matter-of-fact'),
    Word('curious', 'settled', 'neutral', 'interested, wants to know more'),
    Word('surprised', 'settled', 'surprise', 'taken aback, did not expect it'),
    Word('thoughtful', 'settled', 'neutral', 'weighing it, thinking it through'),
    Word('focused', 'settled', 'neutral', 'concentrating, on the task'),
    Word('confident', 'settled', 'neutral', 'sure of themselves, assured'),
    Word('receptive', 'settled', 'neutral', 'open to it, going along with what was said'),
    Word('warm', 'positive', 'happy', 'kind, caring, reassuring'),
    Word('upbeat', 'positive', 'happy', 'cheerful, pleased'),
    Word('amused', 'positive', 'happy', 'finding it funny'),
    Word('hopeful', 'positive', 'happy', 'optimistic, looking forward'),
    Word('playful', 'positive', 'happy', 'teasing, joking around'),
    Word('excited', 'positive', 'happy', 'energised, thrilled'),
    Word('grateful', 'positive', 'happy', 'thankful, appreciative'),
    Word('proud', 'positive', 'happy', 'pleased with what they or someone else did'),
    Word('relieved', 'positive', 'happy', 'a weight has lifted'),
    Word('affectionate', 'positive', 'happy', 'loving, tender'),
    Word('impressed', 'positive', 'happy', 'admiring, struck by it'),
    Word('content', 'positive', 'happy', 'at ease, satisfied'),
    Word('eager', 'positive', 'happy', 'keen, wants it to happen'),
    Word('unsure', 'uneasy', 'fear', 'hesitant, hedging'),
    Word('anxious', 'uneasy', 'fear', 'worried about what may happen'),
    Word('overwhelmed', 'uneasy', 'fear', 'too much at once, struggling to cope'),
    Word('confused', 'uneasy', 'fear', 'lost, not following'),
    Word('nervous', 'uneasy', 'fear', 'on edge, jittery'),
    Word('afraid', 'uneasy', 'fear', 'scared, alarmed'),
    Word('embarrassed', 'uneasy', 'fear', 'self-conscious, awkward'),
    Word('guilty', 'uneasy', 'fear', 'sorry, blaming themselves'),
    Word('guarded', 'uneasy', 'fear', 'careful, holding something back'),
    Word('tense', 'heated', 'angry', 'strained, tight'),
    Word('defensive', 'heated', 'angry', 'justifying themselves, pushing back'),
    Word('irritated', 'heated', 'angry', 'annoyed, short'),
    Word('frustrated', 'heated', 'angry', 'blocked, fed up'),
    Word('dismissive', 'heated', 'disgust', 'brushing it off, belittling'),
    Word('impatient', 'heated', 'angry', 'wants it to move on, cutting in'),
    Word('angry', 'heated', 'angry', 'openly angry'),
    Word('resentful', 'heated', 'angry', 'bitter about something that has built up'),
    Word('critical', 'heated', 'angry', 'finding fault, disapproving'),
    Word('jealous', 'heated', 'angry', 'envious, feeling left out or threatened'),
    Word('sarcastic', 'heated', 'disgust', 'mocking, saying the opposite with an edge'),
    Word('disgusted', 'heated', 'disgust', 'repelled, appalled'),
    Word('hurt', 'low', 'sad', 'wounded by what was said or done'),
    Word('down', 'low', 'sad', 'sad, low'),
    Word('disappointed', 'low', 'sad', 'let down, expected better'),
    Word('withdrawn', 'low', 'sad', 'shut down, giving little'),
    Word('flat', 'low', 'sad', 'numb, no energy in it'),
    Word('discouraged', 'low', 'sad', 'losing heart, close to giving up'),
    Word('resigned', 'low', 'sad', 'given up arguing, going along without hope'),
    Word('lonely', 'low', 'sad', 'feeling alone, unseen'),
    Word('regretful', 'low', 'sad', 'wishing it had gone differently'),
    Word('tired', 'low', 'sad', 'worn out, drained'),
    Word('grieving', 'low', 'sad', 'mourning a loss'),
    Word('wistful', 'low', 'sad', 'longing, missing something'),
)

WORDS: tuple[str, ...] = tuple(w.word for w in WORD_TABLE)
FAMILIES: tuple[str, ...] = tuple(dict.fromkeys(w.family for w in WORD_TABLE))
_BY_WORD = {w.word: w for w in WORD_TABLE}


def family_of(word: str) -> str:
    """The family of a vocabulary word (``settled`` for anything else)."""
    entry = _BY_WORD.get(word)
    return entry.family if entry else "settled"
