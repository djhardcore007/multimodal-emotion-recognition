"""The constructed wordings, split into development and test.

Development: the 30 held-out tone-carried wordings and the 26 emotion-stating control lines of the
first draft. Every setting of every system was already looked at on these, so nothing reported as a
test result uses them.

Test: written on 2026-12-10 in one sitting, before any system was scored on them, and not edited
afterwards (results/overlap_test.json records which of them occur in the training scenes).

The first draft's four neutral control lines ("the meeting is at three") are gone: CREMA-D's human
ratings show listeners hear the voice on such lines, so "stay with the words" was the wrong gold.
Neutral content is now tested on the real CREMA-D and RAVDESS sentences with their own labels.
"""

from __future__ import annotations

TONE_TEST = [
    "oh that's just perfect", "you've got to be kidding", "nice one", "well done you",
    "sure, whatever you say", "oh shut it", "you're unbelievable", "look at you",
    "get out of here", "I'm going to kill you", "you cheeky thing", "oh here we go",
    "seriously", "good for you", "you're such a pain", "well look at that", "oh please",
    "you didn't", "don't you dare", "what is wrong with you", "oh that's hilarious",
    "way to go", "you're killing me", "I can't with you", "oh you would",
    "thanks for nothing", "what a surprise", "you monster", "stop, just stop",
    "of course you did",
]  # fmt: skip

CONTROL_DEV: dict[str, list[str]] = {
    "low": [
        "my dad died last night", "I didn't get the job", "we had to put the dog down",
        "I miss her so much", "I failed the exam again", "nobody came to my birthday",
        "I'm so tired of being alone", "they cancelled the wedding",
    ],
    "positive": [
        "I got the job", "we're having a baby", "I passed the exam",
        "thank you so much for helping me", "I love spending time with you",
        "that was the best day of my life", "I'm so proud of you", "we won the game",
    ],
    "uneasy": [
        "I'm really scared about the surgery", "I don't know if I can do this",
        "I'm worried about the results", "what if something goes wrong",
        "I'm so nervous about tomorrow",
    ],
    "heated": [
        "you lied to me again", "I'm so sick of your excuses", "stop blaming me for everything",
        "you never listen to me", "that is completely unacceptable",
    ],
}  # fmt: skip

CONTROL_TEST: dict[str, list[str]] = {
    "low": [
        "my grandmother passed away this morning", "I lost my job today", "she left me",
        "I didn't make the team", "our cat died yesterday", "I feel so empty without him",
        "nobody remembered my birthday", "I failed my driving test again",
    ],
    "positive": [
        "I got into the program", "we just got engaged", "I finally paid off my loan",
        "thank you, that means a lot to me", "I had such a lovely time tonight",
        "I'm really happy for you", "we won the championship", "the test came back clear",
    ],
    "uneasy": [
        "I'm terrified of the operation", "I'm not sure I can handle this",
        "I'm dreading the interview", "what if they say no", "I'm anxious about the flight",
        "I keep worrying about the baby", "I'm scared I'll mess it up",
    ],
    "heated": [
        "you broke your promise again", "I'm fed up with your lies", "stop interrupting me",
        "you always do this to me", "this is completely unfair", "I'm furious with you",
        "you had no right to do that",
    ],
}  # fmt: skip

CREMA_SENTENCES = {
    "IEO": "It's eleven o'clock.",
    "TIE": "That is exactly what happened.",
    "IOM": "I'm on my way to the meeting.",
    "IWW": "I wonder what this is about.",
    "TAI": "The airplane is almost full.",
    "MTI": "Maybe tomorrow it will be cold.",
    "IWL": "I would like a new alarm clock.",
    "ITH": "I think I have a doctor's appointment.",
    "DFA": "Don't forget a jacket.",
    "ITS": "I think I've seen this before.",
    "TSI": "The surface is slick.",
    "WSI": "We'll stop in a couple of minutes.",
}
RAVDESS_SENTENCES = {"01": "Kids are talking by the door.", "02": "Dogs are sitting by the door."}
