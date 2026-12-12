"""Shared pieces of the evaluation battery: reads, vectorised fusion rules, data loaders.

The fusion here is :func:`swdv.fusion.mix_deliveries` + :func:`swdv.fusion.blend` written over a
matrix of clips; :func:`check_against_reference` asserts the two agree.

Data is read from the directory named by ``SWDV_BENCH`` (default ``./bench``); see eval/README.md
for its layout. None of it is part of this repository.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from swdv import fusion as F  # noqa: E402
from swdv.fusion import MAX_TONES, TONE_FLOOR  # noqa: E402
from swdv.gate import WordingGate  # noqa: E402
from swdv.reader import load_reader  # noqa: E402
from swdv.textfmt import DELIVERIES  # noqa: E402
from swdv.vocab import CATEGORIES, WORD_TABLE, WORDS, family_of  # noqa: E402
from swdv.voice import E2V_CLASSES, categories_from_e2v  # noqa: E402

import lines as L  # noqa: E402

BENCH = Path(os.environ.get("SWDV_BENCH", "bench"))
CHECKPOINTS = Path(os.environ.get("SWDV_CHECKPOINTS", HERE / "checkpoints"))

NOVEL = [
    "oh you did not just do that", "get lost", "I swear to god", "you are something else",
    "thanks, genius", "well that's just fantastic", "look who finally showed up",
    "nice going", "oh you're hilarious", "I could strangle you", "you little rascal",
    "unreal", "oh for crying out loud", "who asked you", "you think this is funny",
    "well aren't you clever", "I'm not talking to you", "you have got some nerve",
    "alright smartass", "oh come off it", "knock it off", "big deal", "oh wonderful",
    "that's rich", "how could you", "tell me you're joking", "I can't even look at you",
    "you absolute muppet", "yeah yeah very funny", "oh you are in so much trouble",
]  # fmt: skip
"""Development wordings for Follow: tone-dependent lines, looked at while the systems were built."""

EXPECTED: dict[str, set[str]] = {
    "angry": {"heated"},
    "happy": {"positive"},
    "sad": {"low"},
    "fear": {"uneasy"},
    "disgust": {"heated"},
    "surprise": {"settled", "positive"},
}
"""Acted emotion → the families a tone-dependent line may land in. A neutral or calm clip has
no single right family and is not scored."""


def _fix(text: str) -> str:
    """Repair MELD's mis-encoded apostrophes."""
    return re.sub(r"[\x80-\x9f]|Â|â", "'", text).replace("''", "'")


assert tuple(DELIVERIES) == tuple(CATEGORIES)
CATS = tuple(CATEGORIES)
FAM = np.array([family_of(w) for w in WORDS])
CAT_INDEX = np.array([CATS.index(w.category) for w in WORD_TABLE])
CAT_COUNT = np.bincount(CAT_INDEX, minlength=len(CATS))
WORDS_WEIGHT = 0.75
MER_CLASSES = ("neutral", "happy", "sad", "angry", "fear", "disgust", "surprise")
CAT_FAMILY = {"neutral": "settled", "happy": "positive", "angry": "heated", "sad": "low",
              "fear": "uneasy", "disgust": "heated", "surprise": "settled"}  # fmt: skip


# ---------------------------------------------------------------- reads


@dataclass
class Line:
    """Everything the text side says about one line (with its context), read once."""

    text: str
    a2: np.ndarray  # baseline reader, words
    c2: np.ndarray  # baseline reader, categories
    a3: np.ndarray  # conditioned reader with no delivery, words
    c3: np.ndarray
    rd: np.ndarray  # [delivery, word]
    rc: np.ndarray  # [delivery, category]
    gates: dict[str, float] = field(default_factory=dict)


class Readers:
    def __init__(self, checkpoints: Path = CHECKPOINTS) -> None:
        self.cond = load_reader(checkpoints / "conditioned-reader")
        self.base = load_reader(checkpoints / "baseline-reader")
        self.gate_first = WordingGate.load(checkpoints / "gates/gate_first.json")
        self.gate_refit = WordingGate.load(checkpoints / "gates/gate_refit.json")
        self._cache: dict = {}

    def line(self, text: str, ctx=(), speaker: str = "") -> Line:
        key = (text, tuple(map(tuple, ctx)), speaker)
        if key in self._cache:
            return self._cache[key]
        r2 = self.base.read(text, ctx, speaker)
        order = ("", *DELIVERIES)
        reads = dict(zip(order, self.cond.read_many(text, ctx, speaker, order), strict=True))

        def cats(r):
            return np.array([r[2][c] for c in CATS])

        a3 = reads[""][0]
        gates = {"none": 1.0, "first": float(self.gate_first(text)),
                 "conf": float(1.0 - a3.max()), "refit": float(self.gate_refit(text))}
        out = Line(
            text, r2[0], cats(r2), a3, cats(reads[""]),
            np.stack([reads[d][0] for d in DELIVERIES]),
            np.stack([cats(reads[d]) for d in DELIVERIES]), gates,
        )  # fmt: skip
        out._reads = reads  # noqa: SLF001 - for check_against_reference
        self._cache[key] = out
        return out


# ---------------------------------------------------------------- fusion


def norm_rows(v: np.ndarray) -> np.ndarray:
    v = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    s = v.sum(1, keepdims=True)
    return np.divide(v, s, out=np.zeros_like(v), where=s > 0)


def prior(v: np.ndarray) -> np.ndarray:
    """``swdv.fusion.voice_prior`` over rows: the voice as a family-level word prior."""
    out = np.maximum(v[:, CAT_INDEX], 1e-4) / CAT_COUNT[CAT_INDEX]
    return out / out.sum(1, keepdims=True)


def _loglin(a: np.ndarray, b: np.ndarray, w: float, eps: float) -> np.ndarray:
    log = w * np.log(a + eps) + (1.0 - w) * np.log(b + eps)
    p = np.exp(log - log.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def fuse(alone, alone_c, v, p, w, share=0.0, rd=None, rc=None, mode="cond"):
    """Word and category distributions for one line against every row of ``v`` (normalised).

    ``share = trust * gate`` goes to the voice: through the delivery-conditioned readings
    (``mode="cond"``) or to the voice's own prior (``mode="over"``). The rest is
    late fusion ``words^w * voice^(1-w)``. ``share=0`` is plain late fusion.
    """
    dead = v.sum(1) <= 0
    rest_d = _loglin(alone[None, :], p, w, 1e-6)
    rest_c = _loglin(alone_c[None, :], v, w, 1e-4)
    rest_d[dead], rest_c[dead] = alone, alone_c
    if share <= 0.0:
        return rest_d, rest_c
    if mode == "over":
        d = share * p + (1 - share) * rest_d
        c = share * v + (1 - share) * rest_c
        d[dead], c[dead] = alone, alone_c
        return d, c
    order = np.argsort(-v, axis=1, kind="stable")[:, :MAX_TONES]
    wt = np.zeros_like(v)
    rows = np.arange(len(v))[:, None]
    top = np.take_along_axis(v, order, 1)
    wt[rows, order] = np.where(top >= TONE_FLOOR, top, 0.0) * share
    rest = 1.0 - wt.sum(1, keepdims=True)
    return rest * rest_d + wt @ rd, rest * rest_c + wt @ rc


@dataclass(frozen=True)
class System:
    name: str
    kind: str  # voice | words2 | words3 | lf | lf3 | cond | over
    w: float = WORDS_WEIGHT
    tau: float = 0.0
    gate: str = "none"

    def __call__(self, ln: Line, v: np.ndarray, p: np.ndarray):
        n = len(v)
        if self.kind == "voice":
            return p, v
        if self.kind == "words2":
            return np.tile(ln.a2, (n, 1)), np.tile(ln.c2, (n, 1))
        if self.kind == "words3":
            return np.tile(ln.a3, (n, 1)), np.tile(ln.c3, (n, 1))
        if self.kind == "lf":
            return fuse(ln.a2, ln.c2, v, p, self.w)
        if self.kind == "lf3":
            return fuse(ln.a3, ln.c3, v, p, self.w)
        share = self.tau * ln.gates[self.gate]
        return fuse(ln.a3, ln.c3, v, p, self.w, share, ln.rd, ln.rc, self.kind)


WGRID = [round(float(x), 4) for x in np.arange(0.0, 1.001, 0.0625)]
TGRID = [round(float(x), 1) for x in np.arange(0.1, 1.01, 0.1)]


def families(gates: list[str]) -> dict[str, list[System]]:
    """Each tunable system as the list of its settings."""
    fam = {
        "voice alone": [System("voice", "voice")],
        "words alone (baseline reader)": [System("words2", "words2")],
        "words alone (conditioned reader, no tag)": [System("words3", "words3")],
        "late fusion, baseline reader": [System(f"lf w={w}", "lf", w=w) for w in WGRID],
        "late fusion, conditioned reader's untagged read": [
            System(f"lf3 w={w}", "lf3", w=w) for w in WGRID
        ],
    }
    for g in gates:
        label = {"none": "no gate", "first": "first gate", "refit": "refitted gate",
                 "conf": "confidence gate"}[g]  # fmt: skip
        fam[f"voice override, {label}"] = [
            System(f"over {g} t={t}", "over", tau=t, gate=g) for t in TGRID
        ]
        fam[f"delivery-conditioned, {label}"] = [
            System(f"cond {g} t={t}", "cond", tau=t, gate=g) for t in TGRID
        ]
    return fam


def voice_sets() -> list[tuple[str, str, dict[str, float]]]:
    """``(corpus, acted emotion, voice categories)`` for every CREMA-D and RAVDESS clip."""
    out = []
    for corpus in ("crema", "ravdess"):
        z = np.load(BENCH / f"out/e2v_ship__{corpus}.npz", allow_pickle=True)
        for label, probs in zip(z["labels"], z["probs"], strict=True):
            out.append((corpus, str(label), categories_from_e2v(probs, E2V_CLASSES)))
    return out


def check_against_reference(readers: Readers, n: int = 300) -> float:
    """Largest gap between :func:`fuse` and ``swdv.fusion.mix_deliveries`` + ``blend``."""
    rng = np.random.default_rng(0)
    clips = voice_sets()
    worst = 0.0
    for text in ("shut up", "my dad died last night", "It's eleven o'clock.", "oh great"):
        ln = readers.line(text)
        pick = rng.integers(0, len(clips), n)
        v = norm_rows(np.array([[clips[i][2].get(c, 0.0) for c in CATS] for i in pick]))
        for tau, g in ((0.7, ln.gates["first"]), (0.3, 1.0), (1.0, 1.0)):
            d, c = fuse(ln.a3, ln.c3, v, prior(v), WORDS_WEIGHT, tau * g, ln.rd, ln.rc)
            for k, i in enumerate(pick):
                weights, _ = F.mix_deliveries(clips[i][2], tau, g)
                sd, _, sc = F.blend(ln._reads, weights, clips[i][2], WORDS_WEIGHT)  # noqa: SLF001
                worst = max(worst, float(np.abs(sd - d[k]).max()),
                            float(np.abs(np.array([sc[x] for x in CATS]) - c[k]).max()))  # fmt: skip
    return worst


# ---------------------------------------------------------------- voices


def voice_npz(tag: str, name: str):
    """``ids, labels, speakers, V`` (normalised over CATS) for one cached voice model output."""
    z = np.load(BENCH / f"out/{tag}__{name}.npz", allow_pickle=True)
    if tag == "meralion":
        v = np.zeros((len(z["probs"]), len(CATS)))
        for j, c in enumerate(MER_CLASSES):
            v[:, CATS.index(c)] = z["probs"][:, j]
    else:
        v = np.array([[categories_from_e2v(p, E2V_CLASSES).get(c, 0.0) for c in CATS]
                      for p in z["probs"]])  # fmt: skip
    return [str(i) for i in z["ids"]], [str(x) for x in z["labels"]], \
        [str(s) for s in z["speakers"]], norm_rows(v)  # fmt: skip


CREMA_DEV_ACTORS = {str(a) for a in range(1001, 1031)}


@dataclass
class Clips:
    """Acted clips for the constructed tests."""

    corpus: np.ndarray
    ids: np.ndarray
    emo: np.ndarray
    spk: np.ndarray
    v: np.ndarray
    split: np.ndarray  # "dev" | "test"

    def take(self, mask) -> "Clips":
        return Clips(*(getattr(self, f)[mask] for f in
                       ("corpus", "ids", "emo", "spk", "v", "split")))  # fmt: skip


def acted(tag: str = "e2v_ship") -> Clips:
    cols: dict[str, list] = {k: [] for k in ("corpus", "ids", "emo", "spk", "split")}
    vs = []
    for corpus in ("crema", "ravdess"):
        ids, labels, spk, v = voice_npz(tag, corpus)
        vs.append(v)
        for i, lab, s in zip(ids, labels, spk, strict=True):
            cols["corpus"].append(corpus)
            cols["ids"].append(i)
            cols["emo"].append(lab)
            cols["spk"].append(f"{corpus}:{s}")
            cols["split"].append("dev" if corpus == "crema" and s in CREMA_DEV_ACTORS else "test")
    return Clips(*(np.array(cols[k]) for k in ("corpus", "ids", "emo", "spk")),
                 np.concatenate(vs), np.array(cols["split"]))  # fmt: skip


# ---------------------------------------------------------------- natural speech sets


@dataclass
class Natural:
    """Recorded speech with its own words and a human label."""

    name: str
    items: list[dict]  # text, ctx, speaker, gold, group
    v: np.ndarray
    metric: str  # "wf1" over categories | "family" accuracy over word families

    def take(self, mask) -> "Natural":
        idx = np.where(mask)[0]
        return Natural(self.name, [self.items[i] for i in idx], self.v[idx], self.metric)


_VOTE = {"A": "angry", "D": "disgust", "F": "fear", "H": "happy", "N": "neutral", "S": "sad"}


def crema_natural(tag: str = "e2v_ship") -> tuple[Natural, np.ndarray]:
    """CREMA-D clips with the sentence the actor said; gold = listeners' voice-only vote.

    Clips whose voice-only vote is a tie, or that have no row in the ratings table, are dropped. Returns the set and its dev mask (by actor).
    """
    votes = {}
    with (BENCH / "data/crema_ratings/summaryTable.csv").open(newline="") as fh:
        for r in csv.DictReader(fh):
            votes[r["FileName"]] = r["VoiceVote"]
    ids, labels, spk, v = voice_npz(tag, "crema")
    items, keep, dev = [], [], []
    for k, (cid, acted_as, s) in enumerate(zip(ids, labels, spk, strict=True)):
        vote = votes.get(cid, "")
        if vote not in _VOTE:
            continue
        items.append({"id": cid, "text": L.CREMA_SENTENCES[cid.split("_")[1]], "ctx": (),
                      "speaker": "", "gold": _VOTE[vote], "group": f"crema:{s}", "acted": acted_as})  # fmt: skip
        keep.append(k)
        dev.append(s in CREMA_DEV_ACTORS)
    return Natural("crema", items, v[keep], "wf1"), np.array(dev)


def ravdess_natural(tag: str = "e2v_ship") -> Natural:
    """RAVDESS clips with their sentence; gold = the intended emotion (calm counts as neutral)."""
    ids, labels, spk, v = voice_npz(tag, "ravdess")
    items = [{"id": cid, "text": L.RAVDESS_SENTENCES[cid.split("-")[4]], "ctx": (), "speaker": "",
              "gold": "neutral" if lab == "calm" else lab, "group": f"ravdess:{s}"}
             for cid, lab, s in zip(ids, labels, spk, strict=True)]  # fmt: skip
    return Natural("ravdess", items, v, "wf1")


def meld_natural(split: str, tag: str = "e2v_ship") -> Natural:
    ids, labels, _spk, v = voice_npz(tag, f"meld_{split}")
    at = {i: k for k, i in enumerate(ids)}
    by_dia: dict[str, list[dict]] = {}
    with (BENCH / f"data/meld/{split}.csv").open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            by_dia.setdefault(r["Dialogue_ID"], []).append(r)
    items, keep = [], []
    for dia, utts in by_dia.items():
        utts.sort(key=lambda r: int(r["Utterance_ID"]))
        for i, r in enumerate(utts):
            cid = f"dia{dia}_utt{r['Utterance_ID']}"
            if cid not in at:
                continue
            ctx = tuple((u["Speaker"], _fix(u["Utterance"])) for u in utts[max(0, i - 6): i])
            items.append({"id": cid, "text": _fix(r["Utterance"]), "ctx": ctx,  # noqa: SLF001
                          "speaker": r["Speaker"], "gold": labels[at[cid]], "group": dia})  # fmt: skip
            keep.append(at[cid])
    return Natural(f"meld_{split}", items, v[keep], "wf1")


MUSTARD_FAMILY = {
    "Ridicule": {"heated"}, "Frustration": {"heated"}, "Disgust": {"heated"}, "Anger": {"heated"},
    "Sadness": {"low"}, "Happiness": {"positive"}, "Excitement": {"positive"},
    "Fear": {"uneasy"}, "Neutral": {"settled"}, "Surprise": {"settled", "positive"},
}  # fmt: skip


def mustard_natural(tag: str = "e2v_ship") -> tuple[Natural, np.ndarray] | None:
    """MUStARD++ utterances with context; gold = the annotators' implicit emotion, as a family.

    Returns the set and its dev mask (scene hash), or ``None`` when the voice outputs are missing.
    """
    path = BENCH / f"out/{tag}__mustardpp.npz"
    if not path.exists():
        return None
    ids, _labels, _spk, v = voice_npz(tag, "mustardpp")
    at = {i: k for k, i in enumerate(ids)}
    scenes: dict[str, list[dict]] = {}
    with (BENCH / "data/mustardpp/repo/mustard++_text.csv").open(
        newline="", encoding="utf-8", errors="replace"
    ) as fh:
        for r in csv.DictReader(fh):
            scenes.setdefault(r["SCENE"], []).append(r)

    def clean(s: str) -> str:
        return re.sub(r"\s+", " ", s).strip()

    items, keep, dev = [], [], []
    for scene, rows in scenes.items():
        utt = [r for r in rows if r["KEY"].endswith("_u") and r["Sarcasm"] != ""]
        if not utt or utt[0]["KEY"] not in at or utt[0]["Implicit_Emotion"] not in MUSTARD_FAMILY:
            continue
        u = utt[0]
        ctx = tuple((r["SPEAKER"], clean(r["SENTENCE"])) for r in rows if "_c_" in r["KEY"])[-6:]
        items.append({
            "id": u["KEY"], "text": clean(u["SENTENCE"]), "ctx": ctx, "speaker": u["SPEAKER"],
            "gold": MUSTARD_FAMILY[u["Implicit_Emotion"]],
            "explicit": MUSTARD_FAMILY.get(u["Explicit_Emotion"], set()),
            "sarcasm": u["Sarcasm"] == "1", "group": scene, "show": u["SHOW"],
        })  # fmt: skip
        keep.append(at[u["KEY"]])
        dev.append(int(hashlib.md5(scene.encode()).hexdigest(), 16) % 10 < 3)  # noqa: S324
    return Natural("mustard", items, v[keep], "family"), np.array(dev)


def weighted_f1(gold, pred) -> float:
    """Weighted F1 over the classes present in ``gold``."""
    g, p = np.array(list(gold)), np.array(list(pred))
    f1, weight = [], []
    for c in sorted(set(g.tolist())):
        tp = np.sum((g == c) & (p == c))
        fp = np.sum((g != c) & (p == c))
        fn = np.sum((g == c) & (p != c))
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
        weight.append(np.sum(g == c))
    w = np.array(weight) / np.sum(weight)
    return float(np.sum(w * np.array(f1)))


def dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1))
