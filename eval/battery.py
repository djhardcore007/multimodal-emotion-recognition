"""The whole evaluation: every system, one setting chosen on development data, scored on test data.

    SWDV_BENCH=/path/to/bench python eval/battery.py

Tests (development part / test part):
  follow   tone-carried wordings x acted clips; the reading should land in the family the acted
           emotion implies (30 first-draft wordings x 30 CREMA-D actors / 30 new wordings x the
           other 61 CREMA-D actors and all 24 RAVDESS actors)
  stay     emotion-stating wordings x the same clips, pairs where the voice implies another family;
           the reading should keep the words' family (26 / 30 wordings, same actor split)
  crema    CREMA-D clips with the sentence the actor really said, gold = listeners' voice-only
           majority vote (30 actors / 61 actors)
  ravdess  RAVDESS clips with their real sentence, gold = intended emotion (test only)
  meld     MELD dev / test, seven classes
  mustard  MUStARD++ with dialogue context, gold = annotators' implicit emotion as a family
           (scene-hash 30% / 70%); skipped when its voice outputs are not cached

Each tunable system gets one setting: the one with the best mean development score over the
development parts. That setting is then scored on every test part, with bootstrap intervals
(wordings x actors, actors, dialogues, scenes). Writes results/battery.json (or the path in ``SWDV_OUT``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import core as C  # noqa: E402
import lines as L  # noqa: E402

B = 1000
RNG = np.random.default_rng(20261211)
FIXED = {"fixed late fusion (w=0.75)": C.System("lf w=0.75", "lf", w=0.75),
         "fixed conditioned (trust 0.7, first gate)":
             C.System("cond first t=0.7", "cond", tau=0.7, gate="first")}  # fmt: skip


class Constructed:
    """Wordings x clips. ``gold`` per wording: a family to stay in, or None to follow the voice."""

    def __init__(self, name, readers, wordings, clips: C.Clips):
        self.name, self.clips = name, clips
        self.lines = [(readers.line(t), g) for t, g in wordings]
        self.p = C.prior(clips.v)
        implied = [C.EXPECTED.get(e) for e in clips.emo]
        self.valid = np.zeros((len(self.lines), len(clips.emo)), bool)
        for i, (_ln, gold) in enumerate(self.lines):
            for j, fams in enumerate(implied):
                self.valid[i, j] = fams is not None and (gold is None or gold not in fams)
        self.implied = implied
        self.keys = sorted(set(clips.spk))
        self.groups = [np.where(clips.spk == s)[0] for s in self.keys]
        self.hits: dict[str, np.ndarray] = {}
        self.idx = None

    def run(self, system: C.System) -> None:
        if system.name in self.hits:
            return
        hit = np.zeros(self.valid.shape)
        for i, (ln, gold) in enumerate(self.lines):
            fam = C.FAM[system(ln, self.clips.v, self.p)[0].argmax(1)]
            if gold is None:
                hit[i] = [f in (s or ()) for f, s in zip(fam, self.implied, strict=True)]
            else:
                hit[i] = fam == gold
        self.hits[system.name] = hit

    def constant(self) -> dict:
        """The score of always answering one family."""
        out = {}
        for fam in ("settled", "positive", "uneasy", "heated", "low"):
            hit = np.zeros(self.valid.shape)
            for i, (_ln, gold) in enumerate(self.lines):
                hit[i] = [fam in (s or ()) for s in self.implied] if gold is None else fam == gold
            out[fam] = float(hit[self.valid].mean())
        return out

    def score(self, name: str, idx=None) -> float:
        h, v = self.hits[name], self.valid
        if idx is not None:
            h, v = h[np.ix_(*idx)], v[np.ix_(*idx)]
        return float(h[v].mean())

    def resamples(self):
        if self.idx is None:
            n = len(self.lines)
            self.idx = [
                (RNG.integers(0, n, n),
                 np.concatenate([self.groups[k] for k in
                                 RNG.integers(0, len(self.groups), len(self.groups))]))
                for _ in range(B)
            ]  # fmt: skip
        return self.idx


class NaturalTest:
    def __init__(self, readers, nat: C.Natural):
        self.name, self.nat = nat.name, nat
        self.lines = [readers.line(it["text"], it["ctx"], it["speaker"]) for it in nat.items]
        self.p = C.prior(nat.v)
        g = np.array([it["group"] for it in nat.items])
        self.keys = sorted(set(g))
        self.groups = [np.where(g == s)[0] for s in self.keys]
        self.gold = [it["gold"] for it in nat.items]
        self.pred: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.idx = None
        # items that share a line are fused together
        keys: dict[int, list[int]] = {}
        for k, ln in enumerate(self.lines):
            keys.setdefault(id(ln), []).append(k)
        self.batches = [np.array(v) for v in keys.values()]

    def run(self, system: C.System) -> None:
        if system.name in self.pred:
            return
        w, c = np.zeros(len(self.lines), int), np.zeros(len(self.lines), int)
        for rows in self.batches:
            d, cc = system(self.lines[rows[0]], self.nat.v[rows], self.p[rows])
            w[rows], c[rows] = d.argmax(1), cc.argmax(1)
        self.pred[system.name] = (w, c)

    def constant(self) -> dict:
        """The score of always answering one family or one class."""
        if self.nat.metric == "family":
            return {fam: float(np.mean([fam in g for g in self.gold]))
                    for fam in ("settled", "positive", "uneasy", "heated", "low")}
        return {c: C.weighted_f1(self.gold, [c] * len(self.gold)) for c in C.CATS}

    def correct(self, name: str) -> np.ndarray:
        w, c = self.pred[name]
        if self.nat.metric == "family":
            return np.array([C.FAM[i] in g for i, g in zip(w, self.gold, strict=True)])
        return np.array([C.CATS[i] == g for i, g in zip(c, self.gold, strict=True)])

    def score(self, name: str, idx=None) -> float:
        if self.nat.metric == "family":
            ok = self.correct(name)
            return float(ok.mean() if idx is None else ok[idx].mean())
        gold = np.array(self.gold)
        pred = np.array(C.CATS)[self.pred[name][1]]
        if idx is not None:
            gold, pred = gold[idx], pred[idx]
        return C.weighted_f1(gold, pred)

    def resamples(self):
        if self.idx is None:
            self.idx = [
                np.concatenate([self.groups[k] for k in
                                RNG.integers(0, len(self.groups), len(self.groups))])
                for _ in range(B)
            ]  # fmt: skip
        return self.idx


def interval(test, name: str, other: str | None = None) -> dict:
    vals = [test.score(name, ix) - (test.score(other, ix) if other else 0.0)
            for ix in test.resamples()]  # fmt: skip
    lo, hi = np.percentile(vals, [2.5, 97.5])
    point = test.score(name) - (test.score(other) if other else 0.0)
    return {"mean": point, "lo": float(lo), "hi": float(hi)}


def main() -> None:
    readers = C.Readers()
    gap = C.check_against_reference(readers)
    print(f"vectorised fusion vs reference rule: max gap {gap:.2e}")
    assert gap < 1e-6
    gates = ["none", "first", "conf", "refit"]
    fams = C.families(gates)
    out: dict = {"fusion_check_gap": gap, "bootstrap": B}

    # ------------------------------------------------------------ data
    clips = C.acted()
    dev_c, test_c = clips.take(clips.split == "dev"), clips.take(clips.split == "test")
    follow_dev = [(t, None) for t in C.NOVEL]
    follow_test = [(t, None) for t in L.TONE_TEST]
    stay_dev = [(t, f) for f, ts in L.CONTROL_DEV.items() for t in ts]
    stay_test = [(t, f) for f, ts in L.CONTROL_TEST.items() for t in ts]
    crema, crema_dev = C.crema_natural()
    dev = {
        "follow": Constructed("follow", readers, follow_dev, dev_c),
        "stay": Constructed("stay", readers, stay_dev, dev_c),
        "crema": NaturalTest(readers, crema.take(crema_dev)),
        "meld": NaturalTest(readers, C.meld_natural("dev")),
    }
    test = {
        "follow": Constructed("follow", readers, follow_test, test_c),
        "stay": Constructed("stay", readers, stay_test, test_c),
        "crema": NaturalTest(readers, crema.take(~crema_dev)),
        "ravdess": NaturalTest(readers, C.ravdess_natural()),
        "meld": NaturalTest(readers, C.meld_natural("test")),
    }
    must = C.mustard_natural()
    if must is not None:
        dev["mustard"] = NaturalTest(readers, must[0].take(must[1]))
        test["mustard"] = NaturalTest(readers, must[0].take(~must[1]))
    # Follow, Stay, CREMA-D and RAVDESS test parts share actors: one actor draw per resample for all
    actors = test["follow"].keys
    for _ in range(B):
        draw = [actors[k] for k in RNG.integers(0, len(actors), len(actors))]
        for k in ("follow", "stay", "crema", "ravdess"):
            t = test[k]
            at = dict(zip(t.keys, t.groups, strict=True))
            cols = np.concatenate([at[a] for a in draw if a in at])
            if t.idx is None:
                t.idx = []
            if isinstance(t, Constructed):
                n = len(t.lines)
                t.idx.append((RNG.integers(0, n, n), cols))
            else:
                t.idx.append(cols)
    out["n"] = {
        "dev": {k: (int(t.valid.sum()) if isinstance(t, Constructed) else len(t.lines))
                for k, t in dev.items()},
        "test": {k: (int(t.valid.sum()) if isinstance(t, Constructed) else len(t.lines))
                 for k, t in test.items()},
        "wordings": {"follow_dev": len(follow_dev), "follow_test": len(follow_test),
                     "stay_dev": len(stay_dev), "stay_test": len(stay_test)},
        "actors": {"dev": len(dev["follow"].groups), "test": len(test["follow"].groups)},
        "clips": {"dev": len(dev_c.emo), "test": len(test_c.emo)},
        "crema_dropped_ties": int(7442 - len(crema.items)),
    }  # fmt: skip
    print(out["n"])

    # ------------------------------------------------------------ every setting, dev and test
    grid: dict = {}
    for fam, settings in fams.items():
        grid[fam] = {}
        for s in settings:
            row = {"dev": {}, "test": {}}
            for part, tests in (("dev", dev), ("test", test)):
                for k, t in tests.items():
                    t.run(s)
                    row[part][k] = t.score(s.name)
            row["dev_mean"] = float(np.mean(list(row["dev"].values())))
            grid[fam][s.name] = row
        print(f"{fam}: {len(settings)} settings done", flush=True)
    for name, s in FIXED.items():
        row = {"dev": {}, "test": {}}
        for part, tests in (("dev", dev), ("test", test)):
            for k, t in tests.items():
                t.run(s)
                row[part][k] = t.score(s.name)
        row["dev_mean"] = float(np.mean(list(row["dev"].values())))
        grid[name] = {s.name: row}
    out["grid"] = grid

    # ------------------------------------------------------------ one setting per system
    chosen = {fam: max(rows, key=lambda k: rows[k]["dev_mean"]) for fam, rows in grid.items()}
    out["chosen"] = chosen
    ref = chosen["late fusion, baseline reader"]
    table: dict = {}
    for fam, name in chosen.items():
        row = {"setting": name, "dev_mean": grid[fam][name]["dev_mean"], "test": {}, "vs_lf": {}}
        boots, boots_ref = [], []
        for k, t in test.items():
            row["test"][k] = interval(t, name)
            row["vs_lf"][k] = interval(t, name, ref)
            boots.append([t.score(name, ix) for ix in t.resamples()])
            boots_ref.append([t.score(ref, ix) for ix in t.resamples()])
        m = np.mean(boots, 0)
        d = m - np.mean(boots_ref, 0)
        point = float(np.mean([row["test"][k]["mean"] for k in test]))
        point_ref = float(np.mean([test[k].score(ref) for k in test]))
        row["test_mean"] = {"mean": point, "lo": float(np.percentile(m, 2.5)),
                            "hi": float(np.percentile(m, 97.5))}  # fmt: skip
        row["test_mean_vs_lf"] = {"mean": point - point_ref, "lo": float(np.percentile(d, 2.5)),
                                  "hi": float(np.percentile(d, 97.5))}  # fmt: skip
        keep = [i for i, k in enumerate(test) if k != "ravdess"]
        m5 = np.mean([boots[i] for i in keep], 0)
        d5 = m5 - np.mean([boots_ref[i] for i in keep], 0)
        p5 = float(np.mean([row["test"][k]["mean"] for k in test if k != "ravdess"]))
        r5 = float(np.mean([test[k].score(ref) for k in test if k != "ravdess"]))
        row["test_mean_no_ravdess"] = {"mean": p5, "lo": float(np.percentile(m5, 2.5)),
                                       "hi": float(np.percentile(m5, 97.5))}
        row["test_mean_no_ravdess_vs_lf"] = {"mean": p5 - r5, "lo": float(np.percentile(d5, 2.5)),
                                             "hi": float(np.percentile(d5, 97.5))}
        table[fam] = row
        print(f"{fam:52} {name:22} dev {row['dev_mean']:.3f} test {point:.3f}  "
              + "  ".join(f"{k} {v['mean']:.3f}" for k, v in row["test"].items()), flush=True)  # fmt: skip
    out["table"] = table
    out["constant"] = {k: t.constant() for k, t in test.items()}

    # ------------------------------------------------------------ breakdowns on test
    brk: dict = {}
    ft = test["follow"]
    for fam, name in chosen.items():
        h = ft.hits[name]
        brk.setdefault("follow_by_emotion", {})[fam] = {
            e: float(h[:, test_c.emo == e].mean()) for e in sorted(C.EXPECTED)}  # fmt: skip
        st = test["stay"]
        golds = np.array([g for _ln, g in st.lines])
        brk.setdefault("stay_by_family", {})[fam] = {
            f: float(st.hits[name][golds == f][st.valid[golds == f]].mean())
            for f in L.CONTROL_TEST}  # fmt: skip
        ct = test["crema"]
        ok = ct.correct(name)
        gold = np.array(ct.gold)
        brk.setdefault("crema_acc", {})[fam] = {
            "all": float(ok.mean()), "heard_emotion": float(ok[gold != "neutral"].mean()),
            "heard_neutral": float(ok[gold == "neutral"].mean())}  # fmt: skip
        if "mustard" in test:
            mt = test["mustard"]
            w = mt.pred[name][0]
            sar = np.array([it["sarcasm"] for it in mt.nat.items])
            flip = np.array([it["sarcasm"] and not (it["explicit"] & it["gold"])
                             and bool(it["explicit"]) for it in mt.nat.items])  # fmt: skip
            okm = mt.correct(name)
            on_explicit = np.array([C.FAM[i] in it["explicit"]
                                    for i, it in zip(w, mt.nat.items, strict=True)])  # fmt: skip
            brk.setdefault("mustard", {})[fam] = {
                "sarcastic": float(okm[sar].mean()), "not_sarcastic": float(okm[~sar].mean()),
                "flip_n": int(flip.sum()), "flip_on_implicit": float(okm[flip].mean()),
                "flip_on_explicit": float(on_explicit[flip].mean()),
                "heated_share": float(np.mean(C.FAM[w] == "heated")),
            }  # fmt: skip
    # CREMA-D against the emotion the actor was asked for, and tone-carried wordings never trained on
    import json as _json
    seen = _json.loads((C.HERE / "results/overlap_test.json").read_text())["tone_test"][
        "verbatim_in_training"]
    unseen = np.array([ln.text not in seen for ln, _ in ft.lines])
    acted_gold = np.array([it["acted"] for it in test["crema"].nat.items])
    for fam, name in chosen.items():
        h = ft.hits[name]
        brk.setdefault("follow_unseen", {})[fam] = float(h[unseen][ft.valid[unseen]].mean())
        brk.setdefault("follow_seen", {})[fam] = float(h[~unseen][ft.valid[~unseen]].mean())
        pred = np.array(C.CATS)[test["crema"].pred[name][1]]
        brk.setdefault("crema_intended_wf1", {})[fam] = C.weighted_f1(acted_gold, pred)
    brk["follow_unseen_n"] = int(unseen.sum())
    # paired comparisons that the text leans on
    pairs = {
        "cond_refit_minus_over_refit": ("delivery-conditioned, refitted gate",
                                  "voice override, refitted gate"),
        "cond_refit_minus_cond_first": ("delivery-conditioned, refitted gate",
                                       "delivery-conditioned, first gate"),
        "cond_first_minus_over_first": ("delivery-conditioned, first gate",
                                            "voice override, first gate"),
        "cond_refit_minus_cond_none": ("delivery-conditioned, refitted gate",
                                    "delivery-conditioned, no gate"),
        "over_refit_minus_over_none": ("voice override, refitted gate", "voice override, no gate"),
        "over_refit_minus_voice": ("voice override, refitted gate", "voice alone"),
        "lf_minus_voice": ("late fusion, baseline reader", "voice alone"),
    }
    out["pairs"] = {}
    for key, (a, b) in pairs.items():
        if a not in chosen or b not in chosen:
            continue
        row, da = {}, []
        for k, t in test.items():
            row[k] = interval(t, chosen[a], chosen[b])
            da.append([t.score(chosen[a], ix) - t.score(chosen[b], ix) for ix in t.resamples()])
        m = np.mean(da, 0)
        row["mean"] = {"mean": float(np.mean([row[k]["mean"] for k in test])),
                       "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5))}
        m5 = np.mean([d for d, k in zip(da, test, strict=True) if k != "ravdess"], 0)
        row["mean_no_ravdess"] = {
            "mean": float(np.mean([row[k]["mean"] for k in test if k != "ravdess"])),
            "lo": float(np.percentile(m5, 2.5)), "hi": float(np.percentile(m5, 97.5))}
        out["pairs"][key] = row
    out["breakdown"] = brk
    out["gates"] = {
        "crema_sentences": {t: readers.line(t).gates for t in L.CREMA_SENTENCES.values()},
        "ravdess_sentences": {t: readers.line(t).gates for t in L.RAVDESS_SENTENCES.values()},
        "follow_test_mean": {g: float(np.mean([ln.gates[g] for ln, _ in ft.lines])) for g in gates},
        "stay_test_mean": {g: float(np.mean([ln.gates[g] for ln, _ in test["stay"].lines]))
                           for g in gates},
        "meld_test_mean": {g: float(np.mean([ln.gates[g] for ln in test["meld"].lines]))
                           for g in gates},
        "stay_test": {ln.text: ln.gates for ln, _ in test["stay"].lines},
        "follow_test": {ln.text: ln.gates for ln, _ in ft.lines},
        "follow_test_unseen_mean": {g: float(np.mean([ln.gates[g] for (ln, _), u in
                                                      zip(ft.lines, unseen, strict=True) if u]))
                                    for g in gates},
        "follow_test_seen_mean": {g: float(np.mean([ln.gates[g] for (ln, _), u in
                                                    zip(ft.lines, unseen, strict=True) if not u]))
                                  for g in gates},
        "stay_test_by_family": {f: {g: float(np.mean([ln.gates[g] for ln, gold in
                                                      test["stay"].lines if gold == f]))
                                    for g in gates} for f in L.CONTROL_TEST},
    }  # fmt: skip
    # the voice model's own agreement with the labels
    out["voice"] = {
        "crema_test_acc": float(test["crema"].correct("voice").mean()),
        "ravdess_acc": float(test["ravdess"].correct("voice").mean()),
        "meld_test_acc": float(test["meld"].correct("voice").mean()),
    }

    # ------------------------------------------------------------ a second voice model
    try:
        clips2 = C.acted("meralion")
        t2 = clips2.take(clips2.split == "test")
        crema2, dev2 = C.crema_natural("meralion")
        second = {
            "follow": Constructed("follow", readers, follow_test, t2),
            "stay": Constructed("stay", readers, stay_test, t2),
            "crema": NaturalTest(readers, crema2.take(~dev2)),
            "ravdess": NaturalTest(readers, C.ravdess_natural("meralion")),
            "meld": NaturalTest(readers, C.meld_natural("test", "meralion")),
        }
        settings = {s.name: s for ss in fams.values() for s in ss}
        settings.update({s.name: s for s in FIXED.values()})
        out["second_voice"] = {}
        for fam, name in chosen.items():
            row = {}
            for k, t in second.items():
                t.run(settings[name])
                row[k] = t.score(name)
            row["mean"] = float(np.mean(list(row.values())))
            out["second_voice"][fam] = row
        print("second voice model done")
    except FileNotFoundError as e:
        print("second voice model skipped:", e)
    import os

    path = Path(os.environ.get("SWDV_OUT", C.HERE / "results/battery.json"))
    C.dump(path, out)
    print("wrote", path)


if __name__ == "__main__":
    main()
