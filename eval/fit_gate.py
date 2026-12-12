"""Refit the wording gate with outside examples of words that say the feeling.

Kept for reference: it needs the generated training lines (``readings.jsonl``), which are not
part of this release, and GoEmotions' training split as parquet. Point ``SWDV_TRAIN`` at a
directory holding ``tone/readings.jsonl`` and ``goemotions/train.parquet``.

The first gate's negatives all come from its own generator, and it scores "you lied to me again"
0.91. This refit keeps the method (log-odds lexicon + logistic regression, the same feature code)
and adds, as negatives, GoEmotions training comments that text-only raters gave exactly one
non-neutral label: evidence from people that the words alone carried a feeling. Neutral comments
are left out (whether the voice decides a neutral statement is what CREMA-D tests, not something
to assume). Nothing from any test set is used. Writes checkpoints/gates/gate_refit_new.json (the gate, beside the released one)
and results/gate_refit_metrics.json.
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("SWDV_TRAIN", "train"))
sys.path.insert(0, str(HERE))
from swdv import gate as tg  # noqa: E402

VOCAB, MIN_COUNT, NEUTRAL = 4000, 5, 27
PLAIN_KINDS = {"dialogue turn", "plain everyday lines", "lines whose words already say the feeling"}


def main() -> None:
    rows = [json.loads(x) for x in (ROOT / "tone/readings.jsonl").open()]
    text = [r["text"] for r in rows]
    y = [0 if r["kind"] in PLAIN_KINDS else 1 for r in rows]
    group = [r.get("request", -1 - r.get("dialogue", 0)) for r in rows]
    held = [g % 10 == 0 for g in group]
    src = ["gen"] * len(rows)
    go = pq.read_table(ROOT / "goemotions/train.parquet").to_pylist()
    rng = np.random.default_rng(0)
    for r in go:
        labs = list(r["labels"])
        if len(labs) == 1 and labs[0] != NEUTRAL and len(r["text"].split()) <= 20:
            text.append(r["text"])
            y.append(0)
            held.append(bool(rng.random() < 0.1))
            src.append("goemotions")
    y, held, src = np.array(y), np.array(held), np.array(src)
    # balance: the outside negatives get the total weight of the generator's negatives
    weight = np.ones(len(y))
    n_gen_neg = ((src == "gen") & (y == 0)).sum()
    weight[src == "goemotions"] = n_gen_neg / max((src == "goemotions").sum(), 1)
    df = [Counter(), Counter()]
    mass = [0.0, 0.0]
    for t, lab, h, w in zip(text, y, held, weight, strict=True):
        if not h:
            for g in set(tg.ngrams(t)):
                df[lab][g] += w
            mass[lab] += w
    background = df[0] + df[1]

    def z(w: str) -> float:
        a, a0 = background[w] * 0.1 + 0.01, sum(mass) * 0.1
        y1, y0 = df[1][w] + a, df[0][w] + a
        delta = math.log(y1 / (mass[1] + a0 - y1)) - math.log(y0 / (mass[0] + a0 - y0))
        return delta / math.sqrt(1 / y1 + 1 / y0)

    scores = {w: z(w) for w, c in background.items() if c >= MIN_COUNT}
    vocab = [w for w, _ in sorted(scores.items(), key=lambda kv: -abs(kv[1]))[:VOCAB]]
    stub = tg.WordingGate(vocab, np.zeros(len(vocab) + tg.EXTRA), 0.0)
    x = np.stack([stub.features(t) for t in text])
    lr = LogisticRegression(C=0.3, max_iter=3000).fit(x[~held], y[~held], sample_weight=weight[~held])
    p = lr.predict_proba(x[held])[:, 1]
    gen = src[held] == "gen"
    metrics = {
        "train": int((~held).sum()), "test": int(held.sum()),
        "goemotions_negatives": int((src == "goemotions").sum()),
        "generator_rows": int((src == "gen").sum()),
        "auc_all": float(roc_auc_score(y[held], p)),
        "auc_generator_only": float(roc_auc_score(y[held][gen], p[gen])),
        "acc_generator_only": float(np.mean((p[gen] > 0.5) == y[held][gen])),
        "goemotions_heldout_below_half": float(np.mean(p[~gen] < 0.5)),
    }  # fmt: skip
    out = {"vocab": vocab, "coef": [round(float(c), 5) for c in lr.coef_[0]],
           "intercept": round(float(lr.intercept_[0]), 5), "metrics": metrics}  # fmt: skip
    (HERE / "checkpoints/gates/gate_refit_new.json").write_text(json.dumps(out))
    (HERE / "results/gate_refit_metrics.json").write_text(json.dumps(metrics, indent=1))
    gate = tg.WordingGate.load(HERE / "checkpoints/gates/gate_refit_new.json")
    old = tg.WordingGate.load(HERE / "checkpoints/gates/gate_first.json")
    print(json.dumps(metrics, indent=1))
    for line in ("shut up", "oh great", "you lied to me again", "my dad died last night",
                 "the train leaves at nine", "I got the job", "It's eleven o'clock.", "really"):  # fmt: skip
        print(f"  old {old(line):.2f}  new {gate(line):.2f}  {line}")


if __name__ == "__main__":
    main()
