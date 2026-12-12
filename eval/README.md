# Evaluation

`battery.py` scores every system in the paper on six tests and writes `results/battery.json`.
`core.py` holds the readers, the vectorised fusion rules and the data loaders; `lines.py` holds
the constructed wordings (development and test) and the corpora's prompt sentences. `fit_gate.py`
is the script that fitted the refitted gate; it needs the generated training lines, which are
not released, and is kept for reference.

## Data layout

Nothing below is redistributed. Point `SWDV_BENCH` at a directory laid out like this:

```
bench/
  out/
    e2v_ship__crema.npz        voice model outputs, one row per clip (see below)
    e2v_ship__ravdess.npz
    e2v_ship__meld_dev.npz
    e2v_ship__meld_test.npz
    e2v_ship__mustardpp.npz    optional; the MUStARD++ test is skipped without it
    meralion__crema.npz        optional second voice model (also ravdess, meld_test)
  data/
    crema_ratings/summaryTable.csv     from the CREMA-D repository (processedResults)
    meld/dev.csv, meld/test.csv        MELD's dev_sent_emo.csv and test_sent_emo.csv
    mustardpp/repo/mustard++_text.csv  from the MUStARD++ repository
```

Each `.npz` has four arrays of equal length:

| Array | Content |
|---|---|
| `ids` | Clip id. CREMA-D: file stem (`1001_IEO_ANG_HI`). RAVDESS: file stem (`03-01-05-01-01-01-01`). MELD: `dia{Dialogue_ID}_utt{Utterance_ID}`. MUStARD++: the utterance `KEY`. |
| `labels` | The corpus label as one of `neutral, happy, angry, sad, fear, disgust, surprise` (RAVDESS also `calm`); empty for MUStARD++. |
| `speakers` | Actor or speaker id (CREMA-D actors are `1001`…`1091`). |
| `probs` | Voice model output per clip. `e2v_ship__*`: emotion2vec+ base's nine class probabilities in the order `angry, disgusted, fearful, happy, neutral, other, sad, surprised, unk`. `meralion__*`: seven probabilities in the order `neutral, happy, sad, angry, fear, disgust, surprise`. |

The paper's emotion2vec+ outputs come from an 8-bit ONNX export of the base checkpoint, run on
each whole clip at 16 kHz mono. Outputs from the original checkpoint will differ slightly, and so
will the last digit of some scores.

## Splits

- CREMA-D actors 1001–1030 are development; actors 1031–1091 and all 24 RAVDESS actors are test.
- MELD uses its own dev and test splits.
- MUStARD++ scenes are split 30/70 by a hash of the scene id.
