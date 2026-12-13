# Same Words, Different Voice: Multimodal Emotion Recognition

<p align="center">
  <img src="assets/feeling_wheel.png" alt="Feeling wheel: the 53 feeling words the model can name, in 5 families and 7 voice categories" width="100%">
</p>
<p align="center"><em>The 53 feeling words the model can name: 5 families (inner ring), 7 voice categories (band) and one petal per word.</em></p>

<p align="center">
  <img src="assets/fusion_diagram.png" alt="How the voice and the words are fused: two encoders, a wording gate, and a gated voice override" width="100%">
</p>
<p align="center"><em>How the voice and the words are fused. The wording gate decides how much the voice may change the reading of the words: “shut up” with a laughing voice becomes <b>playful</b> (gate 0.96), while “my aunt died last night” stays <b>grieving</b> (gate 0.05).</em></p>

Code and model checkpoints for the paper **"Same Words, Different Voice: Learning Selective Modality Reliance for Multimodal Emotion Recognition"** (Denglin Jiang and Annie Wang, New York University). The paper is in [`paper/same_words_different_voice.pdf`](paper/same_words_different_voice.pdf).

**Links:** [paper (PDF)](paper/same_words_different_voice.pdf) · [code on GitHub](https://github.com/djhardcore007/multimodal-emotion-recognition) · [model on Hugging Face](https://huggingface.co/florencejiang/multimodal-emotion-recognition) · [how to cite](#citation)

**What this is:** a multimodal emotion recognition system for speech (voice + words → one of 53 feeling words), in which a speech emotion model hears the voice and these text readers decide how far the voice should change the reading of the words. The checkpoints here take text (optionally with a described vocal delivery); they pair with any audio emotion classifier, such as emotion2vec+.

"Shut up" can be playful or angry; the voice decides. "My dad died last night" should not become good news because the speaker sounds cheerful. This repository holds the pieces the paper uses to study that decision:

| Checkpoint | What it is | Size |
|---|---|---|
| `checkpoints/baseline-reader` | Text reader: words and context → 53 feeling words, intensity, 7 categories | 82 MB |
| `checkpoints/conditioned-reader` | The same reader, also trained on each line under seven deliveries ("(laughing voice) shut up") | 82 MB |
| `checkpoints/gates/gate_first.json` | Wording gate: how much of a line's feeling its wording leaves to the voice | 86 KB |
| `checkpoints/gates/gate_refit.json` | The gate refitted with GoEmotions comments as extra negatives (the paper's best gate) | 85 KB |

Both readers are DistilRoBERTa encoders, exported to ONNX and quantised to 8 bits; they run on CPU. The gates are a 4,000-entry lexicon with logistic-regression weights, in plain JSON. The same files are on Hugging Face: <https://huggingface.co/florencejiang/multimodal-emotion-recognition>.

The voice model is **not** included. The paper uses emotion2vec+ base (Ma et al., 2024); any speech emotion model that outputs the seven categories can be plugged in.

## Install

```bash
git clone https://github.com/djhardcore007/multimodal-emotion-recognition
cd multimodal-emotion-recognition
pip install -e .
```

The checkpoints can also be fetched on their own from Hugging Face:

```bash
pip install huggingface_hub
hf download florencejiang/multimodal-emotion-recognition --include "checkpoints/*" --local-dir .
```

## Use

```python
import swdv

models = swdv.load("checkpoints")

# the voice, as probabilities over: neutral, happy, angry, sad, fear, disgust, surprise
laughing = {"happy": 0.8, "neutral": 0.2}

r = swdv.read(models, "shut up", laughing)                 # gated voice override (default)
print(r.word, r.family, r.gate)                             # playful positive 0.96

r = swdv.read(models, "my dad died last night", laughing)
print(r.word, r.family, r.gate)                             # grieving low 0.04
```

`system=` selects the fusion rule: `"override"` (default), `"conditioned"`, `"late_fusion"` or `"words"`. `gate=` selects `"refit"` (default), `"first"` or `"none"`. The default trust and weights are the settings the paper chose on its development data.

```bash
python examples/quickstart.py "oh great"
python examples/voice_from_audio.py clip.wav "shut up"     # needs: pip install -e ".[voice]"
python tests/test_swdv.py
```

## Results in the paper

Six tests, one setting per system chosen on development data, scores on the test parts (emotion2vec+ base as the voice model). Follow and Stay are constructed tests: accuracy at the family level. CREMA-D, RAVDESS and MELD are weighted F1 over seven categories; MUStARD++ is family accuracy against the annotated implicit emotion.

| System | Mean | Follow | Stay | CREMA-D | RAVDESS | MELD | MUStARD++ |
|---|---|---|---|---|---|---|---|
| Voice alone | 0.51 | 0.87 | 0.02 | 0.50 | 0.93 | 0.45 | 0.25 |
| Words alone (baseline reader) | 0.38 | 0.20 | 0.87 | 0.41 | 0.07 | 0.49 | 0.24 |
| Late fusion (baseline reader) | 0.50 | 0.37 | 0.72 | 0.58 | 0.58 | 0.51 | 0.24 |
| Voice override, no gate | 0.56 | 0.50 | 0.78 | 0.54 | 0.75 | 0.50 | 0.27 |
| Voice override, first gate | 0.59 | 0.83 | 0.51 | 0.52 | 0.93 | 0.47 | 0.27 |
| Voice override, refitted gate | 0.62 | 0.78 | 0.71 | 0.54 | 0.93 | 0.48 | 0.27 |
| Conditioned reader, first gate | 0.60 | 0.78 | 0.57 | 0.53 | 0.92 | 0.50 | 0.28 |
| Conditioned reader, refitted gate | 0.62 | 0.83 | 0.63 | 0.53 | 0.92 | 0.49 | 0.28 |

What the paper concludes from this, including what does not work:

- The wording gate is what helps: a gated system scores 0.62 against 0.50 for tuned late fusion. Nearly half of that gain comes from RAVDESS, which has two sentences.
- The conditioned reader adds nothing measurable over a plain gated override (difference −0.3 points, interval includes zero).
- On CREMA-D (listeners' votes) and MELD the gated systems are 1 to 4 points **below** late fusion.
- MUStARD++ is not solved by any system here: always answering "heated" scores 0.59.

Full numbers with bootstrap intervals are in `results/battery.json`.

## Reproducing the evaluation

`eval/battery.py` runs every system. It needs the evaluation corpora and the voice model's cached outputs, which are not redistributed here; `eval/README.md` gives the layout. With that in place:

```bash
SWDV_BENCH=/path/to/bench python eval/battery.py     # about 16 minutes on a laptop CPU
```

## How the checkpoints were trained

- **Readers.** `distilroberta-base`, three epochs, soft targets. Training material: short two-person scenes written by a commercial large language model and interpreted by the same model as a listener (for the conditioned reader, each target line once without delivery information and once under each of seven stage directions: 138,296 readings of 18,223 lines), plus 33,173 GoEmotions comments mapped to the 53-word vocabulary. No labelled speech and no user recordings were used. The generated training text is not part of this release.
- **Gates.** Log-odds lexicon of 1- and 2-grams with an informative Dirichlet prior, weighted by logistic regression, fitted on the generated lines (tone-dependent kinds against plain kinds); the refit adds single-label GoEmotions comments as negatives. `eval/fit_gate.py` is the fitting script, kept for reference.

## Limits and intended use

These checkpoints are released for research on multimodal emotion recognition. Read this before using them for anything else:

- Their training labels are a language model's readings, not human judgments. Agreement with human labels is what the table above shows, and it is modest.
- The readers are English only, and the tone-dependent wordings they were trained on are a list of kinds chosen by the authors.
- Inferring emotion from voice and language is sensitive and can be wrong in ways that matter. Such inference is restricted or prohibited in some settings and jurisdictions, including certain workplace and educational uses. Do not use these models for decisions about people.
- The training labels were produced with a commercial language model. If you build on these weights, review that kind of provider's terms on training with generated outputs and on emotion inference.

## Licence

Code and checkpoints: Apache License 2.0 (`LICENSE`). Third-party material and the licences of the evaluation corpora are listed in `NOTICE.md`.

## Citation

If you use these checkpoints, the wording gates, or the Follow/Stay tests, please cite the paper:

```bibtex
@misc{jiang2026samewords,
  title  = {Same Words, Different Voice: Learning Selective Modality Reliance for Multimodal Emotion Recognition},
  author = {Jiang, Denglin and Wang, Annie},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/djhardcore007/multimodal-emotion-recognition}
}
```
