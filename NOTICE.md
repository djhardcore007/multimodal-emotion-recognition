# Third-party material

## Inside the checkpoints

- **distilroberta-base** (Sanh et al., 2019), Apache License 2.0: the encoder both readers were fine-tuned from, and its tokenizer.
- **GoEmotions** (Demszky et al., 2020), Apache License 2.0: 33,173 comments were part of the readers' training data; single-label comments were negatives for the refitted gate.

## Not included, needed to reproduce the paper

- **emotion2vec+ base** (Ma et al., 2024), the voice model. Distributed by its authors under their own model licence: <https://github.com/ddlBoJack/emotion2vec>.
- **MERaLiON-SER** (the second voice model in the paper), MERaLiON Public Licence.
- **CREMA-D** (Cao et al., 2014), Open Database License. Listener ratings from the corpus repository.
- **RAVDESS** (Livingstone and Russo, 2018), CC BY-NC-SA 4.0.
- **MELD** (Poria et al., 2019), GPL-3.0.
- **MUStARD++** (Ray et al., 2022), released for research purposes without a stated licence.

No audio, transcripts, labels or model outputs from these corpora are in this repository. `eval/lines.py` contains the twelve CREMA-D and two RAVDESS prompt sentences, which the evaluation needs as text.
