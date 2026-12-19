# Spanish News Classification (Real, Fake and Satire): MLP, GRU and BETO

Comparison of three neural network architectures — an **MLP**, a **GRU** and **BETO** (used as a frozen feature extractor) — to classify Spanish-language news as `REAL`, `FAKE` or `SATIRE`.

Academic project for the Data Science course at the Universidad de Costa Rica. The full paper is in [`docs/paper_spanish_fake_news_classification_ES.pdf`](docs/paper_spanish_fake_news_classification_ES.pdf) (written in Spanish).

## Summary

Fake news and satire share formal features that make them hard to tell apart automatically in Spanish. This project compares three architectures on the *Unified and Balanced Spanish Fake News Corpus* (61,674 articles), split 80/10/10 in a stratified way. Models were tuned on the validation set and compared on the test set by macro F1, with 95% bootstrap confidence intervals.

- **Best model: GRU**, with macro F1 of 0.848 (95% CI 0.840–0.856), ahead of BETO (0.818) and the MLP (0.790).
- Satire was the easiest class (F1 > 0.98); telling fake news apart from real news was the hardest.
- LIME and SHAP on a few cases suggest the GRU may rely on source-related cues (party names, social-media residue) rather than on truthfulness, a possible case of shortcut learning.
- Main limitation: BETO was not fine-tuned, which is the most natural next step.

## Main results

Test set (10% stratified split, about 6,168 articles). 95% confidence intervals from a paired bootstrap with 1,000 resamples.

| Model | Text representation | Macro F1 | 95% CI |
|---|---|---|---|
| MLP | Average of SBW word embeddings (300-d) | 0.790 | 0.781 – 0.798 |
| **GRU** | Sequence of frozen SBW embeddings | **0.848** | 0.840 – 0.856 |
| BETO + dense head | Contextual 768-d vectors (no fine-tuning) | 0.818 | 0.810 – 0.827 |

- Differences between models are statistically distinguishable (the confidence intervals of the differences do not include zero).
- **Satire** was the easiest class (F1 > 0.98 in all three models). The difficulty lies in separating **fake** from **real** news (F1 for FAKE: 0.651 MLP, 0.647 BETO, 0.730 GRU).
- With LIME and SHAP on four cases, the GRU seems to rely on source-related cues (party names, social-media residue) more than on truthfulness. This is an indication of *shortcut learning*, not a definitive conclusion given the small sample.

<p align="center">
  <img src="figures/gru_confusion_matrix.png" width="420" alt="GRU confusion matrix on the test set">
  <img src="figures/lime_shap_case2.png" width="560" alt="LIME and SHAP explanation for a real-news case">
</p>

## Data

- **Corpus**: *Unified and Balanced Spanish Fake News Corpus* (Hugging Face, user `gabrielhuav`; Avilés et al., 2026). 61,674 articles labeled 0 = FAKE, 1 = REAL, 2 = SATIRE.
- Original class distribution: 50.2% real, 35.3% fake, 14.5% satire (imbalanced, hence macro F1 and class weights).
- **Embeddings**: 300-dimensional SBW word vectors (Kaggle, `rtatman/pretrained-word-vectors-for-spanish`).
- Because of size and licensing, **the data is not included in this repository**. Download the corpus from its Hugging Face page and store it locally (see "How to reproduce").

## Methodology

1. Cleaning and normalization (lowercasing, URLs, mentions, special characters) and exploratory analysis.
2. Stratified 80/10/10 split with a fixed random seed.
3. Empirical decision on keeping accents (kept: +0.01 macro F1 on validation) and Spanish stop word removal (NLTK).
4. Three models:
   - **MLP**: dense layers of 128 and 64 units on the average of word embeddings.
   - **GRU**: 64 units, 30,000-term vocabulary, 300-token sequences, frozen embeddings.
   - **BETO**: mean pooling over real tokens (max. 256 tokens) + dense head of 128/64 units; no fine-tuning.
5. Training with Adam, batches of 64, categorical cross-entropy with class weights and early stopping (patience 3). Learning-rate sweep {0.0005, 0.001, 0.005, 0.01}, chosen by validation macro F1.
6. Overfitting diagnosis (gap between training and validation macro F1 > 0.1). No model exceeded it, so dropout was not applied.
7. Final evaluation on the test set with bootstrap confidence intervals; interpretability with LIME and SHAP on the best model.

## How to reproduce

Requires Python 3.12 and, ideally, a GPU (developed on Google Colab).

```bash
pip install -r requirements.txt
```

1. Download the corpus and save it as an `.xlsx` file in a local folder, for example `data/`.
2. Open `notebooks/spanish_fake_news_mlp_gru_beto.ipynb` and set the `RUTA_DATOS` variable (the notebook uses Spanish variable names and comments). In the original it pointed to a Google Drive folder; if you are not using Colab, skip the `drive.mount` cell.
3. The SBW embeddings are downloaded with `kagglehub` (you need your own Kaggle credentials).
4. The full notebook is heavy (BETO over about 60,000 texts), so a GPU on Colab is recommended. At the end it exports the models to a local folder ignored by git.

> If GitHub cannot display the notebook because of its size, open it with [nbviewer](https://nbviewer.org/).

## Limitations

- BETO was used **frozen**; fine-tuning would probably improve it and is the main future direction.
- Maximum sequence lengths (300 and 256 tokens) truncate long articles, and satirical articles are much longer (median 369 words vs. 37–38), which may inflate performance on that class.
- Interpretability was reviewed on only 4 cases.

## Repository structure

```
├── notebooks/   # Full code with saved outputs from the final run (Spanish comments)
├── docs/        # Paper in PDF (Spanish)
├── figures/     # Figures used in this README
├── requirements.txt
└── LICENSE
```

## Contributions

Team project. All three authors took part in every stage (code, methodology, analysis of results and paper writing), and design decisions were made jointly.

## Authors

Alejandro Bonilla Cortés · Mariana Sánchez Espinoza · Bryan Segura Rivera — students at the Universidad de Costa Rica.

## Acknowledgements and references

The workflow builds on the course labs. Full references are in the paper.

## License

Code under the MIT license (see [`LICENSE`](LICENSE)). Datasets and pretrained models keep the licenses of their original authors.
