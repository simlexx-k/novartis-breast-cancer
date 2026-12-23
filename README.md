# Novartis breast cancer progression prediction

[Competition](https://www.kaggle.com/competitions/novartis-breastcancer) · [Data dictionary](https://www.kaggle.com/competitions/novartis-breastcancer/data) · [Evaluation](https://www.kaggle.com/competitions/novartis-breastcancer/overview/evaluation) · [Rules](https://www.kaggle.com/competitions/novartis-breastcancer/rules)

This [Kaggle notebook](novartis.ipynb) ranks patients by risk of earlier breast cancer progression using records through day 99. It combines Cox regression, CatBoost and XGBoost. Higher scores mean earlier expected progression.

The selected ensemble achieved a **mean C-index of 0.6402** in repeated cross-validation on the observational registry. The clinical trial cohort contributes half of Kaggle's score and has no labeled examples in training. The model has no clinical validation.

## Run locally

The pipeline was tested on Ubuntu under WSL with Python 3.14 and GNU Make. Install the [Kaggle CLI](https://github.com/Kaggle/kaggle-cli), authenticate and accept the [competition rules](https://www.kaggle.com/competitions/novartis-breastcancer/rules) before downloading data.

```bash
git clone https://github.com/simlexx-k/novartis-breast-cancer.git
cd novartis-breast-cancer
make setup
make data
make validate
make check
```

The Makefile looks for `kaggle` on your PATH and falls back to `~/.local/bin/kaggle`. Override with `make data KAGGLE=/path/to/kaggle`. Keep the archive, patient data and predictions private. Git ignores both `data/` and `artifacts/`.

## Data and validation

The 1,146 training patients come from an observational registry. There are 606 progression events and 540 right-censored observations. The six synthetic test patients exercise the file format only. Kaggle replaces them and the sample submission at scoring time.

| Training table | Rows | Patients represented |
|---|---:|---:|
| Vital signs | 4,632 | 1,120 |
| Performance status | 4,311 | 1,041 |
| ECG | 2,324 | 930 |
| General quality of life | 1,336 | 889 |
| Breast cancer quality of life | 1,335 | 887 |
| Prior systemic therapy | 1,180 | 622 |
| Prior radiotherapy | 738 | 600 |
| Prior surgery | 909 | 725 |

`features.py` aggregates the histories and visits by patient. It rejects feature dates after day 99, keeps missing measurements distinct from zero counts and omits the trial-incompatible QRS and PR intervals. Neither patient IDs nor outcomes are predictors. The tree models drop constant columns on each training fold, including inactive study-specific codes.

`models.py` fits ridge-penalized Cox regression with Breslow ties and two boosted Cox models. For both tree libraries negative follow-up times encode right censoring. The ensemble averages the three within-study risk ranks. Only the expanded Cox model participates in the blend.

`validate.py` runs five patient folds stratified by event status with three split seeds. Each fold learns its preprocessing from its own training subset. Kaggle computes Harrell's C within each study and averages the two scores equally.

## Local results

Mean fold C-index over 15 folds using seeds 42, 137 and 2026. Fold standard deviations describe variation across splits. The folds overlap across repeats.

| Model | Mean C-index | Fold SD |
|---|---:|---:|
| Baseline Cox, 28 patient features | 0.6097 | 0.0298 |
| Expanded Cox, 63 features | 0.6261 | 0.0267 |
| CatBoost Cox | 0.6276 | 0.0267 |
| XGBoost Cox | 0.6264 | 0.0289 |
| Three-model ensemble | 0.6377 | 0.0303 |
| Ensemble with questionnaires masked only at inference | 0.6402 | 0.0321 |
| **Selected ensemble trained and evaluated without questionnaires** | **0.6402** | **0.0307** |

The selected variant improved the mean in all three repeats and in 10 of 15 folds. This small improvement was measured on the same splits used for model selection. It needs independent confirmation. Both survey tables are still checked for schema compatibility, then their features are set to zero before training and prediction. No change to the template is needed if questionnaire data are sparse.

See `artifacts/metrics.csv` for unrounded results, `artifacts/folds.csv` for split scores, and `artifacts/oof.csv` for per-patient out-of-fold predictions. The selected model's column is `retrained_without_qs`.

## Notebook

`make notebook` rebuilds [novartis.ipynb](novartis.ipynb) from the Python sources. Edit those sources first. `make check` compares the notebook's predictions with `artifacts/submission.csv`. The local CSV contains synthetic cases only.

For a scored run, import the notebook into the competition, attach `novartis-breastcancer`, disable internet, and save a full run. The notebook reads the current test IDs, computes predictions and writes `submission.csv` in the working directory. Submit the saved notebook version through Kaggle.
