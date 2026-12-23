# Novartis breast cancer progression prediction

[Competition](https://www.kaggle.com/competitions/novartis-breastcancer) · [Data dictionary](https://www.kaggle.com/competitions/novartis-breastcancer/data) · [Evaluation](https://www.kaggle.com/competitions/novartis-breastcancer/overview/evaluation) · [Rules](https://www.kaggle.com/competitions/novartis-breastcancer/rules)

Rank patients by the risk of earlier progression using information available through day 99. Higher scores mean earlier expected progression. This is a competition model and has no clinical validation.

## Run locally

The WSL workspace already contains the data and Python environment. From the project directory run `make validate` for cross-validation and `make check` to test the code and execute the notebook.

For a fresh installation on Ubuntu with Python 3.14 and an authenticated Kaggle CLI, use these commands.

```bash
make setup
make data
make validate
make check
```

The CLI defaults to `~/.local/bin/kaggle`. Override with `make data KAGGLE=/path/to/kaggle`. Keep the archive, patient data and prediction artifacts private. Both `data/` and `artifacts/` are excluded from version control.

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

`validate.py` runs five patient folds stratified by event status with three split seeds. Each fold learns its preprocessing from its own training subset. Harrell's C is computed within each study and averaged equally across studies. The hidden trial cohort accounts for half of the competition score and has no labeled examples here. Local validation can only estimate the registry component.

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
# novartis-breast-cancer
