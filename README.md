# Novartis breast cancer progression prediction

[Competition](https://www.kaggle.com/competitions/novartis-breastcancer) · [Data dictionary](https://www.kaggle.com/competitions/novartis-breastcancer/data) · [Evaluation](https://www.kaggle.com/competitions/novartis-breastcancer/overview/evaluation) · [Rules](https://www.kaggle.com/competitions/novartis-breastcancer/rules)

This [Kaggle notebook](novartis.ipynb) ranks patients by risk of earlier breast cancer progression using records through day 99. It averages the within-study ranks of a Cox ensemble and a clinical ranking panel. Higher scores mean earlier expected progression.

The hybrid achieved a **mean C-index of 0.6456** on the original registry splits and **0.6417** on reshuffled splits. The clinical trial cohort contributes half of Kaggle's score and has no labeled examples in training. The model has no clinical validation.

## V82 clinical feature penalties

[V82](V82.md) improved the trial ranking on the registry holdout from
V70's 0.64069 to 0.66412. Against the stronger V79 linear control,
it won all six single group exclusions and 14 of 20 additional folds.
The gain was concentrated in year one. V70 leads publicly at **0.74**.

## V81 external cohort checks

[V81](V81.md) matched registry patients by treatment and monitoring.
It scored 0.64033 against V70's 0.64069 on the full registry holdout.
Three published cohorts provided 90 eligible patients for testing the
baseline component. Matching showed no clear advantage. V81 remains
unsubmitted. V70 leads at **0.74**.

## V80 treatment timing

[V80](V80.md) tested whether the order, gaps and overlap between
medication, radiotherapy and surgery records improve V70's trial ranks.
It corrected 681 holdout pairs that both V70 and V77 missed but
reversed 1,049 they both ranked correctly. It won 6/15 quick folds.
V80 stays local. V70 leads at **0.74**.

## V79 period-balanced ranking

[V79](V79.md) gave extra weight to the most difficult follow-up periods.
It scored 0.62560 against full V70's 0.64069 on the registry holdout.
In a separate comparison, changing preprocessing improved a simpler
linear model in 9/10 new folds. It repeated 93% of V77's changes to
V70's holdout pair orderings. V79 remains local. V70 leads at **0.74**.

## V78 trial ranking by patient matching

[V78](V78.md) estimates progression order using comparable pairs of
matched registry patients. It won 7/10 quick folds but scored 0.63981
against 0.64069 for full V70 on the holdout. The audit found no displayed
Kaggle improvement in seven matched historical changes with local gains.
V78 remains a local experiment. V70 leads at **0.74**.

## V77 nested trial ensemble

[V77](V77.md) combines V70 trial ranks with three models weighted by
their errors on inner folds. It won 9/10 local folds with a mean gain
of 0.01477 and 4/6 V70 transfer checks. A simpler polynomial kernel
blend scored slightly higher. V77 scored **0.73** on Kaggle. The separate
V20 registry comparison is documented in the report.

## V76 masked visit Transformer

[V76](V76.md) learns to recover masked visit measurements before
training on progression. Its trial blend won 7/10 folds against V70
quick but only 3/10 against the simpler 52-feature blend. V76 remains
unsubmitted. V70 remains the public baseline at 0.74.

## V75 conditional survival

[V75](V75.md) fits separate survival models for year one, year two and
later follow-up. It won 8/10 folds against V70 quick, but the mean gain
of 0.00750 had a paired interval spanning zero. Second-year concordance
fell by 0.01732 on the full holdout. V75 remains unsubmitted.

## V74 trial experiment

[V74](V74.md) tests whether a trial model can keep its advantage when
therapy mix and measurement availability change. It preserves V70's
registry predictions. On 574 registry patients scored as trial patients,
the full V70 baseline scored 0.64069 and V74 scored 0.64393. V74 lost
0.01053 on pairs whose earlier progression occurred after the first year.
Keep V70 as the public baseline. V74 remains a local experiment.

## V73 trial experiment

[V73](V73.md) keeps the V70 registry rankings and adds a time-varying
neural survival model to the trial route. On 574 held-out registry patients
scored as trial patients, the blend reached 0.64494 against 0.64069 for
V70. The paired interval includes zero. V70 remains the public baseline
at 0.74. The [V73 notebook](kaggle/v73/novartis_v73.ipynb) scored **0.73**
on Kaggle (submission 60667092).

## V71 registry experiment

[V71 results and reproduction](V71.md) compare the [offline notebook](kaggle/v71/novartis_v71.ipynb)
with the V70 quick replay. V71 keeps the trial route and limits changes to
registry ranks. It improved registry concordance in 15/15 folds, averaging
0.65860 against 0.64390 for V70 quick and 0.66387 for V20. V70 scored
0.74 publicly. V71 scored **0.73** on Kaggle. The [V72 audit](V72.md)
examines how model configuration, sampling and selection affect that comparison.

## Run locally

The pipeline was tested on Ubuntu under WSL with Python 3.14 and GNU Make. Install the [Kaggle CLI](https://github.com/Kaggle/kaggle-cli), authenticate and accept the [competition rules](https://www.kaggle.com/competitions/novartis-breastcancer/rules) before downloading data.

```bash
git clone https://github.com/simlexx-k/novartis-breast-cancer.git
cd novartis-breast-cancer
make setup
make data
make validate
make experiment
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

## Public 0.72 ensemble

The [V13 reconstruction and matched experiments](PEAK_072.md) trace two public notebooks to the same scoring script. The wide clinical panel feeds two branches. SurvivalPFN contributes only to trial predictions.

The [Clinical Cox Trio benchmark](PEAK_072.md#clinical-cox-trio-benchmark) found that averaging its registry ranks with our hybrid raised the mean C-index from 0.64367 to 0.64661 across 30 folds. The paired 95% bootstrap range for the gain includes zero. The experimental notebook keeps trial predictions unchanged. Run `make peak`, `make trio` and `make check-trio` after `make experiment` to reproduce it locally.

## Patient-specific clinical expert weights

The [mixture-of-experts experiment](MIXTURE.md) compared patient-specific, equal and learned constant weights on three clinical models. The adaptive blend scored 0.65389 across the reshuffled checks, versus 0.65428 with equal weights and 0.65472 with the fixed core model. The candidate remains local.

## Trial model with standardized visits

The [distribution shift experiment](DOMAIN.md) keeps Probit for the registry and blends 75% Probit with 25% clinical Cox for the trial. The narrower panel led three new candidates. It scored 0.65472 on reshuffled checks compared with 0.65405 for Probit and 0.65434 for the two-clock mix. The advantage reversed on the original checks. The notebook `artifacts/novartis_domain.ipynb` was tested locally and remains unsubmitted.

## Oblique forests and prior-treatment history

The [forest and treatment history comparison](OBLIQUE.md) tested five trial alternatives on 30 matched folds. Adding history to Probit’s two polynomial rankers gained 0.00017 over standalone Probit on the reshuffled checks, with a paired 95% interval spanning zero. The forest blends did not consistently beat both existing controls. No submission was made.

## Study-specific Probit and two clocks

The [trial transfer experiment](TRANSFER.md) keeps standalone Probit for the registry. It adds compact Cox models and two survival time windows to trial predictions. On reshuffled registry checks the combined mix scored 0.65434 versus 0.65405 for Probit. The difference was uncertain and reversed on the original folds. [Submission 60375348](https://www.kaggle.com/code/simonkosgei/novartis-day-99-probit-two-clocks) scored **0.71** publicly, matching standalone Probit.

## Probit experiment

[Removing one disease-site interaction at a time](PROBIT.md#which-disease-site-interactions-helped) identified one consistent contributor across six split seeds, the interaction of metastatic site count with a prior progression reason. A four-interaction refit scored 0.65472 on reshuffled folds, slightly below the full eight-interaction model at 0.65476. The four-interaction refit remains unsubmitted.

[Clinical feature experiments](PROBIT.md#clinical-features-for-the-polynomial-rankers) tested 23 additional features. Eight disease-site interactions raised reshuffled registry C from 0.65458 to 0.65476, winning 10 of 15 folds. The paired 95% interval includes zero. [Submission 60391239](https://www.kaggle.com/code/simonkosgei/novartis-day-99-probit-disease-burden) scored **0.71** publicly with all eight interactions.

[Probit tuning](PROBIT.md#tuning-the-six-family-model) tested kernel penalties, fold averaging, CatBoost weights and a 12-seed refit. The candidate selected on the original registry folds scored 0.65397 on reshuffled folds, compared with 0.65458 for the submitted model. The original four-seed Probit remains the default.

The [six-family Probit experiment](PROBIT.md) compares the hybrid submission `60352060` with new models on the same patient folds. On reshuffled registry folds, 20% Probit improved mean C from 0.64542 to 0.64801. An exploratory Probit-only model reached 0.65458. [Standalone Probit submission 60359661](https://www.kaggle.com/code/simonkosgei/novartis-day-99-probit-survival) scored **0.71** publicly, matching the earlier hybrid. The 20% blend remains unsubmitted. See [validation and reproduction steps](PROBIT.md#reproduce).

## Trial branch

The [trial experiment](TRIAL.md) keeps the registry at 50% baseline and 50% registry Trio. The selected trial mix uses 45% baseline, 45% trial Trio and 10% compact SurvivalPFN. It raised the average across five registry stress tests from 0.64181 to 0.64456 on reshuffled folds. The simpler mix without PFN performed almost identically. The trial has no labeled examples for direct validation.

[Submission 60352060](https://www.kaggle.com/code/simonkosgei/novartis-day-99-trial-registry-trio) scored **0.71** on the public leaderboard, up from 0.70 for both earlier submissions. The submitted notebook is `artifacts/novartis_trial.ipynb`. See [reproduction steps](TRIAL.md#reproduce) for the required inputs and checks.

## SurvivalPFN experiment

[novartis_pfn.ipynb](novartis_pfn.ipynb) is a separate CPU candidate. Attach the competition and [SurvivalPFN v0.1 Offline Inference, version 1](https://www.kaggle.com/datasets/leoprovorov/survivalpfn-v01-offline/versions/1) to the Kaggle notebook. Keep internet access off. The notebook checks the local checkpoint and inference source before importing the model. It stops if either is missing or different.

The bundle redistributes [SurvivalPFN by Qi et al.](https://github.com/rgklab/SurvivalPFN) and [the authors' checkpoint](https://huggingface.co/shi-ang/SurvivalPFN) under Apache 2.0. The project uses the bundle's inference code directly. The upstream package specifies PyTorch 2.15 or later. This WSL experiment used the available 2.13.0 CPU build with the pinned v0.1 bundle.

Run these commands after the standard setup, data download and `make experiment`. The experiment reuses the saved version 1 predictions and checks every held-out patient set before comparison. Regenerate those predictions if version 1 changes.

```bash
make pfn-setup
make pfn
make check-pfn
```

[pfn.py](pfn.py) supplies the fitting patients as context with event indicators and residual days after day 99. It removes constant features using only the context. The model estimates the event-time distribution for each held-out patient. We rank negative median and negative restricted mean survival times within each study, then average these two ranks.

| PFN weight | Original folds | Reshuffled folds | Folds beating version 1 |
|---|---:|---:|---:|
| 0% (version 1) | 0.64560 | 0.64174 | — |
| **10% (experimental notebook)** | **0.64602** | **0.64249** | **18/30** |
| 25% (initial comparison) | 0.64544 | 0.64238 | 14/30 |
| 50% | 0.64297 | 0.64060 | 10/30 |
| 100% | 0.63320 | 0.63146 | 4/30 |

The 10% weight was chosen after inspecting both sets of folds. Its paired gain was +0.00041 on the original folds (95% patient bootstrap range −0.00120 to +0.00190) and +0.00075 on the reshuffled folds (−0.00072 to +0.00220). Neither range excludes zero. Both use the same patients and omit model selection uncertainty. The experiment leaves the default notebook unchanged.

`artifacts/pfn_summary.csv` records the initial 25% comparison. [pfn_report.py](pfn_report.py) writes the 10% results to `artifacts/pfn_exploratory.csv` and other blend weights and subgroup results to `artifacts/pfn_sensitivity.csv`. It preserves the original held-out ranks when restricting pairs. The subgroup checks are exploratory.

## Study-specific experiment

The first Kaggle submission scored **0.70** on the public leaderboard. Its 50% Cox and 50% clinical blend remains the default. [The experimental notebook](novartis_study.ipynb) changes the trial alone to 25% Cox and 75% clinical. Each patient is ranked only against patients from the same study. Neither model uses trial labels.

Run `make study` to compare five blends and `make check-study` to rebuild and run the experimental notebook. [study.py](study.py) also evaluates a smaller panel that excludes visit timing, adverse-event codes and dose actions. It combines penalized Cox regression, a quadratic pairwise ranker and extra trees fitted to training-fold martingale residuals. Only the two original model groups are needed for inference.

The screening criterion was the equal-weight mean of five registry stress tests. The trial candidate scored 0.64539 versus 0.64522 for the default over 15 folds. The lead reversed on 15 reshuffled folds using seeds 811, 2203 and 4909. Both stages reuse the same registry patients.

| Check on reshuffled folds | Patients | Default | Trial candidate |
|---|---:|---:|---:|
| Standardized visit counts and days | 1,146 | 0.64685 | 0.64596 |
| Standardized visits and erased event, history and medication codes | 1,146 | 0.64775 | 0.64645 |
| Standardized visits and missing ECG | 1,146 | 0.64574 | 0.64444 |
| Frequent assessments and first ECOG ≤ 1 | 505 | 0.64548 | 0.64597 |
| THERAPY2 = 1, MENOSTAT = 2 and first ECOG ≤ 1 | 626 | 0.64375 | 0.64349 |
| **Five-check mean** | | **0.64591** | **0.64526** |

The candidate reduced average absolute rank movement after standardizing visit schedules from 0.64 to 0.34 percentile points. With ECG removed, movement increased from 3.62 to 3.91 points. Every paired 95% patient bootstrap interval for the C-index difference included zero. These tests measure sensitivity to changes in registry inputs. They cannot establish which approach scores better on the hidden trial.

See `artifacts/study_summary.csv` for paired gains and intervals, `artifacts/study_check_drift.csv` for rank changes and [study_experiment.py](study_experiment.py) for subgroup and perturbation definitions. The row named `registry` compares both recipes applied to everyone for diagnostic purposes. The experimental notebook still uses the original recipe for all registry patients.

## Ranking experiment

Several public notebooks reporting 0.72 share a seven-model approach. See [Day 100 Risk Set](https://www.kaggle.com/code/leoprovorov/novartis-day-100-risk-set), [Breasts and Hope](https://www.kaggle.com/code/prvsiyan/breasts-and-hope) and [Clinical Cox + 7-Ranker Blend](https://www.kaggle.com/code/kalidenaiarys/novartis-lb-0-72-clinical-cox-7-ranker-blend). Their leaderboard scores use a different population from local cross-validation.

Our CPU implementation uses a simpler blend with no external weights. [ranking.py](ranking.py) fits two logistic models on comparable pairs, one linear and one with interactions. A third model combines four progression horizons and a fourth uses XGBoost accelerated failure time regression on time after day 99. The panel uses prior treatment recency and duration, and omits visit counts. The notebook gives this panel and the original Cox ensemble equal weight in each study.

| Registry folds | Cox ensemble | Hybrid | Hybrid wins | Paired gain, 95% bootstrap range |
|---|---:|---:|---:|---:|
| Original, seeds 42, 137, 2026 | 0.6402 | 0.6456 | 12/15 | +0.0054 [0.0003, 0.0103] |
| Reshuffled, seeds 713, 1597, 3109 | 0.6379 | 0.6417 | 11/15 | +0.0038 [−0.0011, 0.0084] |

Both sets of splits use the same 1,146 patients. Registry-wide exploratory associations informed feature selection. The results may therefore be optimistic. [compare.py](compare.py) draws 2,000 patient bootstrap samples and applies the same patient counts to every repeat. The ranges condition on fitted predictions and omit training and selection uncertainty. The reshuffled range includes zero.

Run `make experiment` to regenerate paired comparisons and the sensitivity analysis. See `artifacts/ranking_summary.csv` and the two `*_ranking_folds.csv` files for the individual models and a comparison that removes timing features from the new panel.

## Original Cox ensemble

Mean fold C-index over 15 folds using seeds 42, 137 and 2026. Fold standard deviations describe variation across splits. The folds overlap across repeats.

| Model | Mean C-index | Fold SD |
|---|---:|---:|
| Baseline Cox, 28 patient features | 0.6097 | 0.0298 |
| Expanded Cox, 63 features | 0.6261 | 0.0267 |
| CatBoost Cox | 0.6276 | 0.0267 |
| XGBoost Cox | 0.6264 | 0.0289 |
| Three-model ensemble | 0.6377 | 0.0303 |
| Ensemble with questionnaires masked only at inference | 0.6402 | 0.0321 |
| **Cox ensemble trained and evaluated without questionnaires** | **0.6402** | **0.0307** |

The selected variant improved the mean in all three repeats and in 10 of 15 folds. This small improvement was measured on the same splits used for model selection. It needs independent confirmation. Both survey tables are still checked for schema compatibility, then their features are set to zero before training and prediction. No change to the template is needed if questionnaire data are sparse.

See `artifacts/metrics.csv` for unrounded results, `artifacts/folds.csv` for split scores, and `artifacts/oof.csv` for per-patient out-of-fold predictions. The selected model's column is `retrained_without_qs`.

## Notebook

`make notebook` rebuilds [novartis.ipynb](novartis.ipynb) from the Python sources. Edit those sources first. `make check` compares the notebook's predictions with `artifacts/submission.csv`. The local CSV contains synthetic cases only.

For a scored run, import the notebook into the competition, attach `novartis-breastcancer`, disable internet, and save a full run. The notebook reads the current test IDs, computes predictions and writes `submission.csv` in the working directory. Submit the saved notebook version through Kaggle.
