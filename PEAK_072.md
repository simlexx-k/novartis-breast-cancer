# What the public 0.72 ensemble actually runs

**The strongest registry candidate combines our hybrid and the Clinical Cox Trio.** The equal rank blend averaged 0.64661 across 30 matched folds, up from 0.64367 for the hybrid. Its uncertainty interval includes zero. The existing submission stays unchanged. The full seven-component leaderboard score and the effect of SurvivalPFN in the hidden trial remain unverified locally.

## Source trail

The final scoring cells in [Day 100 Risk Set](https://www.kaggle.com/code/leoprovorov/novartis-day-100-risk-set) and [What Survives Distribution Shift](https://www.kaggle.com/code/areebbb/novartis-what-survives-distribution-shift-0-72) execute the same embedded Python program and overwrite earlier predictions. The string in each downloaded copy matches [SpeedSci's V13, version 1](https://www.kaggle.com/code/caoyupeng/novartis-bc-v13-peak-072?scriptVersionId=386179584) byte for byte. The two notebooks therefore provide one recipe. The 0.72 figure is a public leaderboard reference.

[peak_reference.py](peak_reference.py) checks the SHA-256 fingerprint before loading code. It extracts the two weight dictionaries and nine embedded modules from the syntax tree. If the downloaded notebooks are in `artifacts/research/`, it also checks their embedded scripts without executing notebook cells.

## How the final predictions are built

Each column sums to 100%. The script ranks patients separately within each study before combining components. It ranks that sum again. Ties receive their average rank.

| Component | Trial (1) | Registry (2) |
|---|---:|---:|
| Wide clinical panel | 42% | 39% |
| Roman M Clinical Cox Trio | 21% | 20% |
| Day 100 | 21% | 19% |
| Probit ensemble | 8% | 10% |
| Discrete-time CatBoost hazard | 4% | 5% |
| Malyshev Danil ridge Cox and Extra Trees | 2% | 3% |
| Study-specific extra models | 2% | 4% |

The key dependency is that **Day 100 reuses the wide panel**. Let R be the within-study percentile rank, W the ranked wide panel and P the ranked PFN output. C and O are clinical ridge Cox and a Cox fit that gives more weight to events with more comparable patients. H is the mean of four horizon probabilities.

```text
Trial Cox        = R(0.65 R(C) + 0.35 R(O))
Trial Day 100    = R(0.65 (0.65 W + 0.35 Trial Cox) + 0.35 P)
Registry Day 100 = R(0.65 W + 0.35 R(H))
```

Multiplying coefficients along these paths gives 50.87% for W in the trial and 51.35% in the registry. **PFN appears only in the trial**, with a path product of 21% × 35% = 7.35%. Intermediate ranking means none of these products measures the actual effect on patient order. The original script skips PFN outside Kaggle. Our local reconstruction explicitly enables it using the pinned offline bundle.

### What differs from our submitted models

- **Wide panel.** V13 creates 490 fields on the full training set. It drops constants and fields with fewer than ten values different from the mode after filling missing values with zero. Excluding visit schedule fields leaves 337 fields. Removing sparse coding blocks leaves 210. A 115-field subset covers baseline characteristics, prior treatment, ECOG and questionnaires. Our registry model excludes questionnaires.
- **Longitudinal measurements.** The wide panel uses first, last, minimum, maximum, mean, a 30-day slope, baseline, late value and change. Baseline favors the latest pre-treatment value through day zero, then the earliest available through day 14. The late window starts on day 56. It derives BMI from each patient's median height and clips QTc to 300–650. Prior therapy features include timing, treatment class and response.
- **Nine wide learners.** One ridge Cox, six XGBoost Cox fits and two Extra Trees regressions on martingale residuals. One clinical XGBoost gets 22% of the panel. The other 78% mixes an equal-weight three-model average with a second grouping of ridge, boosted and tree predictions. The ridge preprocessing uses median imputation, indicators above 5% missingness, 1st and 99th percentile clipping and standardization.
- **Trio.** A study-specific blend of compact, clinical and extended feature sets gets 63%. XGBoost Cox gets 22% and linear Cox 15%. CatBoost Cox and horizon classifiers use five seeds. Horizons here are 150, 300 and 540 days **after** day 99.
- **Registry Day 100.** Four histogram gradient boosting classifiers use days 182, 365, 548 and 730 **from baseline**. Each excludes patients censored before the horizon and weights known outcomes by inverse censoring survival, capped at five. Our ranking panel uses four annual logistic models.
- **Trial PFN.** The public input has 73 fields before constant filtering. It combines baseline and prior treatment with ECOG, quality of life and vitals measured in days −45 to 14 and 56 to 99. It uses medians, changes and time from day 99. It averages ranks of negative median survival and negative restricted mean survival time. Our submitted PFN variant used a different feature set at 10% in both studies.
- **Remaining families.** Probit blending uses two kernel pair models, splines, elastic net, ridge Cox and multiscale CatBoost AFT. The default is ten five-fold repeats plus full refits. The discrete hazard model uses eight intervals after day 99, five five-fold repeats and a full refit. The small trial term combines opponent-weighted Cox, balanced pair comparisons and horizon risk. The registry term averages two censoring-weighted horizon models and a pair model.

The wide code credits prvsiyan, kalidenaiarys and AlekseiProvorov. The Trio credits Roman M (helloromiro). The downloaded source retains their notices and stays in the ignored research directory.

## Registry evidence

We reused the original and reshuffled event-stratified splits of the same 1,146 patients. Each column averages 15 held-out folds. Column selection and model fitting use only the fitting patients. The wide plus Day 100 comparison keeps their published 39 to 19 ratio and omits the other five families.

| Recipe | Original | Reshuffled |
|---|---:|---:|
| Current Cox and ranking hybrid | **0.64560** | **0.64174** |
| Wide panel | 0.63433 | 0.63219 |
| Four registry horizons | 0.62598 | 0.62010 |
| Registry Day 100 | 0.63550 | 0.63258 |
| Wide plus registry Day 100 | 0.63530 | 0.63272 |
| Wide refit without questionnaires | 0.63874 | 0.63805 |
| Equal ranks of current hybrid and wide plus Day 100 | 0.64416 | 0.64039 |
| Our earlier standalone PFN | 0.63320 | 0.63146 |
| Public compact PFN applied to registry | 0.61934 | 0.61816 |
| Current hybrid with 25% compact PFN | 0.64427 | 0.64114 |

Removing questionnaires improved the wide panel in 22 of 30 folds, by 0.00514 on average (paired 95% bootstrap range −0.00119 to +0.01161). The equal blend won 14 of 30 against the current hybrid and changed C by −0.00140 (−0.00635 to +0.00370). Neither interval rules out zero.

At our previously submitted 10% weight, substituting the public compact PFN for our PFN gave 0.64408 overall. It beat the hybrid without PFN in 17 of 30 folds and gained 0.00041 on average (−0.00126 to +0.00211). Our own 10% PFN blend averaged 0.64426. These results give little reason to switch representations on the registry.

The bootstrap draws 2,000 patient samples, sharing multiplicities across all repeats. It conditions on the fitted scores and omits retraining and model selection uncertainty. The PFN rows are diagnostic. Training contains no labeled trial patients, and the public registry branch never calls PFN.

## Clinical Cox Trio benchmark

[trio_experiment.py](trio_experiment.py) fits the pinned public Trio on the same 30 folds. Each stochastic member averages raw predictions for seeds 512, 539, 584, 617 and 701 before ranking. The experiment runs two split seeds in parallel and limits each CatBoost fit to one thread. The clinical, extended and compact feature views summarize each patient separately. The model fits its feature filters, transformations and censoring weights using the training portion of each fold.

[trio_report.py](trio_report.py) matches all 6,876 predictions by patient, split, seed and fold. The two hybrid blends average percentile ranks within each held-out fold. The public three-component comparison uses the original relative weights of 39 for wide, 20 for Trio and 19 for Day 100.

| Registry model | Original | Reshuffled | Overall | Wins vs hybrid | Paired change vs hybrid, 95% bootstrap range |
|---|---:|---:|---:|---:|---:|
| Existing hybrid | 0.64560 | 0.64174 | 0.64367 | — | — |
| Trio alone | 0.64358 | 0.64359 | 0.64358 | 19/30 | −0.00009 [−0.00918, +0.00958] |
| 80% hybrid, 20% Trio | 0.64713 | 0.64384 | 0.64549 | 24/30 | +0.00182 [−0.00012, +0.00380] |
| **50% hybrid, 50% Trio** | **0.64779** | **0.64542** | **0.64661** | 22/30 | +0.00293 [−0.00175, +0.00787] |
| Public three-component blend | 0.63920 | 0.63634 | 0.63777 | 11/30 | −0.00590 [−0.01468, +0.00331] |

Both hybrid blends improved the mean in each of the six split seeds. These repeats share the same patients. The equal blend had the highest mean, while 20% Trio won more individual folds. With only model seed 512 the equal blend averaged 0.64647. This first run informed the candidate choice and uses the same folds as the five-seed run.

Adding Trio to wide and Day 100 raised their mean from 0.63401 to 0.63777, winning 26 of 30 folds. Applying the trial Trio weights to the registry scored 0.64220. This last comparison measures sensitivity to weights and gives no estimate of hidden trial performance.

The [candidate](trio_candidate.py) changes registry predictions only. On the six synthetic patients the offline notebook matched the local script, and all three trial predictions matched the original hybrid exactly. The sample checks validate routing and file format. The estimated registry improvement is too uncertain to justify a submission on its own.

## Reproduce locally

After `make setup` and `make data`, reuse any finished steps with matching artifacts.

```bash
make experiment
make peak-source
make peak
make trio
make check-trio
make pfn-setup
make peak-pfn
make peak-core
make test
```

- `make peak-source` fetches the pinned public version if missing and prints its weights.
- `make peak` runs the wide and registry Day 100 comparisons. `make peak-pfn` runs the compact PFN diagnostic. The summary files are `artifacts/peak_summary.csv` and `artifacts/peak_pfn_summary.csv`. Run `make pfn` to regenerate the earlier PFN reference.
- `make peak-core` fits the top three components on all training patients and writes `artifacts/peak_core.csv` for the six synthetic test patients. This exercises both study branches and the submission schema. The output omits the remaining 16% trial and 22% registry weight. No leaderboard score can be inferred from the fixture.

- `make trio` reuses `artifacts/peak_oof.csv` and writes `artifacts/trio_5_oof.csv`, `artifacts/trio_5_folds.csv` and `artifacts/trio_5_summary.csv`. Run `make trio-report` to recompute statistics without fitting. Set `TRIO_SEEDS=1` for the single-seed comparison. Cached member predictions live under `artifacts/trio_cache/` and stay private.
- `make check-trio` builds `artifacts/novartis_trio.ipynb` and verifies it against `artifacts/trio_submission.csv`. The notebook embeds the pinned Trio source and Apache 2.0 license. Building it locally uses the Ubuntu license file at `/usr/share/common-licenses/Apache-2.0`. The notebook itself needs only the competition data and no network access.
