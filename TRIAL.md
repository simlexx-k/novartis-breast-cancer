# Trial scoring experiment

The local candidate keeps the registry at **50% baseline and 50% registry Trio**. For the trial it uses **45% baseline, 45% trial Trio and 10% compact SurvivalPFN**. Every component is ranked within its study. The baseline is the original Cox and ranking hybrid from [novartis.ipynb](novartis.ipynb). The [V13 analysis](PEAK_072.md) describes the public models.

**Kaggle awarded a public score of 0.71.** [Private notebook version 1](https://www.kaggle.com/code/simonkosgei/novartis-day-99-trial-registry-trio) completed scoring as submission `60352060` on 2026-12-23. Both earlier submissions displayed 0.70. Both study branches changed, so the leaderboard result cannot isolate the effect of the trial mix or PFN.

We have no labeled trial patients. The local scores below measure how the trial recipe behaves on registry patients under altered collection patterns.

## Recipe selection

We compared seven recipes on the same 1,146 patients. Each split set uses three repetitions of five-fold validation stratified by event status. We selected the highest average C-index across five equally weighted stress tests on seeds 42, 137 and 2026. We then evaluated those weights on seeds 713, 1597 and 3109. Each patient occurs in both sets and several scenarios.

| Trial mix in percent, baseline / Trio / opponent Cox / PFN | Selection mean | Reshuffled mean |
|---|---:|---:|
| 100 / 0 / 0 / 0 | 0.64529 | 0.64181 |
| 0 / 100 / 0 / 0 | 0.63927 | 0.64179 |
| 50 / 50 / 0 / 0 | 0.64533 | 0.64457 |
| 45 / 45 / 10 / 0 | 0.64484 | 0.64422 |
| **45 / 45 / 0 / 10** | **0.64555** | **0.64456** |
| 40 / 40 / 10 / 10 | 0.64491 | 0.64416 |
| 0 / 70 / 20 / 10 | 0.63933 | 0.64151 |

The selected recipe gained 0.00027 on the selection folds and 0.00275 on the reshuffled folds. The 50/50 baseline and trial Trio mix finished within 0.000002 of it on reshuffled folds. The evidence for an incremental PFN benefit is weak. Opponent weighting did not improve either mean when added to the equal blend.

## Selected recipe across all 30 folds

The first row is an unaltered reference excluded from selection. Each range uses 2,000 paired patient bootstrap draws with the same multiplicities across all folds. The ranges condition on fitted predictions, omit selection uncertainty and include zero in every case.

| Registry scenario | Patients | Baseline | Trial recipe | Change and 95% range | Folds won |
|---|---:|---:|---:|---:|---:|
| Unaltered | 1,146 | 0.64367 | 0.64600 | +0.00232 [−0.00269, +0.00732] | 20 |
| Fixed visit schedule | 1,146 | 0.64386 | 0.64643 | +0.00257 [−0.00245, +0.00759] | 20 |
| Fixed schedule, codes removed | 1,146 | 0.64342 | 0.64579 | +0.00238 [−0.00224, +0.00693] | 20 |
| Fixed schedule, ECG missing | 1,146 | 0.64466 | 0.64658 | +0.00192 [−0.00256, +0.00634] | 23 |
| Densely monitored | 505 | 0.64444 | 0.64397 | −0.00047 [−0.00789, +0.00691] | 15 |
| Therapy subgroup | 626 | 0.64136 | 0.64252 | +0.00115 [−0.00666, +0.00883] | 15 |

With recorded codes removed, the average absolute rank change fell from 3.29 to 1.84 percentile points. With ECG missing it fell from 3.59 to 2.00 points. The small loss in the densely monitored subgroup matters because trial monitoring may differ from registry monitoring.

## What the checks measure

- [trial_shift.py](trial_shift.py) scores each held-out fold with the public five-seed trial Trio. Fixed schedules change visit metadata for patients with records while preserving measured values. The code-removal scenario additionally zeros SAE, CTC, MH, CM and treatment-action features. The ECG scenario instead removes ECG measurements and sets ECG visit counts to zero. Each unaltered Trio score must match its earlier held-out value within 1e−12.
- [trial_inputs.py](trial_inputs.py) applies the corresponding changes to the baseline and verifies the unaltered scores. The public opponent-weighted Cox fitter uses the Trio clinical features, with an L2 penalty of 0.25. It weights each event by its number of comparable patients. This adapts V13's choice of input features. The compact PFN and clinical Cox inputs exclude the altered metadata, codes and ECG fields, so their original predictions remain valid across these changes.
- [trial_report.py](trial_report.py) restricts comparable pairs to the two subgroups defined in [study_experiment.py](study_experiment.py) after ranking each complete fold. The dense group requires first ECOG at most 1, at least two ECG and ECOG visits each and at least three vital-sign visits. The therapy group requires first ECOG at most 1, THERAPY2 equal to 1 and MENOSTAT equal to 2.
- [trial_branch.py](trial_branch.py) applies the same trial ranking logic in validation and prediction. The PFN score averages the ranks of negative median and negative restricted mean survival time, then ranks that average. The model uses [SurvivalPFN v0.1 offline, version 1](https://www.kaggle.com/datasets/leoprovorov/survivalpfn-v01-offline/versions/1).

## Reproduce

After setup and the competition download, reuse completed steps when their inputs are unchanged.

```bash
make experiment
make study
make peak
make trio
make check-trio
make pfn-setup
make peak-pfn
make trial
make check-trial
make test
```

Run `make trial-report` to recalculate the comparisons from existing scores. The selection, per-fold metrics, sensitivity and paired results are in `artifacts/trial_screen.csv`, `artifacts/trial_folds.csv`, `artifacts/trial_drift.csv` and `artifacts/trial_summary.csv`.

The standalone notebook is `artifacts/novartis_trial.ipynb`. Attach the competition data and offline PFN bundle. The Kaggle run matched the local script for all six synthetic patients and preserved all three registry predictions from the registry Trio candidate exactly. The commands above reproduce the experiment locally. The submitted notebook's SHA-256 digest is `0f355f8d7d3f92b93bbce4d886eec8d425bd95a6e9303b869c76248612b0f865`.
