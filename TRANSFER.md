# Study-specific Probit and two-clock survival ranking

[Private Kaggle notebook, version 1](https://www.kaggle.com/code/simonkosgei/novartis-day-99-probit-two-clocks) keeps [standalone Probit](PROBIT.md) for registry patients. Trial patients receive 80% Probit plus 5% each from ridge Cox, shallow XGBoost Cox, first-year progression-free time and progression-free time in years two and three. Rank each component within the relevant study. Only the trial branch changes from submission `60359661`.

## Kaggle result

Submission `60375348` completed on December 24, 2026 with a public score of **0.71**, matching the displayed scores of standalone Probit and the earlier Trio blend. The public leaderboard at 08:08 Nairobi time placed the team 914th of 3,452 teams, up from 931st of 3,444 at 07:45. Neither the rounded score nor the rank change establishes a trial-specific improvement.

The private notebook produced exactly the same six sample predictions as the local run. Version 1 SHA-256 is `ae312e721474be1bf0eae86061572583898689779c0ad7a9956101bda6fab888`.

## What the validation says

The combined recipe placed first among the three new mixes on the original folds. Probit alone was slightly ahead on that split set. On the reshuffled folds the combined recipe had a small lead. The table averages five equally weighted registry checks on each of 15 folds per split set. All 1,146 patients appear in both split sets. The hidden trial contributes half the competition score and has no training labels.

| Trial ranking | Original mean C | Reshuffled mean C |
|---|---:|---:|
| Probit | 0.656508 | 0.654053 |
| 80% Probit, 10% each Cox model | 0.655911 | 0.654049 |
| 80% Probit, 10% each time window | 0.656375 | 0.654134 |
| 80% Probit, 5% each of the four new models | 0.656393 | 0.654335 |

The combined change was −0.000116 on original folds and +0.000282 on reshuffled folds. The respective 95% paired patient bootstrap intervals were [−0.002120, +0.001857] and [−0.001720, +0.002213]. Both include zero. The 2,000 draws share patient multiplicities across folds and checks and condition on the fitted predictions. They exclude selection and retraining uncertainty.

| Reshuffled check | Probit | Combined |
|---|---:|---:|
| All registry patients | 0.654582 | 0.654416 |
| Treatment action flags cleared | 0.654861 | 0.654576 |
| ECG absent | 0.655463 | 0.655113 |
| Densely monitored subgroup | 0.654244 | 0.655730 |
| Therapy subgroup | 0.651116 | 0.651843 |

Only the last two checks favor the new mix. The compact predictors exclude ECG and treatment actions, so their scores stay fixed during these changes. Subgroups restrict comparable pairs after ranking the complete validation fold.

### Further checks outside selection

- For comparable pairs whose earlier event fell within the first year after day 99, mean C on reshuffled folds fell from 0.692918 to 0.691912. For later pairs it rose from 0.606268 to 0.607082. Both directions repeated on the original folds. With follow-up administratively censored at two years, C fell from 0.668951 to 0.668148 on reshuffled folds.
- Holding out every THERAPY1 patient (238) during fitting changed C from 0.672289 to 0.675042. Holding out every THERAPY2 patient (870) changed C from 0.633151 to 0.633360. These groups overlap and use different training sizes. They provide limited evidence about transfer to other populations.
- Masking questionnaire fields at inference on five folds with seed 713 gave 0.652789 for Probit and 0.652534 for the combined model.
- [The V13 comparison](transfer_v13.py) used the seven public trial weights on the same five unaltered folds. It scored 0.638660 against 0.653877 for Probit. Blending 20% of that trial recipe into Probit scored 0.652099. This approximation reuses matched wide, five-seed Trio, compact PFN and Probit predictions. It omits V13's internal repeated Probit and hazard bagging and uses two hazard fits per fold. It cannot establish the exact V13 leaderboard result.

## Model and reproduction

[transfer.py](transfer.py) uses only day-99 information at inference. Fitting uses a compact clinical panel with fold-specific feature filtering and preprocessing. The right-censored Cox fits use days after day 99. The other two regressions predict areas under the Kaplan–Meier curve for days 0–365 and 365–1,095 after the landmark. Each target uses [jackknife pseudo-observations](https://pubmed.ncbi.nlm.nih.gov/15690989/) computed inside the training fold. Lower predicted time implies higher risk. The windows were inspired by [Two Clocks](https://www.kaggle.com/code/dxeeeee/novartis-two-clocks-for-survival-ranking). Both predictions apply to every trial patient without using their future outcomes.

After the [Probit prerequisites](PROBIT.md#reproduce), run

```bash
make transfer
make transfer-v13
make test
make check-transfer
```

The local artifacts include `transfer_folds.csv`, `transfer_summary.csv`, `transfer_diagnostics.csv`, `transfer_v13.csv` and `novartis_transfer.ipynb` under `artifacts/`. The standalone notebook needs only the competition data. The sample fixture checks patient alignment, registry preservation and offline execution. The tiny fixture can yield identical patient order under different recipes.
