# Patient-specific clinical expert weights

**Keep the [fixed clinical blend](DOMAIN.md) as the trial reference.** Patient-specific weights trailed equal weights, learned constant weights and the fixed clinical blend on both sets of repeated splits. This experiment used registry outcomes only and did not consume a submission. The six synthetic patients test execution and the submission schema. The hidden trial remains unvalidated.

## Method

The [offline notebook](artifacts/novartis_mixture.ipynb) preserves standalone [Probit](PROBIT.md) for the registry. Trial patients receive 75% Probit and 25% from a mixture of three ridge Cox models. These experts share the same demographic, disease and pathology blocks and use the standardized visit windows and training-only penalties from [domain.py](domain.py).

| Expert | Additional features |
|---|---|
| Core | Prior treatment history and performance status |
| History | Prior treatment history |
| Function | Performance status, vital signs and questionnaire scores |

[mixture.py](mixture.py) builds a set of expert predictions for the training patients using three event-stratified inner folds. Each patient is scored by experts fitted without that patient. Each expert is ranked within its inner validation fold. The model learns from comparable pairs in the same fold, with ties between events and censorings handled consistently with the project C-index. Its objective is mean pairwise logistic loss with a margin multiplier of four and an L2 penalty of 0.01. Every outer fold and group holdout repeats this process from scratch.

A softmax converts the learned scores to three nonnegative weights summing to one. The patient-specific model uses day-99 indicators of prior treatment, THERAPY1 and THERAPY2, de novo disease, multiple metastatic sites, ECOG availability and worsening, and availability of either questionnaire score 2 or 4. Both the gate and experts use registry training data. Expert predictions are refitted on all fitting patients, then ranked within the study being scored. The learned constant comparator uses the same objective with only intercepts. Equal weights and the core model alone provide two further controls.

## Matched results

Each column averages the five registry checks described in [DOMAIN.md](DOMAIN.md) across 15 held-out folds. The two split sets contain the same 1,146 patients. The adaptive rule was evaluated directly. No rule was selected using the reshuffled results.

| Trial prediction rule | Original mean C | Reshuffled mean C |
|---|---:|---:|
| Probit alone | 0.656508 | 0.654053 |
| Submitted two-clock blend | 0.656393 | 0.654335 |
| 75% Probit + 25% core | 0.656373 | 0.654723 |
| 75% Probit + equal-weight experts | 0.656248 | 0.654276 |
| 75% Probit + learned constant weights | 0.656166 | 0.654057 |
| 75% Probit + patient-specific weights | 0.656161 | 0.653891 |

The adaptive model's average expert weights were 33.0% core, 34.1% history and 32.9% function within the clinical quarter of the prediction. The spread across 6,876 patient predictions includes variation from changing the fitting patients across repetitions.

| Adaptive change on reshuffled folds | Mean difference | Paired 95% interval | Folds won |
|---|---:|---:|---:|
| Versus fixed core | −0.000832 | [−0.002389, +0.000716] | 4/15 |
| Versus learned constant weights | −0.000166 | [−0.000492, +0.000157] | 7/15 |
| Versus equal weights | −0.000386 | [−0.000785, −0.000027] | 3/15 |

Intervals use 2,000 paired bootstrap draws, reusing each patient's multiplicity across folds and scenarios. They condition on fitted scores and omit refitting and model-selection uncertainty. The comparisons are exploratory and the intervals have no multiple-comparison correction.

## Distribution shift checks

The first five rows exclude the entire named group during training. The last three average the same five seed-713 validation folds after changing the information available at prediction time.

| Check | Fixed core | Equal experts | Constant weights | Adaptive weights |
|---|---:|---:|---:|---:|
| More closely monitored | 0.635377 | 0.638010 | 0.637849 | 0.638313 |
| Less closely monitored | 0.649301 | 0.648794 | 0.648869 | 0.648710 |
| No questionnaire records | 0.630024 | 0.631076 | 0.630997 | 0.630945 |
| THERAPY1 | 0.671683 | 0.670496 | 0.670320 | 0.670623 |
| THERAPY2 | 0.634331 | 0.634480 | 0.634091 | 0.634321 |
| Original visits | 0.655033 | 0.654592 | 0.654395 | 0.654502 |
| One visit day per window | 0.653451 | 0.652425 | 0.652207 | 0.652077 |
| Questionnaire features masked | 0.653157 | 0.652654 | 0.652399 | 0.652601 |

For the closely monitored holdout the adaptive blend gained 0.002936 over the fixed core. Equal expert weights already gained 0.002634. The additional benefit of adapting weights was only 0.000303 in that group and did not extend to the overall comparison.

## Reproduction

Run the [domain experiment](DOMAIN.md#reproduce) first. Then run

```bash
make mixture
make test
make check-mixture
```

The experiment verifies both submitted controls and the fixed core blend against their saved scores. Run `make mixture-report` to recompute the paired comparisons. Private data and predictions stay in `artifacts/`. Aggregate results are in `mixture_summary.csv`, `mixture_paired.csv`, `mixture_folds.csv` and `mixture_holdouts.csv`. The notebook requires only the competition data.
