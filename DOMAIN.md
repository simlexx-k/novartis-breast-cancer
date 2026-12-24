# Clinical trial ranking under changes in data collection

The local notebook `artifacts/novartis_domain.ipynb` keeps [Probit](PROBIT.md) for registry patients. The trial branch uses 75% Probit and 25% of a new ridge Cox model. Both components rank patients within their own study. The core Cox model draws on demographics, disease extent and timing, pathology, treatment history and performance status. Its inputs exclude current therapy indicators, vital signs, questionnaires, ECG, dose actions and visit counts. The Probit portion still uses the original features.

All 1,146 labeled patients are from the registry. These comparisons assess robustness to changes within the registry. The actual trial population and outcomes are unavailable locally, and the six synthetic test patients supply no evidence about transfer.

**Decision.** Keep the candidate local and preserve the remaining entry. The narrower panel improved performance under several changes in data collection, but gains were inconsistent across treatment groups. No competition submission was made.

## Which features helped?

For each feature group we refit the full, stability-penalized Cox model without those columns. Positive values below are losses in mean C-index caused by removing the group. The comparisons describe the Cox component by itself, before blending. Related predictors can remain in other groups.

| Removed group | Original registry | Reshuffled registry | Reshuffled dense subgroup | Reshuffled therapy subgroup |
|---|---:|---:|---:|---:|
| Prior treatment history | +0.01496 | +0.01383 | +0.01435 | +0.00697 |
| Pathology | +0.00815 | +0.00760 | +0.01372 | +0.00790 |
| Performance status | +0.00538 | +0.00449 | +0.00371 | +0.01140 |
| Demographics | +0.00380 | +0.00264 | +0.00080 | +0.00390 |
| Disease extent and timing | +0.00159 | +0.00355 | +0.00189 | −0.00211 |
| Therapy indicators and interactions | −0.00082 | +0.00014 | −0.00009 | +0.00005 |
| Vitals | +0.00021 | −0.00065 | +0.00055 | +0.00292 |
| Questionnaires | −0.00041 | +0.00088 | +0.00063 | +0.00063 |

Prior treatment history, pathology, performance status and demographics helped on all three cohorts in both sets of splits. The larger effects include prior treatment timing, receptor and grade measures, and ECOG performance status. Group effects do not establish the independent value of each individual variable.

## Trial model selection

All three candidates use the same 75/25 blend. The pooled panel uses one common ridge penalty. The stable panel increases the penalty for a shifted feature mean or a reversal in the direction of association with progression between groups. The core variant applies those penalties and removes the current therapy, vital signs and questionnaire blocks. The original folds choose the best new variant by the average of five registry checks. Each set contains three repetitions of five folds. The reshuffled sets reuse the same patients.

| Trial scoring rule | Original mean C | Reshuffled mean C |
|---|---:|---:|
| Probit, submission 60359661 | 0.656508 | 0.654053 |
| [Two-clock mix](TRANSFER.md), submission 60375348 | 0.656393 | 0.654335 |
| Probit with pooled panel | 0.654914 | 0.652951 |
| Probit with stable panel | 0.655354 | 0.653119 |
| Probit with core panel | 0.656373 | 0.654723 |

The core blend trailed both controls on the original checks and beat both on reshuffled checks. Its reshuffled gain over standalone Probit was +0.000669 (paired 95% interval −0.001978 to +0.003349). Against the two-clock mix it was +0.000387 (−0.002169 to +0.002920). The 2,000 paired bootstrap draws reuse patient counts across folds and checks. They condition on fitted scores and omit model selection and retraining uncertainty.

| Reshuffled check | Probit | Two-clock mix | Core blend |
|---|---:|---:|---:|
| Unaltered registry | 0.654582 | 0.654416 | 0.655652 |
| Treatment action flags cleared | 0.654861 | 0.654576 | 0.655729 |
| ECG removed | 0.655463 | 0.655113 | 0.655965 |
| Densely monitored subgroup | 0.654244 | 0.655730 | 0.654868 |
| Therapy subgroup | 0.651116 | 0.651843 | 0.651399 |

The two subgroups use [the existing definitions](study_experiment.py). These checks restrict comparable pairs after scoring each whole validation fold. The unaltered registry gain over Probit was positive in 21 of 30 folds. The actual notebook leaves the registry predictions unchanged.

## Checks on entirely held-out groups

In each row below we excluded everyone in the named group from training. The groups overlap. These diagnostics were outside model selection. Monitoring intensity uses at least three vital-sign visit days, two ECG days and two ECOG days. Unlike the dense subgroup in the main comparison, this split imposes no additional restriction on ECOG values.

| Excluded group | Patients | Probit | Two-clock mix | Core blend |
|---|---:|---:|---:|---:|
| More closely monitored | 546 | 0.635034 | 0.635599 | 0.635377 |
| Less closely monitored | 600 | 0.647164 | 0.646815 | 0.649301 |
| No questionnaire records | 256 | 0.631313 | 0.630656 | 0.630024 |
| THERAPY1 | 238 | 0.672289 | 0.675042 | 0.671683 |
| THERAPY2 | 870 | 0.633151 | 0.633360 | 0.634331 |

The ablations tell a different story when entire groups are absent from training. Demographics were the only block whose removal lowered the full Cox score in all five holdouts. Removing prior treatment history helped by 0.00972 for the more closely monitored group, yet hurt by 0.01122 in the reverse direction. Removing performance status helped by 0.00990 for THERAPY1. These reversals limit the evidence for transfer. A feature's contribution here can depend on correlations with the remaining predictors and the size of the training group.

### Changes to observed visits

In five matched folds with seed 713, we changed the validation measurements while keeping the training patients fixed. Restricting records to a common schedule altered mean heart rate for 707 patients, mean systolic blood pressure for 702, and mean ECOG for 175. The largest count for any questionnaire feature was five.

| Validation records | Probit | Two-clock mix | Core blend |
|---|---:|---:|---:|
| As recorded | 0.653877 | 0.653771 | 0.655033 |
| One observed day per window | 0.651596 | 0.650596 | 0.653451 |
| Questionnaire features masked | 0.652789 | 0.652534 | 0.653157 |

These paired perturbations measure sensitivity to removing information. The subgroup without questionnaires above also differs in the patients being evaluated. Its result illustrates why a masking check alone is insufficient.

## Method

[domain.py](domain.py) selects the observed visit day nearest day 0 through day 14, day 28 between days 15 and 56, and day 84 thereafter through day 99. It handles each visit table separately. Ties favor earlier dates, all readings from the selected day are retained, and absent windows stay empty. The Cox model trains and predicts on this schedule. Probit normally uses all observations through day 99.

Within each training fold the Cox model drops poorly supported and constant columns, clips at the 1st and 99th percentiles, imputes medians and standardizes features. Columns with more than ten distinct clipped values receive a training-based normal rank transform. Three binary comparisons use monitoring intensity, questionnaire availability and THERAPY2. The penalty multiplier is one plus twice the fraction of supported group comparisons with opposing Cox score signs, plus the square of the largest absolute standardized mean difference capped at two before squaring. A sign comparison requires within-group variation and at least 20 events on each side. The baseline penalty is 1.5. No patient ID, monitoring flag or test-set distribution enters the fitted predictors.

## Reproduce

After [the forest comparison](OBLIQUE.md#reproduction), run

```bash
make domain
make test
make check-domain
```

The private artifacts directory holds `domain_summary.csv`, `domain_paired.csv`, `domain_effects.csv`, `domain_features.csv`, `domain_visits.csv` and `domain_holdouts.csv`. Run `make domain-report` to regenerate the matched-fold statistics from cached predictions. The standalone notebook uses only the competition data and needs no internet. The six local sample predictions matched the independent fixture calculation, including all three original registry scores.
