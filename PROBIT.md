# Probit survival ranking

**The standalone Probit ensemble scored 0.71 on Kaggle.** Submission `60359661` (Probit Survival Ens) completed on December 24, 2026, tying the displayed public score of the reference submission `60352060`. The 20% blend remains unsubmitted.

All six sample predictions from version 1 of the [private Probit notebook](https://www.kaggle.com/code/simonkosgei/novartis-day-99-probit-survival) matched the local run exactly. Local C-indices use registry outcomes only.

## Results

The registry column measures the registry recipe on all held-out patients. The trial column averages the five [registry stress tests](TRIAL.md) for the trial recipe. The latter measures sensitivity to data collection and cohort composition. There are no labeled clinical trial patients.

| Probit share | Registry original | Registry reshuffled | Trial checks original | Trial checks reshuffled |
|---|---:|---:|---:|---:|
| 0% | 0.64779 | 0.64542 | 0.64555 | 0.64456 |
| 5% | 0.64835 | 0.64601 | 0.64621 | 0.64516 |
| 10% | 0.64907 | 0.64669 | 0.64699 | 0.64601 |
| **20%** | **0.65073** | **0.64801** | **0.64866** | **0.64726** |
| 35% exploratory | 0.65272 | 0.64984 | 0.65093 | 0.64942 |
| 50% exploratory | 0.65436 | 0.65162 | 0.65292 | 0.65119 |
| 65% exploratory | 0.65573 | 0.65334 | 0.65457 | 0.65250 |
| 80% exploratory | 0.65680 | 0.65398 | 0.65567 | 0.65327 |
| **100% exploratory** | **0.65736** | **0.65458** | **0.65651** | **0.65405** |

Among 0%, 5%, 10% and 20%, the original folds selected 20% for both studies. On reshuffled folds it beat the baseline in 14 of 15 registry folds and 15 of 15 averages across the trial checks. The registry gain was +0.00259 (paired 95% bootstrap range +0.00087 to +0.00421). The trial check gain was +0.00270 (+0.00111 to +0.00431).

We expanded the range after seeing the initial results. At 100%, the reshuffled registry gain was +0.00916 (+0.00158 to +0.01678) and the trial check gain was +0.00949 (+0.00203 to +0.01714). The standalone model performed best locally and requires only the competition data. Its local gains did not translate into a higher displayed public score.

### Trial checks on reshuffled folds

| Scenario | Previous recipe | 20% Probit | Probit alone |
|---|---:|---:|---:|
| Fixed schedule | 0.64560 | 0.64802 | 0.65458 |
| Coded events and treatment actions removed | 0.64518 | 0.64781 | 0.65486 |
| ECG removed | 0.64566 | 0.64813 | 0.65546 |
| Dense monitoring subgroup | 0.64301 | 0.64635 | 0.65424 |
| Therapy subgroup | 0.64337 | 0.64598 | 0.65112 |

## What changed

[probit.py](probit.py) fits six families from the V1 module embedded in [SpeedSci V13](https://www.kaggle.com/code/caoyupeng/novartis-bc-v13-peak-072?scriptVersionId=386179584). The public header mentions seven families. The scoring loop actually uses six. [peak_reference.py](peak_reference.py) verifies the source digest and extracts the feature builder, preprocessing, rank transformations and model classes.

| Model | Internal weight | Reshuffled registry C |
|---|---:|---:|
| Degree-two polynomial kernel pairwise ranker | 26% | 0.65446 |
| Same kernel weighted by time gap | 16% | 0.65437 |
| Spline pairwise ranker | 10% | 0.65258 |
| Elastic-net pairwise ranker | 8% | 0.65272 |
| Ridge Cox | 10% | 0.65204 |
| Multiscale CatBoost AFT | 30% | 0.64855 |

Each family predicts earlier progression as higher risk. Within each study, the ensemble converts average ranks to normal quantiles, takes the weighted sum and ranks it again. For groups of four or fewer it uses V13's centered percentile fallback. The 20% notebook averages that final rank with the previous model's rank in an 80/20 ratio. The 100% notebook scores directly from the six families.

Using plain percentiles with the same families and weights scored 0.65455 on reshuffled registry folds. The normal-quantile transform added roughly 0.00004. Most of the observed improvement is present with the new features and estimators before that transform.

The experiment fits each model on the training portion of each fold. The notebooks refit on the full registry. CatBoost uses four normal AFT scales of 0.60, 0.75, 0.55 and 0.85. We omitted V13's additional repeated fold bagging and larger AFT refit to keep CPU inference practical and match the validation recipe.

## Validation and limitations

- We reused 1,146 registry patients across six event-stratified five-fold splits. Original seeds are 42, 137 and 2026. Reshuffled seeds are 713, 1597 and 3109. Each patient's baseline, Trio, PFN and Probit scores are matched by seed, fold and ID.
- Feature selection uses only fitting patients. The public compact list yielded 154 or 155 usable columns. The treatment-action test clears both action indicators. Removing ECG rebuilds the fused heart-rate and shock-index features from vital signs alone. Schedule metadata changes leave Probit inputs unchanged. Subgroup tests restrict comparable pairs after ranking the full validation fold.
- Bootstrap ranges use 2,000 draws. Each patient has the same multiplicity across all folds and overlapping scenarios within a draw. The ranges condition on fitted predictions. They omit uncertainty from training, prior feature selection and trying multiple weights. These repeated splits do not establish transfer to the hidden trial or predict a Kaggle score.

## Reproduce

After the [trial experiment](TRIAL.md#reproduce), keep its saved predictions and the pinned V13 script in place. The local environment uses the CPU PyTorch installation from `make pfn-setup`.

```bash
make probit
make test
make check-probit
```

`make probit-report` recomputes the report from cached predictions. The results are in `artifacts/probit_summary.csv`, `artifacts/probit_exploratory.csv`, `artifacts/probit_families.csv` and `artifacts/probit_folds.csv`. Patient-level files remain private under `artifacts/`.

| Offline notebook | Kaggle inputs |
|---|---|
| `artifacts/novartis_probit_only.ipynb` | Competition data |
| `artifacts/novartis_probit.ipynb` | Competition data and [SurvivalPFN v0.1 offline, version 1](https://www.kaggle.com/datasets/leoprovorov/survivalpfn-v01-offline/versions/1) |

Both notebooks read the mounted test patients at runtime. The sample check executes each notebook in isolation and compares all six synthetic predictions against the local script. None of the commands submits a notebook.

## Tuning the six-family model

**Keep the submitted four-seed model at 30% AFT.** The 12-seed, 40% candidate led by 0.000097 on the original folds. It lost ground in all three reshuffled splits and won only 6 of their 15 folds. The paired intervals include zero for all four changes. These data provide little evidence of an improvement.

| Probit variant | Original C | Reshuffled C | Reshuffled change | Paired 95% range | Wins out of 15 |
|---|---:|---:|---:|---:|---:|
| Submitted model | 0.657357 | **0.654582** | — | — | — |
| 40% AFT | 0.657435 | 0.654507 | −0.000074 | −0.001296 to +0.001153 | 7 |
| 40% AFT and five kernel fits per bag | 0.657374 | 0.654522 | −0.000060 | −0.001253 to +0.001155 | 7 |
| 12 seeds, 30% AFT | 0.657313 | 0.654300 | −0.000282 | −0.001016 to +0.000441 | 5 |
| 12 seeds, 40% AFT | **0.657454** | 0.653965 | −0.000617 | −0.002063 to +0.000842 | 6 |

The selected 12-seed candidate also trailed the baseline on three of the four additional reshuffled checks. Only the dense monitoring subgroup improved, by 0.000039. No labeled trial data were available. The offline notebook `artifacts/novartis_probit_tuned.ipynb` matched all six sample predictions from the local script. It remains unsubmitted.

The original full-fit penalties match the [public V1 scoring loop in SpeedSci V13](https://www.kaggle.com/code/caoyupeng/novartis-bc-v13-peak-072?scriptVersionId=386179584). Its runner also averages 25 fold fits per family and refits CatBoost with 12 seeds. We tested a smaller kernel bag and the larger CatBoost refit separately.

### Selection procedure

1. Use the 15 original validation folds to vary the two polynomial rankers' shared L2 penalty and the CatBoost weight. Rescale the other five weights proportionally. Keep the spline, elastic-net and Cox fits fixed throughout.
2. Compare the winning setting with the submitted model, a five-fold kernel bag, and the 12-seed AFT refit at both 30% and 40%. Choose the highest mean original registry C-index. Evaluate the same candidates on reshuffled folds and four additional registry scenarios. All splits reuse the same patients.
3. Compute paired differences with 2,000 patient bootstrap draws shared across folds. Intervals condition on fitted predictions and omit model selection uncertainty.

### Original registry C-index

| Kernel fit | 10% AFT | 20% AFT | 30% AFT | 40% AFT |
|---|---:|---:|---:|---:|
| Original Torch, L2 0.015 | 0.656275 | 0.657099 | 0.657357 | **0.657435** |
| SciPy, L2 0.005 | 0.655490 | 0.656307 | 0.656897 | 0.657129 |
| SciPy, L2 0.015 | 0.656244 | 0.657087 | 0.657360 | 0.657395 |
| SciPy, L2 0.045 | 0.654532 | 0.655334 | 0.656038 | 0.656435 |
| SciPy, L2 0.135 | 0.652998 | 0.654012 | 0.654791 | 0.654942 |

[The kernel solver](probit_tuning.py) uses a Cholesky factor of the training Gram matrix to optimize the pairwise logistic loss in transformed coordinates. It shares preprocessing, comparable pairs and the factorization across fits. A diagonal adjustment of 1e-10 stabilizes duplicate rows. The original Torch predictions provide a control for numerical differences. The sweep retained the original Torch fit and L2 of 0.015.

The bagged variant uses V13's event and follow-up time strata with seed 2026. For each outer training set it selects features once, recomputes preprocessing inside each of five inner fits, and predicts the untouched outer validation set. It averages within-study Probit scores across the five fits, transforms that average again, then blends it equally with the full-fit Probit score for each kernel. The final family weights are applied after a further rank transformation. The 12-seed variant uses the public sequence starting at 101 with a step of 37, cycling through all four AFT scales three times.

### Reproduce the tuning experiment

Keep the original Probit predictions and trial subgroup flags. The comparison checks baseline scores against all 150 saved Probit fold and scenario results.

```bash
make probit-tuning
make test
make check-probit-tuned
```

Use `make probit-tuning-report` to recompute comparisons without training. The grid, fold scores, scenario means and paired differences are in `artifacts/probit_grid.csv`, `artifacts/probit_tuning_comparison.csv`, `artifacts/probit_tuning_summary.csv` and `artifacts/probit_tuning_paired.csv`. Only the offline notebook needs to travel to Kaggle. It uses competition data alone.

## Clinical features for the polynomial rankers

**Kaggle submission `60391239` scored 0.71 with all eight disease-site interactions.** Kaggle accepted version 1 of the [private notebook](https://www.kaggle.com/code/simonkosgei/novartis-day-99-probit-disease-burden) on December 24, 2026 at 11:02 UTC. Its six sample predictions matched the local CSV byte for byte. Kaggle reported a team rank of 842 out of 3,547 after scoring, up from 962 out of 3,545 before submission. Both entries display 0.71, so the displayed scores alone cannot quantify a difference. The comparisons below use standalone Probit submission `60359661` as the baseline.

| Features used by the two kernels | Original registry C | Reshuffled registry C |
|---|---:|---:|
| Submitted Probit | 0.657357 | 0.654582 |
| Same features with the SciPy solver | 0.657360 | 0.654617 |
| Added treatment history | 0.657257 | 0.654584 |
| **Added disease burden interactions** | **0.657436** | **0.654759** |
| Added changes in measurements | 0.656811 | 0.654213 |
| All additions | 0.656865 | 0.654643 |

The disease burden candidate beat the submitted model in 7 of 15 original folds and 10 of 15 reshuffled folds. On reshuffled folds, its mean difference was +0.000177 (paired 95% range −0.000776 to +0.001196). Relative to the SciPy control it gained +0.000142 (−0.000810 to +0.001208). Both ranges use 2,000 patient bootstrap draws shared across folds. They condition on fitted scores and omit selection uncertainty. These splits reuse the same 1,146 registry patients. There are no labeled trial patients.

| Reshuffled registry check | Submitted model | Disease burden |
|---|---:|---:|
| Remove action codes | 0.654861 | 0.655085 |
| Remove ECG | 0.655463 | 0.655654 |
| Dense monitoring subgroup | 0.654244 | 0.653859 |
| Therapy subgroup | 0.651116 | 0.651464 |

Separate refits holding out all 238 THERAPY1 patients raised C from 0.672289 to 0.672340. Holding out all 870 THERAPY2 patients raised C from 0.633151 to 0.633669. The small gains and the lower score in the dense monitoring subgroup warrant caution about transfer.

### Design

[The experiment](probit_feature_experiment.py) changes the two polynomial rankers, which together carry 42% of the original Probit weight. It reuses the matched held-out scores from the four unchanged families. The original Torch model is the primary comparison. A second control fits the original features with the same [SciPy solver](probit_tuning.py) as the candidates to isolate changes due to the solver.

The [feature builder](probit_features.py) creates 23 fields from records available through day 99. It uses no follow-up outcomes or patient identifiers as predictors.

| Group | Fields | Construction |
|---|---:|---|
| History | 7 | Count distinct medication classes, days covered and gaps longer than 30 days in the two years before day 0. Merge overlapping intervals and skip undated or reversed intervals for these summaries. Add recency of documented progression codes by medication class, setting 3 radiotherapy and a residual disease flag at surgery. |
| Disease burden | 8 | Multiply the number of recorded metastatic sites by high grade, negative receptor status, recurrent presentation, diagnosis recency, medication end recency and a prior progression reason. Cross the visceral site count with high grade and negative receptor status. |
| Changes | 8 | Compare median daily measurements through day 14 with days 56–99. Use changes in heart rate, systolic pressure and their ratio, relative weight loss, and interactions with performance status, heart rate and disease sites. |
| Combined | 23 | Add all three groups to the same pair of rankers. |

The history codes follow the existing [treatment-history convention](OBLIQUE.md#treatment-history). They summarize recorded signals only. Missing paired measurements stay missing until training-fold imputation. Each training fold removes constant new columns and those with fewer than 30 observed values before applying V13 preprocessing. The rankers retain the original L2 penalty of 0.015.

The best mean C-index on the 15 original registry folds determines the candidate before evaluating the 15 reshuffled folds. Each study receives its own ranks. Removing action indicators or ECG changes only the baseline features. Dense monitoring and therapy subgroup checks restrict pairs after ranking the entire fold. The two additional therapy holdouts exclude every member of the specified group from fitting. Their populations overlap.

### Reproduce the clinical feature comparison

Keep the original Probit fold scores, family predictions and trial subgroup masks. The experiment uses the pinned V13 code. Run the following commands after the [original experiment](#reproduce).

```bash
make probit-features
make test
make check-probit-features
```

Use `make probit-feature-report` to recompute the comparison from cached predictions. See `artifacts/probit_feature_summary.csv`, `artifacts/probit_feature_paired.csv` and `artifacts/probit_feature_treatment.csv` for aggregate results. The standalone notebook `artifacts/novartis_probit_features.ipynb` refits the selected variant using competition data only. Its six synthetic sample predictions matched the local run.

## Which disease-site interactions helped?

**The four-interaction model remains unsubmitted.** It trailed the eight-interaction model on both sets of registry folds and both therapy holdouts. It beat the eight-interaction model on only 5 of 15 reshuffled folds. The paired 95% range for their difference was −0.000806 to +0.000734.

| Model | Original C | Reshuffled C | THERAPY1 held out | THERAPY2 held out |
|---|---:|---:|---:|---:|
| Submitted Probit | 0.657357 | 0.654582 | 0.672289 | 0.633151 |
| All eight interactions | **0.657436** | **0.654759** | **0.672340** | **0.633669** |
| Four selected interactions | 0.657388 | 0.654719 | 0.671532 | 0.633352 |

Only the interaction of metastatic site count with a prior medication stopping reason coded as progression contributed positively on all six split seeds. Its reshuffled contribution was +0.000082, with a paired 95% range of −0.000255 to +0.000439. All eight intervals included zero. The strongest original result, site count with recurrent presentation, reversed direction on all three reshuffled seeds.

The table shows the C-index with all eight features minus the C-index after removing the listed interaction. The last column records the decision using original folds alone.

| Interaction | Original contribution | Reshuffled contribution | Positive seeds out of 6 | Selected |
|---|---:|---:|---:|---|
| Site count × prior progression reason | +0.000077 | +0.000082 | 6 | Yes |
| Site count × medication end recency | +0.000002 | +0.000004 | 4 | Yes |
| Site count × high grade | +0.000009 | −0.000201 | 2 | Yes |
| Site count × recurrent presentation | +0.000136 | −0.000208 | 2 | Yes |
| Site count × negative receptor status | −0.000104 | −0.000016 | 2 | No |
| Site count × diagnosis recency in recurrent cases | −0.000028 | −0.000098 | 2 | No |
| Visceral site count × high grade | −0.000042 | +0.000086 | 3 | No |
| Visceral site count × negative receptor status | −0.000078 | −0.000078 | 1 | No |

### How we measured each interaction

[The removal experiment](probit_ablation.py) takes one of the eight disease-site interactions out of both polynomial kernels, then refits the two kernels on the remaining seven. The other four Probit families keep their original held-out scores and weights. On the first fold of each seed the experiment also refits all eight interactions and checks every resulting rank against the earlier candidate.

For each feature, the contribution is the mean fold C-index with all eight minus the mean after removing that feature. A positive value favors keeping the feature in the eight-feature model. The kernel scales its dot product by the number of columns, so removing one column also changes the normalization slightly. Interactions can share information. The contributions cannot be added to predict a smaller model's score.

The selection rule uses only the 15 original registry folds. Keep a feature when its mean contribution is positive overall and positive on at least two of the three original seeds. [The subset experiment](probit_subset.py) refits the retained interactions together on the 30 matched folds. It compares the reduced set with the submitted Probit model, the same SciPy solver without added interactions and the eight-feature model.

[The paired report](probit_ablation_report.py) uses 2,000 patient bootstrap draws shared across folds. The 95% intervals condition on fitted scores and omit uncertainty from training, selection and multiple comparisons. All folds use the same registry cohort. These results cannot establish an improvement on the hidden trial patients.

### Reproduce the interaction analysis

First run the [clinical feature comparison](#reproduce-the-clinical-feature-comparison). Keep its patient predictions under the ignored `artifacts/` directory.

```bash
make probit-ablation
make test
make check-probit-subset
```

Use `make probit-ablation-report` to recompute paired estimates from saved predictions. The main results are in `artifacts/probit_ablation_paired.csv`, `artifacts/probit_subset_paired.csv`, `artifacts/probit_subset_folds.csv` and `artifacts/probit_subset_treatment.csv`. The offline notebook `artifacts/novartis_probit_subset.ipynb` embeds the selected interactions and uses only competition data at runtime. These commands leave Kaggle submissions unchanged.
