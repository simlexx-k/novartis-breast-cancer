# Oblique survival forests and prior therapy

## Decision on December 24, 2026

**Save the remaining submission.** Adding ten prior-treatment features to Probit's two polynomial rankers led the five candidates on the original splits. The effect was small and uncertain. The 20% forest blend led on reshuffled folds but trailed both existing submissions on the original folds. No new entry was sent.

| Model | Original five-check mean C | Reshuffled five-check mean C |
|---|---:|---:|
| Standalone Probit | 0.656508 | 0.654053 |
| Submitted two-clock trial mix | 0.656393 | 0.654335 |
| Forest alone | 0.640972 | 0.640721 |
| Forest alone with added history | 0.640961 | 0.640771 |
| Probit with 20% forest | 0.656066 | **0.654556** |
| Probit with 20% history forest | 0.656262 | 0.654391 |
| Probit with extra history in both rankers | **0.656570** | 0.654220 |
| Enhanced Probit with 20% history forest | 0.656311 | 0.654288 |
| Two-clock mix with 20% history forest | 0.655396 | 0.654035 |

The selected enhanced Probit model gained 0.000062 over Probit on original splits (95% interval −0.000681 to +0.000762), winning 7 of 15 folds. The reshuffled gain was 0.000167 (−0.000637 to +0.000909), winning 9 of 15. Against the submitted two-clock model the difference was +0.000178 on original splits and −0.000115 on reshuffled splits. The intervals crossed zero in both comparisons.

### Where the models differed

For the 521 patients with an informative prior medication record, enhanced Probit raised the reshuffled C-index from 0.659171 to 0.659809. Among all registry patients it rose from 0.654582 to 0.654623. A 20% forest blend without the extra history improved later-event ordering from 0.606268 to 0.607378 but lowered first-year ordering from 0.692918 to 0.691819.

| Held out during training | Probit | Two-clock mix | Enhanced Probit | Probit with 20% forest | Probit with 20% history forest |
|---|---:|---:|---:|---:|---:|
| THERAPY1, 238 patients | 0.672289 | 0.675042 | 0.672289 | 0.674739 | 0.674385 |
| THERAPY2, 870 patients | 0.633151 | 0.633360 | 0.632968 | 0.634306 | 0.632113 |

The two holdouts favor the plain forest blend over standalone Probit. The gain disappears against the two-clock mix for THERAPY1. The two groups overlap. The forest results use a corrected rerun that grows every training branch even when no validation patients enter it. This changed some holdout ranks and preserved all ranks on the 30 regular folds. The report checked both submitted controls against the previous experiment on every common fold and scenario.

## Study design

The controls are [standalone Probit](PROBIT.md) and the [combined trial recipe](TRANSFER.md) from Kaggle submissions `60359661` and `60375348`. Each displayed 0.71 publicly. The experiment varies only the proposed trial scoring rule. Every local outcome comes from the registry.

We compare five new candidates. Each 20% blend uses within-fold percentile ranks for the forest. The other component keeps its existing scale.

| Candidate in the reports | Trial scoring rule |
|---|---|
| `forest20` | 80% Probit and 20% forest on the compact clinical panel |
| `history20` | 80% Probit and 20% forest with extra prior-treatment features |
| `enhanced` | Probit with both polynomial rankers refitted using extra prior-treatment features |
| `joint` | 80% enhanced Probit and 20% forest with the extra features |
| `transfer20` | 80% combined trial recipe and 20% forest with the extra features |

The two polynomial rankers account for 42% of the Probit blend before its final rank transformation. The other four model predictions are held fixed. The compact clinical panel already includes prior therapy counts, timing and response indicators. The comparison measures the value of adding more detail.

### Treatment history

The registry contains 1,180 prior medication records for 622 patients. Of those patients, 521 have a recorded response or stopping reason. The history features follow the [V1 convention embedded in V13](https://www.kaggle.com/code/caoyupeng/novartis-bc-v13-peak-072) of using reason code 1 or response code 4 as a proxy for progression. These fields cannot establish a clinical diagnosis of resistance.

[oblique.py](oblique.py) counts a record only once if both indicators appear. The ten derived fields summarize recency with and without a recorded signal, signals at the latest recorded end, fraction of informative records with a signal, repeated signals, short recent courses with a signal, duration of the last course, number of therapy classes and settings, and starts since day −365. Records with neither code are excluded from the fraction's denominator. Missing dates and six reversed intervals supply no duration. These exclusions apply to the new fields. The baseline feature builder stays unchanged.

### Forest implementation

The local Python implementation draws on [Jaeger et al., Accelerated and Interpretable Oblique Random Survival Forests](https://pmc.ncbi.nlm.nih.gov/articles/PMC11343578/). It uses 128 patient bootstrap samples. Each node samples up to ten features, computes one ridge-regularized Newton step for Cox regression with Breslow ties and evaluates seven candidate thresholds on the resulting linear combination. It chooses the largest squared log-rank statistic subject to the child size and event limits. Maximum depth is five. Each child must contain at least 35 bootstrap observations and 12 observed events.

Each leaf estimates a Kaplan–Meier curve. The forest averages negative restricted mean survival through three years after day 99, so higher values indicate earlier expected progression. The implementation learns clipping, imputation and scaling from training patients. All training splits are independent of the patients being scored, including when no prediction rows enter a branch.

### Validation

The original 15 folds select the highest average among the five new candidates over the same five checks as the [transfer experiment](TRANSFER.md). The checks use all patients, remove treatment action flags, remove ECG, or restrict comparison pairs to the dense and therapy subgroups. The last two subsets retain ranks computed over the entire validation fold. Fifteen reshuffled folds reuse the same patients. We separately report earlier and later events, patients with prior therapy, patients with documented treatment outcomes and two treatment-group holdouts. The holdouts exclude every patient with the specified therapy from training.

Paired 95% bootstrap intervals use 2,000 patient draws with shared multiplicities across checks and folds. They condition on fitted predictions, omit model selection uncertainty and give no direct estimate of hidden trial performance.

## Reproduction

Complete the [transfer experiment](TRANSFER.md#model-and-reproduction) first. The experiment uses its control predictions, trial masks and the pinned V13 feature code. No new package or network connection is needed once those inputs are available.

```bash
make oblique
make test
```

Use `make oblique-report` to recompute the report from private predictions. Under `artifacts/`, `oblique_summary.csv` contains means across the five checks, `oblique_folds.csv` holds fold and subgroup scores, `oblique_paired.csv` holds paired uncertainty estimates and `oblique_groups.csv` holds treatment-group results. Patient predictions stay in the ignored artifacts directory.
