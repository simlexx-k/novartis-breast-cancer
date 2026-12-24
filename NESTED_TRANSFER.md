# Nested proxy-domain transfer benchmark

## Decision to test

The submitted six-family Probit ensemble has a documented public score of 0.71.
Prior registry experiments found some improvements from compact clinical Cox
blends, but results were split-sensitive, and trial outcomes are unavailable.
This benchmark tests whether a conservative blend-selection rule travels to a
registry subgroup that was entirely excluded from fitting *and* tuning.
It does not replace the submitted model or create a Kaggle submission.

## Protocol (freeze before execution)

1. Construct the existing day-99 clinical representations and the three binary
   registry proxies: monitoring intensity, questionnaire availability and
   THERAPY2. Hold out either side of each proxy in turn (six outer experiments).
2. On the remaining source patients, run three event-stratified inner folds
   using seed 9371. Refit the six-family Probit model and stability-penalized
   core Cox panel for each fold. Use normal features to fit Probit and the
   standardized visit representation to fit the core panel.
3. Evaluate the same fixed four core weights (0%, 10%, 25%, 50%) on each inner
   validation fold under three predeclared feature views: normal, one visit
   per time window, and masked questionnaire features. The core score always
   uses standardized visits and excludes questionnaire variables.
4. Compute each weight's mean C-index gain over pure Probit separately for each
   scenario, then take the worst of the three gains. Select the smaller weight
   on ties. Retain 0% unless the chosen alternative improves every scenario by
   at least 0.001 C-index. Selection cannot access the outer group's outcomes.
5. Fit both components on all source patients and score the previously excluded
   target group, reporting the frozen choice, Probit, and fixed-weight controls.
   The fixed-weight outer results are diagnostics, not a second tuning grid.

The goal is to assess the **selection procedure**, not pick the weight with the
best retrospective outer score. Preserve the same four weights, thresholds,
scenario definitions and seed until the report has been evaluated.

## Reproduce

From the repository root, with the already authenticated Kaggle CLI and local
competition files from `make data`, and the CPU Probit dependencies from the
previous experiments:

```bash
make peak-source
.venv/bin/python -m unittest -v test_nested_transfer.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python nested_transfer.py
```

This does 24 refits of the Probit ensemble and compact Cox panel (6 outer
populations x [3 inner folds + 1 outer fit]). Plan for substantial CPU time;
there is no checkpoint/resume in this initial implementation. The experiment
reads only `data/raw/train.csv` and its train tables, with the existing pinned
reference code. It does not require the real test cohort or a submission slot.
Outputs are aggregate CSVs under the existing ignored `artifacts/` folder:

| File | Meaning |
|---|---|
| `nested_transfer_inner.csv` | Source-only tuning scores by fold and scenario |
| `nested_transfer_choices.csv` | Frozen choice and worst scenario gains in each source |
| `nested_transfer_outer.csv` | Held-out diagnostic scores of all four fixed weights |
| `nested_transfer_summary.csv` | Selected vs Probit outer gains by group and scenario |

## Interpreting the outcome

- Inspect each held-out group's patient and event counts, selected weight, and
  whether the benefit persists across feature views. Do not optimize directly
  against these outer scores.
- If the selection procedure is unstable or loses to pure Probit under a
  meaningful shift, keep the submitted model. No change in the notebook is
  implied merely by completing the benchmark.
- If the procedure is consistently favorable, lock a single selection recipe
  on registry-only data and evaluate another genuinely different validation
  design before spending a submission slot.
- Because proxy groups overlap across experiments, their descriptive mean
  and minimum gains are not independent estimates or a confidence interval.
  These patients and proxy definitions have already informed previous research;
  the nested benchmark limits within-run selection leakage but does not produce
  an untouched external cohort.
- This is a proxy for distribution shift, not validation on actual clinical
  trial patients, clinical predictive performance, or proof of a better Kaggle
  score. Source code tests use synthetic scenarios only; real results have not
  yet been generated in this workspace.

