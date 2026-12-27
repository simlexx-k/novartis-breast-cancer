# V39 survey-free domain replay recovery

The recorded V39 full run completed 20/20 fresh outer folds and both
monitored holdouts. In the `surveys=0` domain (890 fit / 256 query),
the pinned reference completed Wide, Trio, DK and Probit, then raised a
KeyError in `run_c3_discrete_haz` at
`F_te.iloc[idx1][cols]`. The source-selected hazard columns included
19 survey-derived columns absent from the entirely survey-free query.

The recovery is deliberately separate from the original V39 package.
`v39_recover.py` recomputes the unchanged V39 signature and requires
the exact observed signature and worker hash. All 20 outer and two
monitored fit pairs must already have original-cache receipts. This
prevents accidental reruns or re-labeling the old cache. The remaining
unmodified jobs use the original worker and original signature.

Only the failed `surveys=0` exact worker gets an in-memory, one-point
schema adapter: append the exact 19 structurally absent query features
as NaN before selecting the existing source columns. Fail if any
different missing-column set occurs or observed survey dates are present
in the query. Source fitting, preprocessing, outcomes, split assignments,
PFN, weights, ranking, bootstrap and gate are otherwise unchanged. No
fake observations or zero-valued questionnaire measurements are inserted.
The adapted worker gets a separate script digest, signature, log and
capture receipt under `artifacts/v39/cache/domain_recovery/`; the kernel
remains in the original cache. The resulting report explicitly identifies
the adapted domain and is not a pristine original V39 replay.

Run on the same data, environment and branch as the failed full run:

```bash
.venv/bin/python -m unittest test_v39_recover v39.test_v39 -v
set -o pipefail
.venv/bin/python -u -m v39_recover --draws 2000 \
  2>&1 | tee artifacts/v39/recover.log
```

Expect 20 cached outer folds and two cached monitored domains, then four
outstanding domain fits and the paired patient bootstrap. If a different
failure is encountered, stop and inspect the worker log; do not change
the promotion thresholds or substitute a weaker comparator.

Reports are written separately to `artifacts/v39/recovered-full/`:
summary.csv, paired.csv, domain_holdouts.csv, stress_summary.csv,
choice.json and a recovery-specific manifest. No submission is made.
A positive gate still reflects repeated registry outcomes, not independent
labeled trial validation. Synthetic tests verify schema-only repair,
strict failure on unexpected columns, exact dispatch, and agreement of
the original signature recipe. They don't execute the actual private
reference/data; real recovery must be verified locally.
