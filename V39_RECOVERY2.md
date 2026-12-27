# V39 reverse-survey recovery

The first recovery finished the `surveys=0` holdout (gain +0.003393), in
addition to 20 original outer folds and two monitored holdouts. The
reverse `surveys=1` holdout (256 fit / 890 query) subsequently failed in
`public_dk.Cox2.fit`, because the survey-free source has no five selected
questionnaire baseline/change features. `public_dk.tables` already aligns
query columns to the source. Both Cox2 and ETMartImputed use `self.cols`
for training and prediction; the original `Pct` wrapper does not add columns.

`v39_recover2.py` retains the exact existing original and first-recovery
signature recipes, verifies the first recovery implementation and cache
receipt, and requires all 23 completed observations to be cached. Do not
remove or change either older recovery module or any cache files.
Only the reverse-survey worker omits the five structurally absent DK
features from both learner-specific column lists, retaining their order.
It rejects unexpected missing columns, model layouts, train/query schemas,
or observed questionnaire dates in the source. It does not synthesize
survey observations, modify globally shared DK lists, use target outcomes
for selecting columns, or change model settings, V39 weights or gates.
Both V27 and V39 use the same adapted reference for this holdout.

Run in the original WSL environment and branch:

```bash
.venv/bin/python -m unittest test_v39_recover2 test_v39_recover v39.test_v39 -v
set -o pipefail
.venv/bin/python -u -m v39_recover2 --draws 2000 2>&1 | tee artifacts/v39/recover2.log
```

Reports: `artifacts/v39/recovered2-full/`, including the paired results,
domain holdouts, stress summary, choice and provenance manifest. The
manifest explicitly maps each repaired domain to its separate cache
namespace and worker hash. Only three new domain observations should be
needed; exact/kernel receipts are reused on subsequent resumes.
The unchanged gates produce `submission_ready`; no automatic submission
or promotion occurs. If another domain fails, stop and inspect its log.

Regression tests cover both DK estimators, failure on unrelated column
loss, routing, first-cache receipt checking, source-day checking and
immutable first-recovery code. The actual DK classes supplied in the log
were also tested on synthetic features with mock objective/target functions.
Full private-data execution is not verified until the local run completes.
These domain adaptations are explicitly documented, not a pristine exact
replay or independent trial validation.
