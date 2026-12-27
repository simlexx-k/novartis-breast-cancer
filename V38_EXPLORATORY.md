# V38 exploratory Kaggle submission

The user elected to test V38 on Kaggle after its completed, positive cached
audit. This is **not** a promotion: V27 remains the incumbent (public score
0.72). V38 is a post-hoc selection from V37's diagnostic control on the reused
registry proxy, not independent labeled trial validation.

Reported audit: +0.001063 original, +0.001195 repeat; 29/30 fold wins, all
six seed means positive; paired conditional lower bounds +0.000299 and
+0.000475. V28/V29 differences are inconclusive.

## Fixed production recipe

- Same verified V27 notebook, run once, pinned SurvivalPFN checkpoint and
  unchanged registry route.
- Exact V37 kernel-control pipeline: pinned clinical-v3 features, source-only
  column selection and preprocessing, polynomial Gram
  (L + 0.30 L^2), ridge .015, two full-source fits on all comparable
  survival pairs (gap exponents 0 and .35).
- Reproduce V37 query-only view stack; score all six views in one cross-Gram,
  combine the full-view risks with the original .26/.16 Probit-rank weights,
  then use the original V38 rank blend: 90% V27 + 10% control.
- Train only on supplied labeled registry patients, predict only supplied
  trial IDs. Check source-only feature invariance, no fit/query overlap,
  day-99 guard, study routing, template order, finite scores and exact
  registry CSV roundtrip. No tree training, extra data, private OOF rows,
  trained weights, or local dataset rows are embedded.
- Outside the existing v38/ folder to preserve the audit code signatures.
  Verify all upstream manifests, reconstruct all 30 folds, recompute the
  patient bootstrap intervals, and require audit_ready=true/promote=false
  before packaging. The original audit stays intact.

Synthetic tests check numerical parity with the original kernel control,
source/query isolation, malformed inputs, executable notebook routing, and
audit/tamper guards. The pinned external reference/PFN and actual competition
data are required to test the complete real notebook.

## Build and launch

```bash
cd ~/projects/novartis
git switch research/v38-kernel-reinforcement
git pull --ff-only
.venv/bin/python -m unittest test_v38_exploratory v38.test_v38 -v
.venv/bin/python -m v38_exploratory --acknowledge-exploratory --preflight
kaggle kernels push -p artifacts/kaggle/v38-exploratory
```

Uses CPU, private notebook, internet disabled, competition source and
pinned SurvivalPFN offline attachment. If the previous working V27 kernel
used GPU, the builder supports an explicit --gpu flag. The V18B reference
wrapper checks the attached PFN checkpoint and source hashes. Packaging
does not itself run or submit the notebook.

Kaggle notebook: simonkosgei/novartis-v38-exploratory.

```bash
watch -n 30 'kaggle kernels status simonkosgei/novartis-v38-exploratory'
```

Only after the notebook succeeds and a submission slot is available, submit
the exact version returned by push (replace 1 with that integer if different):

```bash
kaggle competitions submit -c novartis-breastcancer \
  -k simonkosgei/novartis-v38-exploratory \
  -v 1 -f submission.csv \
  -m "V38 exploratory | 90% V27 + 10% exact polynomial | 29/30 audit wins"
```

The hidden scoring environment reruns the notebook. No automated repeated
submission or leaderboard-based model tuning. The builder writes a separate
receipt under artifacts/v38/exploratory/; only notebook and Kaggle metadata
are in the dedicated upload directory.

## Version-1 Kaggle index metadata fix

The first notebook run finished the reference but stopped at the exact
source-feature parity check: the feature builder returned an unnamed index,
while the combined frame named it `USUBJID`. Some pandas versions retain
an unnamed index on the combined selection instead. The wrapper now normalizes
both index names after strictly verifying each frame's patient IDs and order. Actual
feature equality, source-only column selection and all routing checks stay
strict. The regression tests include both directions of the unnamed-index case.

Use --preflight to verify the real local feature extraction and preprocessing
before pushing again; this fits no survival models. Push a new version of the
same notebook and submit only the successful version number returned by Kaggle.
