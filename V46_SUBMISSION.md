# V46 registry-only fixed shrinkage submission

The full V46 gate passed all eight checks: 20/20 fresh-fold wins and
6/6 registry domain-exclusion wins, with gains +0.004388 and +0.004907
on the two fresh seed groups. Conditional paired lower bounds are
+0.002651 and +0.003154. Mean domain gain is +0.003967; worst +0.002278.
These are repeat partitions of the same labeled registry patients, not
independent clinical trial validation. V27 remains incumbent until a
scored submission is reviewed. Do not infer a leaderboard gain from CV.

The fixed submitted recipe preserves V27's Study 1 predictions exactly.
Study 2 uses 80% within-study rank of V27's registry reference + 20%
within-study rank of the V20 weighted-rank ensemble (46% V18A fixed
registry correction, 54% compact IPCW pairwise). V18A uses its existing
production seed 17017; validation used distinct deterministic fold seeds.
Both V13 captures are read-only output hooks. No fold-only schema adapter,
registry validation predictions, fitted parameters or competition data
are embedded in the production notebook.

The standalone builder does not modify the V46 package or its cache
signature. It validates the frozen V45 screen and V46 full manifest,
checks source and dependency fingerprints, reads all 52 cache receipts
for the 26 observations without permitting fits, recomputes all seven
reports and the paired patient bootstrap, and verifies the full choice.
Then it packages the existing V27 and V18A production paths, plus the
exact frozen V45 rank rule. The notebook checks cohort alignment, V13
reconstruction, score bounds and exact V27 trial parity after CSV
roundtrip. Trial-only runs skip the V18A fit. The notebook runs private,
offline, CPU, with the competition and pinned SurvivalPFN v0.1 attachment.

From the repository root:

```bash
.venv/bin/python -m unittest test_v46_submission v46.test_v46 -v
.venv/bin/python -u -m v46_submission --acknowledge-exploratory
kaggle kernels push -p artifacts/kaggle/v46
kaggle kernels status simonkosgei/novartis-v46
```

Only after the notebook has completed successfully, submit the exact
successful notebook version via Kaggle's competition submission interface.
Do not upload the six-row preview CSV as a scored prediction. The builder
writes `artifacts/kaggle/v46/novartis_v46.ipynb`, `kernel-metadata.json`,
and `artifacts/v46/submission/build_receipt.json`. It does not push or
submit automatically. Unit tests exercise the production routing cells
with mock model outputs, receipt integrity, report comparison and metadata.
The actual private-data verifier and pinned model execution must run on
Kosgei and Kaggle respectively.
