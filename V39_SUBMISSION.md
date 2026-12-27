# V39 fixed 50% submission candidate

Completed V39 fresh splits: 20/20 wins over V27; 19/20 over V38;
mean gains +0.00656124 and +0.00528329, respectively. Both groups have
positive conditional patient-bootstrap lower bounds versus both comparators.
All six domain holdouts are complete, 5/6 gains positive (mean +0.00535939;
worst -0.00193324). All nine submission-readiness checks passed, and no
new weight is selected from the diagnostic 25%, 75% or standalone kernel.
Two domains used documented schema adaptations to support the original
comparison under structural missingness. The full experiment remains a
registry-proxy validation, not independent labeled clinical-trial validation.

The standalone `v39_submission.py` builder preserves all V39 signatures,
reconstructs the original/first/second recovery manifest identities and
all 26 capture receipts, re-evaluates predictions, domain and stress
scores and the 2000-draw paired patient bootstrap, and compares every
saved report. It refuses missing caches, altered reports or a failed gate
rather than silently fitting. The validation reports are never written.
The pinned reference, V27 trial route and previously tested V38 production
kernel helper are reused; the exact V39 50% rank blend is extracted from
the frozen source. The production notebook contains neither repair hook,
OOF predictions nor fitted parameters. Registry scores are byte-roundtrip
checked against the same-run V18B reference. No external data are added.

```bash
.venv/bin/python -m unittest test_v39_submission test_v39_recover2 test_v39_recover v39.test_v39 test_v38_exploratory -v
.venv/bin/python -u -m v39_submission --acknowledge-exploratory --preflight
kaggle kernels push -p artifacts/kaggle/v39
kaggle kernels status simonkosgei/novartis-v39
```

After successful notebook execution, use Kaggle's submission workflow for
`novartis-breastcancer`; do not submit the small public preview CSV as if it
were a scored hidden-test prediction. Verify the exact version and complete
status first. The builder writes `artifacts/kaggle/v39/novartis_v39.ipynb`,
`kernel-metadata.json`, and `artifacts/v39/submission/build_receipt.json`.
The notebook runs offline, private, CPU, with the competition and the
pinned SurvivalPFN v0.1 dataset. It does not push or submit automatically.
Synthetic tests exercise actual paired kernels and notebook code cells,
registry parity, missing/tampered receipts, report/manifest changes and
metadata. The full private-data verifier and pinned notebook must still
be executed on Kosgei and Kaggle respectively.
