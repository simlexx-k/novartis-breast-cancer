# V30 — one-off exploratory submission

The user elected to spend one available competition submission slot on
the unchanged V30 model while awaiting V31-B external-data clearance.
This is **not** a model promotion. V27 remains the validated incumbent.
V30 smoke was positive on both folds (+0.000723 and +0.001062), but neither
gain reached the prespecified +0.002 material-gain requirement. Quick,
full, and domain transport gates remain unverified. Do not interpret
the public result as independent clinical validation or retune to it.

This separate entry point leaves all files in `v30/` untouched, keeping
existing input/cache signatures valid. It rechecks the complete V27
exact captures, pinned source/PFN bundle, existing V30 smoke manifest
and the six cache-only nested captures. It rebuilds the original V30
notebook, adds a Markdown-only exploratory label, and creates standalone
private, offline competition kernel metadata. No external patient data,
private OOF predictions or local coefficients are embedded. It trains the
full production residual inside Kaggle using three new inner fits, not
the small smoke residual. The original full-gated builder remains unchanged.

## Build and push

```bash
.venv/bin/python -m unittest test_v30_exploratory v30.test_v30 -v
.venv/bin/python -m v30_exploratory --acknowledge-smoke-only
kaggle kernels push -p artifacts/kaggle/v30-exploratory
```

The new notebook is named `simonkosgei/novartis-v30-exploratory`.
Defaults to CPU, private, and internet disabled; if the successful V27
kernel used GPU and that accelerator is appropriate, pass `--gpu` to
the builder instead. The expected offline PFN attachment is checked by
the original V18B wrapper for exact version-1 hashes. No automatic
fallback or download is performed.

Inspect the kernel version returned by Kaggle push. Use status to check
completion **before consuming the submission slot**:

```bash
watch -n 30 'kaggle kernels status simonkosgei/novartis-v30-exploratory'
```

Only after a successful run, and if a slot is still available, submit
the exact successful notebook version (replace 1 if push reports a
different version):

```bash
kaggle competitions submit -c novartis-breastcancer \
  -k simonkosgei/novartis-v30-exploratory \
  -v 1 -f submission.csv \
  -m "V30 exploratory: nested bounded residual; two smoke folds only"
```

No repeated submission loop. The hidden scoring environment reruns the
notebook; total runtime may be substantially longer than a standard V27
submission. Based on the user's CPU timings, allow roughly 1–2 hours
or more per run, not a guaranteed completion time. The local builder
must have access to the user's pinned source, raw competition data,
V23–V27 artifacts and V30 smoke caches, as in the original V30 commands.
Real Kaggle execution and the final score are not verified by local
synthetic tests.
