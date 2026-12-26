# V31 candidate: lesion-aware survival transfer

Status: **Parked — research hypothesis only (2026-12-26).**
V30 continues independently. No new fitting, Kaggle submission, or production routing change is authorized by this note. V27 remains the incumbent until a later candidate passes its promotion gate.

## Motivation and evidence status

A competitor name, `MomTumor2019_BackToNTL&Ring`, reported at public score 0.73, prompted a possible dataset/methodology lead. Neither the exact dataset nor the meanings of NTL and Ring in that name have been verified. Do not attribute any method to the team without public evidence or infer patient identities. In oncology, NTL can mean non-target lesions; a published FDA–Novartis research poster discusses target/non-target lesion monitoring in metastatic breast cancer using MONALEESA trial data: https://www.fda.gov/media/183033/download. This is a scientific lead, not evidence that the competitor uses it or that these data are accessible or permitted for competition use.

## Deferred investigation

- Verify whether MomTumor2019 is a real public dataset and whether Ring/NTL denote published methods.
- Audit competition feature names and metadata for eligible baseline lesion burden, metastatic sites and early longitudinal progression proxies; do not assume imaging or actual non-target lesion measurements exist.
- Identify openly available, appropriately licensed external datasets and pretrained models; verify official competition rules and eligibility before use. Do not attempt patient linkage or use held-out outcomes.
- Evaluate lesion/site interactions, burden summaries, progression-mechanism heads and registry-to-trial transfer; begin with a small fixed candidate and fit only within training folds.
- Compare against the incumbent on the existing fold grid, paired uncertainty and domain holdouts, distinguishing registry proxy outcomes from independently labeled trial validation. Avoid public leaderboard tuning.

## Activation condition

Revisit after V30 smoke results have been reviewed. Proceed to an implementation only if the feature/data audit supports a concrete, leakage-safe experiment. This branch contains a research note, not evidence of a performance improvement.
