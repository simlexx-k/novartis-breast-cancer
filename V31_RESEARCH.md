# V31 candidate: lesion-aware survival transfer

Status: **V31-A active for local screening; V31-B (external data) remains parked.**
V30 smoke completed and is preserved; additional V30 fits are paused. V27 remains the incumbent. The schema audit identified metastatic-site indicators, not direct lesion measurements. V31-A now tests conservative historical medication chronology against a matched unordered control (see [V31.md](V31.md)). No production routing change or submission is permitted by the screen.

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
