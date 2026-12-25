# Novartis research audit • 25 December 2026

## Decision

Keep standalone Probit as the control. Preserve the 0.71 Trio as a distinct
alternative. The account screenshot shows four 0.71 entries (Trio, Probit,
Two Clocks and Disease Burden) and three 0.70 entries (Hybrid, SurvivalPFN
and V17). Scores are rounded. We cannot attribute the change to one study
or reconstruct either study score. Neither cohort's hidden labels are available.

The V17 branch at 1128fcd contains the post-submission CSV reader change.
That change applies to comparison, not inference in the already generated
notebook. This review used repository sources and supplied run logs. The
private Kaggle copy was not downloaded for a byte-level comparison.

## What the code actually measures

1. [V17 selection](v17_compare.py) chose half Sequence and half Interaction
   on original registry folds. On repeat folds it reached 0.656400 against
   0.654582 for Probit. The difference of 0.001818 has a conditional 95%
   interval from −0.001387 to +0.004872. Versus Interaction alone the gain
   was 0.000071. These repeated splits reuse patients and influenced model
   development. They are weak evidence of improvement.
2. [Inference](v17.py) computes separate study ranks. Both arms change from
   standalone Probit. A single public score cannot identify a failing arm.
   The synthetic sample tests ordering and schema, not hidden generalisation.
3. [V16 selection](v16.py) chooses a gate per training partition. V17 used
   100% of this adaptive procedure for the trial. All trial blend weights
   tied at zero worst gain because therapy2=1 matched Probit throughout.
   The mean gain broke the tie. Five positive point estimates and one tie
   describe the adaptive procedure on the same domains used for selection.
   The full-data fit selected two_tail. It keeps Probit for 0–1 episodes,
   applies the full Sequence correction for two, and 25% for three or more.
   The proxy results do not prove that this particular rule is safe.
4. The V16 robust selector was not the submitted gate. The gate optimises
   overall inner-fold C. The separate robust selector looks at proxy groups.
   The episode bins derive from overlapping medication dates and cannot be
   interpreted as verified treatment lines.

## Reproduce the diagnostic

Run `make audit-v17` in the checkout containing data/raw and the V16 full
and domains directories. No network, model fitting or test set is used.
The audit checks fold membership, the selection log and score reconstruction.
It compares the submitted registry formula and fixed two_tail with Probit
and the adaptive gate. Use the private artifacts/audit_v17 directory.

- summary.csv reports unweighted mean fold C and gains. The eligible rows
  restrict evaluation to first ECOG 0–1 and THERAPY2=1 with administrative
  censoring at day 1155. They are exploratory registry subsets.
- choices.csv counts gates used in the original validation. Eligible rows
  reuse full-fold choices.
- pairs.csv partitions pairs by the two episode counts (3 means 3+).
  Sum net_credit across the ten bins within a fold and divide by total
  comparable pairs. This gives the overall fixed gate gain. Exclude the
  all row from that sum. Keep mixed groups because a correction can move
  one patient across another group. Never route by future outcomes.

This is a retrospective check of the selected recipe. It cannot establish
trial performance. If the fixed gate loses against Probit in the eligible
or sparse-monitoring groups, retire it as the default trial correction.
Even if positive, retain Probit for a controlled registry-only experiment.

## Public evidence and reference reproduction

On the [public leaderboard](https://www.kaggle.com/competitions/novartis-breastcancer/leaderboard)
the top four scores observed were 0.80, 0.78, 0.78, 0.75. Approximately 35%
of test data contributes to this board. The remaining 65% determines final
standings. The [code list](https://www.kaggle.com/competitions/novartis-breastcancer/code)
sorted by public score showed 0.72 at the top, including
[Breasts and Hope](https://www.kaggle.com/code/prvsiyan/breasts-and-hope),
[Roman M](https://www.kaggle.com/code/helloromiro/day-99-ranking-breast-cancer)
and [Clinical Cox + 7-Ranker](https://www.kaggle.com/code/kalidenaiarys/novartis-lb-0-72-clinical-cox-7-ranker-blend).
Scores alone do not establish independent implementations or reveal the leaders' methods.
[Guerrero Juarez](https://www.ajuarez93.com/competitions/novartis-breast-cancer)
also documents a local improvement that lost public score.

[PEAK_072.md](PEAK_072.md) and the supplied fingerprint logs link the two
downloaded Day 100 and Distribution Shift notebooks to the same SpeedSci V13
scoring program. The source check is strong evidence of shared code. It does
not reproduce a leaderboard score. The wide, Trio and Day 100 top-level
weights sum to 84% for trial and 78% for registry. Day 100 reuses wide.
The Probit component carries just 8% and 10%. The full trial path requires
the offline SurvivalPFN bundle. The local peak experiments cover subsets.
The registry wide/Day100 pair scored 0.63272 on repeat folds, so these
components alone are a poor reason to replace Probit. For a reference run
verify all seven component outputs per study, the pinned PFN bundle and
execution path, within-study ranks, and dependency versions. Keep the
reference unmodified as a benchmark and respect all attribution terms.

## First V18 test

Freeze the Probit trial ordering. Change only the registry branch to the
V17 half-and-half blend. Require identical trial order versus standalone
Probit on mixed-study fixtures and compare the registry ranking against
saved held-out predictions. Audit every shared preprocessing step. Keep
this separate from a full V13 reproduction. Do not tune on public score
changes or infer individual patient labels. A rounded tie is inconclusive.

Before external pretraining, check the [rules](https://www.kaggle.com/competitions/novartis-breastcancer/rules)
for accessibility, reasonableness, rights, and any host restrictions. Avoid
patient linkage or de-anonymisation. No external clinical data was imported.
