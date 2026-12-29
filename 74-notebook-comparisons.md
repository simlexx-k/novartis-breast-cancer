# **Technical examination of the 0.74 Novartis notebooks**

The most important finding from examining the four notebooks is that **they are not four independently developed architectures achieving 0.74.** They share a substantial amount of executable code, model ancestry, ensemble coefficients and post-processing methodology.

In particular, Roman M's **Day 99 V19** appears to be the common foundation of the reported 0.74 performance.

This changes how we should interpret the competitive landscape and approach our target of 0.76.

I have treated your latest instruction as authorisation to examine these external solutions for comparative research, rather than maintaining the previous strict no-peeking restriction.

## **1. Comparison of the four notebooks**

| Notebook                                   | Principal contribution                                                                    | Relationship to 0.74                            |
| ------------------------------------------ | ----------------------------------------------------------------------------------------- | ----------------------------------------------- |
| Day 99 – Ranking Breast Cancer Progression | Survival ensemble, signed rank blending and bounded cohort-specific corrections           | Original V19 achieved 0.74                      |
| The First 100 Days – Deep EDA              | Exploratory clinical analysis, longitudinal feature investigation and survival modelling  | Integrates the exact Day 99 V19 source          |
| What Survives Distribution Shift           | Robustness experiments, missingness simulation, temporal truncation and domain adaptation | Reproduces the V19 scoring pipeline             |
| Breasts & Hope – The Deciding Vote         | Multi-model survival ensemble with an additional registry consensus mechanism             | Adapts Day 99 V19 and adds a further correction |

An important distinction is that a notebook's displayed best leaderboard score does not necessarily belong to its latest executable version. Several of these notebooks explicitly acknowledge that distinction.

## **2. How the 0.74 solution evolved**

The Day 99 notebook documents the following historical progression.

0.680.70.720.740.76InitialV2TrioV13V14V15V16V17V18V19V20

Historical public leaderboard scores documented in the Day 99 notebook, cells 0 and 7.

| Version           | Methodology                                                           | Public score |
| ----------------- | --------------------------------------------------------------------- | ------------ |
| Initial           | Cox ensemble                                                          | 0.69         |
| V2                | Cox and progression horizons                                          | 0.70         |
| Clinical Cox Trio | Complementary clinical survival models                                | 0.71         |
| V13               | Seven-model ranking ensemble                                          | 0.72         |
| V14               | Pairwise ranking                                                      | 0.72         |
| V15               | Signed ensemble coefficients                                          | 0.73         |
| V16               | 15% pairwise vote                                                     | 0.72         |
| V17               | Capped trial adjustment                                               | 0.73         |
| V18               | Double adjustment                                                     | 0.73         |
| **V19**           | **G adaptation, capped survival-time correction and trial agreement** | **0.74**     |
| V20               | Early-risk and time-course adjustment                                 | 0.73         |

This is particularly relevant to our previous 0.72 plateau. The breakthrough did not come exclusively from training a stronger base learner. It came from changing how multiple survival models interact and how their disagreements are resolved within each study.

## **3. Anatomy of the shared architecture**

The architecture is considerably more sophisticated than a conventional ensemble of CatBoost, LightGBM and Cox regression.

**Clinical data at Day 99**

Patient characteristics, treatment history and longitudinal observations

Clinical feature panels

Longitudinal feature panels

Ridge Cox

Boosted Cox

Probit ensemble

Pairwise ranking

Discrete hazard

Survival forests

Kernel models

TabPFN

Survival-time models

**Gaussian rank transformation**

Put heterogeneous model predictions on a common scale

**Registry**

Signed ensemble

G correction

Capped time adjustment

**Clinical trial**

Adaptive weight solver

Auxiliary student model and G correction

Agreement-based adjustment

**Final study-specific patient rankings**

submission.csv

The architecture operates at three levels:

- **Representation diversity:** Different models see different clinical feature panels.
- **Objective diversity:** Models learn hazards, progression probabilities, survival times or relative patient ordering.
- **Decision diversity:** Separate inference mechanisms determine the final ranking for registry and trial patients.

The third level is especially important. The system is not merely an ensemble; it is a multi-stage ranking decision system.

## **4. The fundamental problem: distribution shift**

All **1,146 labelled training patients** originate from the registry population. There are no labelled clinical-trial patients available for local validation.

Labelled registry patients

# **1,146**

Supervised survival learning

Labelled trial patients

# **0**

Unsupervised domain adaptation

The registry and clinical-trial populations differ in their observation schedules, feature availability and potentially their clinical characteristics.

Consequently, a model that performs exceptionally well in registry cross-validation may perform poorly in the clinical trial.

The Day 99 V20 experiment demonstrates this directly: the new trial blend won all five local checks on registry patients, yet the public score dropped from 0.74 to 0.73.

This means that improving registry OOF concordance alone is insufficient.

## **5. Mathematical mechanisms behind the improvement**

### **5.1 Gaussian rank transformation**

Instead of averaging raw model predictions, the notebooks transform predictions into percentile ranks and then standard normal scores.

\\[ u\_{im}=\frac{r\_{im}-0.5}{n} \\]

\\[ z\_{im}=\Phi^{-1}(u\_{im}) \\]

Where \\(r\_{im}\\) is patient \\(i\\)'s rank according to model \\(m\\), and \\(\Phi^{-1}\\) is the inverse standard normal cumulative distribution function.

This transformation gives greater separation to extreme rankings and makes model outputs comparable without requiring their original risk scales to agree.

### **5.2 Signed ensemble coefficients**

This is one of the more unconventional features of the notebooks.

Rather than restricting all ensemble weights to positive values, they permit negative coefficients.

\\[ s_i=\sum\_{m=1}^{M}w_mz\_{im} \\]

The following coefficients are shared across the examined implementations.

**Registry core coefficients**

Signed weights

Blend

1.665

M

1.008

F

0.106

P

-0.256

Y

-0.304

V1

-0.588

K

-0.631

**Clinical-trial core coefficients**

Blend

2.297

C

1.622

V1

0.849

K

0.232

P

-0.134

Y

-0.177

W

-0.222

F

-0.605

V1LP

-1.056

M

-1.805

Positive

Negative

Notice that component M receives a weight of +1.008 in the registry but −1.805 in the trial.

A negative coefficient does not necessarily mean that a model is intrinsically bad. It may remove redundant or systematically biased information when combined with other correlated models.

However, these large opposing coefficients can also amplify estimation errors and become unstable under distribution shift.

### **5.3 Adaptive trial weight optimisation**

The function `l26_weights()` implements constrained optimisation using SLSQP.

Its objective is approximately:

\\[ \max\_{\mathbf w} \frac{\mathbf w^\top\mathbf c} {\sqrt{\mathbf w^\top R\mathbf w}} \\]

Subject to:

\\[ \sum_j w_j=1 \\]

\\[ -2\leq w_j\leq3 \\]

\\[ \sum_j\max(-w_j,0)\leq4 \\]

Here, \\(R\\) is the correlation matrix of model rankings in the target trial population, while \\(\mathbf c\\) represents estimated model strengths informed by the solver's prior information.

This resembles a risk-adjusted portfolio optimisation problem, except that the assets are survival rankers.

The algorithm also checks that the resulting ranking remains sufficiently correlated with the reference blend, using a minimum correlation of 0.90 and a minimum cohort size of 100.

**This is a genuine architectural distinction from fixed-weight ensembling.** The final weights can respond to the composition of the unlabelled target cohort.

### **5.4 Cross-fitted auxiliary student model**

The `h081_student()` and `h081_apply()` functions implement another interesting mechanism.

They use the predictions of an existing teacher model as pseudo-targets for a ridge-based student model operating on target-cohort features.

The student uses repeated cross-fitting, singular value decomposition, regularisation selection and permutation testing.

An adjustment is permitted only when the student demonstrates sufficient predictive association with the teacher.

The default permutation test uses 200 permutations and a minimum standardized significance score of 2.

This is a form of **transductive knowledge distillation**. It does not require trial outcome labels, but agreement with a teacher does not establish that the teacher or student is clinically correct.

## **6. The most important V19 innovation: bounded consensus**

The final adjustment is surprisingly simple compared with the complexity of the underlying ensemble.

### **Registry adjustment**

Let \\(g_i\\) be the G ensemble's Gaussian rank score and \\(t_i\\) the progression-free-time model score.

\\[ s_i=g_i+0.12\cdot \operatorname{clip}(t_i-g_i,-0.75,0.75) \\]

The maximum absolute adjustment is:

\\[ 0.12\times0.75=0.09 \\]

The progression-free-time model can therefore influence the final ranking, but it cannot arbitrarily overwhelm the main ensemble.

### **Clinical-trial adjustment**

The trial uses three independent score inputs to the correction (although the underlying models may share components):

\\[ m_i=\operatorname{median}(g_i,v\_{17,i},t_i) \\]

\\[ s_i=g_i+0.22\cdot \operatorname{clip}(m_i-g_i,-0.50,0.50) \\]

The maximum adjustment is 0.11 normal-score units.

If V17 and the time model disagree about the direction of the correction, the median remains the G score. No adjustment occurs.

The following interactive demonstration implements these exact final V19 correction equations.

### **V19 consensus simulator**

RegistryClinical trial

G ensemble score

0.30

Progression-free-time score

0.90

V17 ensemble score

0.10

Original

# **0.300**

Adjustment

# **0.000**

Final score

# **0.300**

No correction: the alternative estimates do not establish a common direction. Final percentile reranking is performed across the complete cohort.

Reset example

This mechanism attempts to preserve useful existing rankings while correcting patients for whom alternative models offer a consistent signal.

## **7. Individual notebook findings**

### **Notebook A — Day 99: Ranking Breast Cancer Progression**

**Primary value: architectural evolution.**

This notebook provides the clearest account of how the solution progressed from 0.69 to 0.74.

Its feature engineering incorporates prior treatment history, disease characteristics, ECOG, vital signs, questionnaires and other clinical domains.

The survival objectives include ridge-penalised Cox regression, nonlinear boosted Cox, discrete-time hazard modelling, multi-horizon progression prediction, restricted survival-time estimation and pairwise ranking.

One particularly interesting experiment concerns weighting comparable survival pairs differently during training.

| Experiment        | Reference C-index | New C-index | Gain    |
| ----------------- | ----------------- | ----------- | ------- |
| Selection split 1 | 0.6414            | 0.6532      | +0.0117 |
| Selection split 2 | 0.6351            | 0.6481      | +0.0131 |
| Random check      | 0.6411            | 0.6491      | +0.0080 |

The author experiments with reducing the influence of pairs separated by short survival intervals and pairs involving censoring.

However, despite these promising local gains, the corresponding V14 public score remained 0.72.

That is another example of the discrepancy between local model improvement and target-domain generalisation.

**Version caveat:** The uploaded notebook is V21, not the original V19. Its executable inference includes additional registry blending and early-visit trial ranking. The historical V19 score cannot automatically be attributed to those newer changes.

### **Notebook B — The First 100 Days: Deep Clinical EDA**

**Primary value: understanding the data-generating process.**

This notebook is arguably the most valuable of the four for scientific feature research, rather than simply reproducing a competitive score.

It investigates 1,146 patients, eight clinical domains and 292 features.

**Observed progression status**

1,146 patients

52.9%

47.1%

606 events

540 censored

Its important methodological observations include the following.

| Research area               | Implication for modelling                                                            |
| --------------------------- | ------------------------------------------------------------------------------------ |
| One-to-many clinical tables | Aggregate by patient before joining to avoid artificial row multiplication.          |
| Observation timing          | The Day 99 landmark must be respected to prevent temporal leakage.                   |
| Missingness                 | Missing clinical records are not equivalent to zero-valued observations.             |
| Metastatic burden           | Relationships between multiple recorded site codes may carry prognostic information. |
| Treatment recency           | Historical treatment intervals may be more informative than simple treatment counts. |
| Within-patient changes      | Compare early and late observations for the same patient.                            |
| Observation frequency       | Visit frequency may encode the clinical protocol rather than disease severity.       |
| Censoring                   | Binary event classification alone discards survival-time information.                |

The notebook reports observed event fractions of approximately 72.9–75.3% for certain prior-treatment groups whose most recent recorded treatment dates were 366–1,095 days before Day 0.

This is a descriptive association, not an adjusted survival probability, but it motivates investigating nonlinear treatment-history effects.

The central insight is that we have two intertwined processes:

Disease process

Latent progression and clinical deterioration

Observation process

Visit schedules, protocols and missing records

Observed patient records

Survival risk estimation

If a model learns the observation process instead of the disease process, it can fail when transferred to a different clinical protocol.

The notebook's prediction section, however, explicitly integrates the exact Day 99 V19 implementation. Its original EDA should not be confused with an independently developed 0.74 prediction architecture.

### **Notebook C — What Survives Distribution Shift**

**Primary value: robustness and validation design.**

This notebook performs controlled experiments under simulated changes in clinical feature availability.

Its historical V18 model demonstrates consistent improvements against two reference models across 15 registry validation folds.

Gain over V4

Gain over V10

00.0030.0060.0090.012As recordedFull coverageThrough Day 56

| Validation condition | Wins vs V4 | Wins vs V10 |
| -------------------- | ---------- | ----------- |
| As recorded          | 15/15      | 15/15       |
| Full coverage        | 13/15      | 13/15       |
| Truncated at Day 56  | 14/15      | 15/15       |
| **Total**            | **42/45**  | **43/45**   |

The V18 model reached a registry concordance of 0.643892 under the as-recorded condition.

These results are useful because the model's improvement survives multiple observation regimes. However, the 45 comparisons reuse the same underlying splits and are not independent experiments.

The notebook also identifies ECOG as a particularly valuable source of information, especially longitudinal change rather than just the baseline measurement.

Its robustness methodology includes:

- Progressive masking of clinical visits.
- Temporal truncation of patient records.
- Patient-level bootstrap uncertainty estimation.
- Stratification by event status and follow-up duration.
- Testing empty histories and repeated observations.
- Evaluating models under different feature coverage conditions.

This is a stronger research direction than merely increasing the number of ensemble seeds.

Nevertheless, the final 0.74 scoring path is a reproduction of Roman M's V19. The original robustness experiments and the reproduced leaderboard solution must be evaluated separately.

### **Notebook D — Breasts & Hope: The Deciding Vote**

**Primary value: robust aggregation of model disagreements.**

The uploaded edition adds another consensus layer to the existing V19-derived pipeline.

Seven model families each receive one vote, irrespective of how many individual models or random seeds are present in that family.

The selected families are `blend`, `K`, `P`, `Free time`, `C`, `W` and `Clinical pairs`.

The median normal score is calculated across these families:

\\[ q_i=\operatorname{median}\_{m=1}^{7}(z\_{im}) \\]

The registry adjustment is:

\\[ s_i=a_i+0.40\cdot \operatorname{clip}(q_i-a_i,-0.75,0.75) \\]

Where \\(a_i\\) is the previous final ensemble score on the Gaussian rank scale.

The trial ranking is left unchanged.

The reported full-ensemble registry validation is particularly interesting.

Fold 5

Change in C-index0

-0.003500.00350.0070.0105Fold 1Fold 2Fold 3Fold 4Fold 5

Reference

# **0.63993**

Candidate

# **0.64531**

Mean gain

# **+0.00538**

The candidate wins four of five folds.

This is promising because median aggregation reduces the influence of extreme individual model predictions.

However, the seven families are not necessarily statistically independent, and these five registry folds do not establish a clinical-trial improvement or confirm that the latest consensus modification itself achieves 0.74.

## **8. Critical weaknesses of the 0.74 architecture**

Despite its competitive performance, I identify several important weaknesses that could provide opportunities for further research.

| Weakness                                       | Severity    | Research opportunity                                            |
| ---------------------------------------------- | ----------- | --------------------------------------------------------------- |
| Dependence on public leaderboard feedback      | High        | Develop outcome-independent adaptation methods.                 |
| No labelled trial validation                   | High        | Construct realistic pseudo-trial validation environments.       |
| Large signed ensemble coefficients             | High        | Develop regularised, uncertainty-aware aggregation.             |
| Fixed correction thresholds                    | Medium–high | Learn patient-specific correction strengths.                    |
| Correlated model families                      | Medium–high | Measure conditional information rather than model count.        |
| Dependence on target-cohort composition        | Medium–high | Test sensitivity to cohort size and composition.                |
| Loss of information during rank transformation | Medium      | Preserve predictive uncertainty and survival-curve information. |
| Computational complexity                       | Medium      | Develop more efficient unified survival architectures.          |

### **The public leaderboard inference problem**

The trial weight solver contains historical score intervals, correlation information and coefficients derived from previous public submissions.

This means the architecture is not exclusively learning from the labelled training dataset. It is also using information obtained through leaderboard feedback.

There is an important distinction between legitimate unsupervised domain adaptation and repeatedly using public scores to infer the hidden evaluation objective.

I cannot conclude from the notebooks alone that competition rules were violated. However, from a scientific standpoint, this creates a risk of adaptive overfitting to the public leaderboard.

### **Cross-validation is not fully independent**

Several model architectures, feature panels and coefficients were selected after examining results from repeated splits of the same 1,146 patients.

Repeated cross-validation reduces uncertainty associated with random partitioning, but it does not eliminate model-selection bias.

Even an impressive result such as 20/20 fold wins does not automatically guarantee improvement on a genuinely independent clinical population.

### **Excessive architectural inheritance**

The four notebooks share substantial model ancestry.

V13 Peak 0.72

Seven-ranker foundation

Breasts & Hope

Extended models and weight solver

Siem Mebrahtu's signed blend and G correction

**Roman M — Day 99 V19**

# **0.74**

Deep EDA

Reproduction

Distribution Shift

Reproduction

Deciding Vote

Consensus extension

Simplified architectural lineage based on the notebooks' source code and attribution sections.

The reported 0.74 results therefore do not constitute four independent confirmations of the same methodology.

## **9. Where I believe we should concentrate our research**

Given these findings, I would prioritise the following research directions.

| Priority | Research direction                                        | Potential |
| -------- | --------------------------------------------------------- | --------- |
| 1        | Domain-invariant survival representation learning         | Very high |
| 2        | Separating disease progression from observation processes | Very high |
| 3        | Patient-specific model reliability estimation             | High      |
| 4        | Censoring-aware pairwise ranking                          | High      |
| 5        | Robust survival-curve aggregation                         | High      |
| 6        | Regularised covariance-aware ensemble learning            | High      |
| 7        | Increasing model seeds and ensemble size                  | Lower     |
| 8        | Repeatedly modifying fixed blending coefficients          | Lower     |

These are research hypotheses, not demonstrated improvements.

## **10. Proposed architecture: Domain-Invariant Adaptive Survival Network**

Rather than making another incremental modification to the imported 0.72 architecture, I would investigate a unified system that explicitly models both clinical progression and the observation process.

### **DIAS-Net**

Domain-Invariant Adaptive Survival Network

Static clinical data

Temporal trajectories

Treatment history

Disease-state encoder

Observation-process encoder

**Domain-invariant latent representation**

Missingness augmentation and consistency regularisation

Hazard head

Time-to-event

Ranking head

Concordance

Survival head

Survival curve

**Patient-specific reliability gate**

Uncertainty-aware prediction aggregation

Study-specific risk ranking

This is a proposed architecture, not one extracted from the four notebooks or an implemented and validated model.

### **Proposed objective function**

\\[ \begin{aligned} \mathcal L={}& \lambda_1\mathcal L\_{\mathrm{survival}}\\\ &+\lambda_2\mathcal L\_{\mathrm{pairwise}}\\\ &+\lambda_3\mathcal L\_{\mathrm{domain}}\\\ &+\lambda_4\mathcal L\_{\mathrm{consistency}}\\\ &+\lambda_5\mathcal L\_{\mathrm{regularisation}} \end{aligned} \\]

| Loss component      | Purpose                                                    |
| ------------------- | ---------------------------------------------------------- |
| Survival loss       | Learn censored time-to-event distributions.                |
| Pairwise loss       | Directly improve comparable patient ordering.              |
| Domain loss         | Reduce sensitivity to observation regimes.                 |
| Consistency loss    | Preserve predictions under realistic record perturbations. |
| Regularisation loss | Control overfitting on the small training dataset.         |

Given the sample size, I would initially implement this using compact encoders and strongly regularised models, rather than a large Transformer.

The proposed architecture should be evaluated against simpler alternatives. There is no evidence yet that greater neural-network complexity would outperform the existing statistical models.

## **11. Experimental roadmap**

| Phase | Experiment                          | Success criterion                                      |
| ----- | ----------------------------------- | ------------------------------------------------------ |
| 1     | Independent data and leakage audit  | Verified temporal availability of features             |
| 2     | Observation-process modelling       | Identify protocol-dependent features                   |
| 3     | Compact survival baseline           | Reproducible OOF performance                           |
| 4     | Multi-objective survival learning   | Improvement over matched baselines                     |
| 5     | Simulated distribution shifts       | Stable gains under missingness and temporal truncation |
| 6     | Patient-specific reliability gating | Improvement over fixed-weight aggregation              |
| 7     | Frozen independent validation       | Positive paired improvement with uncertainty estimates |
| 8     | Kaggle submission                   | Evaluate the frozen architecture externally            |

Our performance objectives could be organised as follows.

Previous plateau

0.72

External reported benchmark

0.74

Competitive target

0.76

Stretch target

0.78

Illustrative public leaderboard targets, with bars scaled from 0.50 to 0.80. Targets are not performance forecasts.

## **12. Overall assessment**

The four notebooks reveal that the competitive advantage at 0.74 is primarily a combination of:

| Mechanism                                  | Importance                         |
| ------------------------------------------ | ---------------------------------- |
| Diverse survival-learning objectives       | High                               |
| Cohort-specific inference                  | Very high                          |
| Signed Gaussian rank blending              | High                               |
| Adaptive target-domain weight optimisation | Very high                          |
| Bounded consensus corrections              | High                               |
| Clinical longitudinal feature engineering  | High                               |
| Public leaderboard feedback                | Substantial methodological concern |

**The next breakthrough may come from improving how the model handles the target population, rather than simply improving how it fits the training population.**

For our Novartis project, I would not recommend spending another 30–40 versions adjusting the coefficients of the inherited ensemble. The more scientifically interesting problem is learning which clinical signals remain prognostic when the observation regime changes.

That also offers a potential publication direction:

*Domain-Invariant Survival Ranking Under Heterogeneous Clinical Observation Regimes: A Study of Breast Cancer Progression Prediction.*

### **Scope and limitations of this examination**

I inspected the uploaded notebooks' source code, methodological descriptions, reported validation results, ensemble equations, inference functions and attribution sections. I did not execute the complete training pipelines, independently reproduce their scores, or verify the current Kaggle leaderboard.

The reported 0.74 results are therefore historical benchmarks documented in the supplied notebooks, not independently reproduced findings.

Additionally, because we have now examined these external architectures, subsequent research informed by this examination should be described as **comparative, literature-informed development**, rather than strict clean-room research. We can still develop original methods without copying their implementations or coefficients.


# **Which of our models could surpass 0.74?**

Based on our previous experiments and the four external notebooks, I would concentrate on **V20, V27, V46 and V63**. Each addresses a different aspect of the architecture that achieved 0.74.

Our biggest mistake would be to assume that V46 is necessarily our strongest model simply because it achieved 0.72 on the public leaderboard. Some of our other architectures demonstrated stronger local predictive capabilities but did not transfer as effectively.

## **1. Ranking our most promising candidates**

| Our version | Principal strength                            | Public LB   | Research priority |
| ----------- | --------------------------------------------- | ----------- | ----------------- |
| **V20**     | Registry survival discrimination              | 0.71        | Very high         |
| **V27**     | Trial-proxy adaptation                        | Unconfirmed | Very high         |
| **V63**     | Standalone survival-ranking development       | Unconfirmed | Very high         |
| **V46**     | Cohort-specific inference and robust blending | 0.72        | High              |
| V39         | Polynomial ranking overlay                    | 0.72        | Medium            |
| V18B        | SurvivalPFN integration                       | 0.72        | Medium            |
| V54         | Hierarchical ranking improvements             | Unconfirmed | Medium            |
| V55         | Hierarchical representation experiments       | Unconfirmed | Low–medium        |
| V13         | Imported ensemble foundation                  | 0.72        | Reference only    |

The priorities represent my assessment of their research potential, not verified future leaderboard performance.

## **2. Where our models already demonstrate competitive performance**

### **Registry validation concordance**

Our V20 — split A

0.66290

Our V20 — split B

0.66040

Our V63

0.65339

Our V46 — matched V63 folds

0.64812

External Deciding Vote

0.64531

External Distribution Shift V18

0.64389

Our V62

0.63356

Our V54 — split B

0.62938

Our V54 — split A

0.62895

Our experiments

External experiments

Different validation protocols are represented. These values are descriptive and should not be interpreted as a controlled head-to-head comparison. Bars start at 0.60.

Notice that our V20 achieved local concordance exceeding 0.66, whereas some of the external experiments associated with the 0.74 solutions report approximately 0.64–0.65.

This does not prove that V20 is superior. However, it gives us a strong reason to investigate whether **domain transfer and final ranking aggregation, rather than insufficient registry predictive power, are our primary bottlenecks.**

## **3. How our architectures relate to the 0.74 solutions**

| Architectural mechanism             | External 0.74 solution                | Closest version of ours           |
| ----------------------------------- | ------------------------------------- | --------------------------------- |
| Cohort-specific ranking             | Separate registry and trial pipelines | **V46, V27**                      |
| Strong registry survival model      | Multiple clinical survival rankers    | **V20**                           |
| Direct pairwise optimisation        | Censoring-aware ranking               | **V62, V63**                      |
| Foundation survival models          | TabPFN-based components               | **V18B**                          |
| Distribution-shift validation       | Masking and temporal truncation       | **V27, V46**                      |
| Nonlinear risk relationships        | Multiple feature panels               | **V39, V63**                      |
| Bounded ranking corrections         | Capped consensus adjustments          | **V27, V46** — partial similarity |
| Adaptive signed weights             | Target-cohort covariance optimisation | No confirmed equivalent           |
| Transductive distillation           | Cross-fitted target student           | No confirmed equivalent           |
| Patient-specific reliability gating | Not explicitly established            | New research opportunity          |

The last three mechanisms represent particularly interesting gaps in our existing work.

## **4. V20 — our strongest registry candidate**

Validation split A

# **0.6629**

Previous reference: 0.6449

Validation split B

# **0.6604**

Previous reference: 0.6422

V20 combined Probit-based survival modelling with compact IPCW-based predictions.

Its weakness was that the substantial local improvement did not translate into leaderboard performance. It achieved 0.71.

I would investigate whether V20's predictions contain valuable information that is being suppressed by the inherited ensemble.

Specifically, we should measure its conditional contribution to patient ranking, rather than simply its correlation with the existing ensemble.

## **5. V27 — our strongest trial-adaptation candidate**

V27 applied a fixed 20% Probit overlay to the trial-routed reference.

Validation wins

# **30/30**

Proxy gain A

# **+0.00354**

Proxy gain B

# **+0.00360**

V27 is conceptually close to the external V19 approach because both attempt to preserve a strong reference ranking while introducing complementary information.

However, V27 uses a fixed overlay. The external solution incorporates bounded corrections, adaptive weights and consensus.

### **Potential improvement**

Instead of:

\\[ s_i=0.8b_i+0.2p_i \\]

We could investigate:

\\[ s_i=b_i+\alpha_i\operatorname{clip} (p_i-b_i,-\tau,\tau) \\]

Where:

- \\(b_i\\) is the reference prediction.
- \\(p_i\\) is the complementary prediction.
- \\(\alpha_i\\) is a patient-specific reliability coefficient.
- \\(\tau\\) limits the magnitude of corrections.

Unlike a fixed overlay, this would allow different patients to receive different correction strengths.

The reliability coefficients must be learned through cross-fitting and simulated domain shifts, not selected through repeated leaderboard submissions.

## **6. V46 — our closest overall equivalent**

V46 is probably our closest existing submission to the external 0.74 architecture at the inference level.

**V46 inference architecture**

**Registry**

80%

20%

80% V27 + 20% V20

**Trial**

100%

V27 preserved

Fold wins

# **20/20**

Domain wins

# **6/6**

Public LB

# **0.72**

The fundamental difference is that V46 uses static, positive blending coefficients.

The external 0.74 solution uses a more elaborate decision mechanism involving signed coefficients, covariance information, target-cohort adaptation and bounded consensus.

V46 would therefore be an appropriate experimental control for evaluating these mechanisms.

However, I would not make it the foundation of all future development because it still inherits the architecture that has kept us near 0.72.

## **7. V63 — our best candidate for a new architecture**

This is where I would invest most of our original research effort.

### **Matched 20-fold comparison**

V63

0.65339

V46

0.64812

Absolute gain

# **+0.00527**

V62 comparison

# **37/40**

Relative gain vs V46

# **0.81%**

V63 represents a more promising direction for architectural independence.

However, V20 remained stronger in the reported comparisons, and another independent model outperformed V63 on the 253-patient validation check.

Therefore, V63 should not automatically be promoted to production. It should become one of the principal candidates in a controlled comparative experiment.

## **8. What I would develop next**

I propose five new experimental branches, numbered **V68–V72**. The original draft provisionally numbered them V64–V68, but those identifiers are already used in the repository: V64 (patient-specific survival scales; evaluated, below V63), V65 (cross-fitted survival ranking distillation; screened, hold), V66 (masked patient representation learning; evaluated, hold), and the V67 transformer research design. The numbering below therefore starts at V68.

V68

**Conditional survival consensus**

Combine V20 and V63 predictions using cross-fitted reliability estimates. Determine which patients benefit from each model.

Objective: exploit complementary prognostic information.

V69

**Regularised covariance-aware ranking**

Learn ensemble coefficients from independent validation predictions, penalising redundancy and unstable negative coefficients.

Objective: improve on static rank blending.

V70

**Observation-invariant survival learning**

Train under simulated changes in visit schedules, missingness and temporal coverage.

Objective: improve registry-to-trial transfer.

V71

**Target-domain survival distillation**

Use cross-fitted pseudo-targets and stability tests to extract transferable clinical signals from unlabelled trial features, subject to competition rules.

Objective: unsupervised target adaptation.

V72

**Unified adaptive survival architecture**

Integrate only the components that demonstrate independent validation improvements.

Objective: challenge the 0.74 benchmark.

## **9. Proposed final architecture**

**Day 99 clinical records**

V20

Survival discrimination

V63

Standalone ranking

V70

Domain invariance

Cross-fitted reliability estimation

Patient-level uncertainty and model disagreement

**Registry**

Conditional survival consensus

**Trial**

Domain adaptation and distillation

**Adaptive patient risk ranking**

Frozen inference pipeline

## **10. Acceptance criteria before submission**

I would impose stricter experimental requirements to avoid repeating our previous cycle of local improvements without leaderboard gains.

| Metric                        | Proposed acceptance threshold                        |
| ----------------------------- | ---------------------------------------------------- |
| Matched registry CV           | Improvement over V20 and V63                         |
| Fold wins                     | At least 16/20                                       |
| Domain holdouts               | At least 5/6 wins                                    |
| Paired bootstrap              | Positive lower 95% confidence bound                  |
| Worst domain regression       | No greater than 0.005                                |
| Temporal truncation           | No substantial performance deterioration             |
| Missingness perturbation      | Stable ranking                                       |
| Independent 253-patient check | Positive improvement, if still suitable as a holdout |
| Public leaderboard            | Target ≥0.74                                         |
| Stretch leaderboard target    | ≥0.76                                                |

These are proposed experimental gates, not guaranteed achievable scores.

## **11. My recommendation**

| Role                              | Selected model         |
| --------------------------------- | ---------------------- |
| Registry predictive foundation    | **V20**                |
| Original architecture development | **V63**                |
| Trial adaptation reference        | **V27**                |
| Existing submission control       | **V46**                |
| External competitive benchmark    | **Roman M V19 — 0.74** |

I would start with **V68: conditional survival consensus between V20 and V63**, followed by domain-adaptation experiments.

We already have evidence of strong registry prediction capabilities. What we have not demonstrated is an equally strong ability to transfer those capabilities to the trial population.

That is where I believe our most credible opportunity to reach and surpass 0.74 lies.

**Limitation:** This assessment uses our previously documented experiment results and the preceding notebook examination. I have not re-audited the current repository, verified every submitted version's executable code, or run new experiments. The proposed V68–V72 architectures are research proposals, not completed implementations.
