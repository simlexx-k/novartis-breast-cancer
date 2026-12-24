"""Fit the public V13 Probit families and combine their within-study ranks."""
import numpy as np
import pandas as pd

from features import ID, TARGETS, HISTORY, VISITS, read_table

AFT_SEEDS = (11, 29, 47, 73)
REFIT_SEEDS = tuple(101 + 37 * k for k in range(12))
FAMILY_WEIGHTS = {"kernel": .26, "gap": .16, "spline": .10,
                  "elastic": .08, "ridge": .10, "aft": .30}


def features_v3(module, root, split, stress=False):
    base = read_table(root / f"{split}.csv").drop(columns=TARGETS, errors="ignore")
    tabs = {k: read_table(root / split / f"{k}.csv") for k in (*VISITS, *HISTORY)}
    frame = module.build_features_v3(base, tabs)
    if not frame.index.equals(pd.Index(base[ID])) or not frame.index.is_unique:
        raise ValueError("V3 patient IDs are not aligned")
    frame.index.name = ID
    if not stress:
        return frame
    # C3 excludes schedule fields and coding blocks. Two action indicators remain.
    uncoded = frame.copy()
    uncoded[["p_ae_rib1", "p_ae_rib2"]] = 0.
    # Rebuild heart-rate summaries from vital signs alone, including derived ratios.
    missing = dict(tabs, ECG=tabs["ECG"].iloc[:0])
    no_ecg = module.build_features_v3(base, missing).reindex_like(frame)
    return {"registry": frame, "no_codes": uncoded, "no_ecg": no_ecg}


def predict_families(module, train, patients, query, *, aft_seeds=AFT_SEEDS, kernels=None):
    if not train.index.equals(patients.index) or not train.index.is_unique:
        raise ValueError("Misaligned fitting patients")
    if not train.index.intersection(query.index).empty:
        raise ValueError("Training and evaluation patients overlap")
    cols = module.select_usable_c3(train)
    x = train[cols]
    z = query.reindex(columns=cols)
    t = patients.PROGRESSDAY.to_numpy(float)
    e = patients.PROGRESS.to_numpy(int)
    if kernels is not None and (not kernels.index.equals(query.index)
                                or list(kernels) != ["kernel", "gap"]):
        raise ValueError("Misaligned Probit kernel scores")
    models = {} if kernels is not None else {
        "kernel": module.Poly2KernelPairwise(), "gap": module.Poly2KernelPairwise(alpha=.35)}
    models.update({
        "spline": module.SplinePairwise(),
        "elastic": module.PairwiseElasticNet(),
        "ridge": module.CoxRidge(),
        "aft": module.MultiScaleCatAFT(seeds=aft_seeds),
    })
    scores = pd.DataFrame({k: m.fit(x, t, e).predict(z) for k, m in models.items()}, index=query.index)
    if kernels is not None:
        scores = pd.concat([kernels, scores], axis=1)
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Nonfinite Probit family score")
    return scores


def probit_ranks(module, raw):
    """Use average ranks for ties, including V13's small-cohort fallback."""
    if not raw.index.is_unique or not np.isfinite(raw.to_numpy()).all():
        raise ValueError("Expected unique patients and finite predictions")
    blended = sum(w * module.probit_rank(raw[k]) for k, w in FAMILY_WEIGHTS.items())
    return pd.Series(module.rank01(blended), index=raw.index)


def blend_probit(base, component, weight):
    if (not base.index.equals(component.index) or not base.index.is_unique
            or not 0 <= weight <= 1 or not np.isfinite(base).all() or not np.isfinite(component).all()):
        raise ValueError("Invalid Probit blend inputs")
    if not weight:
        return base.copy()
    return (1 - weight) * base.rank(pct=True) + weight * component


def blend_studies(module, base, raw, study, trial_weight, registry_weight):
    if (not base.index.equals(study.index) or not base.index.equals(raw.index)
            or not base.index.is_unique or not study.isin([1, 2]).all()):
        raise ValueError("Mismatched Probit patient IDs or unknown study")
    result = base.copy()
    for code, weight in ((1, trial_weight), (2, registry_weight)):
        mask = study.eq(code)
        if mask.any() and weight:
            ranks = probit_ranks(module, raw.loc[mask])
            result.loc[mask] = blend_probit(base.loc[mask], ranks, weight)
    return result


def probit_adjustment(root, module, previous, trial_weight, registry_weight):
    def adjust(base, train, patients, test, study):
        current = previous(base, train, patients, test, study)
        x = features_v3(module, root, "train")
        query = features_v3(module, root, "test")
        raw = predict_families(module, x, patients, query)
        return blend_studies(module, current, raw, study, trial_weight, registry_weight)
    return adjust


def probit_scores(module, train, patients, query, study):
    raw = predict_families(module, train, patients, query)
    return pd.concat([probit_ranks(module, block) for _, block in raw.groupby(study)])


def probit_submission(root, module, output, *, predictor=probit_scores):
    """Refit on all patients and create the Probit-only candidate."""
    patients = read_table(root / "train.csv").set_index(ID)
    study = read_table(root / "test.csv").set_index(ID).STUDYTYPE
    template = read_table(root / "sample_submission.csv")
    if (not study.isin([1, 2]).all() or not template[ID].is_unique
            or set(template[ID]) != set(study.index)):
        raise ValueError("Invalid studies or template")
    scores = predictor(module, features_v3(module, root, "train"), patients,
                       features_v3(module, root, "test"), study)
    template["prediction"] = template[ID].map(scores)
    if not template.prediction.between(0, 1).all():
        raise ValueError("Invalid Probit predictions")
    template.to_csv(output, index=False)
