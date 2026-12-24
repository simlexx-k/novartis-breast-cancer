"""Trial-only ranks. Fit all models using labeled registry patients."""
import numpy as np
import pandas as pd

# Columns in order: v1, trial-weighted Trio, opponent-weighted Cox, compact PFN.
TRIAL_WEIGHTS = {
    "baseline": (1., 0., 0., 0.),
    "trio": (0., 1., 0., 0.),
    "half": (.50, .50, 0., 0.),
    "with_cox": (.45, .45, .10, 0.),
    "with_pfn": (.45, .45, 0., .10),
    "combined": (.40, .40, .10, .10),
    "clinical_only": (0., .70, .20, .10),
}


def trial_risk(frame, recipe):
    weights = pd.Series(TRIAL_WEIGHTS[recipe], index=["baseline", "trio", "opponent", "pfn"])
    weights = weights[weights > 0]
    values = frame[weights.index]
    if not values.index.is_unique or not np.isfinite(values.to_numpy()).all():
        raise ValueError("Expected one finite risk per trial patient and model")
    return (values.rank(pct=True) * weights).sum(axis=1)


def opponent_risk(fitter, train, patients, query):
    if (not train.index.equals(patients.index) or not train.index.is_unique
            or not query.index.is_unique or not train.index.intersection(query.index).empty):
        raise ValueError("Cox fitting and query patients must be aligned and disjoint")
    keep = train.columns[train.nunique().gt(1)]
    risk = fitter(train[keep], patients.PROGRESSDAY.to_numpy(float),
                  patients.PROGRESS.to_numpy(int), query[keep], l2=.25)
    return pd.Series(risk, index=query.index)


def trial_adjustment(recipe, *, fitter=None, pfn=None):
    """Score only trial patients. Keep optional models out of unused branches."""
    def adjust(base, trio, module, core):
        if list(base.index) != list(core.index):
            raise ValueError("Trial views are out of order")
        parts = pd.DataFrame({"baseline": base, "trio": trio}, index=base.index)
        if TRIAL_WEIGHTS[recipe][2]:
            parts["opponent"] = opponent_risk(fitter, module.X["core"], module.train, core).to_numpy()
        if TRIAL_WEIGHTS[recipe][3]:
            parts["pfn"] = pfn(base.index)
        return trial_risk(parts, recipe)
    return adjust
