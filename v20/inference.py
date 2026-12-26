"""Shared ranking and inference rules; deliberately independent of model training."""
import numpy as np
import pandas as pd

ID = "USUBJID"
MEMBERS = ("Wide_Exact", "Trio_ST2", "Day100_Reg", "V1_Exact_C3",
           "C3_DiscreteHaz", "DK_Exact", "Compact_IPCW_P")
COLUMNS = ("reference", "registry", *(f"only_{name}" for name in MEMBERS))
COMPACT = "only_Compact_IPCW_P"


def checked_weights(weights):
    if not isinstance(weights, dict) or not weights or set(weights) - set(COLUMNS):
        raise ValueError("Unexpected ensemble members")
    if any(not isinstance(v, (int, float)) or not np.isfinite(v) or v < 0
           for v in weights.values()) or not np.isclose(sum(weights.values()), 1, atol=1e-12, rtol=0):
        raise ValueError("Weights must be finite, non-negative and sum to one")
    return {c: float(weights[c]) for c in COLUMNS if weights.get(c, 0) > 0}


def check_scores(frame):
    if not frame.index.is_unique or frame.index.hasnans or frame.columns.has_duplicates:
        raise ValueError("Invalid patient IDs or duplicate component names")
    arr = frame.to_numpy(dtype=float)
    if not np.isfinite(arr).all() or (arr < 0).any() or (arr > 1).any():
        raise ValueError("Expected finite scores in [0,1]")


def weighted_ranks(frame, weights):
    """Rank each component within one study/fold, then combine with stable ties."""
    weights = checked_weights(weights)
    x = frame.loc[:, list(weights)]
    check_scores(x)
    ranked = x.rank(pct=True, method="average")
    result = sum(ranked[c] * w for c, w in weights.items()).round(12)
    return result


def route(reference, registry_components, study, weights):
    """Copy trial scores exactly; apply candidate only to the registry IDs."""
    weights = checked_weights(weights)
    if (not study.index.is_unique or study.index.hasnans or not study.isin([1, 2]).all()
            or not reference.index.is_unique or set(reference.index) != set(study.index)):
        raise ValueError("Invalid study assignments or reference IDs")
    check_scores(reference.to_frame("reference"))
    ids = study.index[study.eq(2)]
    if not registry_components.index.is_unique or set(registry_components.index) != set(ids):
        raise ValueError("Registry component IDs do not match test registry")
    result = reference.copy().astype(float)
    if len(ids):
        components = registry_components.loc[ids].copy()
        components["reference"] = reference.loc[ids]
        result.loc[ids] = weighted_ranks(components, weights)
    trial = study.index[study.eq(1)]
    if not result.loc[trial].equals(reference.loc[trial].astype(float)):
        raise ValueError("Trial ranks changed")
    check_scores(result.to_frame("prediction"))
    return result
