"""Production V29 score: fixed trial-only 10% exact hazard overlay."""
import numpy as np
import pandas as pd

ID = "USUBJID"
HAZARD = "C3_DiscreteHaz"
DK = "DK_Exact"
WEIGHTS = {"v27": .90, HAZARD: .10}


def blend(incumbent, head):
    if (not incumbent.index.is_unique or incumbent.index.hasnans
            or not incumbent.index.equals(head.index)
            or not incumbent.between(0, 1).all() or not head.between(0, 1).all()
            or not np.isfinite(incumbent.to_numpy(float)).all()
            or not np.isfinite(head.to_numpy(float)).all()):
        raise ValueError("Invalid matched V29 ranks")
    return (.90 * incumbent.rank(pct=True, method="average")
            + .10 * head.rank(pct=True, method="average")).round(12)


def route(incumbent, study, terms):
    """Apply to the already-verified V27 scores; preserve registry exactly."""
    if (not incumbent.index.is_unique or incumbent.index.hasnans
            or not study.index.is_unique or study.index.hasnans
            or set(incumbent.index) != set(study.index)
            or not study.isin([1, 2]).all() or not incumbent.between(0, 1).all()
            or not terms.index.is_unique or terms.index.hasnans or HAZARD not in terms):
        raise ValueError("Invalid V29 cohort routing")
    ids = study.index[study.eq(1)]
    if set(ids) != set(terms.index):
        raise ValueError("Unexpected V29 trial cohort")
    result = incumbent.copy()
    if len(ids):
        result.loc[ids] = blend(incumbent.loc[ids], terms.loc[ids, HAZARD])
    reg = study.index[study.eq(2)]
    if not result.loc[reg].equals(incumbent.loc[reg]) or not result.between(0, 1).all():
        raise ValueError("V29 registry parity or range failed")
    return result
