"""Fixed patient-level score. Reuses existing fitted heads; registry unchanged."""
import numpy as np
import pandas as pd

ID = "USUBJID"
HAZARD = "C3_DiscreteHaz"
DK = "DK_Exact"
WEIGHTS = {"v27": .90, HAZARD: .05, DK: .05}


def blend(incumbent, hazard, dk):
    """Fixed average-tie within-cohort ranks. No fitted weights or pair gating."""
    if (not incumbent.index.is_unique or incumbent.index.hasnans
            or not incumbent.index.equals(hazard.index)
            or not incumbent.index.equals(dk.index)):
        raise ValueError("Unmatched V28 trial scores")
    x = pd.DataFrame({"v27": incumbent, HAZARD: hazard, DK: dk})
    if not np.isfinite(x.to_numpy(float)).all() or not x.apply(lambda s: s.between(0, 1)).all().all():
        raise ValueError("Invalid V28 score range")
    r = x.rank(pct=True, method="average")
    return (WEIGHTS["v27"] * r["v27"] + WEIGHTS[HAZARD] * r[HAZARD]
            + WEIGHTS[DK] * r[DK]).round(12)


def route(incumbent, study, terms):
    """Apply V28 only after V27 has reconstructed and verified its V18B inputs."""
    if (not incumbent.index.is_unique or incumbent.index.hasnans
            or not study.index.is_unique or study.index.hasnans
            or set(incumbent.index) != set(study.index)
            or not study.isin([1, 2]).all() or not incumbent.between(0, 1).all()
            or not terms.index.is_unique or terms.index.hasnans
            or {HAZARD, DK} - set(terms)):
        raise ValueError("Invalid V28 cohort routing")
    ids = study.index[study.eq(1)]
    if set(ids) != set(terms.index):
        raise ValueError("Unexpected V28 trial cohort")
    result = incumbent.copy()
    if len(ids):
        result.loc[ids] = blend(incumbent.loc[ids], terms.loc[ids, HAZARD], terms.loc[ids, DK])
    reg = study.index[study.eq(2)]
    if not result.loc[reg].equals(incumbent.loc[reg]) or not result.between(0, 1).all():
        raise ValueError("V28 registry parity or range failed")
    return result
