"""Production scoring: fixed V26-discovered Probit correction, no registry change."""
import numpy as np
import pandas as pd

ID="USUBJID"
HEAD="V1_Exact_C3"
WEIGHT=.20


def blend(reference,head):
    if (not reference.index.equals(head.index) or not reference.index.is_unique
            or reference.index.hasnans or not reference.between(0,1).all()
            or not head.between(0,1).all() or not np.isfinite(reference.to_numpy(float)).all()
            or not np.isfinite(head.to_numpy(float)).all()):
        raise ValueError("Invalid matched Probit ranks")
    # Exactly V26's fixed overlay, not a probability calibration.
    return ((1-WEIGHT)*reference.rank(pct=True,method="average")+
            WEIGHT*head.rank(pct=True,method="average")).round(12)


def route(reference,study,terms):
    if (not reference.index.is_unique or reference.index.hasnans or
            not study.index.is_unique or study.index.hasnans or set(reference.index)!=set(study.index)
            or not study.isin([1,2]).all() or not reference.between(0,1).all()
            or not terms.index.is_unique or {HEAD,"reference"}-set(terms)):
        raise ValueError("Invalid cohort routing")
    ids=study.index[study.eq(1)]
    if set(ids)!=set(terms.index):
        raise ValueError("Unexpected trial capture cohort")
    f=terms.loc[ids]
    if not np.array_equal(reference.loc[ids].to_numpy(float),f.reference.to_numpy(float)):
        raise ValueError("Captured trial reference differs from generated CSV")
    result=reference.copy()
    if len(ids):
        result.loc[ids]=blend(f.reference,f[HEAD])
    reg=study.index[study.eq(2)]
    if not result.loc[reg].equals(reference.loc[reg]) or not result.between(0,1).all():
        raise ValueError("Registry parity or result range failed")
    return result
