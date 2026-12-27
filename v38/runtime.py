"""Frozen 90:10 trial-route polynomial rank overlay."""
import numpy as np
import pandas as pd

ID="USUBJID"
WEIGHT=.10


def blend(incumbent,head):
    if (not incumbent.index.equals(head.index) or not incumbent.index.is_unique
            or incumbent.index.hasnans or not incumbent.between(0,1).all()
            or not head.between(0,1).all()
            or not np.isfinite(incumbent.to_numpy(float)).all()
            or not np.isfinite(head.to_numpy(float)).all()):
        raise ValueError("Invalid matched V38 percentile risks")
    def rank(x):
        return x.rank(pct=True,method="average") if len(x)>1 else x*0+.5
    return ((1-WEIGHT)*rank(incumbent)+WEIGHT*rank(head)).round(12)


def route(incumbent,study,head):
    """Trial-only route contract; this audit does not build a submission."""
    if (not incumbent.index.is_unique or incumbent.index.hasnans
            or not study.index.is_unique or study.index.hasnans
            or set(incumbent.index)!=set(study.index) or not study.isin([1,2]).all()
            or not incumbent.between(0,1).all() or not head.index.is_unique):
        raise ValueError("Invalid V38 study routing inputs")
    ids=study.index[study.eq(1)]
    if set(head.index)!=set(ids):
        raise ValueError("Unexpected polynomial trial query")
    out=incumbent.copy()
    if len(ids):
        out.loc[ids]=blend(incumbent.loc[ids],head.loc[ids])
    reg=study.index[study.eq(2)]
    if not out.loc[reg].equals(incumbent.loc[reg]) or not out.between(0,1).all():
        raise ValueError("V38 registry parity failed")
    return out
