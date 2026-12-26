"""Scheduled, study-agnostic clinical panel; domain flags for fit strata only."""
import numpy as np
import pandas as pd

ID="USUBJID"
DOMAINS=("monitored","surveys","therapy2")
TARGETS=("PROGRESSDAY","PROGRESS")


def load(engine,stable,root,split):
    base=engine.read_table(root/f"{split}.csv")
    p=base.set_index(ID)
    if p.empty or not p.index.is_unique or not p.STUDYTYPE.isin([1,2]).all():
        raise ValueError("Invalid cohort")
    if split=="train":
        if (not p.STUDYTYPE.eq(2).all() or not p.PROGRESS.isin([0,1]).all()
                or not np.isfinite(p.PROGRESSDAY).all() or not p.PROGRESSDAY.gt(99).all()):
            raise ValueError("Expected day-99 registry training cohort")
    elif set(TARGETS).intersection(p):
        raise ValueError("Query outcomes are forbidden")
    tabs={k:engine.read_table(root/split/f"{k}.csv") for k in (*engine.VISITS,*engine.HISTORY)}
    for k,t in tabs.items():
        if not t[ID].isin(p.index).all() or set((*TARGETS,"STUDYTYPE")).intersection(t):
            raise ValueError(f"Invalid side table {k}")
    # V23's reviewed scheduled stable view: no actual study indicator,
    # therapy codes, surveys, ECG, monitoring intensity or follow-up labels.
    x=stable.stable_panel(engine,p.drop(columns=list(TARGETS),errors="ignore"),tabs)
    if not x.index.equals(p.index) or not x.columns.is_unique:
        raise ValueError("Clinical view not aligned")
    if {ID,"STUDYTYPE",*TARGETS}.intersection(x) or any(c.startswith(("THERAPY","QS","ECG","SCORE")) for c in x):
        raise ValueError("Forbidden feature")
    counts={k:tabs[k].groupby(ID)[day].nunique().reindex(p.index,fill_value=0)
            for k,(day,_) in engine.VISITS.items()}
    flags=pd.DataFrame(dict(monitored=counts["VS"].ge(3)&counts["ECG"].ge(2)&counts["ECOG"].ge(2),
        surveys=counts["QS1"].gt(0)|counts["QS2"].gt(0),therapy2=p.THERAPY2.eq(1)),index=p.index)
    return p,flags,x


def shift_report(source,target):
    """Descriptive unlabeled support audit only; never consumed by model fitting."""
    rows=[]
    for c in source:
        a=source[c].to_numpy(float);b=target[c].to_numpy(float)
        aa=a[np.isfinite(a)];bb=b[np.isfinite(b)]
        mean_diff=None;outside=None
        if len(aa) and len(bb):
            lo,hi=np.quantile(aa,[.01,.99])
            outside=float(((bb<lo)|(bb>hi)).mean())
            if aa.std()>1e-10:
                mean_diff=float((bb.mean()-aa.mean())/aa.std())
        rows.append(dict(feature=c,source_n=len(aa),target_n=len(bb),
            source_missing=1-len(aa)/len(a),target_missing=1-len(bb)/len(b),
            standardized_mean_difference=mean_diff,target_outside_source_98pct=outside))
    return pd.DataFrame(rows)
