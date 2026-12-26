"""Lightweight fixed ridge-Cox comparison of unordered vs sequence history."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from v25.model import RiskSet
from .panel import CATEGORICAL

RIDGE = .06
WEIGHT = .20
MIN_SUPPORT = 8
SCORES = ("unordered","sequence")


def rank(a):
    if not a.index.is_unique or not np.isfinite(a.to_numpy(float)).all():
        raise ValueError("Invalid risk vector")
    return a.rank(pct=True,method="average") if len(a)>1 else a*0+.5


def design(train,query):
    """Source-only encodings, clipping and scaling. Query values choose no features."""
    if (not train.index.is_unique or not query.index.is_unique
            or len(train.index.intersection(query.index)) or not train.columns.is_unique
            or not train.columns.equals(query.columns)):
        raise ValueError("Unexpected source/query alignment")
    if {"USUBJID","STUDYTYPE","PROGRESS","PROGRESSDAY"}.intersection(train):
        raise ValueError("Forbidden feature")
    a,b,names = [],[],[]
    def emit(c,x,z):
        mu,sd=x.mean(),x.std()
        if sd>1e-9:
            a.append(np.clip((x-mu)/sd,-4,4))
            b.append(np.clip((z-mu)/sd,-4,4))
            names.append(c)
    for c in train:
        x,z=train[c].to_numpy(float),query[c].to_numpy(float)
        t=x[np.isfinite(x)]
        if len(t)<2*MIN_SUPPORT:
            continue
        if c in CATEGORICAL:
            levels,n=np.unique(t,return_counts=True)
            levels=levels[n>=MIN_SUPPORT]
            if len(levels)<2:
                continue
            supported=np.isin(x,levels);target=np.isin(z,levels)
            for v in levels:
                freq=float((x[supported]==v).mean())
                emit(f"{c}={v}",np.where(supported,x==v,freq),np.where(target,z==v,freq))
        else:
            # Require nontrivial support in the training cohort; do not learn
            # a transition coefficient from one or two rare cases.
            _,counts=np.unique(t,return_counts=True)
            if len(t)-counts.max()<MIN_SUPPORT:
                continue
            lo,med,hi=np.quantile(t,[.01,.5,.99])
            if lo>=hi:
                continue
            emit(c,np.clip(np.where(np.isfinite(x),x,med),lo,hi),
                   np.clip(np.where(np.isfinite(z),z,med),lo,hi))
    if not a:
        raise ValueError("No supported predictors")
    return np.column_stack(a),np.column_stack(b),names


def loss(beta,a,risk):
    value,grad=risk.loss_grad(a@beta,len(a))
    return value+.5*RIDGE*(beta@beta), a.T@grad+RIDGE*beta


def fit(views,y,query_ids):
    """The only labels received belong to fitting patients."""
    if (not y.index.is_unique or not query_ids.is_unique or len(y.index.intersection(query_ids))
            or not y.STUDYTYPE.eq(2).all() or not y.PROGRESS.isin([0,1]).all()):
        raise ValueError("Invalid fit labels or query cohort")
    t=y.PROGRESSDAY.to_numpy(float)-99
    e=y.PROGRESS.to_numpy(int)
    if not np.isfinite(t).all() or (t<=0).any() or e.sum()<2:
        raise ValueError("Invalid post-landmark event times")
    risk=RiskSet(t,e,np.arange(len(y)))
    out=pd.DataFrame(index=query_ids);info={}
    for name in SCORES:
        frame=views[name]
        a,b,names=design(frame.loc[y.index],frame.loc[query_ids])
        result=minimize(loss,np.zeros(a.shape[1]),args=(a,risk),jac=True,
                        method="L-BFGS-B",options=dict(maxiter=250,ftol=1e-10,gtol=1e-6))
        if not result.success or not np.isfinite(result.x).all():
            raise RuntimeError(f"{name} ridge-Cox failed: {result.message}")
        out[name]=rank(pd.Series(b@result.x,index=query_ids))
        info[name]=dict(n_features=len(names),n_sequence=sum(n.startswith("seq_") for n in names),
                        n_pair_features=sum(n.startswith("seq_transition_") or n in {
                            "seq_n_ordered_pairs","seq_switch_fraction","seq_last_pair_gap",
                            "seq_last_pair_duration_delta","seq_prior_duration"} for n in names),
                        iterations=int(result.nit),objective=float(result.fun))
    return out,info


def blend(incumbent,head):
    if (not incumbent.index.equals(head.index) or not incumbent.between(0,1).all()
            or not head.between(0,1).all()):
        raise ValueError("Invalid incumbent/sequence ranks")
    return ((1-WEIGHT)*rank(incumbent)+WEIGHT*rank(head)).round(12)


def route(incumbent,study,head):
    """Trial-only correction; registry scores must remain bit-exact."""
    if (not incumbent.index.is_unique or not study.index.equals(incumbent.index)
            or not study.isin([1,2]).all() or not incumbent.between(0,1).all()
            or not head.index.is_unique):
        raise ValueError("Invalid routing")
    ids=study.index[study.eq(1)]
    if set(head.index)!=set(ids):
        raise ValueError("Trial query IDs differ")
    result=incumbent.copy()
    if len(ids):
        result.loc[ids]=blend(incumbent.loc[ids],head.loc[ids])
    return result
