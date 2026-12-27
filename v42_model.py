"""Fixed site-interaction kernel experiment; full clinical-v3 source features.

Site codes are opaque binary fields, not anatomical labels or causal factors.
The general polynomial baseline already permits interactions; V42 changes
their regularization/relative kernel weight rather than claiming new data.
"""
from itertools import combinations

import numpy as np
import pandas as pd
from probit_tuning import polynomial_kernel
from v23.panel import SITES
from v33.model import combine
from v34.teacher import validate_labels
from v36.model import prepare, fit_grams, centered_trace
from v31.model import rank

HEADS = ("kernel_control", "site_additive", "site_interaction")
BASE_WEIGHT = .75
SITE_WEIGHT = .25
RESIDUAL_WEIGHT = .10
MIN_PATTERN = 50
N_PATTERNS = 3
CONFIG = dict(sites=SITES, base_weight=BASE_WEIGHT, site_weight=SITE_WEIGHT,
              interaction_shares=(.5,.25,.25), residual_weight=RESIDUAL_WEIGHT,
              min_pattern=MIN_PATTERN, n_patterns=N_PATTERNS,
              missing="neutral_source_mean", selection="source_only",
              pattern_rule="three_largest_complete_binary_patterns_with_50_patients_each_side")


def sites_only(p):
    if not set(SITES).issubset(p) or not p.index.is_unique or p.index.hasnans:
        raise ValueError("Missing/aligned site-code schema required")
    s=p.loc[:,list(SITES)].astype(float)
    return s.where(s.isin([0.,1.]))


def patterns(s):
    """Only complete site profiles participate in exact-pattern holdouts."""
    z=sites_only(s)
    x=z.to_numpy()
    return pd.Series([ "".join(str(int(k)) for k in row) if np.isfinite(row).all()
                       else None for row in x], index=z.index, dtype=object)


def site_holdouts(s):
    pat=patterns(s)
    counts=pat.value_counts().rename("n").rename_axis("pattern").reset_index()
    counts=counts[(counts.n>=MIN_PATTERN)&(len(s)-counts.n>=MIN_PATTERN)]
    counts=counts.sort_values(["n","pattern"],ascending=[False,True]).head(N_PATTERNS)
    for name in counts.pattern:
        m=pat.eq(name)
        yield str(name),s.index[~m],s.index[m]


def site_map(s,q,cooccur=False):
    a,b=sites_only(s),sites_only(q)
    if len(a.index.intersection(b.index)) or not len(a) or not len(b):
        raise ValueError("Site feature fit/query overlap or empty cohort")
    x,y=a.to_numpy(),b.to_numpy()
    if cooccur:
        ij=list(combinations(range(len(SITES)),2))
        x=np.column_stack([x[:,i]*x[:,j] for i,j in ij])
        y=np.column_stack([y[:,i]*y[:,j] for i,j in ij])
    observed=np.isfinite(x)
    count=observed.sum(0)
    mu=np.divide(np.nansum(x,axis=0),count,out=np.zeros(x.shape[1]),where=count>0)
    # No coefficient for source-absent or constant binary columns.
    use=(count>0)&(mu>0)&(mu<1)
    return (np.where(observed,x-mu,0.)[:,use],
            np.where(np.isfinite(y),y-mu,0.)[:,use],int(use.sum()))


def center_scale(k,q,target):
    """Center by the fitted feature-map mean and match source effective trace."""
    v=centered_trace(k)
    if v<=1e-12:
        return None
    m=k.mean(0);grand=float(m.mean())
    scale=target/v
    g=(k-m[:,None]-m[None,:]+grand)*scale
    cross=(q-q.mean(1,keepdims=True)-m[None,:]+grand)*scale
    return (g+g.T)/2,cross


def make_grams(a,b,s,q):
    if (a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or not a.shape[1]
            or len(a)!=len(s) or len(b)!=len(q) or not np.isfinite(a).all()
            or not np.isfinite(b).all()):
        raise ValueError("Invalid complete clinical input")
    p,pq=polynomial_kernel(a,a),polynomial_kernel(b,a)
    target=centered_trace(p)
    if target<=1e-12 or not np.isfinite(target):
        raise ValueError("Degenerate polynomial baseline")
    x,y,n=site_map(s,q)
    c,d,m=site_map(s,q,True)
    # Centered products specify a positive semidefinite interaction map.
    lin=a-a.mean(0);linq=b-a.mean(0)
    sk,sq=x@x.T,y@x.T
    blocks={
        "main":center_scale(sk,sq,target),
        "cooccur":center_scale(c@c.T,d@c.T,target),
        "cross":center_scale(sk*(lin@lin.T),sq*(linq@lin.T),target)
    }
    def extra(parts):
        available=[(blocks[k],w) for k,w in parts if blocks[k] is not None]
        if not available:
            return p,pq
        total=sum(w for _,w in available)
        return tuple(BASE_WEIGHT*z+SITE_WEIGHT*sum(w*g[j] for g,w in available)/total
                     for j,z in enumerate((p,pq)))
    out={"kernel_control":(p,pq),"site_additive":extra([("main",1.)]),
         "site_interaction":extra([("main",.5),("cooccur",.25),("cross",.25)])}
    info=dict(site_features=n,cooccurrence_features=m,
              active_blocks=";".join(k for k,v in blocks.items() if v is not None),
              base_trace=target)
    for name,(g,z) in out.items():
        if not np.isfinite(g).all() or not np.isfinite(z).all():
            raise ValueError("Nonfinite site kernel")
        if not np.isclose(centered_trace(g),target,rtol=1e-8,atol=1e-10):
            raise ValueError("Unmatched source kernel variance")
    return out,info


def fit(module,views,sites,y,v):
    validate_labels(y)
    if not sites.index.equals(views["full"].index):
        raise ValueError("Site and clinical feature order mismatch")
    a,target,cols=prepare(module,views,y.index,v)
    grams,info=make_grams(a,target["full"],sites.loc[y.index],sites.loc[v])
    pred={}
    for name,g in grams.items():
        raw,details=fit_grams(*g,y,v)
        pred[name]=combine(module,raw)
        info[name+"_iterations"]=sum(r["iterations"] for r in details.values())
    info.update(features=len(cols),width=a.shape[1])
    return pd.DataFrame(pred,index=v),info


def correction(incumbent,control,head):
    """Fixed rank-difference overlay; does not add the general kernel twice."""
    if (not incumbent.index.equals(control.index) or not incumbent.index.equals(head.index)
            or not all(z.between(0,1).all() for z in (incumbent,control,head))):
        raise ValueError("Invalid residual overlay ranks")
    return rank((incumbent+RESIDUAL_WEIGHT*(rank(head)-rank(control))).round(12))
