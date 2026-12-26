"""Fixed low-dimensional Cox prior: fit source, then adapt on registry fit IDs."""
from io import BytesIO

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from v25.model import RiskSet, rank
from .approval import FEATURES, verified_bytes

RIDGE=.08
WEIGHT=.20
MIN_COVERAGE=.8
MIN_LEVEL=5
MIN_SOURCE_N=60
MIN_SOURCE_EVENTS=20
MONTH_DAYS=365.25/12
DAY=99


def binary(x,zero,one):
    x=pd.to_numeric(x,errors="raise")
    return pd.Series(np.where(x.isin(one),1.,np.where(x.isin(zero),0.,np.nan)),
                     index=x.index)


def features(raw,fields,external=False):
    # No arbitrary raw-to-clinical mapping. Only these three named, explicitly
    # documented correspondences are available, after timing review.
    out=pd.DataFrame(index=raw.index)
    for k in fields:
        c=FEATURES[k][0 if external else 1]
        x=pd.to_numeric(raw[c],errors="raise")
        if external and k=="age60":
            out[k]=np.where(x.between(18,110),x.ge(60).astype(float),np.nan)
        elif external:
            out[k]=binary(x,[0],[1])
        elif k=="postmenopause":
            out[k]=binary(x,[1],[2])
        elif k=="de_novo":
            out[k]=binary(x,range(8),[8])
        elif k=="age60":
            out[k]=binary(x,[1,2],[3,4,5])
        else:
            raise ValueError("Unknown shared feature")
    return out


def design(train,query):
    if list(train)!=list(query) or train.empty or not train.columns.is_unique:
        raise ValueError("Shared feature schema differs")
    for c in train:
        x=train[c]
        if (x.notna().mean()<MIN_COVERAGE or x.eq(0).sum()<MIN_LEVEL
                or x.eq(1).sum()<MIN_LEVEL or not x.dropna().isin([0,1]).all()):
            raise ValueError("Insufficient fit support for "+c)
        if not query[c].dropna().isin([0,1]).all():
            raise ValueError("Invalid query binary feature")
    mu=train.mean()
    # Same native binary units across cohorts; fit-only mean imputation,
    # no target centering or per-population standardization.
    return train.fillna(mu).to_numpy(float),query.fillna(mu).to_numpy(float)


def loss(beta,x,risk,center):
    f,g=risk.loss_grad(x@beta,len(x))
    d=beta-center
    return float(f+.5*RIDGE*(d@d)),x.T@g+RIDGE*d


def coefficients(x,t,e,center):
    e=np.asarray(e);t=np.asarray(t,float)
    if (not np.isfinite(t).all() or (t<=0).any() or not np.isin(e,[0,1]).all()
            or e.sum()<2 or (1-e).sum()<2 or not np.isfinite(x).all()
            or not np.isfinite(center).all() or len(center)!=x.shape[1]):
        raise ValueError("Invalid Cox training data")
    rs=RiskSet(t,e,np.arange(len(t)))
    opt=minimize(loss,np.zeros(x.shape[1]),args=(x,rs,center),jac=True,
                 method="L-BFGS-B",options=dict(maxiter=250,ftol=1e-12,gtol=1e-7))
    if not opt.success or not np.isfinite(opt.x).all():
        raise RuntimeError("Cox fit failed: "+str(opt.message))
    return opt.x


def external_prior(path,spec):
    data=verified_bytes(path,spec)
    fields=spec["features"]
    usecols=[FEATURES[k][0] for k in fields]+["PFS","PD"]
    # Only these columns are ever parsed; never read IDs or attempt linkage.
    if str(path).lower().endswith(".xlsx"):
        raw=pd.read_excel(BytesIO(data),usecols=usecols)
    else:
        raw=pd.read_csv(BytesIO(data),usecols=usecols)
    t=pd.to_numeric(raw.PFS,errors="raise")*MONTH_DAYS
    e=pd.to_numeric(raw.PD,errors="raise")
    if not np.isfinite(t).all() or (t<0).any() or not e.isin([0,1]).all():
        raise ValueError("Invalid external follow-up or event values")
    keep=t.gt(DAY)
    raw=raw.loc[keep]
    t=t[keep]-DAY;e=e[keep]
    if len(raw)<MIN_SOURCE_N or e.sum()<MIN_SOURCE_EVENTS or (1-e).sum()<10:
        raise ValueError("External day-99 risk set too small for the prespecified prior")
    x=features(raw,fields,True)
    a,_=design(x,x.iloc[:0])
    beta=coefficients(a,t,e,np.zeros(a.shape[1]))
    return beta,dict(n_landmark=len(raw),events=int(e.sum()),n_before_landmark=int((~keep).sum()),
                     coverage={c:float(x[c].notna().mean()) for c in x},
                     coefficients=dict(zip(fields,beta.tolist())))


def fit(view,y,ids,center):
    if (not view.index.is_unique or not y.index.is_unique or not ids.is_unique
            or len(y.index.intersection(ids)) or not y.STUDYTYPE.eq(2).all()
            or not y.PROGRESS.isin([0,1]).all()):
        raise ValueError("Training/validation cohorts overlap or labels invalid")
    a,b=design(view.loc[y.index],view.loc[ids])
    t=y.PROGRESSDAY.to_numpy(float)-DAY;e=y.PROGRESS.to_numpy(int)
    control=coefficients(a,t,e,np.zeros(a.shape[1]))
    adapted=coefficients(a,t,e,np.asarray(center,float))
    out=pd.DataFrame(index=ids)
    out["registry_head"]=rank(pd.Series(b@control,index=ids))
    out["adapted_head"]=rank(pd.Series(b@adapted,index=ids))
    return out


def blend(base,head):
    if not base.index.equals(head.index) or not base.between(0,1).all() or not head.between(0,1).all():
        raise ValueError("Invalid shared-feature blend")
    return ((1-WEIGHT)*rank(base)+WEIGHT*rank(head)).round(12)
