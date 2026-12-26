"""Domain-stratified shared Cox score with nonlinear clinical interactions.

No target cohort fitting, group-specific prediction offsets, or labels outside
the fit cohort. Cox risk sets and stratification are fit-only.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax

CATEGORICAL=("AGEGROUP","MENOSTAT","STAGEINIT","STAGEBSL","HISTGRAD","META","LOC",
             "RECSTATUS1","RECSTATUS2","RECSTATUS3",*[f"METALOC{i}" for i in range(1,7)])
# Predetermined low-order clinical interaction blocks; no search.
INTERACTIONS=(("site_count","ECOG_last"),("site_count","diagnosis_log_days"),
              ("ECOG_last","weight_pct"),("ECOG_last","bmi"),
              ("site_count","PriorMED_count"),("ECOG_last","ECOG_change"),
              ("AGEGROUP","ECOG_last"),("HISTGRAD","site_count"))
DOMAIN_NAMES=("monitored","surveys","therapy2")
POOLED_WEIGHT=.35
TEMPERATURE=.12
RIDGE=.035
PRIMARY_WEIGHT=.25
MIN_GROUP_N=25
MIN_EVENTS=10
SCORES=("pooled","robust")


def rank(x):
    if not np.isfinite(x.to_numpy(float)).all() or not x.index.is_unique:
        raise ValueError("Invalid score")
    return x.rank(pct=True,method="average") if len(x)>1 else x*0+.5


def representation(train,query):
    """Source-only clipping, median imputation, additive hinge and interaction basis.

    Missing continuous measurements map to the training median. Unknown or
    missing categories map to the source mean encoding (neutral contribution).
    No missingness flag is introduced. Basis groups are normalized by width.
    """
    if (not train.index.is_unique or not query.index.is_unique or len(train.index.intersection(query.index))
            or not train.columns.is_unique or not query.columns.is_unique):
        raise ValueError("Invalid representation cohorts")
    query=query.reindex(columns=train.columns)
    a=[];b=[];groups={};names=[]
    def emit(name,x,z):
        if x.ndim==1:
            x=x[:,None];z=z[:,None]
        mu=x.mean(0);sd=x.std(0);keep=sd>1e-8
        if not keep.any(): return
        width=int(keep.sum())
        xx=np.clip((x[:,keep]-mu[keep])/sd[keep],-4,4)
        zz=np.clip((z[:,keep]-mu[keep])/sd[keep],-4,4)
        a.append(xx/np.sqrt(width));b.append(zz/np.sqrt(width));names.extend([name]*width)
        return xx,zz
    for c in train:
        x=train[c].to_numpy(float);z=query[c].to_numpy(float)
        valid=np.isfinite(x);t=x[valid]
        if len(t)<10 or len(np.unique(t))<2: continue
        if c in CATEGORICAL:
            levels,n=np.unique(t,return_counts=True)
            levels=levels[n>=5]
            if len(levels)<2: continue
            # Neutralize unsupported and missing levels to the fitted frequency
            # vector. Nothing about query missingness is a model input.
            p=np.array([(t==k).sum() for k in levels],float);p/=p.sum()
            ax=np.column_stack([x==k for k in levels]).astype(float)
            bx=np.column_stack([z==k for k in levels]).astype(float)
            ax[~np.isin(x,levels)]=p;bx[~np.isin(z,levels)]=p
            pair=emit(c,ax,bx)
            if pair is not None: groups[c]=pair
        else:
            lo,med,hi=np.quantile(t,[.01,.5,.99])
            if hi-lo<1e-10: continue
            x=np.clip(np.where(valid,x,med),lo,hi)
            z=np.clip(np.where(np.isfinite(z),z,med),lo,hi)
            scale=max(x.std(),1e-8)
            x=(x-med)/scale;z=(z-med)/scale
            knots=np.unique(np.quantile(x,[.25,.50,.75]))
            # Do not include hinge knots equal to the boundary.
            knots=knots[(knots>x.min())&(knots<x.max())]
            pair=emit(c,np.column_stack([x,*[np.maximum(x-k,0.) for k in knots]]),
                      np.column_stack([z,*[np.maximum(z-k,0.) for k in knots]]))
            # A single bounded linear coordinate for continuous interactions.
            if pair is not None: groups[c]=(np.clip(x[:,None],-4,4),np.clip(z[:,None],-4,4))
    for left,right in INTERACTIONS:
        if left not in groups or right not in groups: continue
        x,z=groups[left];u,v=groups[right]
        xx=(x[:,:,None]*u[:,None,:]).reshape(len(x),x.shape[1]*u.shape[1])
        zz=(z[:,:,None]*v[:,None,:]).reshape(len(z),z.shape[1]*v.shape[1])
        emit(left+"×"+right,xx,zz)
    if not a:
        raise ValueError("No supported clinical inputs")
    aa,bb=np.column_stack(a),np.column_stack(b)
    if not np.isfinite(aa).all() or not np.isfinite(bb).all():
        raise ValueError("Invalid clinical basis")
    return aa,bb,names


class RiskSet:
    """Breslow Cox partial likelihood, evaluated in O(n) after sorting times."""
    def __init__(self,t,e,ids):
        ids=np.asarray(ids,int)
        self.order=ids[np.argsort(-t[ids],kind="stable")]
        d=t[self.order];self.events=e[self.order].astype(float)
        _,start,counts=np.unique(-d,return_index=True,return_counts=True)
        self.ends=start+counts-1
        self.counts=counts
        self.fail=np.add.reduceat(self.events,start)
        self.n_events=int(self.events.sum())
        if not self.n_events: raise ValueError("Empty risk set events")
        self.null=float(self.fail@np.log(self.ends+1)/self.n_events)

    def loss_grad(self,eta,n):
        score=eta[self.order];offset=score.max()
        exp=np.exp(score-offset)
        risk=np.cumsum(exp)[self.ends]
        # The tied event count contributes the complete tied risk set.
        if (risk<=0).any():
            raise FloatingPointError("Risk set underflow")
        loss=(self.fail@np.log(risk)-self.events@(score-offset))/self.n_events-self.null
        tail=np.cumsum((self.fail/risk)[::-1])[::-1]
        g=(exp*np.repeat(tail,self.counts)-self.events)/self.n_events
        grad=np.zeros(n);grad[self.order]=g
        return float(loss),grad


def environments(t,e,flags):
    pooled=RiskSet(t,e,np.arange(len(t)))
    strata=[];names=[]
    for c in DOMAIN_NAMES:
        f=flags[c].to_numpy(bool)
        # On whole-domain holdouts a flag may be constant. Do not duplicate
        # the pooled likelihood or train a group on a missing environment.
        if f.all() or not f.any(): continue
        for v in (False,True):
            ids=np.flatnonzero(f==v)
            if len(ids)>=MIN_GROUP_N and e[ids].sum()>=MIN_EVENTS:
                strata.append(RiskSet(t,e,ids));names.append(f"{c}={int(v)}")
    return pooled,strata,names


def objective(beta,a,pooled,strata,robust):
    eta=a@beta
    p,pg=pooled.loss_grad(eta,len(a))
    if robust and strata:
        results=[s.loss_grad(eta,len(a)) for s in strata]
        losses=np.array([l for l,_ in results]);grads=np.array([g for _,g in results])
        # Center each group by its no-risk-model loss before the smooth
        # worst-group objective, so group size alone cannot dominate.
        z=losses/TEMPERATURE
        value=TEMPERATURE*(logsumexp(z)-np.log(len(z)))
        g=softmax(z)@grads
        p=POOLED_WEIGHT*p+(1-POOLED_WEIGHT)*value
        pg=POOLED_WEIGHT*pg+(1-POOLED_WEIGHT)*g
    return float(p+.5*RIDGE*(beta@beta)),a.T@pg+RIDGE*beta


def fit(train,y,flags,query):
    if (not train.index.equals(y.index) or not flags.index.equals(y.index)
            or tuple(flags.columns)!=DOMAIN_NAMES or flags.isna().any().any()
            or not y.STUDYTYPE.eq(2).all()):
        raise ValueError("Invalid fit input")
    t=y.PROGRESSDAY.to_numpy(float)-99;e=y.PROGRESS.to_numpy(int)
    if not np.isfinite(t).all() or (t<=0).any() or not np.isin(e,[0,1]).all() or min(e.sum(),len(e)-e.sum())<2:
        raise ValueError("Invalid survival labels")
    a,b,names=representation(train,query)
    pooled,strata,groups=environments(t,e,flags)
    out=pd.DataFrame(index=query.index);diagnostics=dict(basis_features=len(names),environments=groups)
    for name in SCORES:
        result=minimize(objective,np.zeros(a.shape[1]),args=(a,pooled,strata,name=="robust"),
                        method="L-BFGS-B",jac=True,options=dict(maxiter=250,ftol=1e-10,gtol=1e-6))
        if not result.success or not np.isfinite(result.x).all():
            raise RuntimeError(f"{name} Cox fit failed: {result.message}")
        out[name]=rank(pd.Series(b@result.x,index=query.index))
        diagnostics[name+"_iterations"]=int(result.nit)
        diagnostics[name+"_objective"]=float(result.fun)
    return out,diagnostics


def blend(base,head):
    if not base.index.equals(head.index) or not base.between(0,1).all() or not head.between(0,1).all():
        raise ValueError("Invalid trial blend")
    # Fixed before any V25 result, not chosen by CV or leaderboard.
    return ((1-PRIMARY_WEIGHT)*rank(base)+PRIMARY_WEIGHT*rank(head)).round(12)


def route(base,study,head):
    if (not base.index.is_unique or not study.index.is_unique or set(base.index)!=set(study.index)
            or not study.isin([1,2]).all() or not base.between(0,1).all() or not head.index.is_unique):
        raise ValueError("Invalid routing inputs")
    trial=study.index[study.eq(1)];reg=study.index[study.eq(2)]
    if set(trial)!=set(head.index):
        raise ValueError("Trial IDs mismatch")
    result=base.copy()
    if len(trial):
        result.loc[trial]=blend(base.loc[trial],head.loc[trial])
    if not result.loc[reg].equals(base.loc[reg]):
        raise ValueError("Registry changed")
    return result
