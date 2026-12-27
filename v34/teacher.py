"""Fit-only, cross-fitted ridge Cox conditional event-time distributions."""
import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold

from v25.model import RiskSet

INNER_FOLDS=3
INNER_SEED=3401
RIDGE=.06
MAX_HORIZON=1095.  # absolute progression day, not days after landmark
MIN_AT_RISK=10
RISK_FRACTION=.05


def prepare(module,tr,te):
    if (not tr.index.is_unique or not te.index.is_unique or not tr.columns.is_unique
            or not tr.columns.equals(te.columns) or len(tr.index.intersection(te.index))
            or {"USUBJID","STUDYTYPE","PROGRESS","PROGRESSDAY"}.intersection(tr.columns)):
        raise ValueError("Invalid source/query clinical-v3 data")
    cols=list(module.select_usable_c3(tr))
    if not cols or len(set(cols))!=len(cols) or not set(cols).issubset(tr):
        raise ValueError("Invalid source-only C3 selection")
    state=module.prep_fit(tr[cols])
    a=np.asarray(module.prep_apply(state,tr[cols]),float)
    b=np.asarray(module.prep_apply(state,te[cols]),float)
    if (a.ndim!=2 or b.ndim!=2 or len(a)!=len(tr) or len(b)!=len(te)
            or a.shape[1]!=b.shape[1] or not a.shape[1]
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Invalid clinical-v3 preprocessing")
    return a,b,cols


def validate_labels(y):
    if (not y.index.is_unique or y.index.hasnans or not y.STUDYTYPE.eq(2).all()
            or not y.PROGRESS.isin([0,1]).all()
            or not np.isfinite(y.PROGRESSDAY).all() or not y.PROGRESSDAY.gt(99).all()):
        raise ValueError("Invalid day-99 registry labels")
    return y.PROGRESSDAY.to_numpy(float),y.PROGRESS.to_numpy(int)


def fit_cox(a,t,e):
    """Breslow Cox likelihood and baseline cumulative hazard, no query fitting."""
    risk=RiskSet(t,e,np.arange(len(t)))
    def obj(beta):
        f,g=risk.loss_grad(a@beta,len(a))
        return f+.5*RIDGE*(beta@beta),a.T@g+RIDGE*beta
    f=minimize(obj,np.zeros(a.shape[1]),jac=True,method="L-BFGS-B",
               options=dict(maxiter=250,ftol=1e-10,gtol=1e-6))
    if not f.success or not np.isfinite(f.x).all():
        raise RuntimeError("V34 cross-fitted Cox teacher failed: "+str(f.message))
    eta=a@f.x
    offset=float(eta.max())
    order=np.argsort(t,kind="stable")
    ts=t[order]
    risk_sum=np.cumsum(np.exp(eta[order]-offset)[::-1])[::-1]
    times,death=np.unique(t[e==1],return_counts=True)
    start=np.searchsorted(ts,times,side="left")
    if (risk_sum[start]<=0).any():
        raise FloatingPointError("Invalid teacher risk set")
    hazard=np.cumsum(death/risk_sum[start])
    # Never model pseudo-ordering after an event time with insufficient
    # training risk-set support. Use the smallest horizon across inner fits.
    supported=times[(len(t)-start)>=max(MIN_AT_RISK,int(np.ceil(RISK_FRACTION*len(t))))]
    supported=supported[supported<=MAX_HORIZON]
    if not len(supported) or not np.isfinite(hazard).all():
        raise ValueError("No reliable teacher follow-up horizon")
    return dict(beta=f.x,offset=offset,times=times,hazard=hazard,
                horizon=float(supported[-1]),iterations=int(f.nit))


def cumulative(fit,t):
    ix=np.searchsorted(fit["times"],t,side="right")
    return np.r_[0.,fit["hazard"]][ix]


def censored_mass(fit,b,c,grid):
    """Mass strictly after observed censor day plus unresolved last tail bin."""
    c=np.asarray(c,float);grid=np.asarray(grid,float)
    if len(c)!=len(b) or not np.all(np.diff(grid)>0):
        raise ValueError("Invalid conditional survival grid")
    if not len(c):
        return np.empty((0,len(grid)+1))
    eta=b@fit["beta"]-fit["offset"]
    rr=np.exp(np.clip(eta,-40,40))
    delta=np.maximum(cumulative(fit,grid)[None,:]-cumulative(fit,c)[:,None],0.)
    surv=np.exp(-rr[:,None]*delta)
    mass=np.column_stack([1-surv[:,0],-np.diff(surv,axis=1),surv[:,-1]])
    if (not np.isfinite(mass).all() or (mass<-1e-10).any()
            or not np.allclose(mass.sum(1),1,rtol=0,atol=1e-10)
            or np.any(abs(mass[:,:-1][grid[None,:]<=c[:,None]])>1e-10)):
        raise ValueError("Invalid right-censor-conditioned event mass")
    return np.maximum(mass,0.)


def crossfit(module,x,y):
    """Each row's distribution uses a model fitted without that patient's labels/features."""
    t,e=validate_labels(y)
    if not x.index.equals(y.index) or min(np.bincount(e,minlength=2))<INNER_FOLDS:
        raise ValueError("Insufficient or misaligned source-only cross-fit cohort")
    folds=[];seen=np.zeros(len(y),int);membership=np.full(len(y),-1,int)
    kf=StratifiedKFold(INNER_FOLDS,shuffle=True,random_state=INNER_SEED)
    for k,(tr,va) in enumerate(kf.split(np.zeros(len(y)),e)):
        a,b,cols=prepare(module,x.iloc[tr],x.iloc[va])
        fit=fit_cox(a,t[tr],e[tr])
        folds.append((tr,va,b,cols,fit));seen[va]+=1;membership[va]=k
    if not np.all(seen==1):
        raise ValueError("Invalid inner OOF coverage")
    horizon=min(f["horizon"] for _,_,_,_,f in folds)
    grid=np.unique(t[(e==1)&(t<=horizon)])
    if not len(grid):
        raise ValueError("Empty supported event grid")
    out=np.full((len(y),len(grid)+1),np.nan)
    reports=[]
    for tr,va,b,cols,f in folds:
        c=e[va]==0
        out[va[c]]=censored_mass(f,b[c],t[va[c]],grid)
        obs=va[~c]
        # Exact observed event day if within support, otherwise tail.
        out[obs]=0.
        out[obs,np.searchsorted(grid,t[obs],side="left")]=1.
        reports.append(dict(fit_n=len(tr),query_n=len(va),fit_events=int(e[tr].sum()),
                            fit_columns=len(cols),fit_horizon=f["horizon"],iterations=f["iterations"]))
    if not np.isfinite(out).all() or not np.allclose(out.sum(1),1,rtol=0,atol=1e-10):
        raise ValueError("Invalid complete OOF distributed labels")
    detail=dict(inner_folds=reports,horizon=float(horizon),grid_n=len(grid),
                mean_tail_censored=float(out[e==0,-1].mean()),
                censored_with_finite_mass=int((out[e==0,-1]<1-1e-8).sum()))
    return out,membership,detail


def probability(mass):
    """P(i earlier j) + .5 tied/unresolved, under independent teacher margins.

    The terminal cell is an unresolved tail, not an imputed event day.
    Assign .5 to pairs both in that tail, regardless of relative teacher risk.
    """
    if (mass.ndim!=2 or not mass.shape[1] or not np.isfinite(mass).all()
            or (mass<0).any() or not np.allclose(mass.sum(1),1,rtol=0,atol=1e-10)):
        raise ValueError("Invalid event distributions")
    # Each column's survival beyond that cell, plus half the same cell.
    later=np.cumsum(mass[:,::-1],axis=1)[:,::-1]-.5*mass
    p=mass@later.T
    if not np.allclose(p+p.T,1,rtol=0,atol=1e-9):
        raise ValueError("Noncomplementary event-order probabilities")
    return np.clip(p,0,1)
