"""Matched observed, IPCW and soft-pair polynomial ranking objectives."""
import numpy as np
import pandas as pd
from scipy.linalg import cholesky,solve_triangular
from scipy.optimize import minimize
from scipy.special import expit

from v20.search import pairs
from v33.model import RIDGE,KERNEL_WEIGHTS,RESIDUAL_WEIGHT,combine,correction
from . import teacher

IPCW_CAP=10.
MIN_CONFIDENCE=.20  # |2p-1| >= .2
MAX_SOFT_MASS=.15
SCORES=("kernel_control","kernel_ipcw","kernel_soft")


def censor_survival_left(t,e,q):
    """Marginal censoring Kaplan–Meier G(q-), training-only risk sets."""
    ts=np.sort(t)
    ct,n=np.unique(t[e==0],return_counts=True)
    r=len(t)-np.searchsorted(ts,ct,side="left")
    if (n>r).any() or (r<=0).any():
        raise ValueError("Invalid censoring risk sets")
    g=np.r_[1.,np.cumprod(1.-n/r)]
    return g[np.searchsorted(ct,q,side="left")]


def complete_pairs(y,mass,membership):
    """Partition observed hard pairs and one orientation of unresolved pairs.

    No known hard ordering is modified. Tied observed events are excluded.
    """
    t,e=teacher.validate_labels(y)
    i,j=pairs(y)
    g=censor_survival_left(t,e,t[i])
    # Clipped marginal IPCW-inspired C-index weights. No external estimation.
    ipcw=1/np.maximum(g,1/np.sqrt(IPCW_CAP))**2
    ipcw=np.minimum(ipcw,IPCW_CAP)
    gap=np.maximum(np.log(t[j]/t[i]),1e-3)
    u,v=np.triu_indices(len(y),k=1)
    hard=np.zeros((len(y),len(y)),bool)
    hard[i,j]=hard[j,i]=True
    mask=~hard[u,v]&((e[u]==0)|(e[v]==0))
    u,v=u[mask],v[mask]
    if (len(mass)!=len(y) or membership.shape!=(len(y),)
            or set(membership)!=set(range(teacher.INNER_FOLDS))):
        raise ValueError("Mismatched soft pair distributions")
    # Both members must have been excluded from the same teacher fit.
    n_uncertain=len(u)
    same=membership[u]==membership[v]
    u,v=u[same],v[same]
    prob=teacher.probability(mass)[u,v]
    conf=abs(2*prob-1)
    keep=conf>=MIN_CONFIDENCE
    si,sj,sp,sc=u[keep],v[keep],prob[keep],conf[keep]
    # Shrink the auxiliary group's mass when few confident pairs exist.
    soft_mass=min(MAX_SOFT_MASS,float(sc.sum()/(len(i)+sc.sum())))
    detail=dict(observed_pairs=len(i),incomparable_pairs=n_uncertain,same_inner_unresolved_pairs=len(u),
                confident_soft_pairs=len(si),soft_mass=soft_mass,
                mean_soft_confidence=float(sc.mean()) if len(sc) else 0.,
                mean_ipcw=float(ipcw.mean()),max_ipcw=float(ipcw.max()),
                ipcw_capped_fraction=float((ipcw>=IPCW_CAP-1e-10).mean()),
                soft_censored_censored=int(((e[si]==0)&(e[sj]==0)).sum()))
    return (i,j,gap,ipcw),(si,sj,sp,sc,soft_mass),detail


def loss_grad(coef,factor,i,j,p,w):
    """Weighted logistic pair cross-entropy plus the unchanged L2 penalty."""
    score=factor@coef
    d=score[j]-score[i]
    # p = probability that i progresses first. For p=1 the loss is
    # log(1+exp(d)), identical to the existing hard-pair solver.
    grad=w*(expit(d)-(1-p))
    g=np.bincount(j,grad,len(score))-np.bincount(i,grad,len(score))
    f=w@(np.logaddexp(0.,d)-(1-p)*d)+.5*RIDGE*(coef@coef)
    return float(f),factor.T@g+RIDGE*coef


def reweighted_kernels(a,b,y,index,hard,soft):
    from probit_tuning import polynomial_kernel
    gram=polynomial_kernel(a,a)
    gram.flat[::len(a)+1]+=1e-10
    factor=cholesky(gram,lower=True)
    cross=polynomial_kernel(b,a)
    i,j,gap,ipcw=hard
    si,sj,sp,sc,s=soft
    raw={k:{} for k in ("kernel_ipcw","kernel_soft")}
    iterations={}
    for name,alpha in (("kernel",0.),("gap",.35)):
        w=ipcw*gap**alpha;w/=w.sum()
        p=np.ones(len(i))
        for kind in raw:
            if kind=="kernel_soft" and s>0:
                ii,jj=np.r_[i,si],np.r_[j,sj]
                pp=np.r_[p,sp]
                ww=np.r_[(1-s)*w,s*sc/sc.sum()]
            else:
                ii,jj,pp,ww=i,j,p,w
            if not np.isclose(ww.sum(),1,rtol=0,atol=1e-12):
                raise ValueError("Pair objective not normalized")
            fit=minimize(loss_grad,np.zeros(len(a)),args=(factor,ii,jj,pp,ww),jac=True,
                method="L-BFGS-B",options=dict(ftol=1e-11,gtol=1e-7))
            if not fit.success or not np.isfinite(fit.x).all():
                raise RuntimeError("V34 reweighted kernel failed: "+str(fit.message))
            raw[kind][name]=cross@solve_triangular(factor.T,fit.x)
            iterations[kind+":"+name]=int(fit.nit)
    return {k:pd.DataFrame(v,index=index) for k,v in raw.items()},iterations


def fit(module,x,y,query):
    """Outer source only: select/preprocess C3, cross-fit teacher, train kernels."""
    from probit_tuning import fit_kernel_arrays
    teacher.validate_labels(y)
    if not x.index.is_unique or not query.is_unique or len(y.index.intersection(query)):
        raise ValueError("Invalid outer source/query IDs")
    tr,te=x.loc[y.index],x.loc[query]
    a,b,cols=teacher.prepare(module,tr,te)
    mass,membership,teacher_info=teacher.crossfit(module,tr,y)
    hard,soft,detail=complete_pairs(y,mass,membership)
    raw={"kernel_control":fit_kernel_arrays(a,y,b,query,[RIDGE])[RIDGE]}
    variants,its=reweighted_kernels(a,b,y,query,hard,soft)
    raw.update(variants)
    out=pd.DataFrame({k:combine(module,raw[k]) for k in SCORES},index=query)
    if not out.apply(lambda s:s.between(0,1)).all().all():
        raise ValueError("Invalid V34 query ranks")
    return out,dict(**detail,teacher=teacher_info,base_features=cols,
                    base_width=a.shape[1],iterations=its)
