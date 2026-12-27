"""Matched exact-kernel pairwise rankers with a source-only distance scale."""
import numpy as np
import pandas as pd
from scipy.linalg import cholesky,solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import expit

from probit_tuning import fit_kernel_arrays,polynomial_kernel
from v20.search import pairs
from v33.model import RIDGE,KERNEL_WEIGHTS,RESIDUAL_WEIGHT,combine,correction
from v34.teacher import validate_labels
from v35 import panel

SCORES=("kernel_control","kernel_rbf","kernel_hybrid")
SCALES=(.25,1.,4.)
HYBRID_RBF_WEIGHT=.5
JITTER=1e-10


def prepare(module,views,train,query):
    """Fit all population-dependent steps on the original outer source view."""
    if (not train.is_unique or not query.is_unique or train.hasnans or query.hasnans
            or len(train.intersection(query)) or tuple(views)!=panel.VIEWS):
        raise ValueError("Invalid V36 view cohorts")
    base=views["full"]
    if (not base.index.is_unique or not base.columns.is_unique
            or {"USUBJID","PROGRESSDAY","PROGRESS","STUDYTYPE"}.intersection(base.columns)
            or any(not x.index.equals(base.index) or not x.columns.equals(base.columns)
                   for x in views.values())):
        raise ValueError("Misaligned V36 input feature views")
    tr=base.loc[train]
    cols=list(module.select_usable_c3(tr))
    if not cols or len(set(cols))!=len(cols) or not set(cols).issubset(tr):
        raise ValueError("Invalid source-only clinical-v3 selection")
    state=module.prep_fit(tr[cols])
    def transform(x):
        z=np.asarray(module.prep_apply(state,x[cols]),float)
        if z.ndim!=2 or len(z)!=len(x) or not z.shape[1] or not np.isfinite(z).all():
            raise ValueError("Invalid V36 clinical-v3 transform")
        return z
    source=transform(tr)
    # No perturbed source view enters this experiment. They are query-only.
    target={name:transform(x.loc[query]) for name,x in views.items()}
    if any(x.shape[1]!=source.shape[1] for x in target.values()):
        raise ValueError("Feature width changed")
    return source,target,cols


def gaussian(d2,median):
    return sum(np.exp(-d2/(2*median*s)) for s in SCALES)/len(SCALES)


def centered_trace(k):
    """Mean diagonal after centering the source feature map."""
    return float(np.trace(k)/len(k)-k.mean())


def kernel_matrices(a,b):
    """Compute all train/query Gram matrices; normalize RBF effective variance.

    Source-only median of positive off-diagonal squared distances. Kernel
    centering uses the source feature map mean for both source and query.
    Equal mean centered diagonal makes the .015 ridge comparable while
    preserving the exact original polynomial control.
    """
    if (a.ndim!=2 or b.ndim!=2 or len(a)<2 or not len(b) or not a.shape[1]
            or a.shape[1]!=b.shape[1] or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Invalid kernel inputs")
    d=cdist(a,a,"sqeuclidean")
    z=cdist(b,a,"sqeuclidean")
    positive=d[np.triu_indices(len(a),1)]
    positive=positive[positive>0]
    if not len(positive):
        raise ValueError("No nonzero source-patient distances")
    med=float(np.median(positive))
    if not np.isfinite(med) or med<=0 or not np.isfinite(z).all():
        raise ValueError("Invalid source distance scale")
    p=polynomial_kernel(a,a)
    pq=polynomial_kernel(b,a)
    r=gaussian(d,med)
    rq=gaussian(z,med)
    mean=r.mean(0)
    grand=float(mean.mean())
    pvar=centered_trace(p)
    rvar=centered_trace(r)
    if not np.isfinite([pvar,rvar]).all() or min(pvar,rvar)<=1e-12:
        raise ValueError("Degenerate source-centered kernel")
    scale=pvar/rvar
    rc=(r-mean[None,:]-mean[:,None]+grand)*scale
    rqc=(rq-mean[None,:]-rq.mean(1,keepdims=True)+grand)*scale
    # Symmetrize only to remove floating point roundoff before Cholesky.
    rc=(rc+rc.T)/2
    h=(1-HYBRID_RBF_WEIGHT)*p+HYBRID_RBF_WEIGHT*rc
    hq=(1-HYBRID_RBF_WEIGHT)*pq+HYBRID_RBF_WEIGHT*rqc
    out={"kernel_control":(p,pq),"kernel_rbf":(rc,rqc),"kernel_hybrid":(h,hq)}
    if not all(np.isfinite(g).all() and np.isfinite(q).all() for g,q in out.values()):
        raise ValueError("Nonfinite V36 kernels")
    info=dict(median_sq_distance=med,rbf_scale=float(scale),poly_centered_trace=pvar,
              rbf_centered_trace=centered_trace(rc),hybrid_centered_trace=centered_trace(h),
              positive_distance_fraction=float(len(positive)/(len(a)*(len(a)-1)/2)),
              source_rbf_offdiag_median=float(np.median(r[np.triu_indices(len(a),1)])))
    return out,info


def objective(coef,factor,i,j,weight):
    score=factor@coef
    d=score[j]-score[i]
    g=weight*expit(d)
    delta=np.bincount(j,g,len(score))-np.bincount(i,g,len(score))
    return float(weight@np.logaddexp(0.,d)+.5*RIDGE*(coef@coef)),factor.T@delta+RIDGE*coef


def fit_grams(gram,cross,y,index):
    """Same full comparable pairs, two gap exponents, ridge and solver as control."""
    t,_=validate_labels(y)
    if (gram.shape!=(len(y),len(y)) or cross.shape!=(len(index),len(y))
            or not index.is_unique or not np.isfinite(gram).all() or not np.isfinite(cross).all()):
        raise ValueError("Invalid V36 fit Gram dimensions")
    g=gram.copy()
    g.flat[::len(g)+1]+=JITTER
    factor=cholesky(g,lower=True)
    i,j=pairs(y)
    gap=np.maximum(np.log(t[j]/t[i]),1e-3)
    out={};info={}
    for name,alpha in (("kernel",0.),("gap",.35)):
        weight=gap**alpha
        weight/=weight.sum()
        opt=minimize(objective,np.zeros(len(y)),args=(factor,i,j,weight),jac=True,
                     method="L-BFGS-B",options=dict(ftol=1e-11,gtol=1e-7))
        if not opt.success or not np.isfinite(opt.x).all():
            raise RuntimeError("V36 kernel optimizer failed: "+str(opt.message))
        out[name]=cross@solve_triangular(factor.T,opt.x)
        info[name]=dict(iterations=int(opt.nit),objective=float(opt.fun))
    return pd.DataFrame(out,index=index),info


def fit(module,views,y,query):
    validate_labels(y)
    a,target,cols=prepare(module,views,y.index,query)
    index=pd.RangeIndex(len(query)*len(panel.VIEWS))
    all_query=np.vstack([target[n] for n in panel.VIEWS])
    grams,info=kernel_matrices(a,all_query)
    raw={"kernel_control":fit_kernel_arrays(a,y,all_query,index,[RIDGE])[RIDGE]}
    fits={}
    for name in SCORES[1:]:
        raw[name],fits[name]=fit_grams(*grams[name],y,index)
    result={}
    for k,name in enumerate(panel.VIEWS):
        s=slice(k*len(query),(k+1)*len(query))
        f=pd.DataFrame({c:combine(module,raw[c].iloc[s].set_axis(query)) for c in SCORES},index=query)
        if not f.apply(lambda c:c.between(0,1)).all().all():
            raise ValueError("Invalid V36 query ranks")
        result[name]=f
    full=target["full"]
    info.update(base_features=cols,base_width=a.shape[1],fits=fits,
        query_changed={k:float(np.any(np.abs(z-full)>1e-10,axis=1).mean())
                       for k,z in target.items() if k!="full"},
        nearest_query_rbf={name:float(np.median(gaussian(
            cdist(target[name],a,"sqeuclidean").min(1),info["median_sq_distance"])))
            for name in panel.VIEWS})
    return result,info
