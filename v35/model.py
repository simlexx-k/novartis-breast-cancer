"""Multi-view kernel pairwise loss and patient-level consistency penalty.

All predictors share the original training landmark RKHS span. This avoids a
much larger augmented Gram matrix, and keeps the hypothesis class matched.
"""
import numpy as np
import pandas as pd
from scipy.linalg import cholesky,solve_triangular
from scipy.optimize import minimize
from scipy.special import expit

from v20.search import pairs
from v33.model import RIDGE,KERNEL_WEIGHTS,RESIDUAL_WEIGHT,combine,correction
from v34.teacher import validate_labels
from . import panel

CONSISTENCY=.20
FULL_MASS=.50
SCORES=("kernel_control","kernel_multi","kernel_invariant")
TRAIN_WEIGHTS=np.array([FULL_MASS,*[(1-FULL_MASS)/(len(panel.TRAIN_VIEWS)-1)]*(len(panel.TRAIN_VIEWS)-1)])


def preprocess(module,views,train,query):
    if (not train.is_unique or not query.is_unique or len(train.intersection(query))
            or tuple(views)!=panel.VIEWS):
        raise ValueError("Invalid V35 view cohorts")
    base=views["full"]
    if (not base.index.is_unique or not base.columns.is_unique
            or {"USUBJID","PROGRESSDAY","PROGRESS","STUDYTYPE"}.intersection(base.columns)
            or any(not x.index.equals(base.index) or not x.columns.equals(base.columns) for x in views.values())):
        raise ValueError("Misaligned V35 feature views")
    tr=base.loc[train]
    cols=list(module.select_usable_c3(tr))
    if not cols or len(set(cols))!=len(cols) or not set(cols).issubset(tr):
        raise ValueError("Invalid source-only C3 feature selection")
    state=module.prep_fit(tr[cols])
    def apply(frame,ids):
        z=np.asarray(module.prep_apply(state,frame.loc[ids,cols]),float)
        if z.ndim!=2 or len(z)!=len(ids) or not z.shape[1] or not np.isfinite(z).all():
            raise ValueError("Invalid transformed clinical-v3 view")
        return z
    # The combined view is not even transformed for fitting patients.
    source=[apply(views[name],train) for name in panel.TRAIN_VIEWS]
    target={name:apply(views[name],query) for name in panel.VIEWS}
    if any(a.shape!=source[0].shape for a in source) or any(a.shape[1]!=source[0].shape[1] for a in target.values()):
        raise ValueError("Clinical-v3 transform changed feature width")
    return source,target,cols


def projected_basis(source):
    from probit_tuning import polynomial_kernel
    a=source[0]
    gram=polynomial_kernel(a,a)
    gram.flat[::len(a)+1]+=1e-10
    factor=cholesky(gram,lower=True)
    basis=[factor]
    for z in source[1:]:
        # K(z,a) L^-T, where K(a,a)+jitter=L L^T.
        basis.append(solve_triangular(factor,polynomial_kernel(z,a).T,lower=True).T)
    return factor,basis


def consistency_gram(basis):
    first=basis[0]
    g=np.zeros((first.shape[1],first.shape[1]))
    for z in basis[1:]:
        d=z-first
        g+=d.T@d
    g/=len(first)*(len(basis)-1)
    return g


def objective(coef,basis,i,j,weight,view_weights,gram,penalty):
    loss=.5*RIDGE*(coef@coef)
    grad=RIDGE*coef
    for z,mass in zip(basis,view_weights):
        scores=z@coef
        d=scores[j]-scores[i]
        g=weight*expit(d)
        loss+=mass*(weight@np.logaddexp(0.,d))
        gg=np.bincount(j,g,len(scores))-np.bincount(i,g,len(scores))
        grad+=mass*(z.T@gg)
    if penalty:
        v=gram@coef
        loss+=.5*penalty*(coef@v)
        grad+=penalty*v
    return float(loss),grad


def fit(module,views,y,query):
    """One pinned control and two augmentation fits per kernel family."""
    from probit_tuning import fit_kernel_arrays,polynomial_kernel
    t,e=validate_labels(y)
    source,target,cols=preprocess(module,views,y.index,query)
    a=source[0]
    indexes=pd.RangeIndex(len(query)*len(panel.VIEWS))
    all_query=np.vstack([target[name] for name in panel.VIEWS])
    # Direct call to existing exact fast-control implementation.
    raw={"kernel_control":fit_kernel_arrays(a,y,all_query,indexes,[RIDGE])[RIDGE]}
    factor,basis=projected_basis(source)
    gram=consistency_gram(basis)
    cross=polynomial_kernel(all_query,a)
    i,j=pairs(y)
    gap=np.maximum(np.log(t[j]/t[i]),1e-3)
    data={name:{} for name in SCORES[1:]}
    fits={}
    for k,alpha in (("kernel",0.),("gap",.35)):
        w=gap**alpha;w/=w.sum()
        for name,lam in (("kernel_multi",0.),("kernel_invariant",CONSISTENCY)):
            f=minimize(objective,np.zeros(len(a)),args=(basis,i,j,w,TRAIN_WEIGHTS,gram,lam),
                       jac=True,method="L-BFGS-B",options=dict(ftol=1e-11,gtol=1e-7))
            if not f.success or not np.isfinite(f.x).all():
                raise RuntimeError("V35 multi-view kernel failed: "+str(f.message))
            data[name][k]=cross@solve_triangular(factor.T,f.x)
            energy=float(f.x@(gram@f.x))
            fits[name+":"+k]=dict(iterations=int(f.nit),objective=float(f.fun),
                                 training_consistency_mse=max(0.,energy))
    raw.update({k:pd.DataFrame(v,index=indexes) for k,v in data.items()})
    result={}
    for k,name in enumerate(panel.VIEWS):
        sl=slice(k*len(query),(k+1)*len(query))
        f=pd.DataFrame({c:combine(module,raw[c].iloc[sl].set_axis(query)) for c in SCORES},index=query)
        if not f.apply(lambda s:s.between(0,1)).all().all():
            raise ValueError("Invalid V35 view ranks")
        result[name]=f
    # Monitor actual selected feature perturbations. Some deleted tables are
    # already absent from the pinned full C3 schema; report rather than infer.
    def changed(a,b):
        return float(np.any(np.abs(a-b)>1e-10,axis=1).mean())
    info=dict(base_features=cols,base_width=source[0].shape[1],
        source_changed={name:changed(source[0],z) for name,z in zip(panel.TRAIN_VIEWS[1:],source[1:])},
        query_changed={name:changed(target["full"],z) for name,z in target.items() if name!="full"},
        fits=fits)
    return result,info
