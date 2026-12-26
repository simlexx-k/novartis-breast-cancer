"""Two-stage empirical-Bayes mixed-effect trajectory and matched ridge Cox.

A profile Gaussian likelihood estimates population fixed effects, correlated
random intercept/slope variance and residual variance using FIT patients only.
The observation design has <=3 rows per patient. Query posteriors are
patient-local and never update any fitted parameter.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from v25.model import RiskSet
from v31.model import design as baseline_design, rank
from . import panel

RIDGE=.06
WEIGHT=.20
MIN_MARKERS=2
MIN_OBS=20
MIN_REPEAT=12
OBS_FRACTION=.15
REPEAT_FRACTION=.05
# Bounds on log standard deviations in robustly standardized marker units,
# and Fisher-like parameter for intercept/slope correlation.
BOUNDS=[(np.log(.04),np.log(3.)),(np.log(.04),np.log(3.)),
        (-1.5,1.5),(np.log(.025),np.log(3.))]
START=np.array([np.log(.7),np.log(.35),0.,np.log(.3)])
PENALTY=1e-4


def support(series):
    n,span=panel.span_count(series)
    t,y=series.arrays()
    obs=int((n>0).sum());rep=int(((n>=2)&(span>=panel.MIN_SPAN)).sum())
    eligible=(obs>=max(MIN_OBS,int(np.ceil(OBS_FRACTION*len(n))))
              and rep>=max(MIN_REPEAT,int(np.ceil(REPEAT_FRACTION*len(n))))
              and len(np.unique(y[np.isfinite(y)]))>=3)
    return bool(eligible),dict(observed=obs,repeated=rep,fit_n=len(n))


def pack(series,lo,center,hi,scale):
    t,y=series.arrays()
    valid=np.isfinite(y)
    z=np.stack([valid.astype(float),np.where(valid,t/panel.DAY-.5,0.)],axis=-1)
    y=np.where(valid,(np.clip(y,lo,hi)-center)/scale,0.)
    return z,y,valid


def random_cov(theta):
    sd0,sd1=np.exp(theta[:2])
    rho=np.tanh(theta[2])
    d=np.array([[sd0**2,rho*sd0*sd1],[rho*sd0*sd1,sd1**2]])
    return d,float(np.exp(2*theta[3]))


def covariance(z,valid,d,v):
    # Unobserved padded rows have covariance 1, design/value 0;
    # they do not contribute to the observed data likelihood.
    cov=(z@d)@z.transpose(0,2,1)
    i=np.arange(3)
    cov[:,i,i]+=np.where(valid,v,1.)
    return cov


def profile(theta,z,y,valid,details=False):
    d,v=random_cov(theta)
    cov=covariance(z,valid,d,v)
    rhs=np.concatenate([z,y[...,None]],axis=2)
    sol=np.linalg.solve(cov,rhs)
    zt=z.transpose(0,2,1)
    a=np.sum(zt@sol[:,:,:2],axis=0)
    b=np.sum(zt@sol[:,:,2:3],axis=0).ravel()
    beta=np.linalg.solve(a,b)
    r=y-z@beta
    vr=sol[:,:,2]-sol[:,:,:2]@beta
    sign,logdet=np.linalg.slogdet(cov)
    if (sign!=1).any():
        raise FloatingPointError("Invalid mixed-model covariance")
    objective=.5*(logdet.sum()+np.sum(r*vr))/valid.sum()+PENALTY*np.sum((theta-START)**2)
    if details:
        return beta,d,v,float(objective)
    return float(objective)


def learn(series):
    eligible,info=support(series)
    if not eligible:
        return None,info
    _,y=series.arrays();vals=y[np.isfinite(y)]
    lo,center,hi=np.quantile(vals,[.01,.5,.99])
    scale=np.clip(vals,lo,hi).std()
    if not np.isfinite(scale) or scale<1e-8:
        return None,info
    z,y,valid=pack(series,lo,center,hi,scale)
    f=minimize(profile,START.copy(),args=(z,y,valid),method="L-BFGS-B",
        bounds=BOUNDS,options=dict(maxiter=160,ftol=1e-10,gtol=1e-6))
    if not f.success or not np.isfinite(f.x).all():
        raise RuntimeError("Mixed-effects fit failed: "+str(f.message))
    beta,d,v,loss=profile(f.x,z,y,valid,details=True)
    if not np.isfinite([*beta,*d.ravel(),v,loss]).all():
        raise ValueError("Nonfinite mixed-effects parameters")
    param=dict(lo=float(lo),center=float(center),hi=float(hi),scale=float(scale),
        beta=beta.tolist(),cov=d.tolist(),noise=v)
    info.update(eligible=True,iterations=int(f.nit),objective=loss,parameters=param)
    return param,info


def projected(series,param):
    z,y,valid=pack(series,param["lo"],param["center"],param["hi"],param["scale"])
    beta=np.asarray(param["beta"],float)
    d=np.asarray(param["cov"],float);v=param["noise"]
    cov=covariance(z,valid,d,v)
    r=y-z@beta
    dz=d@z.transpose(0,2,1)
    # Posterior mean and covariance via Gaussian conditioning. A patient
    # without observations has exactly the population prior mean.
    sol=np.linalg.solve(cov,r[...,None])
    post=beta+(dz@sol).squeeze(2)
    post_cov=d-dz@np.linalg.solve(cov,dz.transpose(0,2,1))
    latent=np.column_stack([post[:,0]+.5*post[:,1],post[:,1]])
    # Matched ordinary controls: last observed value + OLS slope on the
    # same selected observations, in the same standardized units.
    n=valid.sum(1);t=z[:,:,1]
    mt=t.sum(1)/np.maximum(n,1);my=y.sum(1)/np.maximum(n,1)
    tc=np.where(valid,t-mt[:,None],0.)
    yc=np.where(valid,y-my[:,None],0.)
    denom=np.sum(tc**2,axis=1)
    _,span=panel.span_count(series)
    usable=(n>=2)&(span>=panel.MIN_SPAN)&(denom>1e-12)
    slope=np.where(usable,np.sum(tc*yc,axis=1)/np.maximum(denom,1e-12),beta[1])
    last=np.max(np.where(valid,np.arange(3),-1),axis=1)
    level=np.where(n>0,y[np.arange(len(n)),np.maximum(last,0)],beta[0]+.5*beta[1])
    ordinary=np.column_stack([level,slope])
    uncertainty=post_cov[:,1,1]
    if (not np.isfinite(ordinary).all() or not np.isfinite(latent).all()
            or (uncertainty<-1e-8).any() or (uncertainty>d[1,1]+1e-8).any()):
        raise ValueError("Invalid trajectory posterior")
    return ordinary,latent,uncertainty


def representations(base,views,train,query):
    if (not train.is_unique or not query.is_unique or len(train.intersection(query))
            or set(views)!=set(panel.FIELDS) or not base.index.is_unique
            or any(not v.days.index.equals(base.index) for v in views.values())):
        raise ValueError("Invalid source/query trajectory cohorts")
    a,b,names=baseline_design(base.loc[train],base.loc[query])
    source=[a];target=[b];latent_source=[a];latent_target=[b]
    info={};eligible=[]
    for c in panel.FIELDS:
        fit=views[c].take(train);test=views[c].take(query)
        param,detail=learn(fit)
        info[c]=detail
        if param is None:
            continue
        ca,la,ua=projected(fit,param)
        cb,lb,ub=projected(test,param)
        # IDENTICAL units/scaling for both heads: use train-only ordinary
        # control moments, cap variability near zero, clip both equally.
        mean=ca.mean(0);scale=np.maximum(ca.std(0),.25)
        transform=lambda x:np.clip((x-mean)/scale,-4,4)
        source.append(transform(ca));target.append(transform(cb))
        latent_source.append(transform(la));latent_target.append(transform(lb))
        detail.update(mean_fit_slope_posterior_variance=float(ua.mean()),
                      mean_query_slope_posterior_variance=float(ub.mean()),
                      n_query=len(query),scaling_mean=mean.tolist(),scaling_sd=scale.tolist())
        eligible.append(c)
    return (np.column_stack(source),np.column_stack(target),
            np.column_stack(latent_source),np.column_stack(latent_target),
            dict(markers=eligible,n_baseline=len(names),marker_diagnostics=info))


def loss(beta,x,risk):
    f,g=risk.loss_grad(x@beta,len(x))
    return f+.5*RIDGE*(beta@beta),x.T@g+RIDGE*beta


def fit(base,views,y,query):
    if (not y.index.is_unique or not query.is_unique or len(y.index.intersection(query))
            or not y.STUDYTYPE.eq(2).all() or not y.PROGRESS.isin([0,1]).all()):
        raise ValueError("Invalid V32 training labels/query")
    t=y.PROGRESSDAY.to_numpy(float)-panel.DAY;e=y.PROGRESS.to_numpy(int)
    if not np.isfinite(t).all() or (t<=0).any() or e.sum()<2:
        raise ValueError("Expected post-landmark survival outcomes")
    a,b,c,d,info=representations(base,views,y.index,query)
    risk=RiskSet(t,e,np.arange(len(y)))
    result=pd.DataFrame(index=query)
    for name,tr,te in (("ordinary",a,b),("latent",c,d)):
        fit=minimize(loss,np.zeros(tr.shape[1]),args=(tr,risk),method="L-BFGS-B",jac=True,
            options=dict(maxiter=250,ftol=1e-10,gtol=1e-6))
        if not fit.success or not np.isfinite(fit.x).all():
            raise RuntimeError("Ridge Cox fit failed: "+str(fit.message))
        result[name]=rank(pd.Series(te@fit.x,index=query))
        info[name]=dict(n_features=tr.shape[1],objective=float(fit.fun),iterations=int(fit.nit))
    return result,info


def blend(base,head):
    if not base.index.equals(head.index) or not base.between(0,1).all() or not head.between(0,1).all():
        raise ValueError("Invalid V32 overlay inputs")
    return ((1-WEIGHT)*rank(base)+WEIGHT*rank(head)).round(12)
