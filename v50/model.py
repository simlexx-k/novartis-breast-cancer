"""Differentiate weighted Nelson-Aalen RMST through a local similarity kernel."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, softmax
from v49 import model as old
from v49.metric import HISTORY

NAMES=('v49_control','all_fixed','no_record_fixed','local_fixed','rank_global','rank_local')
PRIMARY=NAMES[-1]
HORIZON=old.HORIZON
HISTORY_NO_RECORD=tuple(k for k in HISTORY if k!='recording')
TEMPERATURE=.04
PENALTY=.005
MIN_ESS=30
TARGET_ESS=80
MIN_TAU=.001


def prepare(t,e):
    t=np.asarray(t,float);e=np.asarray(e,int)
    if len(t)<2 or e.shape!=t.shape or not np.isfinite(t).all() or (t<=0).any() or not np.isin(e,[0,1]).all():
        raise ValueError('Invalid source labels')
    order=np.argsort(t,kind='stable')
    ts=t[order];es=e[order]
    times,first,group=np.unique(ts,return_index=True,return_inverse=True)
    censor=np.add.reduceat(1-es,first)
    g=np.r_[1.,np.cumprod(1-censor/(len(t)-first))]
    before=g[group]
    i,j=np.nonzero((es[:,None]==1)&((ts[:,None]<ts[None,:])|((ts[:,None]==ts[None,:])&(es[None,:]==0))))
    if len(i)==0:raise ValueError('No source comparable pairs')
    # Bounded inverse censoring survival squared, evaluated at earlier event.
    pair_weight=1/np.maximum(before[i]**2,.1)
    pair_weight/=pair_weight.sum()
    last=np.searchsorted(times,HORIZON,side='right')
    widths=np.diff(np.r_[0.,times[:last],HORIZON])
    return dict(order=order,t=ts,e=es,times=times,first=first,group=group,last=last,widths=widths,
                i=i,j=j,pair_weight=pair_weight)


def raw_probability(d,tau,loo=False):
    logits=-np.asarray(d,float)/np.asarray(tau,float).reshape(-1,1)
    if loo:
        if logits.shape[0]!=logits.shape[1]:raise ValueError('LOO needs square matrix')
        np.fill_diagonal(logits,-np.inf)
    return softmax(logits,axis=1)


def shrink(p,loo=False,min_ess=MIN_ESS):
    """Uniform shrinkage and hard minimum ESS, plus differentiable state."""
    rows,n=p.shape
    count=n-int(loo)
    if count<1:raise ValueError('Empty eligible source')
    u=np.full(p.shape,1/count)
    if loo:np.fill_diagonal(u,0.)
    # Centered squared norm is numerically robust near uniform.
    centered=p-u
    ss=np.sum(centered**2,axis=1)
    target=1/min(min_ess,count)-1/count
    a=np.minimum(.95,np.sqrt(target/np.maximum(ss,1e-30)))
    # If the source itself is smaller than the floor, force uniform weights.
    if target<=0:a[:]=0.
    w=u+a[:,None]*centered
    return w,(p,centered,ss,a,target)


def shrink_pullback(grad,state):
    p,centered,ss,a,target=state
    direct=a[:,None]*grad
    active=(a<.95)&(ss>1e-30)&(target>0)
    direct[active]-=(a[active]*np.sum(grad[active]*centered[active],axis=1)/ss[active])[:,None]*centered[active]
    return direct


def local_tau(d,loo=False):
    """Query-specific temperature to target prior-kernel ESS, no query labels."""
    n=d.shape[1]-int(loo)
    target=min(n,TARGET_ESS,max(MIN_ESS,n//5))
    lo=np.full(len(d),MIN_TAU)
    hi=np.full(len(d),4.)
    # Fixed number of bisection steps, using only source distances.
    for _ in range(15):
        mid=(lo+hi)/2
        p=raw_probability(d,mid,loo)
        ess=1/np.sum(p*p,axis=1)
        low=ess<target
        lo=np.where(low,mid,lo);hi=np.where(low,hi,mid)
    return (lo+hi)/2


def rmst_and_gradient(w,ctx,gradient=True):
    """Exact risk and derivative wrt each source weight; tied risk sets."""
    e=ctx['e'];first=ctx['first'];group=ctx['group'];last=ctx['last'];widths=ctx['widths']
    mass=np.add.reduceat(w,first,axis=1)
    event=np.add.reduceat(w*e,first,axis=1)
    risk=np.cumsum(mass[:,::-1],axis=1)[:,::-1]
    valid=risk>0
    hazard=np.divide(event,risk,out=np.zeros_like(event),where=valid)
    s=np.exp(-np.cumsum(hazard,axis=1))
    area=widths[0]+s[:,:last]@widths[1:]
    result=np.clip(1-area/HORIZON,0,1)
    if not gradient:return result,s
    # d score / d hazard at each unique event time.
    adj=np.zeros_like(risk)
    adj[:,:last]=np.cumsum((s[:,:last]*widths[1:])[:,::-1],axis=1)[:,::-1]/HORIZON
    event_grad=np.divide(adj,risk,out=np.zeros_like(adj),where=valid)
    risk_grad=-event_grad*hazard
    # Each observation contributes risk mass at all times <= observed time.
    grad=event_grad[:,group]*e+np.cumsum(risk_grad,axis=1)[:,group]
    return result,grad


def rank_loss(score,ctx):
    i,j,w=ctx['i'],ctx['j'],ctx['pair_weight']
    margin=(score[i]-score[j])/TEMPERATURE
    loss=float(w@np.logaddexp(0,-margin))
    g=-w*expit(-margin)/TEMPERATURE
    adj=np.bincount(i,weights=g,minlength=len(score))-np.bincount(j,weights=g,minlength=len(score))
    return loss,adj


def objective(theta,ds,prior,tau,ctx):
    w=softmax(np.log(prior)+theta)
    distance=np.einsum('g,gij->ij',w,ds,optimize=True)
    p=raw_probability(distance,tau,True)
    kernel,state=shrink(p,True)
    score,derivative=rmst_and_gradient(kernel,ctx)
    loss,dscore=rank_loss(score,ctx)
    dp=shrink_pullback(derivative*dscore[:,None],state)
    logit_grad=p*(dp-(p*dp).sum(1,keepdims=True))
    gd=-logit_grad/np.asarray(tau,float).reshape(-1,1)
    g=np.einsum('gij,ij->g',ds,gd,optimize=True)
    return loss+.5*PENALTY*float(theta@theta),w*(g-w@g)+PENALTY*theta


def learn(source,prior,tau,ctx):
    keys=list(prior);p=np.array([prior[k] for k in keys])
    ds=np.stack([source[k] for k in keys]).astype(float)
    init=np.zeros(len(keys))
    before,_=objective(init,ds,p,tau,ctx)
    result=minimize(objective,init,args=(ds,p,tau,ctx),jac=True,method='L-BFGS-B',
                    bounds=[(-1.25,1.25)]*len(keys),options={'maxiter':40,'ftol':1e-9})
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():raise ValueError('Nonfinite rank objective')
    success=bool(result.success and result.fun<=before+1e-10)
    w=softmax(np.log(p)+result.x) if success else p
    return dict(zip(keys,w)),dict(learned=success,iterations=int(result.nit),initial_loss=before,final_loss=float(result.fun),
                                  comparable_source_pairs=len(ctx['i']))


def fit_views(source,query,t,e,index):
    # Reproduce V49 exactly, including its original bandwidth and Brier fit.
    all_prior=old.prior_for(source,HISTORY)
    tau49=old.bandwidth(old.combine(source,all_prior))
    w49,info49=old.learn(source,all_prior,tau49,t,e)
    preds={};info=[];weight_rows=[]
    def store(name,prior,pred,kernel,tau,extra):
        if not np.isfinite(pred.to_numpy()).all():raise ValueError('Nonfinite prediction')
        preds[name]=pred
        ess=1/np.sum(kernel**2,axis=1)
        info.append(dict(model=name,blocks=len(prior),bandwidth_min=float(np.min(tau)),bandwidth_mean=float(np.mean(tau)),
                         bandwidth_max=float(np.max(tau)),ess_min=float(ess.min()),ess_mean=float(ess.mean()),
                         ess_max=float(ess.max()),**extra))
        weight_rows.extend(dict(model=name,block=k,weight=float(v)) for k,v in prior.items())
    wk=old.weights(old.combine(query,w49),tau49)
    store('v49_control',w49,pd.DataFrame(old.curve(wk,t,e),index=index),wk,tau49,info49)
    wk=old.weights(old.combine(query,all_prior),tau49)
    store('all_fixed',all_prior,pd.DataFrame(old.curve(wk,t,e),index=index),wk,tau49,{})
    # Sort both source axes and query columns so risk-set derivatives are aligned.
    ctx=prepare(t,e)
    order=ctx['order']
    ss={k:v[np.ix_(order,order)] for k,v in source.items()}
    qq={k:v[:,order] for k,v in query.items()}
    prior=old.prior_for(ss,HISTORY_NO_RECORD)
    d0=old.combine(ss,prior);q0=old.combine(qq,prior)
    global_tau=old.bandwidth(d0)
    source_tau=local_tau(d0,True);query_tau=local_tau(q0)
    rank_g,ig=learn(ss,prior,global_tau,ctx)
    rank_l,il=learn(ss,prior,source_tau,ctx)
    views=[('no_record_fixed',prior,global_tau,{}),('local_fixed',prior,query_tau,{}),
           ('rank_global',rank_g,global_tau,ig),('rank_local',rank_l,query_tau,il)]
    for name,p,tau,extra in views:
        d=old.combine(qq,p)
        raw=raw_probability(d,tau)
        wk,_=shrink(raw)
        risk,s=rmst_and_gradient(wk,ctx,False)
        pred={'risk':risk}
        for h in old.HORIZONS[:-1]:
            k=np.searchsorted(ctx['times'],h,side='right')-1
            pred[f'risk_{h}']=1-s[:,k] if k>=0 else np.zeros(len(wk))
        store(name,p,pd.DataFrame(pred,index=index),wk,tau,extra)
    return preds,info,weight_rows
