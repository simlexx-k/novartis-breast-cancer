"""Local weighted Nelson–Aalen risk; source-only bounded metric learning."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from .metric import BASE,HISTORY

HORIZON=1095
HORIZONS=(180,365,730,HORIZON)
NAMES=('base_local','record_local','timing_local','codes_local','all_local','adaptive_local')
PRIMARY=NAMES[-1]
VIEWS=dict(zip(NAMES[:-1],[(),HISTORY[:1],HISTORY[:2],HISTORY[:3],HISTORY]))
PENALTY=.002


def prior_for(blocks,history):
    base=[k for k in BASE if k in blocks]
    hist=[k for k in history if k in blocks]
    if not base:
        raise ValueError('No base block')
    return {**{k:(.75 if hist else 1.)/len(base) for k in base},
            **{k:.25/len(hist) for k in hist}}


def combine(blocks,w):
    return sum(float(value)*blocks[k] for k,value in w.items())


def bandwidth(d):
    n=len(d)
    a=np.array(d,copy=True)
    np.fill_diagonal(a,np.inf)
    k=min(31,n-2)
    return max(.015,float(np.median(np.partition(a,k,axis=1)[:,k]))/3)


def weights(d,tau,min_ess=30):
    w=np.exp(-(d-d.min(1,keepdims=True))/tau).astype(float)
    w/=w.sum(1,keepdims=True)
    n=w.shape[1]
    ss=(w*w).sum(1)
    target=1/min(min_ess,n)-1/n
    frac=np.sqrt(np.divide(target,np.maximum(ss-1/n,1e-15)))
    mix=np.clip(np.maximum(.05,1-frac),0,1)
    w=w*(1-mix[:,None])+mix[:,None]/n
    return w


def censor_status(t,e):
    """Known horizon status and capped IPCW from source censoring KM."""
    # Sort before constructing grouped risk sets.
    order=np.argsort(t,kind='stable')
    ts,es=t[order],e[order]
    times,first=np.unique(ts,return_index=True)
    censor=np.add.reduceat(1-es,first)
    g=np.r_[1.,np.cumprod(1-censor/(len(t)-first))]
    before=g[np.searchsorted(times,t,side='left')]
    ys,ws,hs=[],[],[]
    for h in HORIZONS:
        case=(e==1)&(t<=h); control=t>h
        gh=g[np.searchsorted(times,h,side='right')]
        if case.sum()<5 or control.sum()<5 or gh<=.01:
            continue
        w=np.zeros(len(t))
        w[case]=1/np.maximum(before[case],.1)
        w[control]=1/max(gh,.1)
        ys.append(case.astype(float));ws.append(w);hs.append(h)
    return np.array(ys),np.array(ws),hs


def objective(theta,ds,prior,tau,y,cw):
    w=softmax(np.log(prior)+theta)
    d=np.einsum('g,gij->ij',w,ds,optimize=True)
    k=np.exp(-d/tau)
    np.fill_diagonal(k,0.)
    denom=np.maximum(k@cw.T,1e-12)
    pred=(k@(cw*y).T)/denom
    residual=pred-y.T
    loss=float(np.mean(np.sum(cw.T*residual**2,axis=0)/cw.sum(1)))
    grad=np.zeros_like(k)
    for h in range(len(cw)):
        v=2*cw[h]*residual[:,h]/(cw[h].sum()*denom[:,h]*len(cw))
        grad+=v[:,None]*(cw[h]*y[h]-pred[:,h,None]*cw[h])
    g=np.einsum('gij,ij->g',ds,-k*grad/tau,optimize=True)
    return loss+.5*PENALTY*float(theta@theta),w*(g-w@g)+PENALTY*theta


def learn(source,prior,tau,t,e):
    keys=list(prior);p=np.array([prior[k] for k in keys])
    y,cw,hs=censor_status(t,e)
    info=dict(learned=False,horizons=len(hs),horizon_days=','.join(map(str,hs)),iterations=0,
              initial_loss=np.nan,final_loss=np.nan)
    if not len(hs) or len(keys)<2:
        return prior.copy(),info
    ds=np.stack([source[k] for k in keys]).astype(float)
    init=np.zeros(len(keys))
    before,_=objective(init,ds,p,tau,y,cw)
    result=minimize(objective,init,args=(ds,p,tau,y,cw),jac=True,method='L-BFGS-B',
                    bounds=[(-1.5,1.5)]*len(keys),options={'maxiter':60,'ftol':1e-10})
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise ValueError('Nonfinite metric learning')
    success=bool(result.success and result.fun<=before+1e-10)
    info.update(learned=success,iterations=int(result.nit),initial_loss=before,final_loss=float(result.fun))
    w=softmax(np.log(p)+result.x) if success else p
    return dict(zip(keys,w)),info


def curve(w,t,e):
    """Weighted event increments and exact integration of step survival."""
    order=np.argsort(t,kind='stable')
    t=t[order];e=e[order];w=w[:,order]
    times,first=np.unique(t,return_index=True)
    mass=np.add.reduceat(w,first,axis=1)
    events=np.add.reduceat(w*e,first,axis=1)
    risk=np.cumsum(mass[:,::-1],axis=1)[:,::-1]
    hazard=np.divide(events,risk,out=np.zeros_like(events),where=risk>0)
    survival=np.exp(-np.cumsum(hazard,axis=1))
    n=np.searchsorted(times,HORIZON,side='right')
    intervals=np.diff(np.r_[0.,times[:n],HORIZON])
    s=np.concatenate([np.ones((len(w),1)),survival[:,:n]],axis=1)
    out={'risk':np.clip(1-(s@intervals)/HORIZON,0,1)}
    for h in HORIZONS[:-1]:
        k=np.searchsorted(times,h,side='right')-1
        out[f'risk_{h}']=1-survival[:,k] if k>=0 else np.zeros(len(w))
    return out


def fit_views(source,query,t,e,index):
    t=np.asarray(t,float);e=np.asarray(e,int)
    if not np.isfinite(t).all() or (t<=0).any() or not np.isin(e,[0,1]).all():
        raise ValueError('Invalid source outcomes')
    preds,info,weight_rows={},[],[]
    full_prior=prior_for(source,HISTORY)
    full_tau=bandwidth(combine(source,full_prior))
    adaptive,learn_info=learn(source,full_prior,full_tau,t,e)
    for name in NAMES:
        prior=adaptive if name==PRIMARY else prior_for(source,VIEWS[name])
        tau=full_tau if name in ('all_local',PRIMARY) else bandwidth(combine(source,prior))
        w=weights(combine(query,prior),tau)
        ess=1/np.sum(w*w,axis=1)
        preds[name]=pd.DataFrame(curve(w,t,e),index=index)
        info.append(dict(model=name,blocks=len(prior),bandwidth=tau,ess_min=float(ess.min()),
                         ess_mean=float(ess.mean()),**(learn_info if name==PRIMARY else {})))
        weight_rows.extend(dict(model=name,block=k,weight=float(value)) for k,value in prior.items())
    return preds,info,weight_rows
