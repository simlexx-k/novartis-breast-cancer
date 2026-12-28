"""IPCW multi-horizon gradient boosting: shared isotonic and independent heads."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from v48 import data
from v49 import metric
from v51 import model as v51
from .features import Encoder

NAMES=('v50_global','clinical_shared','broad_shared','history_separate','history_shared')
NEW=NAMES[1:]
PRIMARY=NAMES[-1]
HORIZONS=np.array([90.,180.,365.,540.,730.,1095.])
HORIZON=1095.
STAGES=(30,70,120)
INNER_FOLDS=3
VIEWS={'clinical_shared':'clinical','broad_shared':'broad','history_separate':'full','history_shared':'full'}


def targets(t,e):
    t=np.asarray(t,float);e=np.asarray(e,int)
    if not np.isfinite(t).all() or (t<=0).any() or not np.isin(e,[0,1]).all():raise ValueError('Invalid survival labels')
    order=np.argsort(t,kind='stable');ts=t[order];es=e[order]
    unique,first=np.unique(ts,return_index=True)
    c=np.add.reduceat(1-es,first)
    g=np.r_[1.,np.cumprod(1-c/(len(t)-first))]
    before=g[np.searchsorted(unique,t,side='left')]
    result=[]
    for h in HORIZONS:
        case=(e==1)&(t<=h);control=t>h;known=case|control
        gh=g[np.searchsorted(unique,h,side='right')]
        if case.sum()<5 or control.sum()<5 or gh<=.01:continue
        w=np.where(case,1/np.maximum(before,.1),1/max(gh,.1))[known]
        result.append(dict(h=float(h),known=known,y=case[known].astype(int),w=w,
                           cases=int(case.sum()),controls=int(control.sum()),censor_survival=float(gh)))
    if not result:raise ValueError('No supported training horizons')
    return result


def pav(values):
    """Equal-weight isotonic projection, separately for each patient."""
    a=np.asarray(values,float)
    out=np.empty_like(a)
    for r,row in enumerate(a):
        means=[];counts=[]
        for val in row:
            means.append(float(val));counts.append(1)
            while len(means)>1 and means[-2]>means[-1]:
                c=counts[-2]+counts[-1]
                val=(means[-2]*counts[-2]+means[-1]*counts[-1])/c
                means[-2:]=[val];counts[-2:]=[c]
        out[r]=np.repeat(means,counts)
    return np.clip(out,0,1)


def curves(pred,hs):
    """Monotone probability at the fixed grid and integrated CDF ranking risk."""
    hs=np.asarray(hs,float)
    if not np.isfinite(pred).all() or (pred<0).any() or (pred>1).any() or not len(hs) or not np.all(np.diff(hs)>0):
        raise ValueError('Invalid horizon probabilities')
    monotone=pav(pred)
    times=np.r_[0.,hs];f=np.column_stack([np.zeros(len(pred)),monotone])
    if times[-1]<HORIZON:
        times=np.r_[times,HORIZON];f=np.column_stack([f,f[:,-1]])
    full=np.array([np.interp(HORIZONS,times,row) for row in f])
    z=np.column_stack([np.zeros(len(full)),full])
    risk=np.sum(.5*(z[:,1:]+z[:,:-1])*np.diff(np.r_[0,HORIZONS]),1)/HORIZON
    return np.clip(risk,0,1),full


def learner(n_features,niter,shared,seed):
    # Fixed shallow learner; stage count alone is nested-tuned.
    return HistGradientBoostingClassifier(learning_rate=.06,max_iter=niter,max_leaf_nodes=7,
         min_samples_leaf=45 if shared else 18,l2_regularization=4.,max_bins=32,early_stopping=False,
         monotonic_cst=[0]*n_features+[1] if shared else None,random_state=seed)


def stage_probs(m,x,stages):
    wanted=set(stages)
    results={}
    for k,p in enumerate(m.staged_predict_proba(x),1):
        if k in wanted:results[k]=p[:,1]
    if set(results)!=wanted:raise ValueError('Missing staged prediction')
    return results


def horizon_fit(x,q,labels,stages,shared,seed):
    niter=max(stages);hs=[r['h'] for r in labels]
    if shared:
        rows=[];ys=[];ws=[]
        for r in labels:
            v=x[r['known']]
            rows.append(np.column_stack([v,np.full(len(v),r['h']/HORIZON)]))
            ys.append(r['y']);ws.append(r['w']/r['w'].sum())
        w=np.concatenate(ws);w*=len(w)/w.sum()
        m=learner(x.shape[1],niter,True,seed)
        m.fit(np.concatenate(rows),np.concatenate(ys),sample_weight=w)
        grid=np.concatenate([np.column_stack([q,np.full(len(q),h/HORIZON)]) for h in hs])
        output={k:p.reshape(len(hs),len(q)).T for k,p in stage_probs(m,grid,stages).items()}
        for p in output.values():
            if (np.diff(p,axis=1)<-1e-10).any():raise ValueError('Shared monotonic constraint violated')
    else:
        output={k:[] for k in stages}
        for r in labels:
            w=r['w']*len(r['w'])/r['w'].sum()
            m=learner(x.shape[1],niter,False,seed)
            m.fit(x[r['known']],r['y'],sample_weight=w)
            for k,p in stage_probs(m,q,stages).items():output[k].append(p)
        output={k:np.column_stack(p) for k,p in output.items()}
    return {k:curves(p,hs) for k,p in output.items()}


def views(c,a,b):
    enc=Encoder().fit(c,a)
    s,q=enc.transform(c,a),enc.transform(c,b)
    return s,q


def labels(c,ids):
    p=c.patients.loc[ids]
    return p.PROGRESSDAY.to_numpy(float)-data.LANDMARK,p.PROGRESS.to_numpy(int)


def tune(c,a,seed):
    t,e=labels(c,a);records=[]
    for k,(aa,bb) in enumerate(StratifiedKFold(INNER_FOLDS,shuffle=True,random_state=seed).split(t,e),1):
        si,qi=a[aa],a[bb]
        if len(si.intersection(qi)) or set(si).union(qi)!=set(a):raise ValueError('Invalid nested split')
        s,q=views(c,si,qi);lab=targets(t[aa],e[aa])
        for name,view in VIEWS.items():
            out=horizon_fit(s[view].to_numpy(float),q[view].to_numpy(float),lab,STAGES,name!='history_separate',seed+k)
            for stage,(risk,_) in out.items():
                records.append(dict(model=name,inner_fold=k,stage=stage,cindex=v51.cindex(t[bb],e[bb],risk),
                             fit_n=len(si),target_n=len(qi),features=s[view].shape[1],horizons=len(lab)))
    selected={}
    for name in NEW:
        means={k:np.mean([r['cindex'] for r in records if r['model']==name and r['stage']==k]) for k in STAGES}
        selected[name]=max(STAGES,key=lambda k:means[k])
        for r in records:
            if r['model']==name:r['selected']=bool(r['stage']==selected[name])
    return selected,records


def fit_outer(c,a,b,seed,control_cohort=None):
    selected,search=tune(c,a,seed)
    s,q=views(c,a,b)
    t,e=labels(c,a);lab=targets(t,e)
    # The V50 reference must see original V48 data, never V52 enrichment.
    if control_cohort is None:raise ValueError('Original control cohort required')
    source,query,audit=metric.build(control_cohort,a,b)
    base,info=v51.global_control(source,query,t,e)
    preds={'v50_global':base};report=[dict(model='v50_global',**info)]
    curve={};feature_rows=[]
    for name,view in VIEWS.items():
        out=horizon_fit(s[view].to_numpy(float),q[view].to_numpy(float),lab,(selected[name],),name!='history_separate',seed)
        risk,prob=out[selected[name]]
        preds[name]=risk;curve[name]=prob
        report.append(dict(model=name,stage=selected[name],features=s[view].shape[1],horizons=len(lab),
                           last_supported_horizon=lab[-1]['h'],monotone=bool((np.diff(prob,axis=1)>=-1e-10).all())))
        feature_rows.extend(dict(model=name,feature=col) for col in s[view].columns)
    support=[{k:v for k,v in r.items() if k not in ('known','y','w')} for r in lab]
    return preds,report,feature_rows,search,support,curve
