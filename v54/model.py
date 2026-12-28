"""Fit only the three required heads, with the original nested searches."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from v49 import metric
from v51 import model as ranker
from v52 import model as horizon
from v53.__main__ import rank01, FIXED

BASE='v50_global'
JOINT='v51_joint'
HISTORY='v52_shared'
PRIMARY='v54_primary'
WEIGHTS=dict(FIXED['blend_recent_20'])
CONTROLS={'blend_v52_20':FIXED['blend_v52_20'],
          'blend_v51_20':FIXED['blend_v51_20'],PRIMARY:WEIGHTS}
HEADS=(BASE,JOINT,HISTORY)
NAMES=(*HEADS,*CONTROLS)


def blend(heads):
    if tuple(heads.columns)!=HEADS or not np.isfinite(heads.to_numpy(float)).all():
        raise ValueError('Invalid component predictions')
    ranks=heads.apply(rank01)
    f=heads.copy()
    for name,w in CONTROLS.items():
        f[name]=sum(value*ranks[k] for k,value in w.items())
    return f


def nested_rank(c,a,seed):
    # Same split, representation, penalty grid, scoring and tie-break as V51.
    t,e=ranker.labels(c,a);records=[]
    for k,(aa,bb) in enumerate(StratifiedKFold(ranker.INNER_FOLDS,shuffle=True,random_state=seed).split(t,e),1):
        si,qi=a[aa],a[bb]
        if len(si.intersection(qi)) or set(si).union(qi)!=set(a):
            raise ValueError('Invalid rank inner split')
        source,query,_=metric.build(c,si,qi)
        views,_=ranker.design(source,query)
        x,q=views['joint_rank'];pairs=ranker.ranking_context(t[aa],e[aa])
        for l2 in ranker.PENALTIES:
            beta,info=ranker.fit(x,pairs,l2)
            records.append(dict(model=JOINT,inner_fold=k,setting=l2,
                                cindex=ranker.cindex(t[bb],e[bb],q@beta),
                                fit_n=len(si),target_n=len(qi),**info))
    selected=max(ranker.PENALTIES,key=lambda l2:np.mean([r['cindex'] for r in records if r['setting']==l2]))
    for row in records:row['selected']=bool(row['setting']==selected)
    return selected,records


def nested_history(c,a,seed):
    # Same V52 history_shared head only; skip unrelated ablation fits.
    t,e=horizon.labels(c,a);records=[]
    for k,(aa,bb) in enumerate(StratifiedKFold(horizon.INNER_FOLDS,shuffle=True,random_state=seed).split(t,e),1):
        si,qi=a[aa],a[bb]
        if len(si.intersection(qi)) or set(si).union(qi)!=set(a):
            raise ValueError('Invalid horizon inner split')
        s,q=horizon.views(c,si,qi);lab=horizon.targets(t[aa],e[aa])
        x,z=s['full'].to_numpy(float),q['full'].to_numpy(float)
        output=horizon.horizon_fit(x,z,lab,horizon.STAGES,True,seed+k)
        for stage,(risk,_) in output.items():
            records.append(dict(model=HISTORY,inner_fold=k,setting=stage,
                                cindex=ranker.cindex(t[bb],e[bb],risk),
                                fit_n=len(si),target_n=len(qi),features=x.shape[1],horizons=len(lab)))
    selected=max(horizon.STAGES,key=lambda stage:np.mean([r['cindex'] for r in records if r['setting']==stage]))
    for row in records:row['selected']=bool(row['setting']==selected)
    return selected,records


def fit_outer(original,enriched,a,b,seed):
    if (not original.patients.index.equals(enriched.patients.index)
            or not a.is_unique or not b.is_unique or len(a.intersection(b))
            or set(a).union(b)!=set(original.patients.index)):
        raise ValueError('Invalid full source/query partition')
    # Query outcomes are not used by any head. No learned mixture weights.
    l2,rank_search=nested_rank(original,a,seed)
    stage,hist_search=nested_history(enriched,a,seed)
    t,e=ranker.labels(original,a)
    source,query,distance=metric.build(original,a,b)
    base,base_info=ranker.global_control(source,query,t,e)
    views,basis=ranker.design(source,query)
    x,q=views['joint_rank']
    beta,rank_info=ranker.fit(x,ranker.ranking_context(t,e),l2)
    joint=q@beta
    s,z=horizon.views(enriched,a,b)
    lab=horizon.targets(t,e)
    risk,curve=horizon.horizon_fit(s['full'].to_numpy(float),z['full'].to_numpy(float),
                                  lab,(stage,),True,seed)[stage]
    if not np.isfinite(curve).all() or (np.diff(curve,axis=1)<-1e-10).any():
        raise ValueError('Invalid history curves')
    heads=pd.DataFrame({BASE:base,JOINT:joint,HISTORY:risk},index=b)
    return heads,rank_search+hist_search,dict(l2=float(l2),stage=int(stage),
                horizons=len(lab),history_features=s['full'].shape[1],
                rank_features=x.shape[1],rank_converged=rank_info['converged'],
                v50_ess=base_info['ess_mean'],rank_loss=rank_info['loss'])
