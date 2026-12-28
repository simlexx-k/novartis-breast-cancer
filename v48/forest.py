"""Honest random survival forest with exact tied log-rank splits and NA leaves."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

LANDMARK=99
HORIZON=1095.
HORIZONS=np.array([180.,365.,730.])
N_TREES=64
SAMPLE_FRACTION=.90
MAX_DEPTH=5
MIN_LEAF=16
MIN_EVENTS=3
MIN_ESTIMATE=8
SHRINK=8.
QUANTILES=np.array([.12,.25,.40,.50,.60,.75,.88])
NAMES=('clinical_forest','broad_forest','history_forest')
PRIMARY='history_forest'


def validate_outcomes(time,event):
    t=np.asarray(time,float);e=np.asarray(event)
    if t.ndim!=1 or e.shape!=t.shape or not np.isfinite(t).all() or (t<=0).any() or not np.isin(e,[0,1]).all():
        raise ValueError('Invalid residual follow-up/event arrays')
    return t,e.astype(int)


def logrank_scores(time,event,left):
    """Squared log-rank statistic for simultaneous candidate binary splits.

    Risk set includes both events and censoring at each tied event time.
    Uses finite-population correction for tied failures.
    """
    t,e=validate_outcomes(time,event)
    left=np.asarray(left,bool)
    if left.ndim!=2 or len(left)!=len(t):
        raise ValueError('Misaligned candidate split masks')
    order=np.argsort(t,kind='stable')
    t=t[order];e=e[order];left=left[order]
    _,first=np.unique(t,return_index=True)
    risk=len(t)-first
    d=np.add.reduceat(e,first)
    use=(d>0)&(risk>1)
    if not use.any():
        return np.zeros(left.shape[1])
    left_risk=np.cumsum(left[::-1],axis=0,dtype=np.int32)[::-1][first][use]
    d_left=np.add.reduceat(left*e[:,None],first,axis=0)[use]
    risk=risk[use].astype(float);d=d[use].astype(float)
    fraction=left_risk/risk[:,None]
    u=(d_left-fraction*d[:,None]).sum(axis=0)
    correction=d*(risk-d)/(risk-1)
    var=(fraction*(1.-fraction)*correction[:,None]).sum(axis=0)
    return np.divide(u*u,var,out=np.zeros_like(u,dtype=float),where=var>1e-12)


def curve_summary(time,event):
    """Risk from a Nelson-Aalen curve: exact RMST integral + fixed horizons."""
    t,e=validate_outcomes(time,event)
    if not len(t):
        raise ValueError('Empty estimation leaf')
    unique,dummy=np.unique(t,return_inverse=True)
    counts=np.bincount(dummy,weights=e,minlength=len(unique))
    observed=unique[counts>0]
    d=counts[counts>0]
    if not len(observed):
        return np.zeros(4)
    risk=len(t)-np.searchsorted(np.sort(t),observed,side='left')
    cumulative=np.cumsum(d/risk)
    survival=np.exp(-cumulative)
    within=observed<=HORIZON
    times=observed[within]
    after=survival[within]
    integral=np.dot(np.diff(np.r_[0.,times,HORIZON]),np.r_[1.,after])
    idx=np.searchsorted(observed,HORIZONS,side='right')
    event_risk=1.-np.r_[1.,survival][idx]
    out=np.r_[1.-integral/HORIZON,event_risk]
    if not np.isfinite(out).all() or (out<-1e-12).any() or (out>1+1e-12).any():
        raise ValueError('Invalid leaf curve')
    return np.clip(out,0,1)


@dataclass
class Node:
    feature: int=-1
    threshold: float=0.
    score: float=0.
    left: object=None
    right: object=None
    prediction: object=None
    estimate_n: int=0
    fallback: bool=False


def best_split(x,t,e,idx,rng):
    n,p=x.shape
    if not p or len(idx)<2*MIN_LEAF or e[idx].sum()<2*MIN_EVENTS:
        return None
    m=min(p,max(8,int(np.sqrt(p)*1.5)))
    cols=rng.choice(p,size=m,replace=False)
    xx=x[idx][:,cols]
    # Quantile grid with explicit smallest value to retain rare binary
    # indicators. Duplicate/constant and invalid children discarded.
    thresholds=np.vstack((xx.min(axis=0),np.quantile(xx,QUANTILES,axis=0,method='nearest')))
    f=[];v=[];masks=[]
    for j,col in enumerate(cols):
        for cut in np.unique(thresholds[:,j]):
            mask=xx[:,j]<=cut
            left_n=int(mask.sum());left_e=int(e[idx][mask].sum())
            if min(left_n,len(idx)-left_n)<MIN_LEAF or min(left_e,int(e[idx].sum())-left_e)<MIN_EVENTS:
                continue
            f.append(int(col));v.append(float(cut));masks.append(mask)
    if not masks:
        return None
    scores=logrank_scores(t[idx],e[idx],np.column_stack(masks))
    k=int(np.argmax(scores))
    if scores[k]<=1e-12:
        return None
    return f[k],v[k],float(scores[k]),masks[k]


def grow(x,t,e,idx,rng,depth=0):
    node=Node()
    if depth>=MAX_DEPTH:
        return node
    split=best_split(x,t,e,idx,rng)
    if split is None:
        return node
    node.feature,node.threshold,node.score,mask=split
    node.left=grow(x,t,e,idx[mask],rng,depth+1)
    node.right=grow(x,t,e,idx[~mask],rng,depth+1)
    return node


def estimate(node,x,t,e,idx,parent=None):
    node.estimate_n=len(idx)
    if parent is None:
        node.prediction=curve_summary(t[idx],e[idx])
    elif len(idx)<MIN_ESTIMATE or e[idx].sum()<2:
        node.prediction=parent.copy();node.fallback=True
    else:
        # Convex mixture of parent and local survival distribution. Since
        # RMST and horizon survival are linear functionals of that mixture,
        # storing their summaries is exactly equivalent for these predictions.
        w=len(idx)/(len(idx)+SHRINK)
        node.prediction=w*curve_summary(t[idx],e[idx])+(1-w)*parent
    if node.feature>=0:
        mask=x[idx,node.feature]<=node.threshold
        estimate(node.left,x,t,e,idx[mask],node.prediction)
        estimate(node.right,x,t,e,idx[~mask],node.prediction)


def predict_node(node,x,idx,out):
    if not len(idx):
        return
    if node.feature<0:
        out[idx]=node.prediction
        return
    mask=x[idx,node.feature]<=node.threshold
    predict_node(node.left,x,idx[mask],out)
    predict_node(node.right,x,idx[~mask],out)


def nodes(node):
    yield node
    if node.feature>=0:
        yield from nodes(node.left)
        yield from nodes(node.right)


def honest_partitions(n,seed,trees):
    rng=np.random.default_rng(seed)
    size=min(n,int(n*SAMPLE_FRACTION))
    if size<32:
        raise ValueError('Insufficient source patients for honest subsampling')
    for _ in range(trees):
        sample=rng.choice(n,size=size,replace=False)
        cut=size//2
        yield sample[:cut],sample[cut:],int(rng.integers(0,2**32-1))


class Forest:
    def __init__(self,seed,n_trees=N_TREES):
        if n_trees<1:
            raise ValueError('Expected at least one tree')
        self.seed=seed;self.n_trees=n_trees

    def fit(self,frame,time,event):
        t,e=validate_outcomes(time,event)
        if (len(frame)!=len(t) or not frame.index.is_unique or frame.columns.has_duplicates
                or not e.any() or e.all()):
            raise ValueError('Invalid forest training cohort')
        self.columns=list(frame)
        raw=frame.to_numpy(float)
        if not np.isfinite(raw).all():
            raise ValueError('Nonfinite forest features')
        self.keep=np.flatnonzero(raw.std(axis=0)>1e-10)
        x=raw[:,self.keep]
        self.trees=[];stats=[];splits={}
        for structure,estimation,seed in honest_partitions(len(t),self.seed,self.n_trees):
            if len(np.intersect1d(structure,estimation)):
                raise ValueError('Honesty partition violated')
            tree=grow(x,t,e,structure,np.random.default_rng(seed))
            estimate(tree,x,t,e,estimation)
            self.trees.append(tree)
            allnodes=list(nodes(tree))
            leaves=[n for n in allnodes if n.feature<0]
            stats.append((len(leaves),sum(n.fallback for n in leaves),sum(n.estimate_n for n in leaves)/len(leaves)))
            for node in allnodes:
                if node.feature>=0:
                    name=self.columns[self.keep[node.feature]]
                    count,total=splits.get(name,(0,0.))
                    splits[name]=(count+1,total+node.score)
        mean=np.mean(stats,axis=0)
        self.info=dict(trees=len(self.trees),features=len(self.keep),mean_leaves=float(mean[0]),
                       mean_fallback_leaves=float(mean[1]),mean_leaf_estimation_n=float(mean[2]))
        self.importance=[dict(feature=k,splits=v[0],split_score_sum=v[1]) for k,v in sorted(splits.items())]
        return self

    def predict(self,frame):
        if list(frame)!=self.columns or not frame.index.is_unique:
            raise ValueError('Forest design mismatch')
        x=frame.to_numpy(float)[:,self.keep]
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite query design')
        total=np.zeros((len(x),4))
        for tree in self.trees:
            out=np.full_like(total,np.nan)
            predict_node(tree,x,np.arange(len(x)),out)
            total+=out/len(self.trees)
        if (not np.isfinite(total).all() or (total<-1e-12).any() or (total>1+1e-12).any()
                or (total[:,1]>total[:,2]+1e-12).any() or (total[:,2]>total[:,3]+1e-12).any()):
            raise ValueError('Invalid survival distribution')
        return pd.DataFrame(total.clip(0,1),index=frame.index,
                            columns=['risk','risk_180','risk_365','risk_730'])


def fit_views(source,query,time,event,seed,n_trees=N_TREES):
    preds={};info=[];importance=[]
    for name,view in zip(NAMES,('clinical','broad','full')):
        est=Forest(seed,n_trees).fit(source[view],time,event)
        preds[name]=est.predict(query[view])
        info.append(dict(model=name,**est.info))
        importance.extend(dict(model=name,**r) for r in est.importance)
    return preds,info,importance
