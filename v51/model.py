"""Explicit multi-kernel landmark basis and direct regularised survival ranking."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
from v48 import data
from v49 import metric,model as v49
from v50 import model as v50

NAMES=('v50_global','distance_rank','additive_rank','joint_rank')
NEW=NAMES[1:]
PRIMARY=NAMES[-1]
ANCHORS=48
PENALTIES=(.3,.03,.003)  # stronger first is deterministic tie-break
INNER_FOLDS=3
SCALES=(.5,1.5)
JOINT_FRACTION=.25


def anchors(d,count=ANCHORS):
    """Outcome-free deterministic medoid then farthest-point landmarks."""
    n=len(d)
    first=int(np.argmin(d.mean(1,dtype=np.float64)))
    chosen=[first];nearest=d[:,first].copy();nearest[first]=-np.inf
    while len(chosen)<min(count,n):
        k=int(np.argmax(nearest))
        chosen.append(k)
        nearest=np.minimum(nearest,d[:,k])
        nearest[chosen]=-np.inf
    return np.array(chosen,int)


def standardized(s,q):
    mu=s.mean(0);sd=s.std(0)
    keep=sd>=1e-6
    if not keep.any():
        return np.empty((len(s),0)),np.empty((len(q),0))
    s=np.clip((s[:,keep]-mu[keep])/sd[keep],-8,8)
    q=np.clip((q[:,keep]-mu[keep])/sd[keep],-8,8)
    return s,q


def feature_group(s,q,anchor_ids,radial):
    ds=np.asarray(s[:,anchor_ids],float);dq=np.asarray(q[:,anchor_ids],float)
    if not radial:
        return standardized(ds,dq)
    # Source-only characteristic distance, ignoring the zero self-distances.
    upper=s[np.triu_indices(len(s),1)]
    positive=upper[upper>1e-8]
    if not len(positive):
        return np.empty((len(s),0)),np.empty((len(q),0))
    median=max(.015,float(np.median(positive)))
    ss=np.concatenate([np.exp(-ds/(median*k)) for k in SCALES],1)
    qq=np.concatenate([np.exp(-dq/(median*k)) for k in SCALES],1)
    return standardized(ss,qq)


def stack_balanced(blocks,budget):
    supported={k:v for k,v in blocks.items() if v[0].shape[1]}
    if not supported:raise ValueError('No varying landmark coordinates')
    mass=sum(budget[k] for k in supported)
    x=[];q=[];info=[]
    for k,(a,b) in supported.items():
        w=budget[k]/mass
        scale=np.sqrt(w/a.shape[1])
        x.append(a*scale);q.append(b*scale)
        info.append(dict(block=k,features=a.shape[1],budget=w))
    return np.concatenate(x,1),np.concatenate(q,1),info


def design(source,query):
    prior=v49.prior_for(source,v50.HISTORY_NO_RECORD)
    global_d=v49.combine(source,prior);global_q=v49.combine(query,prior)
    anchor_ids=anchors(global_d)
    linear={k:feature_group(source[k],query[k],anchor_ids,False) for k in prior}
    radial={k:feature_group(source[k],query[k],anchor_ids,True) for k in prior}
    features={};audit=[]
    for name,blocks,budget in [('distance_rank',linear,prior),('additive_rank',radial,prior),
            ('joint_rank',{**radial,'joint':feature_group(global_d,global_q,anchor_ids,True)},
             {**{k:(1-JOINT_FRACTION)*w for k,w in prior.items()},'joint':JOINT_FRACTION})]:
        s,q,report=stack_balanced(blocks,budget)
        if not np.isfinite(s).all() or not np.isfinite(q).all():raise ValueError('Nonfinite landmark features')
        features[name]=(s,q)
        audit.extend(dict(model=name,anchors=len(anchor_ids),**r) for r in report)
    return features,audit


def ranking_context(t,e):
    # Reuse identical censoring-adjusted comparable-pair convention as V50.
    # prepare sorts the labels; restore pair positions to input row order.
    ctx=v50.prepare(t,e)
    i=ctx['order'][ctx['i']];j=ctx['order'][ctx['j']]
    return i,j,ctx['pair_weight']


def objective(beta,x,pairs,l2):
    i,j,w=pairs
    score=x@beta
    margin=score[i]-score[j]
    loss=float(w@np.logaddexp(0,-margin))+.5*l2*float(beta@beta)
    g=-w*expit(-margin)
    adj=np.bincount(i,weights=g,minlength=len(score))-np.bincount(j,weights=g,minlength=len(score))
    return loss,x.T@adj+l2*beta


def fit(x,pairs,l2):
    if x.ndim!=2 or not x.shape[1] or l2<=0:raise ValueError('Invalid ranker input')
    initial=np.zeros(x.shape[1])
    result=minimize(objective,initial,args=(x,pairs,l2),jac=True,method='L-BFGS-B',
                    options={'maxiter':150,'ftol':1e-10,'gtol':1e-6})
    ok=bool(result.success and np.isfinite(result.fun) and np.isfinite(result.x).all()
            and result.fun<=np.log(2)+1e-10)
    if not ok:raise RuntimeError('Direct rank optimisation failed: '+str(result.message))
    return result.x,dict(converged=ok,iterations=int(result.nit),loss=float(result.fun),
                        coef_norm=float(np.linalg.norm(result.x)),features=x.shape[1],source_pairs=len(pairs[0]))


def cindex(t,e,score):
    i,j=np.nonzero((e[:,None]==1)&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&(e[None,:]==0))))
    if not len(i):raise ValueError('No comparable inner pairs')
    a,b=score[i],score[j]
    return float(np.mean((a>b)+.5*(a==b)))


def labels(cohort,ids):
    p=cohort.patients.loc[ids]
    return p.PROGRESSDAY.to_numpy(float)-data.LANDMARK,p.PROGRESS.to_numpy(int)


def tune(cohort,ids,seed):
    """Three nested folds; rebuild entire representation inside each fold."""
    t,e=labels(cohort,ids)
    records=[]
    for k,(aa,bb) in enumerate(StratifiedKFold(INNER_FOLDS,shuffle=True,random_state=seed).split(t,e),1):
        a,b=ids[aa],ids[bb]
        if len(a.intersection(b)) or set(a).union(b)!=set(ids):raise ValueError('Invalid inner split')
        source,query,_=metric.build(cohort,a,b)
        views,_=design(source,query)
        pairs=ranking_context(t[aa],e[aa])
        for name,(x,q) in views.items():
            for l2 in PENALTIES:
                beta,info=fit(x,pairs,l2)
                score=q@beta
                records.append(dict(model=name,inner_fold=k,l2=l2,fit_n=len(a),target_n=len(b),
                                    cindex=cindex(t[bb],e[bb],score),**info))
    selected={}
    for name in NEW:
        means={l2:np.mean([r['cindex'] for r in records if r['model']==name and r['l2']==l2]) for l2 in PENALTIES}
        selected[name]=max(PENALTIES,key=lambda k:means[k])
        for r in records:
            if r['model']==name:r['selected']=bool(r['l2']==selected[name])
    return selected,records


def global_control(source,query,t,e):
    """Refit exactly the V50 rank_global head, not a cached prediction."""
    ctx=v50.prepare(t,e)
    order=ctx['order']
    ss={k:v[np.ix_(order,order)] for k,v in source.items()}
    qq={k:v[:,order] for k,v in query.items()}
    prior=v49.prior_for(ss,v50.HISTORY_NO_RECORD)
    tau=v49.bandwidth(v49.combine(ss,prior))
    w,info=v50.learn(ss,prior,tau,ctx)
    raw=v50.raw_probability(v49.combine(qq,w),tau)
    kernel,_=v50.shrink(raw)
    risk,_=v50.rmst_and_gradient(kernel,ctx,False)
    return risk,dict(**info,ess_mean=float(np.mean(1/np.sum(kernel**2,axis=1))),bandwidth=tau)


def fit_outer(cohort,a,b,seed):
    # Outer query outcomes are deliberately never read here.
    selected,search=tune(cohort,a,seed)
    source,query,distance_audit=metric.build(cohort,a,b)
    t,e=labels(cohort,a)
    base,info=global_control(source,query,t,e)
    preds={'v50_global':base};report=[dict(model='v50_global',**info)]
    views,basis=design(source,query)
    pairs=ranking_context(t,e)
    for name,(x,q) in views.items():
        beta,info=fit(x,pairs,selected[name])
        preds[name]=q@beta  # unconstrained score, NOT a survival probability
        report.append(dict(model=name,l2=selected[name],**info))
    return preds,report,basis,search,distance_audit
