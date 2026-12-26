"""Training-only preprocessing, IPCW horizon boosting, nonlinear survival ranking."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

CATEGORICAL = ("AGEGROUP","MENOSTAT","STAGEINIT","STAGEBSL","HISTGRAD","META","LOC",
               "RECSTATUS1","RECSTATUS2","RECSTATUS3","THERAPY1","THERAPY2","THERAPY3","THERAPY4")
HORIZONS = (180,365,730)
CANDIDATES = ("mixed","balanced","wide","kernel")
PRIMARY_WEIGHT = .25
INNER_FOLDS = 3
PAIR_CAP = 12000
# Favor the fixed diverse unweighted mixture when inner scores are close.
PENALTY = {"mixed":0.,"balanced":.0005,"wide":.0005,"kernel":.0005}


def pairs(y):
    t,e = y.PROGRESSDAY.to_numpy(float),y.PROGRESS.to_numpy(int)
    if not np.isfinite(t).all() or (t<=99).any() or not np.isin(e,[0,1]).all():
        raise ValueError("Invalid survival outcomes")
    i,j = np.nonzero((e[:,None]==1)&((t[:,None]<t)|((t[:,None]==t)&(e==0))))
    if not len(i):
        raise ValueError("No comparable pairs")
    return i,j


def credits(i,j,f):
    x = np.asarray(f,float)
    if not np.isfinite(x).all():
        raise ValueError("Invalid scores")
    return (x[i]>x[j]).astype(float)+.5*(x[i]==x[j])


def mean_c(y,f):
    return credits(*pairs(y),f).mean(axis=0)


def rank(s):
    return s.rank(pct=True,method="average")


def design(a,b):
    """Encode supported categorical levels, omit constant columns, fit on a only."""
    if not a.index.is_unique or not b.index.is_unique or len(a.index.intersection(b.index)):
        raise ValueError("Overlapping or duplicate fit/query patients")
    b = b.reindex(columns=a.columns)
    aa,bb = [],[]
    for c in a:
        x,z = a[c].to_numpy(float),b[c].to_numpy(float)
        if c in CATEGORICAL:
            v,n = np.unique(x[np.isfinite(x)],return_counts=True)
            for level in v[n>=3]:
                aa.append((x==level).astype(float));bb.append((z==level).astype(float))
        elif np.isfinite(x).sum()>=5 and np.nanmax(x)>np.nanmin(x):
            aa.append(x);bb.append(z)
    if not aa:
        raise ValueError("No supported training features")
    return np.column_stack(aa),np.column_stack(bb)


def standard(a,b):
    lo,m,hi = np.nanquantile(a,[.01,.5,.99],axis=0)
    a,b = (np.clip(np.where(np.isfinite(x),x,m),lo,hi) for x in (a,b))
    mu,sd = a.mean(0),a.std(0)
    keep=sd>1e-8
    if not keep.any():
        raise ValueError("Only constant features")
    return (a[:,keep]-mu[keep])/sd[keep],(b[:,keep]-mu[keep])/sd[keep]


def censor_survival(t,e,w=None):
    """Weighted reverse Kaplan-Meier. Censor events, not progression, are failures."""
    w = np.ones(len(t)) if w is None else np.asarray(w,float)
    grid=np.unique(t)
    at=np.array([w[t>=d].sum() for d in grid])
    fail=np.array([w[(t==d)&(e==0)].sum() for d in grid])
    g=np.r_[1.,np.cumprod(1.-fail/at)]
    def survival(q,left=False):
        return g[np.searchsorted(grid,q,side="left" if left else "right")]
    return survival


def horizon_targets(t,e,h,weights=None):
    w=np.ones(len(t)) if weights is None else np.asarray(weights,float)
    if not np.isfinite(w).all() or (w<=0).any():
        raise ValueError("Invalid sample weights")
    get_g=censor_survival(t,e,w)
    event=(e==1)&(t<=h)
    survivor=t>h
    keep=event|survivor
    # Censored before or at horizon have unknown binary outcome and are omitted.
    ipcw=np.where(event,1/np.maximum(get_g(t,left=True),.15),1/max(float(get_g(h)),.15))
    return keep,event[keep].astype(int),w[keep]*np.minimum(ipcw[keep],6.)


def horizon_risk(a,b,y,seed,weights=None):
    t=y.PROGRESSDAY.to_numpy(float)-99
    e=y.PROGRESS.to_numpy(int)
    scores=[]
    for h in HORIZONS:
        keep,target,w=horizon_targets(t,e,h,weights)
        if min(np.bincount(target,minlength=2))<5:
            continue
        model=HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=7,max_depth=3,
            min_samples_leaf=18,learning_rate=.055,l2_regularization=4.,
            early_stopping=False,random_state=seed)
        model.fit(a[keep],target,sample_weight=w/w.mean())
        scores.append(model.predict_proba(b)[:,1])
    if not scores:
        raise ValueError("No supported IPCW horizon")
    return np.column_stack(scores),len(scores)


def balance(flags):
    # Average inverse-frequency weights across observed proxy strata, not a
    # guessed target distribution. Shrink and cap to avoid unstable weights.
    weights=[]
    for c in flags:
        f=flags[c].to_numpy(bool)
        p=f.mean()
        if .05<=p<=.95:
            weights.append(np.where(f,.5/p,.5/(1-p)))
    if not weights:
        return np.ones(len(flags))
    w=np.clip(.5+.5*np.mean(weights,axis=0),.5,2.)
    return w/w.mean()


def kernel_risk(a,b,y,seed):
    a,b=standard(a,b)
    # Fixed RBF basis plus a linear residual. No evaluation rows fit the basis.
    approx=Nystroem(kernel="rbf",gamma=.5/a.shape[1],n_components=min(80,len(a)),random_state=seed)
    ka,kb=approx.fit_transform(a),approx.transform(b)
    a,b=(np.column_stack([x/np.sqrt(x.shape[1]),2*k]) for x,k in ((a,ka),(b,kb)))
    i,j=pairs(y)
    if len(i)>PAIR_CAP:
        take=np.random.default_rng(seed).choice(len(i),PAIR_CAP,replace=False)
        i,j=i[take],j[take]
    d=a[i]-a[j]
    def objective(beta):
        z=d@beta
        return np.logaddexp(0,-z).mean()+.025*(beta@beta), -(d.T@expit(-z))/len(d)+.05*beta
    result=minimize(objective,np.zeros(d.shape[1]),jac=True,method="L-BFGS-B",
                    options={"maxiter":200,"ftol":1e-9})
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"Kernel optimizer failed: {result.message}")
    return b@result.x


def fit_heads(views,labels,flags,query,seed,density=None):
    if (not labels.index.equals(flags.index) or
            any(not x.index.equals(labels.index) for x in views.values()) or
            any(not x.index.equals(query["wide"].index) for x in query.values())):
        raise ValueError("Unaligned model inputs")
    # Pairwise kernel consumes only the compact clinical feature set.
    ac,bc=design(views["compact"],query["compact"])
    a,b=design(views["wide"],query["wide"])
    idx=query["wide"].index
    kernel=rank(pd.Series(kernel_risk(ac,bc,labels,seed),index=idx))
    def boost(w=None):
        raw,n=horizon_risk(a,b,labels,seed,w)
        return pd.DataFrame(raw,index=idx).rank(pct=True).mean(axis=1),n
    wide,n=boost()
    balanced,nb=boost(balance(flags))
    out=pd.DataFrame(dict(kernel=kernel,wide=wide,mixed=.5*kernel+.5*wide,
                          balanced=.5*kernel+.5*balanced),index=idx)
    if density is not None:
        shift,_=boost(density)
        out["density"]=.5*kernel+.5*shift
    if not np.isfinite(out.to_numpy()).all():
        raise ValueError("Nonfinite model outputs")
    return out,dict(wide_features=a.shape[1],compact_features=ac.shape[1],horizons=n,balanced_horizons=nb)


def take(views,ids):
    return {k:x.loc[ids] for k,x in views.items()}


def select_fit(views,y,flags,query,seed,density=None):
    """Inner selection refits every candidate; query outcome is never passed."""
    cv=StratifiedKFold(INNER_FOLDS,shuffle=True,random_state=seed)
    inner=[]
    for k,(a,b) in enumerate(cv.split(y,y.PROGRESS),1):
        fit,val=y.index[a],y.index[b]
        pred,_=fit_heads(take(views,fit),y.loc[fit],flags.loc[fit],take(views,val),seed+k)
        inner.append(dict(zip(CANDIDATES,mean_c(y.loc[val],pred[list(CANDIDATES)]))))
    means=pd.DataFrame(inner).mean()
    chosen=max(CANDIDATES,key=lambda c:(round(float(means[c])-PENALTY[c],12),-CANDIDATES.index(c)))
    out,info=fit_heads(views,y,flags,query,seed,density)
    out["chosen"]=out[chosen]
    return out,dict(**info,chosen=chosen,inner_scores=means.to_dict())


def domain_weights(source,target,seed):
    """Cross-fitted density ratios for research proxy holdouts, covariates only.
    Never used to choose the production head. Balanced domain priors imply odds.
    """
    if len(source.index.intersection(target.index)) or min(len(source),len(target))<15:
        raise ValueError("Need disjoint source and target domains")
    # Fit encoding/imputation inside each domain-classifier fold.
    x=pd.concat([source,target],axis=0)
    d=np.r_[np.zeros(len(source),int),np.ones(len(target),int)]
    prob=np.empty(len(x))
    cv=StratifiedKFold(3,shuffle=True,random_state=seed)
    for a,b in cv.split(x,d):
        aa,bb=design(x.iloc[a],x.iloc[b])
        aa,bb=standard(aa,bb)
        clf=LogisticRegression(C=.15,class_weight="balanced",max_iter=500)
        clf.fit(aa,d[a])
        prob[b]=clf.predict_proba(bb)[:,1]
    p=np.clip(prob[:len(source)],.02,.98)
    w=.5+.5*np.clip(p/(1-p),.25,4.)
    w=w/w.mean()
    return w,dict(domain_auc=float(roc_auc_score(d,prob)),ess=float(w.sum()**2/(w@w)),
                  max_weight=float(w.max()),min_weight=float(w.min()),
                  source_overlap=float(np.mean((p>=.2)&(p<=.8))),
                  target_overlap=float(np.mean((prob[len(source):]>=.2)&(prob[len(source):]<=.8))),
                  source_ratio_clipped=float(np.mean((p<.2)|(p>.8))))


def blend(base,new):
    if not base.index.equals(new.index):
        raise ValueError("Unaligned blend")
    if not np.isfinite(base).all() or not np.isfinite(new).all():
        raise ValueError("Invalid scores")
    return ((1-PRIMARY_WEIGHT)*rank(base)+PRIMARY_WEIGHT*rank(new)).round(12)


def route(base,study,new):
    if (not base.index.is_unique or not study.index.is_unique or set(base.index)!=set(study.index)
            or not study.isin([1,2]).all() or not base.between(0,1).all()
            or not new.index.is_unique or set(new.index)!=set(study.index[study.eq(2)])):
        raise ValueError("Invalid route inputs")
    reg=study.index[study.eq(2)]
    result=base.copy()
    if len(reg):
        result.loc[reg]=blend(base.loc[reg],new.loc[reg])
    trial=study.index[study.eq(1)]
    if not result.loc[trial].equals(base.loc[trial]):
        raise ValueError("Trial changed")
    return result
