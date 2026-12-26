"""Small, regularized survival ranker with multi-view and group-robust training."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

SCENARIOS = ("normal", "scheduled", "no_ecg", "late_dropout")
DOMAINS = ("monitored", "surveys", "therapy2")
PRIMARY_WEIGHT = .15
PAIR_CAP = 12000
PENALTY = .08
TEMPERATURE = .08


def pairs(y):
    t, e = y.PROGRESSDAY.to_numpy(float), y.PROGRESS.to_numpy()
    if not np.isfinite(t).all() or not np.all(t>99) or not np.isin(e,[0,1]).all():
        raise ValueError("Invalid outcomes")
    i,j = np.nonzero((e[:,None]==1)&((t[:,None]<t)|((t[:,None]==t)&(e==0))))
    if not len(i):
        raise ValueError("No comparable pairs")
    return i,j


def design_fit(frame, min_support=5):
    if not frame.index.is_unique or frame.columns.has_duplicates:
        raise ValueError("Invalid feature frame")
    specs = []
    for c in frame:
        x = frame[c].to_numpy(float)
        valid = x[np.isfinite(x)]
        if len(valid)<min_support or np.unique(valid).size<2:
            continue
        if c.startswith("cat_"):
            levels, count = np.unique(valid,return_counts=True)
            keep = count>=min_support
            levels, count = levels[keep], count[keep]
            if len(levels)<2:
                continue
            probs = count/count.sum()
            specs.append((c,"category",levels,probs))
        else:
            lo,med,hi = np.quantile(valid,[.01,.5,.99])
            if hi>lo:
                specs.append((c,"number",lo,med,hi))
    def encode(f):
        out = []
        for c,kind,*args in specs:
            x = f[c].to_numpy(float)
            if kind=="category":
                levels,probs = args
                known = np.isin(x,levels)
                one = (x[:,None]==levels).astype(float)
                one[~known] = probs
                out.append(one)
            else:
                lo,med,hi = args
                out.append(np.clip(np.where(np.isfinite(x),x,med),lo,hi)[:,None])
        if not out:
            raise ValueError("No supported training features")
        return np.column_stack(out)
    x = encode(frame)
    mu,sd = x.mean(0),x.std(0)
    keep = sd>1e-8
    if not keep.any():
        raise ValueError("Degenerate training panel")
    def transform(f):
        if list(f)!=list(frame) or not f.index.is_unique:
            raise ValueError("Query feature schema mismatch")
        return (encode(f)[:,keep]-mu[keep])/sd[keep]
    return transform


def loss(beta, blocks, robust, penalty=PENALTY):
    # One smooth worst-group term, averaged with the ordinary mean loss.
    losses, grads = [], []
    for x in blocks:
        margin = x @ beta
        losses.append(np.logaddexp(0.,-margin).mean())
        grads.append(-(x.T @ expit(-margin))/len(x))
    vals, grad = np.asarray(losses),np.asarray(grads)
    if robust:
        a = vals/TEMPERATURE
        soft = np.exp(a-logsumexp(a))
        value = .5*(vals.mean()+TEMPERATURE*(logsumexp(a)-np.log(len(a))))
        g = .5*(grad.mean(0)+soft@grad)
    else:
        value,g = vals[0],grad[0]
    return value+.5*penalty*(beta@beta), g+penalty*beta


def fit_models(y, train, query, proxy, seed, cap=PAIR_CAP):
    """Fit fair pooled and robust linear rankers; query contains features only."""
    if set(train)!=set(SCENARIOS) or set(query)!=set(SCENARIOS):
        raise ValueError("Unexpected view schema")
    q = query["normal"].index
    if (not y.index.is_unique or not q.is_unique or len(q.intersection(y.index))
            or not proxy.index.equals(y.index)
            or any(not f.index.equals(y.index) for f in train.values())
            or any(not f.index.equals(q) for f in query.values())
            or proxy[list(DOMAINS)].isna().any().any()):
        raise ValueError("Invalid training and held-out IDs")
    i,j = pairs(y)
    transform = design_fit(train["normal"])
    a = {k:transform(train[k]) for k in SCENARIOS}
    z = {k:transform(query[k]) for k in SCENARIOS}
    rng = np.random.default_rng(seed)
    def sample(mask):
        ix = np.flatnonzero(mask)
        if len(ix)>cap:
            ix = np.sort(rng.choice(ix,cap,replace=False))
        return ix
    all_idx = sample(np.ones(len(i),bool))
    # The same comparable patient pairs across scenarios mitigate Monte Carlo differences.
    blocks = [a[k][i[all_idx]]-a[k][j[all_idx]] for k in SCENARIOS]
    group_names = list(SCENARIOS)
    for name in DOMAINS:
        flag = proxy[name].to_numpy(bool)
        for value in (False,True):
            ix = sample((flag[i]==value)&(flag[j]==value))
            if len(ix)>=50:
                blocks.append(a["normal"][i[ix]]-a["normal"][j[ix]])
                group_names.append(f"{name}={int(value)}")
    preds = {k:pd.DataFrame(index=q) for k in SCENARIOS}
    for robust,name in [(False,"pooled"),(True,"robust")]:
        matrices = blocks if robust else blocks[:1]
        fit = minimize(loss,np.zeros(blocks[0].shape[1]),args=(matrices,robust),
                       method="L-BFGS-B",jac=True,options={"maxiter":250,"ftol":1e-10})
        if not fit.success or not np.isfinite(fit.x).all():
            raise RuntimeError(f"{name}: {fit.message}")
        for k in SCENARIOS:
            preds[k][name] = z[k] @ fit.x
    return preds,{"features":blocks[0].shape[1],"groups":group_names,
                  "pairs":len(i),"sampled_pairs":len(all_idx)}


def blend(reference, candidate, weight=PRIMARY_WEIGHT):
    if (not reference.index.equals(candidate.index) or not reference.index.is_unique
            or not reference.between(0,1).all() or not np.isfinite(candidate).all()
            or not 0<=weight<=1):
        raise ValueError("Invalid ensemble inputs")
    return ((1-weight)*reference.rank(pct=True)+weight*candidate.rank(pct=True)).round(12)


def route(reference, candidate, study, weight=PRIMARY_WEIGHT):
    if (not study.index.is_unique or not study.isin([1,2]).all()
            or not reference.index.is_unique or set(reference.index)!=set(study.index)
            or not reference.between(0,1).all()):
        raise ValueError("Invalid study or reference")
    ids = study.index[study.eq(2)]
    if not candidate.index.is_unique or set(candidate.index)!=set(ids):
        raise ValueError("Registry IDs mismatch")
    result = reference.copy().astype(float)
    if len(ids):
        result.loc[ids] = blend(reference.loc[ids],candidate.loc[ids],weight)
    trial = study.index[study.eq(1)]
    if not result.loc[trial].equals(reference.loc[trial].astype(float)):
        raise ValueError("Trial prediction changed")
    return result
