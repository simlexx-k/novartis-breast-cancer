"""Regularized ranking and multi-horizon trees on raw and learned inputs."""
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

from v63.panel import LANDMARK
from .encoder import MaskedEncoder, fit_stats, apply_stats

HORIZONS = (90., 180., 270., 365., 540., 730., 1095.)


def comparison_graph(t, e):
    """Graph Laplacian and net win counts for unit-margin comparable-pair loss."""
    event = np.asarray(e, bool)
    wins = event[:,None] & ((t[:,None]<t) | ((t[:,None]==t) & ~event))
    n = wins.sum()
    if not n:
        raise ValueError("No comparable training pairs")
    degree = wins.sum(1)+wins.sum(0)
    lap = np.diag(degree)-(wins | wins.T)
    return lap/n, (wins.sum(1)-wins.sum(0))/n


def kernel_scores(x, z, graph, ridge=.055):
    lap, votes = graph
    k = x @ x.T / x.shape[1]
    q = z @ x.T / x.shape[1]
    k += .25*k*k
    q += .25*q*q
    system = lap @ k
    system.flat[::len(k)+1] += ridge
    coef = solve(system,votes,assume_a="gen",check_finite=True)
    return q @ coef


def horizon_target(t, e):
    """Collapse weighted squared loss across known landmark statuses per patient."""
    times, ix, counts = np.unique(t,return_inverse=True,return_counts=True)
    events = np.bincount(ix,weights=e)
    risk = np.cumsum(counts[::-1])[::-1]-events
    jumps = np.divide(counts-events,risk,out=np.zeros_like(events),where=risk>0)
    surv = np.r_[1.,np.cumprod(1.-jumps)]
    total = np.zeros(len(t))
    target = np.zeros(len(t))
    for h in HORIZONS:
        cases = (t<=h) & (e==1)
        controls = t>h
        if min(cases.sum(),controls.sum()) < 5:
            continue
        g = surv[np.searchsorted(times,np.minimum(t,h),side="left")]
        w = (cases | controls)/np.maximum(g,.2)
        w /= w.sum()
        target += w*cases
        total += w
    if not total.sum():
        raise ValueError("No supported horizon")
    return np.divide(target,total,out=np.zeros_like(total),where=total>0), total


def heads(x,z,graph,target):
    label, weight = target
    model = ExtraTreesRegressor(n_estimators=128,min_samples_leaf=12,max_features=.55,
                                random_state=6607,n_jobs=1)
    use = weight>0
    model.fit(x[use],label[use],sample_weight=weight[use])
    return kernel_scores(x,z,graph), model.predict(z)


def standardize(train,query):
    mu, sd = train.mean(0), np.maximum(train.std(0),1e-6)
    return (train-mu)/sd, (query-mu)/sd


def combine(heads_by_view,study):
    if not study.index.is_unique or study.index.hasnans or not study.isin([1,2]).all():
        raise ValueError("Invalid study mapping")
    out = pd.DataFrame(index=study.index)
    for name,(a,b) in heads_by_view.items():
        for label, array in (("kernel",a),("trees",b)):
            if not np.isfinite(array).all():
                raise ValueError("Nonfinite head")
            out[f"{name}_{label}"] = pd.Series(array,index=study.index).groupby(study).rank(pct=True)
        out[name] = (.55*out[f"{name}_kernel"]+.45*out[f"{name}_trees"]).round(12)
    return out


def predict(raw, visits, aux, labels, query_raw, query_visits, study, controls=False):
    if (not labels.index.is_unique or not all(z.index.equals(labels.index) for z in (raw,visits,aux))
            or not query_raw.index.equals(study.index) or not query_visits.index.equals(study.index)
            or len(labels.index.intersection(study.index))
            or not labels.PROGRESSDAY.gt(LANDMARK).all() or not labels.PROGRESS.isin([0,1]).all()):
        raise ValueError("Invalid patient partition or outcome")
    with threadpool_limits(limits=1):
        encoder = MaskedEncoder().fit(visits,aux)
        stats = fit_stats(raw)
        x,_ = apply_stats(raw,stats)
        z,_ = apply_stats(query_raw,stats)
        x,z = standardize(x,z)
        x,z = np.clip(x,-3,3), np.clip(z,-3,3)
        t = labels.PROGRESSDAY.to_numpy(float)-LANDMARK
        e = labels.PROGRESS.to_numpy(float)
        graph, target = comparison_graph(t,e), horizon_target(t,e)
        scores = {}
        for view in (("v66","random") if controls else ("v66",)):
            a,b = standardize(encoder.encode(visits,view=="v66"),
                              encoder.encode(query_visits,view=="v66"))
            scores[view] = heads(np.column_stack([x,a]), np.column_stack([z,b]), graph, target)
        if controls:
            scores["raw"] = heads(x,z,graph,target)
        info = dict(n_raw=len(stats), n_encoder=len(encoder.stats), n_aux=len(encoder.aux_stats))
        if controls:
            info.update(encoder.reconstruction(query_visits))
    return combine(scores,study),info
