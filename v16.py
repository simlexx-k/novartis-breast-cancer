"""Nested selection of day-99 registry risk corrections."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from nested_transfer import DOMAINS
from v14 import CONTROL, SEQUENCE, correct, design, pairs
from v15_report import credits

GATES = {"two_only": (1., 0.), "two_soft": (.5, 0.), "two_tail": (1., .25)}
FIXED = ["probit", "sequence", *GATES, "interaction", "ipcw", "combined"]
MODELS = ["probit", "sequence", "gate", "interaction", "ipcw", "combined", "robust"]


def interactions(history, x):
    if not history.index.equals(x.index):
        raise ValueError("Misaligned clinical data")
    out = history[CONTROL+SEQUENCE].copy()
    for col in ["p_high_grade", "p_pr_neg", "e_ECOG_last", "p_recurrent_logdx"]:
        out["ratio_"+col] = history.log_ratio * x[col]
        out["sites_"+col] = history.sites * x[col]
    out["change_signal"] = history.log_ratio * history.signals
    out["shortening"] = (-history.log_ratio).clip(lower=0)
    out["ratio_two"] = history.log_ratio.where(history.episodes.eq(2), 0.)
    return out


def censor_survival(y, times):
    """Reverse Kaplan-Meier G(t-) with progressions removed before same-day censoring."""
    t, pos, count = np.unique(y.PROGRESSDAY.to_numpy(), return_inverse=True, return_counts=True)
    events = np.bincount(pos, weights=y.PROGRESS.to_numpy())
    risk = np.cumsum(count[::-1])[::-1] - events
    hazard = np.divide(count-events, risk, out=np.zeros_like(events), where=risk>0)
    curve = np.r_[1., np.cumprod(1-hazard)]
    return curve[np.searchsorted(t, times, side="left")]


def pair_weights(y, monitored, i, j, cap=10.):
    times = y.PROGRESSDAY.to_numpy()[i]
    g = np.empty((2, len(i)))
    flags = monitored.loc[y.index].to_numpy(bool)
    for value in (0, 1):
        subset = y.iloc[flags == value]
        g[value] = censor_survival(subset if len(subset)>=40 else y, times)
    idx = np.arange(len(i))
    joint = g[flags[i].astype(int), idx] * g[flags[j].astype(int), idx]
    return 1/np.maximum(joint, 1/cap)


def candidates(y, query, features, proxy, predict, seed):
    ids = y.index
    if not ids.is_unique or not query.is_unique or len(ids.intersection(query)):
        raise ValueError("Overlapping or duplicate IDs")

    def ranks(a,b):
        risk = predict(a,b)
        if not risk.index.equals(b) or not risk.between(0,1).all():
            raise ValueError("Invalid held-out ranks")
        return risk.to_numpy(float)

    base = np.empty(len(ids))
    left, right = [], []
    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
    for train, val in cv.split(ids, y.PROGRESS):
        base[val] = ranks(ids[train], ids[val])
        i, j = pairs(y.iloc[val])
        left.append(val[i])
        right.append(val[j])
    i, j = np.concatenate(left), np.concatenate(right)
    risk = ranks(ids, query)
    out = pd.DataFrame({"probit":risk}, index=query)
    weights = pair_weights(y, proxy.monitored, i, j)
    for cols, plain, weighted in [(CONTROL+SEQUENCE, "sequence", "ipcw"),
                                  (list(features), "interaction", "combined")]:
        x,z = design(features.loc[ids,cols], features.loc[query,cols])
        out[plain] = correct(x,z,base,risk,i,j)
        out[weighted] = correct(x,z,base,risk,i,j,weights=weights)
    n = features.loc[query,"episodes"]
    for name, (two, tail) in GATES.items():
        alpha = np.select([n.eq(2), n.gt(2)], [two, tail], default=0.)
        out[name] = risk + alpha*(out.sequence-risk)
    return out[FIXED]


def select(blocks, proxy):
    """Score only inner validation pairs, including cross-coverage pairs."""
    records = []
    for y, frame in blocks:
        i,j,c = credits(y, frame, FIXED)
        masks = {"all":np.ones(len(i),bool)}
        for domain in DOMAINS:
            flag = proxy.loc[y.index,domain].to_numpy(bool)
            for v in (0,1):
                masks[f"{domain}={v}"] = (flag[i]==v) & (flag[j]==v)
        for name, mask in masks.items():
            if name != "all" and mask.sum() < 50:
                continue
            gain = c[mask].mean(0)
            records.append(dict(group=name, **dict(zip(FIXED, gain-gain[0]))))
    data = pd.DataFrame(records).groupby("group")[FIXED]
    means = data.mean().loc[data.size().eq(len(blocks))]
    gate = means.loc["all", ["probit", *GATES]].idxmax()
    worst = means.min(axis=0)
    robust = worst.idxmax() if len(means)>1 and worst.max() >= .0005 else "probit"
    return gate, robust, means


def fit(y, query, features, proxy, predict, seed):
    if len(y.index.intersection(query)):
        raise ValueError("Outer leakage")
    blocks = []
    cv = StratifiedKFold(3, shuffle=True, random_state=seed+16000)
    for k,(a,b) in enumerate(cv.split(y, y.PROGRESS)):
        val = y.iloc[b]
        scores = candidates(y.iloc[a], val.index, features, proxy, predict, seed+17000+k)
        blocks.append((val, scores))
    gate, robust, details = select(blocks, proxy)
    outer = candidates(y, query, features, proxy, predict, seed)
    outer["gate"], outer["robust"] = outer[gate], outer[robust]
    return outer[MODELS], details.reset_index().assign(chosen_gate=gate, chosen_robust=robust)


def diagnostics(train, y, scores):
    """Truncated Uno C and cumulative/dynamic AUC using training censor survival."""
    i,j,c = credits(y, scores, MODELS)
    t = y.PROGRESSDAY.to_numpy()
    g = censor_survival(train, t[i])
    for tau in (280,465):
        if train.PROGRESSDAY.max() <= tau or censor_survival(train,[tau])[0] <= 0:
            continue
        masks = {"uno":(t[i]<=tau) & (t[i]<t[j]),
                 "auc":(t[i]<=tau) & (t[j]>tau)}
        for metric, mask in masks.items():
            if not mask.any():
                continue
            power = 2 if metric=="uno" else 1
            for cap in (5,10,20,np.inf):
                w = np.minimum(cap, g[mask]**(-power))
                yield dict(metric=metric, day=tau, cap=cap, pairs=int(mask.sum()),
                           **dict(zip(MODELS,np.average(c[mask],axis=0,weights=w))))
