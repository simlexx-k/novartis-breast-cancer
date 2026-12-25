"""Ridge Cox ranking with a prespecified change in coefficients after day 365."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from v14 import design

VARY = ["grade3", "sites", "episodes", "log_ratio", "signals"]


def panel(p, history, ecog):
    if not p.index.equals(history.index):
        raise ValueError("Misaligned history")
    x = history[["episodes", "last_duration", "recency", "signals", "log_ratio", "sites"]].copy()
    x["grade3"] = p.HISTGRAD.map({1:0., 2:0., 3:1.})
    x["diagnosis"] = np.log1p((-p.STAGEINITDAY).clip(lower=0))
    ecog = ecog.loc[ecog.ECOGDAY.le(99)]
    x["performance"] = ecog.groupby(["USUBJID","ECOGDAY"]).ECOG.median().groupby(level=0).last()
    for col in ["AGEGROUP","RECSTATUS2","THERAPY1","THERAPY2","THERAPY3"]:
        if col in p:
            x[col] = p[col]
    return x


def risk_sets(y, x, vary, cut=365):
    # Each event day has a risk set of patients with observed time >= day.
    t = y.PROGRESSDAY.to_numpy(float)
    e = y.PROGRESS.to_numpy(int)
    if not np.isfinite(t).all() or np.any(t<=99) or not np.isin(e,[0,1]).all() or not e.sum():
        raise ValueError("Invalid follow-up")
    order = np.argsort(-t)
    for late in (False, True):
        cases = (e==1) & ((t>cut)==late)
        days, counts = np.unique(t[cases],return_counts=True)
        if not len(days):
            continue
        matrix = np.column_stack([x, x[:,vary]*float(late)])
        last = np.searchsorted(-t[order],-days,side="right")-1
        yield matrix[order],matrix[cases].sum(0),last,counts,days


def objective(w, sets, penalty):
    value, grad = .5*np.dot(penalty*w,w), penalty*w
    for x, events, last, counts, _ in sets:
        eta = x @ w
        shift = eta.max()
        exp = np.exp(eta-shift)
        denom = exp.cumsum()[last]
        value += counts @ (np.log(denom)+shift) - events @ w
        grad += (counts/denom) @ (x*exp[:,None]).cumsum(axis=0)[last] - events
    return value,grad


def estimate(y, train, query, dynamic, horizon=1095):
    if (not y.index.equals(train.index) or len(train.index.intersection(query.index))
            or list(train)!=list(query)):
        raise ValueError("Invalid training and query split")
    keep = train.std(ddof=0).gt(1e-8)
    cols = list(train.columns[keep])
    x,z = design(train[cols],query[cols])
    if x.shape[1]!=len(cols):
        raise ValueError("Degenerate design")
    varying = [i for i,c in enumerate(cols) if dynamic and c in VARY]
    sets = list(risk_sets(y,x,varying))
    penalty = np.r_[np.full(len(cols),20.),np.full(len(varying),80.)]
    if not len(penalty):
        return np.zeros(len(query))
    opt = minimize(objective,np.zeros(len(penalty)),args=(sets,penalty),jac=True,method="L-BFGS-B")
    if not opt.success:
        raise RuntimeError(opt.message)
    # Negative restricted mean time after day 99. Apply both regimes to every query.
    prev = 99.
    area = np.zeros(len(query))
    survival = np.ones(len(query))
    for a,_,last,d,days in sets:
        late = float(days[0]>365)
        zeta = np.column_stack([z,z[:,varying]*late]) @ opt.x
        jumps = d / np.exp(a @ opt.x).cumsum()[last]
        for day,jump in zip(days,jumps):
            if day>horizon:
                break
            area += (day-prev)*survival
            survival *= np.exp(-jump*np.exp(zeta))
            prev = day
    return -(area+(horizon-prev)*survival)
