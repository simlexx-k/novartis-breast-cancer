"""Bootstrap oblique survival trees for day-99 risk ranking.

Inspired by Jaeger et al. https://pmc.ncbi.nlm.nih.gov/articles/PMC11343578/
The split direction uses a regularized Cox step. Leaves estimate restricted
mean survival through three years, with shorter times giving higher risk.
"""
import numpy as np
import pandas as pd

from features import ID


def treatment_history(prior, index):
    """Summarize course-level evidence without labeling missing responses."""
    if not index.is_unique or not prior[ID].isin(index).all():
        raise ValueError("Expected one matching patient per treatment record")
    start, end = prior.PTMEDSTARTDAY, prior.PTMEDENDDAY
    if (start > 99).any() or (end > 99).any():
        raise ValueError("Post-landmark treatment information")
    # The public V1 features use reason 1 and response 4 as progression proxies.
    # A recorded end after baseline is allowed if it is known by day 99.
    signal = prior.PTMEDREAS.eq(1) | prior.PTMEDBRESP.eq(4)
    known = prior.PTMEDREAS.notna() | prior.PTMEDBRESP.notna()
    duration = (end-start).where(end >= start)
    gap = 99-end
    recent = 1 / (1 + gap/365)
    by = prior[ID]
    last = end.eq(end.groupby(by).transform("max"))
    def maximum(series):
        return series.groupby(by).max().reindex(index)
    def count(mask):
        return mask.groupby(by).sum().reindex(index, fill_value=0)
    n = count(signal)
    return pd.DataFrame({
        "hx_recent_signal": maximum(recent.where(signal)).fillna(0.),
        "hx_recent_other": maximum(recent.where(known & ~signal)).fillna(0.),
        "hx_last_signal": count(last & signal).gt(0).astype(float),
        "hx_signal_fraction": n / count(known).replace(0, np.nan),
        "hx_repeat_signal": n.gt(1).astype(float),
        "hx_short_signal": maximum((recent / (1 + duration/180)).where(signal)).fillna(0.),
        "hx_last_duration": maximum(np.log1p(duration).where(last)),
        "hx_class_count": prior.PTMEDNAM.groupby(by).nunique().reindex(index, fill_value=0),
        "hx_setting_count": prior.PTMEDSET.groupby(by).nunique().reindex(index, fill_value=0),
        "hx_recent_starts": count(start.ge(-365)),
    }, index=index, dtype=float)


def risk_sets(time, event):
    """Inputs sorted by descending follow-up. Include same-day censorings at risk."""
    ends = np.flatnonzero(np.r_[time[1:] != time[:-1], True])
    deaths = np.diff(np.r_[0, event.cumsum()[ends]])
    observed = deaths > 0
    return ends[observed], deaths[observed]


def cox_step(x, event, ends, deaths):
    # Score and negative Hessian at beta=0, aggregating Breslow ties.
    at_risk = ends + 1
    mean = x.cumsum(axis=0)[ends] / at_risk[:, None]
    increments = np.zeros(len(x))
    increments[ends] = deaths / at_risk
    exposure = increments[::-1].cumsum()[::-1]
    info = x.T @ (exposure[:, None]*x) - mean.T @ (deaths[:, None]*mean)
    info.flat[::len(info)+1] += .25 * deaths.sum()
    return np.linalg.solve(info, x.T @ (event-exposure))


def logrank(left, event, ends, deaths):
    """Squared two-sample log-rank statistics for columns of split indicators."""
    total = (ends+1)[:, None]
    fraction = left.cumsum(axis=0)[ends] / total
    d = deaths[:, None]
    observed = event @ left
    variance = (fraction*(1-fraction)*d*(total-d)/np.maximum(total-1, 1)).sum(axis=0)
    u = observed - deaths @ fraction
    return np.divide(u*u, variance, out=np.zeros_like(variance), where=variance > 0)


def leaf_risk(time, ends, deaths, horizon=1095.):
    """Negative integral of the product-limit curve in days after day 99."""
    times = time[ends]
    keep = times < horizon
    survival = np.cumprod(1 - deaths[keep][::-1] / (ends[keep][::-1]+1))
    return -np.r_[1., survival] @ np.diff(np.r_[0., times[keep][::-1], horizon])


def forest_risk(x, time, event, query, trees=128, seed=1701):
    """Fit bootstrap trees transiently and return their mean negative RMST."""
    x, time, event, query = map(lambda a: np.asarray(a, float), (x, time, event, query))
    if (x.ndim != 2 or query.ndim != 2 or x.shape[1] != query.shape[1] or x.shape[1] < 2
            or time.shape != (len(x),) or event.shape != time.shape or not len(x)
            or not all(np.isfinite(a).all() for a in (x, time, event, query))
            or np.any(time <= 0) or not np.isin(event, [0, 1]).all() or trees < 1):
        raise ValueError("Invalid forest inputs")
    out = np.zeros(len(query))
    rng = np.random.default_rng(seed)
    m = min(10, x.shape[1])

    def visit(rows, targets, depth):
        # Even empty query branches must consume the same training randomness.
        t, e = time[rows], event[rows]
        ends, d = risk_sets(t, e)
        if depth < 5 and len(rows) >= 80 and d.sum() >= 32:
            cols = rng.choice(x.shape[1], m, replace=False)
            a = x[np.ix_(rows, cols)]
            beta = cox_step(a, e, ends, d)
            z = a @ beta
            cuts = np.sort(z)[(np.arange(2, 9)*len(z))//10]
            left = z[:, None] < cuts
            size, events = left.sum(axis=0), e @ left
            ok = (size >= 35) & (size <= len(rows)-35) & (events >= 12) & (events <= d.sum()-12)
            stat = np.where(ok, logrank(left, e, ends, d), 0)
            k = stat.argmax()
            if stat[k] > 0:
                route = query[np.ix_(targets, cols)] @ beta < cuts[k]
                visit(rows[left[:, k]], targets[route], depth+1)
                visit(rows[~left[:, k]], targets[~route], depth+1)
                return
        out[targets] += leaf_risk(t, ends, d)

    for tree_seed in rng.integers(0, 2**32, trees):
        rng = np.random.default_rng(tree_seed)
        ids = rng.integers(len(x), size=len(x))
        visit(ids[np.argsort(-time[ids], kind="stable")], np.arange(len(query)), 0)
    return out/trees
