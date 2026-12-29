"""Symmetric Newton trees for censored piecewise exponential regression."""
import numpy as np


def intervals(t, e, bins=6):
    cuts = np.unique(np.quantile(t[e == 1], np.arange(1, bins)/bins))
    return np.r_[0., cuts[cuts < t.max()]]


def exposure(t, starts):
    """Days at risk in each interval. The final rate extends indefinitely."""
    return np.maximum(0., np.minimum(t[:, None], np.r_[starts[1:], np.inf]) - starts)


def leaf_stats(g, h, trend):
    """Two scores, three entries of the negative Hessian and row count."""
    return np.column_stack((g.sum(1), g @ trend, h.sum(1), h @ trend,
                            h @ (trend**2), np.ones(len(g))))


def solve(stats, ridge):
    a, b, c, d, f, _ = np.moveaxis(stats, -1, 0)
    c, f = c + ridge, f + 4*ridge
    det = c*f - d*d
    x, y = (f*a - d*b)/det, (c*b - d*a)/det
    return a*x + b*y, np.stack((x, y), axis=-1)


def split_bank(X, Z, min_leaf):
    cols, thresholds = [], []
    for j, values in enumerate(X.T):
        unique = np.unique(values)
        if len(unique) <= 10:
            choices = unique[:-1]
        else:
            choices = np.unique(np.quantile(values, np.arange(.1, 1., .1)))
        cols.extend([j]*len(choices))
        thresholds.extend(choices)
    cols = np.asarray(cols, dtype=int)
    left = X[:, cols].T <= np.asarray(thresholds)[:, None]
    count = left.sum(1)
    keep = (count >= min_leaf) & (count <= len(X)-min_leaf)
    return (np.ascontiguousarray(left[keep], float),
            (Z[:, cols[keep]].T <= np.asarray(thresholds)[keep, None]).astype(int))


def symmetric_step(stats, left, query, ridge, min_leaf):
    """Greedy depth two. The second split must improve both-leaf total gain."""
    total = stats.sum(0)
    first = left @ stats
    parent_gain, _ = solve(total, ridge)
    children = np.stack((first, total-first), axis=1)
    gains, updates = solve(children, ridge)
    root = gains.sum(1).argmax()
    best = gains[root].sum()
    if best <= parent_gain:
        return np.zeros((len(stats), 2)), np.zeros((query.shape[1], 2))
    tr, te = 1-left[root].astype(int), 1-query[root]
    both = left @ (stats*left[root, :, None])
    leaves = np.stack((both, first[root]-both, first-both,
                       total-first[root]-first+both), axis=1)
    gains2, updates2 = solve(leaves, ridge)
    score = np.where(leaves[:, :, -1].min(1) >= min_leaf, gains2.sum(1), -np.inf)
    second = score.argmax()
    if score[second] > best:
        tr = 2*tr + 1-left[second].astype(int)
        te = 2*te + 1-query[second]
        weights = updates2[second]
    else:
        weights = updates[root]
    return weights[tr], weights[te]


def tree_risk(X, Z, t, e, grid, *, varying=True, seed=64, rounds=100):
    """Jointly boost a constant and a time-dependent log hazard effect."""
    times, mass = grid
    starts = intervals(t, e)
    at_risk = exposure(t, starts)
    events = np.zeros_like(at_risk)
    events[np.arange(len(t)), np.searchsorted(starts, t, side="left")-1] = e
    # A weak prior stabilizes short intervals with few observed events.
    base = (events.sum(0) + .5)/(at_risk.sum(0) + .5*t.sum()/e.sum())
    trend = np.linspace(-1, 1, len(starts)) if varying and len(starts)>1 else np.zeros(len(starts))
    basis = np.vstack([np.ones_like(trend), trend])
    min_leaf = max(12, len(t)//32)
    left, query = split_bank(X, Z, min_leaf)
    rng = np.random.default_rng(seed)
    fit = np.zeros((len(t), 2))
    pred = np.zeros((len(Z), 2))
    for _ in range(rounds):
        if not len(left):
            break
        h = at_risk * base * np.exp(fit @ basis)
        stats = leaf_stats(events-h, h, trend)
        sample = rng.choice(len(left), max(1, int(.55*len(left))), replace=False)
        dfit, dpred = symmetric_step(stats, left[sample], query[sample], 14., min_leaf)
        fit += .055 * np.clip(dfit, -1, 1)
        pred += .055 * np.clip(dpred, -1, 1)
    rates = base * np.exp(pred @ basis)
    return -np.expm1(-rates @ exposure(times, starts).T) @ mass
