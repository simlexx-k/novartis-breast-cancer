"""Rank-only V71 inference shared by the local replay and Kaggle."""
import numpy as np
from scipy.stats import rankdata


def _vector(x, n):
    a = np.asarray(x, float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError("Expected one finite score per patient")
    return a


def registry_teacher(votes):
    """Apply V20's compact / broad allocation to V70's own fitted votes."""
    compact = votes["Study model"]
    n = len(compact)
    a, b = (_vector(x, n) for x in (compact, votes["M"]))
    # Half-integer average ranks and integer coefficients preserve exact ties.
    return rankdata(54 * rankdata(a) + 46 * rankdata(b))


def restricted_rank(anchor, teacher, budget=.08):
    """Move toward teacher subject to a hard limit on changed pair orders.

    Count any tie made or broken as a change. Along this line each pair
    crosses at most once. Integer half-ranks and dyadic weights keep ties
    exact. Membership of the comparable set is unknown at inference.
    """
    n = len(anchor)
    a = rankdata(_vector(anchor, n))
    b = rankdata(_vector(teacher, n))
    if not 0 <= budget <= 1 or not n:
        raise ValueError("Invalid budget or empty study")
    i, j = np.triu_indices(n, 1)
    sign = np.sign(a[i] - a[j])
    limit = int(budget * len(i))

    def allowed(score):
        return np.count_nonzero(np.sign(score[i] - score[j]) != sign) <= limit

    if allowed(b):
        return b / n
    lo, hi = 0., 1.
    for _ in range(20):
        w = (lo + hi) / 2
        if allowed(a + w*(b-a)):
            lo = w
        else:
            hi = w
    return rankdata(a + lo*(b-a)) / n


def v71_rank(anchor, votes, study):
    if study == "trial":
        return _vector(anchor, len(anchor)).copy()
    if study != "registry":
        raise ValueError("Unknown study")
    return restricted_rank(anchor, registry_teacher(votes))
