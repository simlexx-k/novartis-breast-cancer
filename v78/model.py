"""Transfer observed pair orderings through a soft match between two cohorts."""
import numpy as np
from scipy.spatial.distance import cdist

from v74.model import FEATURES


def scale78(train, query, adapt):
    """Estimate support from training. Shrink features that change at inference."""
    low, high = train.quantile(.01), train.quantile(.99)
    clipped = train.clip(low, high, axis=1)
    mean, sd = clipped.mean(), clipped.std()
    sd = sd.where((sd > 1e-8) & (train.count() >= 15))
    x = ((clipped - mean) / sd).clip(-3, 3)
    z = ((query.clip(low, high, axis=1) - mean) / sd).clip(-3, 3)
    reliability = sd.notna().astype(float)
    if adapt and len(z) >= 30:
        def ratio(a, b):
            return np.minimum(a, b) / np.maximum(a, b).replace(0, np.nan)
        availability = ratio(x.notna().mean(), z.notna().mean())
        spread = ratio(x.std(), z.std())
        gap = (x.mean() - z.mean())**2
        reliability = (availability * spread / (1 + gap)).fillna(0)
    scale = np.sqrt(reliability.to_numpy())
    return x.fillna(0).to_numpy() * scale, z.fillna(0).to_numpy() * scale, reliability


def graph78(labels):
    """A[i,j] is one when i progressed before j was last known at risk."""
    t = labels.PROGRESSDAY.to_numpy(float)
    e = labels.PROGRESS.to_numpy(float)
    if not np.isfinite(t).all() or (t <= 99).any() or not np.isin(e, [0, 1]).all():
        raise ValueError("Invalid follow-up")
    edge = (e[:, None] == 1) & ((t[:, None] < t) | ((t[:, None] == t) & (e == 0)))
    if not edge.any():
        raise ValueError("No comparable survival pairs")
    return edge.astype(float), t - 99


def projection78(x, edges):
    """Ridge fit to unit differences along observed edges, without a pair design matrix."""
    wins, losses = edges.sum(axis=1), edges.sum(axis=0)
    gram = x.T @ ((wins + losses)[:, None] * x)
    cross = x.T @ edges @ x
    gram -= cross + cross.T
    gram += max(1., .7 * wins.sum()) * np.eye(x.shape[1])
    return np.linalg.solve(gram, x.T @ (wins - losses))


def match78(cost, balance=True):
    """Unit row masses and a soft penalty on concentrated registry weights."""
    kernel = np.exp(-np.minimum(cost, 50.))
    m, n = kernel.shape
    v = np.ones(n)
    if balance:
        # KL penalty on column mass with the same scale as the entropy penalty.
        for _ in range(50):
            u = 1. / (kernel @ v)
            new = np.sqrt((m/n) / (kernel.T @ u))
            if np.max(np.abs(new/v - 1.)) < 1e-9:
                v = new
                break
            v = new
    weights = kernel * v
    return weights / weights.sum(axis=1, keepdims=True)


def transfer78(weights, edges):
    """Mean signed win probability against the other query patients, given comparability."""
    wins = (weights @ edges) @ weights.T
    total = wins + wins.T
    margin = np.divide(wins - wins.T, total, out=np.zeros_like(wins), where=total > 1e-12)
    return margin.sum(axis=1) / max(len(weights)-1, 1)


def predict78(train, labels, query, *, adapt=True, balance=True):
    if (not train.index.equals(labels.index) or not len(query) or not train.index.is_unique
            or not query.index.is_unique or train.index.hasnans or query.index.hasnans
            or len(train.index.intersection(query.index))
            or tuple(train) != FEATURES or tuple(query) != FEATURES):
        raise ValueError("Invalid panel or patient alignment")
    edges, days = graph78(labels)
    x, z, reliability = scale78(train, query, adapt)
    # The two period-specific projections define similarity, never final votes.
    early = edges * (days[:, None] <= 365)
    axes = np.column_stack([projection78(x, a) for a in (edges, early, edges-early)])
    a, b = x @ axes, z @ axes
    scale = np.array([1., .5, .5]) / np.maximum(a.std(0), .05)
    cost = .5 * cdist(b * scale, a * scale, "sqeuclidean")
    cost += .5 * cdist(z, x, "sqeuclidean") / max(1., reliability.sum())
    weights = match78(cost, balance)
    score = transfer78(weights, edges)
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite score")
    return score, b[:, 0], reliability, 1. / np.square(weights).sum(axis=1)
