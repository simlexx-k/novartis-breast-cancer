"""Fit conditional Cox models, then integrate the probability of earlier progression."""
import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold

from v74.model import FEATURES, matrices


V75_CUTS = (365, 730)
V75_SHARES = (.25, .5, 1.)


def cox_fit(x, time, event, penalty=.5):
    """Ridge Breslow fit on one risk population. Return the unique event times."""
    order = np.argsort(-time, kind="stable")
    x, time, event = x[order], time[order], event[order]
    cases = np.flatnonzero(event)
    if not len(cases):
        return np.zeros(x.shape[1]), np.array([]), np.array([])
    dates, counts = np.unique(time[cases], return_counts=True)
    last = np.searchsorted(-time, -dates, side="right") - 1
    observed = x[cases].mean(axis=0)

    def loss(beta):
        eta = x @ beta
        shift = eta.max()
        rel = np.exp(eta - shift)
        denom = rel.cumsum()[last]
        expected = np.cumsum(x * rel[:, None], axis=0)[last] / denom[:, None]
        value = counts @ (np.log(denom) + shift) / len(cases) - observed @ beta
        grad = counts @ expected / len(cases) - observed
        return value + .5 * penalty * (beta @ beta), grad + penalty * beta

    result = minimize(loss, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(result.message)
    return result.x, dates, counts


def period_fits(x, time, event):
    """Patients censored or progressing on a boundary never enter the next period."""
    pooled, _, _ = cox_fit(x, time, event)
    fits = []
    for left, right in zip((0, *V75_CUTS), (*V75_CUTS, np.inf)):
        at_risk = time > left
        t = time[at_risk]
        observed = event[at_risk] & (t <= right)
        beta, dates, count = cox_fit(x[at_risk], np.minimum(t, right), observed)
        fits.append((beta, dates, count))
    return pooled, fits


def survival_curve(x, z, time, pooled, fits, share):
    """Recalibrate each baseline hazard after shrinking its log risk toward pooled Cox."""
    jumps = []
    order = np.argsort(-time, kind="stable")
    for beta, dates, count in fits:
        if not len(dates):
            continue
        coef = pooled + share * (beta - pooled)
        denom = np.exp(x[order] @ coef).cumsum()
        last = np.searchsorted(-time[order], -dates, side="right") - 1
        baseline = count / denom[last]
        jumps.append(np.exp(z @ coef)[:, None] * baseline)
    return np.exp(-np.cumsum(np.column_stack(jumps), axis=1))


def censor_before(time, event, dates):
    """Training censoring survival just before each event date, events first on ties."""
    days, ix, n = np.unique(time, return_inverse=True, return_counts=True)
    d = np.bincount(ix[event], minlength=len(days))
    at_risk = n[::-1].cumsum()[::-1] - d
    cens = np.divide(n-d, at_risk, out=np.zeros(len(days)), where=at_risk > 0)
    return np.r_[1., np.cumprod(1. - cens)][np.searchsorted(days, dates)]


def earlier_score(survival, reference, visibility):
    """Expected signed comparable-pair credit against the mean training curve."""
    ref_mass = -np.diff(reference, prepend=1.)
    mass = -np.diff(survival, axis=1, prepend=1.)
    return mass @ (reference * visibility) - survival @ (ref_mass * visibility)


def candidates(train, labels, target):
    if (not train.index.equals(labels.index) or not train.index.is_unique or not target.index.is_unique
            or train.index.intersection(target.index).size or not len(target)
            or tuple(train) != FEATURES or tuple(target) != FEATURES):
        raise ValueError("Invalid feature layout or patient alignment")
    time = labels.PROGRESSDAY.to_numpy(float) - 99.
    e = labels.PROGRESS.to_numpy()
    if (not np.isfinite(time).all() or np.any(time <= 0) or not np.isin(e, [0, 1]).all()
            or not e.any()):
        raise ValueError("Invalid follow-up")
    event = e.astype(bool)
    x, z = (a.numpy().astype(float) for a in matrices(train, target))
    pooled, fits = period_fits(x, time, event)
    dates = np.concatenate([f[1] for f in fits])
    visibility = censor_before(time, event, dates)**2
    scores = {"pooled": z @ pooled, "early": z @ fits[0][0],
              "second": z @ fits[1][0], "later": z @ fits[2][0]}
    for share in V75_SHARES:
        curve = survival_curve(x, np.vstack([x, z]), time, pooled, fits, share)
        scores[share] = earlier_score(curve[len(x):], curve[:len(x)].mean(axis=0), visibility)
    if not np.isfinite(np.stack(list(scores.values()))).all():
        raise ValueError("Nonfinite conditional risk")
    return scores


def selection_metric(y, scores):
    """Balance overall concordance with concordance after the first year."""
    time = y.PROGRESSDAY.to_numpy() - 99
    event = y.PROGRESS.to_numpy()
    cases = np.flatnonzero(event)
    u, j = np.where((time[cases, None] < time) |
                    ((time[cases, None] == time) & (event == 0)))
    i = cases[u]
    if not len(i):
        raise ValueError("No comparable pairs")
    pred = np.stack([scores[k] for k in V75_SHARES])
    credit = .5 + .5 * np.sign(pred[:, i] - pred[:, j])
    late = time[i] > V75_CUTS[0]
    overall = credit.mean(axis=1)
    return .5*(overall + credit[:, late].mean(axis=1)) if late.any() else overall


def v75_predict(train, labels, target):
    if not train.index.equals(labels.index):
        raise ValueError("Misaligned survival labels")
    metrics = []
    cv = StratifiedKFold(3, shuffle=True, random_state=7501)
    for fit, held in cv.split(train, labels.PROGRESS):
        preds = candidates(train.iloc[fit], labels.iloc[fit], train.iloc[held])
        metrics.append(selection_metric(labels.iloc[held], preds))
    choice = V75_SHARES[np.argmax(np.mean(metrics, axis=0))]
    return candidates(train, labels, target), choice
