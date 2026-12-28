"""One risk function trained jointly on risk sets and comparable pairs."""
import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import expit

from .panel import LANDMARK

# Per-block scale before squaring the shared kernel. Context stays additive.
MASS = dict(disease=.28, baseline=.22, history=.19, status=.16, measures=.10, context=.05)
INTERACTION = .20
L2 = .006


def design(x, q):
    """Learn category vocabulary, location, scale and support on the fit partition."""
    if (not x.index.is_unique or not q.index.is_unique or len(x.index.intersection(q.index))
            or x.index.hasnans or q.index.hasnans or not x.columns.is_unique
            or not q.columns.is_unique or x.empty or q.empty):
        raise ValueError('Invalid or overlapping design rows')
    q = q.reindex(columns=x.columns)
    shared, context, widths = [], [], {}
    for group, weight in MASS.items():
        columns = []
        for key in x[group]:
            a = x[group, key].to_numpy(float)
            b = q[group, key].to_numpy(float)
            valid = np.isfinite(a)
            obs = a[valid]
            if len(obs) < 12:
                continue
            if key.startswith('cat_'):
                levels, counts = np.unique(obs, return_counts=True)
                keep = levels[counts >= 5]
                if len(keep) < 2:
                    continue
                values = np.concatenate([a, b])
                known = np.isin(values, keep)
                for level in (keep[1:] if len(keep) == 2 else keep):
                    rate = (obs[np.isin(obs, keep)] == level).mean()
                    sd = max(.2, np.sqrt(rate*(1-rate)))
                    columns.append(np.where(known, ((values == level) - rate) / sd, 0.))
            else:
                if np.ptp(obs) < 1e-9:
                    continue
                low, high = np.quantile(obs, [.01, .99])
                if low == high:
                    continue
                ref = np.clip(obs, low, high)
                sd = max(ref.std(), .2 if np.all(np.isin(obs, [0., 1.])) else 1e-8)
                values = np.concatenate([a, b])
                z = (np.clip(values, low, high) - ref.mean()) / sd
                columns.append(np.where(np.isfinite(values), z, 0.))
        widths[group] = len(columns)
        if columns:
            block = np.clip(np.column_stack(columns), -3.5, 3.5)
            block *= np.sqrt(weight / len(columns))
            (context if group == 'context' else shared).append(block)
    if not shared:
        raise ValueError('No shared predictors supported')
    common = np.column_stack(shared)
    extra = np.column_stack(context) if context else np.empty((len(common), 0))
    return common, extra, widths


def comparable(t, e):
    """Earlier observed event gets higher risk. Event/censor ties count."""
    i, j = np.nonzero((e[:, None] == 1) & ((t[:, None] < t) |
                         ((t[:, None] == t) & (e == 0))))
    if not len(i):
        raise ValueError('No comparable pairs')
    return i, j


def loss_function(t, e):
    """Return the joint loss and its derivative w.r.t. patient log risks.

    Descending time puts the whole risk set before the end of each tied
    block. Efron removes a fraction of just the tied event mass at each step.
    """
    t, e = np.asarray(t, float), np.asarray(e)
    if (t.ndim != 1 or t.shape != e.shape or not np.isfinite(t).all()
            or (t <= 0).any() or not np.isin(e, [0, 1]).all()):
        raise ValueError('Invalid residual survival labels')
    i, j = comparable(t, e)
    e = e.astype(float)
    _, group = np.unique(-t, return_inverse=True)
    count = np.bincount(group, weights=e).astype(int)
    step = np.repeat(np.arange(len(count)), count)
    fraction = (np.arange(len(step)) - (np.cumsum(count) - count)[step]) / count[step]

    def loss(scores):
        # Shift log risks for stability. Both losses are translation invariant.
        s = scores - scores.max()
        rate = np.exp(s)
        at_risk = np.cumsum(np.bincount(group, weights=rate))
        failures = np.bincount(group, weights=rate * e)
        denominator = at_risk[step] - fraction * failures[step]
        if (denominator <= 0).any():
            raise FloatingPointError('Invalid Efron denominator')
        cox = (np.log(denominator).sum() - e @ s) / len(step)
        inv = np.bincount(step, weights=1 / denominator, minlength=len(count))
        remove = np.bincount(step, weights=fraction / denominator, minlength=len(count))
        exposure = np.cumsum(inv[::-1])[::-1][group] - e * remove[group]
        g_cox = (rate * exposure - e) / len(step)

        diff = s[j] - s[i]
        pair = np.logaddexp(0., diff).mean()
        penalty = expit(diff) / len(i)
        g_pair = (np.bincount(j, weights=penalty, minlength=len(e))
                  - np.bincount(i, weights=penalty, minlength=len(e)))
        return .5 * (cox + pair), .5 * (g_cox + g_pair)
    return loss


def predict(x, y, q):
    """Return registry and shared-only scores from one fitted coefficient vector."""
    if not x.index.equals(y.index):
        raise ValueError('Misaligned training labels')
    n = len(x)
    shared, extra, widths = design(x, q)
    kernel = shared @ shared[:n].T
    kernel += INTERACTION * kernel**2
    context = extra @ extra[:n].T
    gram = kernel[:n] + context[:n]
    # Factor the Gram matrix once to optimize in Euclidean coordinates.
    basis = np.linalg.cholesky(gram + 1e-8 * np.eye(n))
    loss = loss_function(y.PROGRESSDAY.to_numpy(float) - LANDMARK, y.PROGRESS.to_numpy())

    def objective(coef):
        value, grad = loss(basis @ coef)
        return value + .5 * L2 * (coef @ coef), basis.T @ grad + L2 * coef

    initial = np.zeros(n)
    fit = minimize(objective, initial, method='L-BFGS-B', jac=True,
                   options={'maxiter': 200, 'ftol': 1e-11, 'gtol': 1e-7})
    if (not fit.success or not np.isfinite(fit.x).all() or not np.isfinite(fit.fun)
            or fit.fun > objective(initial)[0] + 1e-10):
        raise RuntimeError(f'V62 fit failed: {fit.message}')
    beta = solve_triangular(basis.T, fit.x)
    common = kernel[n:] @ beta
    result = pd.DataFrame({'registry': common + context[n:] @ beta,
                           'shared': common}, index=q.index)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError('Nonfinite risk')
    return result, dict(iterations=int(fit.nit), **widths)
