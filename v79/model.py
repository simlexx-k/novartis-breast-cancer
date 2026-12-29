"""Single pairwise ranking with a smooth worst-period loss."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from v77.model import clinical77
from v78.model import graph78, scale78


def panel79(base, tabs):
    """The V77 clinical panel, with explicit date checks for all observation tables."""
    for table, fields in (("VS", ("VSTESTDAY",)), ("ECOG", ("ECOGDAY",)), ("ECG", ("ECGDAY",)),
                          ("QS1", ("QSDAY",)), ("QS2", ("QSDAY",)),
                          ("PriorMED", ("PTMEDSTARTDAY", "PTMEDENDDAY")),
                          ("PriorRAD", ("RADIOSTARTDAY", "RADIOENDDAY")),
                          ("PriorSUR", ("SURGERYDAY",))):
        if tabs[table][list(fields)].gt(99).any().any():
            raise ValueError("Post-landmark input")
    return clinical77(base, tabs).replace([np.inf, -np.inf], np.nan)


def moments79(x, edges):
    """Sufficient statistics of the mean squared error of a unit pair margin."""
    wins, losses = edges.sum(axis=1), edges.sum(axis=0)
    n = wins.sum()
    if not n:
        raise ValueError("Empty pair block")
    cross = x.T @ edges @ x
    gram = x.T @ ((wins + losses)[:, None] * x) - cross - cross.T
    return gram / n, x.T @ (wins - losses) / n


def blocks79(x, labels):
    edges, days = graph78(labels)
    period = np.searchsorted([365, 730], days)
    blocks = [moments79(x, edges)]
    for k in range(3):
        part = edges * (period[:, None] == k)
        if np.count_nonzero(part.any(axis=1)) >= 15:
            blocks.append(moments79(x, part))
    return tuple(np.stack(parts) for parts in zip(*blocks))


def objective79(beta, gram, direction, strength=.7):
    """Half pooled, half smooth maximum across adequately supported periods."""
    fitted = gram @ beta
    error = 1. + (fitted - 2.*direction) @ beta
    temp = .05
    weights = np.zeros(len(error))
    weights[0] = 1.
    value = error[0]
    if len(error) > 1:
        scaled = error[1:] / temp
        worst = temp * (logsumexp(scaled) - np.log(len(scaled)))
        weights[0] = .5
        weights[1:] = .5 * softmax(scaled)
        value = .5 * (value + worst)
    return value + strength * (beta @ beta), 2. * (weights @ (fitted - direction) + strength * beta)


def fit79(x, labels, strength=.7):
    gram, direction = blocks79(x, labels)
    pooled = np.linalg.solve(gram[0] + strength*np.eye(x.shape[1]), direction[0])
    result = minimize(objective79, pooled, args=(gram, direction, strength), method="L-BFGS-B",
                      jac=True, options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 300})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x, pooled


def predict79(train, labels, query, *, adapt=True):
    if (not train.index.equals(labels.index) or not len(query)
            or not train.index.is_unique or not query.index.is_unique
            or train.index.hasnans or query.index.hasnans or len(train.index.intersection(query.index))
            or not train.columns.equals(query.columns) or not train.columns.is_unique
            or {"USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY"}.intersection(train.columns)):
        raise ValueError("Invalid feature layout or patient alignment")
    x, z, _ = scale78(train, query, adapt)
    balanced, pooled = fit79(x, labels)
    scores = np.column_stack([z @ balanced, z @ pooled])
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite risk")
    return scores[:, 0], scores[:, 1]
