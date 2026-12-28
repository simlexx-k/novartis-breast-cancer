"""V61 source-only temporal experts and fixed rank refinements."""
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from v51 import model as ranker
from v52.model import pav
from v54 import model as incumbent
from v55 import encoding, model as marginal
from v59 import __main__ as fixed

HORIZONS = (180., 365., 730.)
L2 = .003
POOL = (1/3, 1/3, 1/3)
LATE = (.2, .3, .5)
BASE = 'v54_primary'
REFERENCE = 'v59_fixed'
PRIMARY = 'v61_temporal_bounded'
HEADS = ['temporal_early', 'temporal_medium', 'temporal_late']
NAMES = [BASE, 'v55_marginal', 'linear_fusion', REFERENCE, *HEADS,
         'temporal_conditional_late', 'temporal_pooled', 'temporal_late_weighted',
         'v61_temporal_linear', 'v61_late_bounded', PRIMARY]


def temporal_fit(x, q, t, e):
    """IPCW logistic fits on one cross-fitted V55 design. Only source labels enter."""
    if encoding.HORIZONS != HORIZONS:
        raise ValueError('V55 horizon grid changed')
    w, y, supported = encoding.ipcw_targets(t, e)
    if tuple(supported) != HORIZONS:
        raise ValueError(f'All V61 source horizons required, supported {supported}')
    predictions, report = [], []
    for k, day in enumerate(HORIZONS):
        keep = w[:, k] > 0
        weights, status = w[keep, k], y[keep, k]
        # sklearn minimizes weighted sum loss + ||beta||^2 / (2*C).
        # Set C for a fixed penalty on mean loss across different risk sets.
        clf = LogisticRegression(C=1 / (L2 * weights.sum()), solver='lbfgs',
                                 max_iter=500, tol=1e-8)
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            clf.fit(x[keep], status, sample_weight=weights)
        predictions.append(clf.predict_proba(q)[:, 1])
        report.append(dict(horizon=int(day), cases=int(status.sum()),
                           controls=int((status == 0).sum()), unknown=int((~keep).sum()),
                           effective_n=float(weights.sum()**2 / (weights @ weights)),
                           iterations=int(clf.n_iter_.max())))
    raw = np.column_stack(predictions)
    if not np.isfinite(raw).all():
        raise ValueError('Nonfinite temporal prediction')
    # Project only across horizons of the same patient, before pooling.
    return pav(raw), report


def fuse(base, expert, curve):
    """The V55 expert enters the V59 controls only. No labels or gate in fusion."""
    curve = np.asarray(curve, float)
    if (curve.shape != (len(base), len(HORIZONS)) or not np.isfinite(curve).all()
            or (curve < 0).any() or (curve > 1).any() or (np.diff(curve, axis=1) < 0).any()):
        raise ValueError('Invalid cumulative risks')
    # Use exactly the V59 average-tie ranks and fixed correction in all three arms.
    controls = fixed.fuse(base, expert)
    pooled = fixed.fuse(base, curve @ POOL)
    weighted = fixed.fuse(base, curve @ LATE)
    # A cumulative 730-day probability also contains early events. Isolate the
    # later interval descriptively, without selecting patients by their outcomes.
    middle, end = curve[:, 1], curve[:, 2]
    conditional = np.divide(end - middle, 1 - middle, out=np.zeros_like(end), where=middle < 1)
    return np.column_stack([controls, curve, conditional, pooled[:, 1], weighted[:, 1],
                            pooled[:, 2], weighted[:, 3], pooled[:, 3]])


def fit_outer(original, cohort, fields, source, query, seed):
    heads, _, info = incumbent.fit_outer(original, cohort, source, query, seed)
    if not info['rank_converged'] or not heads.index.equals(query):
        raise ValueError('Invalid V54 refit')
    base = incumbent.blend(heads)[incumbent.PRIMARY]

    # Follow V55.fit_outer exactly for its primary, sharing the final design
    # with the three new fits. The nested search re-encodes every inner split.
    selected, search, _ = marginal.tune(cohort, fields, source, seed)
    views, crossfit, support = marginal.design(cohort, fields, source, query, seed + 100)
    x, q = views[marginal.PRIMARY]
    t, e = encoding.labels(cohort, source)
    penalty = selected[marginal.PRIMARY]
    beta, fit = ranker.fit(x, ranker.ranking_context(t, e), penalty)
    if not fit['converged'] or not all(row['converged'] for row in search):
        raise ValueError('Invalid V55 refit')

    curve, report = temporal_fit(x, q, t, e)
    values = fuse(base, q @ beta, curve)
    for row in report:
        row.update(v55_l2=float(penalty), v54_rank_l2=info['l2'], v54_stage=info['stage'],
                   features=x.shape[1], hierarchical=support['hierarchical'],
                   min_encoding_horizons=min(r['horizons'] for r in crossfit))
    return pd.DataFrame(values, index=query, columns=NAMES), report
