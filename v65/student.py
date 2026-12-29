"""A standalone quadratic risk score with train-only soft targets."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, ndtri
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from v63.inference import CLIN_BASE
from v63.panel import FitFoldScaler, MEAS_NO_QS
from v64.model import pairs

PANEL = CLIN_BASE + MEAS_NO_QS
# Hard comparable pairs, teacher scores, teacher ordering on close comparisons.
RECIPES = {"v65": (.50, .30, .20), "hard": (1., 0., 0.),
           "global_only": (.50, .50, 0.), "teacher_only": (0., 1., 0.)}
RIDGE = .015


def fit_transform(train):
    scaler = FitFoldScaler(PANEL, add_miss_flags=False).fit(train)
    st = scaler.state_
    cols = st["out_cols"]
    if not cols:
        raise ValueError("No usable predictors")
    return {"cols": cols, **{k: st[k].loc[cols].tolist() for k in ("med", "lo", "hi", "mu", "sd")}}


def transform(frame, st):
    x = frame.reindex(columns=st["cols"]).to_numpy(float)
    x = np.clip(np.where(np.isnan(x), st["med"], x), st["lo"], st["hi"])
    return np.clip((x-st["mu"])/st["sd"], -3, 3)


def score(frame, model):
    x = transform(frame, model["scaler"])
    out = (x @ model["linear"] + np.tanh(x) @ model["smooth"]
           + np.sum((x @ model["quadratic"])*x, axis=1))
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite student prediction")
    return pd.Series(out, index=frame.index)


def basis(x):
    """Main effects, saturating effects and symmetric quadratic interactions."""
    p = x.shape[1]
    i, j = np.triu_indices(p)
    multiplier = np.sqrt(.20*np.where(i == j, 1., 2.))/p
    return np.column_stack([x/np.sqrt(p), np.tanh(x)/np.sqrt(p),
                            x[:, i]*x[:, j]*multiplier])


def export(st, coef):
    p = len(st["cols"])
    i, j = np.triu_indices(p)
    q = np.zeros((p, p))
    q[i, j] = coef[2*p:]*np.sqrt(.20*np.where(i == j, 1., 2.))/p
    return dict(scaler=st, linear=(coef[:p]/np.sqrt(p)).tolist(),
                smooth=(coef[p:2*p]/np.sqrt(p)).tolist(), quadratic=((q+q.T)/2).tolist())


def close_pairs(x, y, groups):
    """A separate cross-fitted linear scorer defines uncertain pairs without teacher input."""
    left, right = [], []
    for group in np.unique(groups):
        tr, te = np.flatnonzero(groups != group), np.flatnonzero(groups == group)
        st = fit_transform(x.iloc[tr])
        a = transform(x.iloc[tr], st)
        b = transform(x.iloc[te], st)
        i, j = pairs(y.PROGRESSDAY.to_numpy()[tr], y.PROGRESS.to_numpy()[tr])
        # One linearized ridge step on the comparable-pair logistic objective.
        votes = np.bincount(i, minlength=len(tr)) - np.bincount(j, minlength=len(tr))
        beta = np.linalg.solve(a.T @ a + len(a)*np.eye(a.shape[1]), a.T @ votes)
        r = rankdata(b @ beta)
        u, v = np.triu_indices(len(te), 1)
        near = np.abs(r[u]-r[v]) < .1*len(te)
        left.append(te[u[near]])
        right.append(te[v[near]])
    return np.concatenate(left), np.concatenate(right)


def supervision(x, y, soft):
    if (not x.index.is_unique or not x.index.equals(y.index) or not x.index.equals(soft.index)
            or not y.PROGRESS.isin([0,1]).all() or not y.PROGRESSDAY.gt(99).all()
            or not soft.risk.between(0,1).all() or set(soft.group) != {0,1}):
        raise ValueError("Invalid student supervision")
    i, j = pairs(y.PROGRESSDAY.to_numpy(), y.PROGRESS.to_numpy())
    u, v = close_pairs(x, y, soft.group.to_numpy())
    if not len(u):
        raise ValueError("No close pairs")
    # Within-teacher-fold normal scores, capped for tail stability.
    by = soft.groupby("group").risk
    z = np.clip(ndtri(((by.rank()-.5)/by.transform("size")).to_numpy()), -2., 2.)
    return (i, j), .7*z, (u, v, expit(1.4*(z[u]-z[v])))


def loss_gradient(w, design, labels, weights):
    (i, j), target, (u, v, q) = labels
    hard, point, close = weights
    s = design @ w
    error = s-target
    loss = .5*point*np.mean(error**2)
    grad = point*error/len(s)
    for a, b, prob, mass in ((i, j, 1., hard), (u, v, q, close)):
        if mass:
            d = s[a]-s[b]
            loss += mass*np.mean(np.logaddexp(0., d)-prob*d)
            change = mass*(expit(d)-prob)/len(d)
            grad += np.bincount(a, change, len(s))-np.bincount(b, change, len(s))
    return loss + .5*RIDGE*(w @ w), design.T @ grad + RIDGE*w


def fit_students(x, y, soft, controls=True):
    with threadpool_limits(limits=1):
        st = fit_transform(x)
        design = basis(transform(x, st))
        labels = supervision(x, y, soft)
        models = {}
        for name, weights in RECIPES.items():
            if not controls and name != "v65":
                continue
            result = minimize(loss_gradient, np.zeros(design.shape[1]), method="L-BFGS-B",
                              args=(design, labels, weights), jac=True,
                              options={"ftol":1e-11, "gtol":1e-7, "maxiter":250})
            if not result.success or not np.isfinite(result.fun):
                raise RuntimeError(f"{name} optimization failed: {result.message}")
            models[name] = export(st, result.x)
    return models
