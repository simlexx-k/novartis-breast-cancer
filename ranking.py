"""Clinical ranking candidates for the day-99 risk set."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import xgboost as xgb


def clinical_panel(x, recency=True):
    """Summarize clinical status and recency without visit counts or calendar schedules."""
    fields = [
        "AGEGROUP", "HISTGRAD", "initial_iv", "RECSTATUS2", "met_sites",
        *[f"METALOC{k}" for k in range(1, 7)], "THERAPY1", "THERAPY2",
        "ECOG_mean", "ECOG_last", "weight_pct", "bmi", "SYSBP_mean", "HRTRATE_mean",
        "RRINTERV_mean", "QTINTERV_change", "PTMEDREAS_1", "PriorMED_count",
        "SAECOUNT", "CTCCOUNT", "action_1", "action_2",
    ]
    out = x[fields].copy()
    if not recency:
        return out
    # Decay by half every two years. Distinguish no recorded course from a missing date.
    for prefix, date in [("PriorMED", "start_max"), ("PriorMED", "end"),
                         ("PriorRAD", "start_max"), ("PriorSUR", "start_max")]:
        days = (-x[f"{prefix}_{date}"]).clip(lower=0)
        out[f"{prefix}_{date}_recent"] = np.exp2(-days / 730).where(x[prefix + "_count"] > 0, 0)
    out["duration"] = np.log1p(x.PriorMED_max_duration)
    out["recent_diagnosis"] = np.exp2(x.STAGEINITDAY.clip(upper=0) / 730)
    out["prior_diagnosis"] = out.recent_diagnosis * (1 - x.initial_iv)
    return out


def scale_panel(train, valid):
    """Apply training medians, limit outliers and shrink rare indicators."""
    median = train.median().fillna(0)
    lower, upper = train.quantile(.01), train.quantile(.99)
    a = train.fillna(median).clip(lower, upper, axis=1)
    b = valid.fillna(median).clip(lower, upper, axis=1)
    center, scale = a.mean(), a.std().clip(lower=.30)
    return ((a - center) / scale).to_numpy(), ((b - center) / scale).to_numpy()


def comparable_pairs(time, event):
    """Orient each usable pair so the earlier observed progression is first."""
    return np.nonzero((event[:, None] == 1) & (
        (time[:, None] < time) | ((time[:, None] == time) & (event == 0))))


def pair_risk(a, b, time, event, penalty=.25, quadratic=False):
    # Compute one score per patient, then aggregate the pairwise gradient by patient.
    i, j = comparable_pairs(time, event)
    if not len(i):
        raise ValueError("No comparable training pairs")
    if quadratic:
        r, c = np.triu_indices(a.shape[1])
        def expand(z):
            return np.column_stack([z, .12 * z[:, r] * z[:, c]])
        a, b = expand(a), expand(b)

    def objective(coef):
        scores = a @ coef
        margin = scores[i] - scores[j]
        loss = np.logaddexp(0, -margin).mean() + penalty * (coef @ coef) / 2
        wrong = expit(-margin) / len(i)
        grad = np.bincount(j, wrong, minlength=len(a)) - np.bincount(i, wrong, minlength=len(a))
        return loss, a.T @ grad + penalty * coef

    with threadpool_limits(limits=1, user_api="blas"):
        fit = minimize(objective, np.zeros(a.shape[1]), method="L-BFGS-B", jac=True)
        if not fit.success:
            raise RuntimeError(fit.message)
        return b @ fit.x


def horizon_risk(a, b, time, event):
    """At each horizon, omit patients censored before we could know the outcome."""
    estimates = []
    # Older Kaggle images use C, the reciprocal of the regularization strength.
    regularization = {'alpha': 200.} if 'alpha' in LogisticRegression().get_params() else {'C': .005}
    for day in (365, 730, 1095, 1460):
        known = (event == 1) | (time >= day)
        label = (time[known] <= day) & (event[known] == 1)
        if np.unique(label).size < 2:
            continue
        fit = LogisticRegression(max_iter=300, **regularization).fit(a[known], label)
        estimates.append(fit.decision_function(b))
    if not estimates:
        raise ValueError("No evaluable progression horizons")
    return np.mean(estimates, axis=0)


def aft_risk(a, b, time, event, seed):
    # Residual days after the landmark. Censored durations have no finite upper bound.
    duration = time - 99.
    train = xgb.DMatrix(a, nthread=2)
    train.set_float_info("label_lower_bound", duration)
    train.set_float_info("label_upper_bound", np.where(event == 1, duration, np.inf))
    params = dict(objective="survival:aft", aft_loss_distribution="normal",
                  aft_loss_distribution_scale=1.3, base_score=600., learning_rate=.05,
                  max_depth=2, min_child_weight=12, reg_lambda=5., nthread=2,
                  tree_method="hist", colsample_bytree=.8, seed=seed)
    model = xgb.train(params, train, num_boost_round=100)
    return -model.predict(xgb.DMatrix(b, nthread=2), output_margin=True)


def rank_candidates(train, valid, patients, seed, recency=True):
    a, b = scale_panel(clinical_panel(train, recency), clinical_panel(valid, recency))
    t = patients.PROGRESSDAY.to_numpy(float)
    e = patients.PROGRESS.to_numpy(int)
    return pd.DataFrame({
        "linear": pair_risk(a, b, t, e),
        "quadratic": pair_risk(a, b, t, e, quadratic=True),
        "horizon": horizon_risk(a, b, t, e),
        "aft": aft_risk(a, b, t, e, seed),
    }, index=valid.index)


def panel_ranks(predictions, study):
    if not predictions.index.equals(study.index) or study.isna().any():
        raise ValueError("Study labels must match all prediction rows")
    if not np.isfinite(predictions.to_numpy()).all():
        raise ValueError("Non-finite ranking model output")
    return predictions.groupby(study).rank(pct=True).mean(axis=1)
