"""Censoring-aware models. Positive predictions mean higher risk."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from catboost import CatBoostRegressor
from xgboost import XGBRegressor

from features import BASE, SHARED


def cox_loss(x, time, event, penalty):
    """Return mean negative Cox log partial likelihood and gradient (Breslow ties)."""
    order = np.argsort(-time, kind="stable")
    x, time, event = x[order], time[order], event[order]
    ends = np.flatnonzero(np.r_[time[:-1] != time[1:], True])
    groups = np.searchsorted(ends, np.arange(len(time)))
    deaths = np.bincount(groups, weights=event)
    total = deaths.sum()
    if not total:
        raise ValueError("Cox fit requires observed events")

    def objective(beta):
        eta = x @ beta
        # All same-day events and censorings share the same risk denominator.
        log_risk = np.logaddexp.accumulate(eta)[ends]
        loss = (deaths @ log_risk - event @ eta) / total
        log_increment = np.log(deaths, where=deaths > 0,
                               out=np.full_like(deaths, -np.inf)) - log_risk
        log_hazard = np.logaddexp.accumulate(log_increment[::-1])[::-1]
        expected = np.exp(eta + log_hazard[groups])
        gradient = x.T @ (expected - event) / total
        return loss + penalty * (beta @ beta) / 2, gradient + penalty * beta

    return objective


def ridge_risk(train, valid, time, event, columns, penalty=0.65):
    # Learn clipping, imputation and scaling on the fitting patients only.
    a, b = train[columns], valid[columns]
    lower, upper = a.quantile(.005), a.quantile(.995)
    med = a.median().fillna(0)
    a = a.clip(lower, upper, axis=1).fillna(med)
    b = b.clip(lower, upper, axis=1).fillna(med)
    center, scale = a.mean(), a.std().clip(lower=.25)
    x = ((a - center) / scale).to_numpy()
    with threadpool_limits(limits=1, user_api="blas"):
        result = minimize(cox_loss(x, time, event, penalty), np.zeros(x.shape[1]),
                          method="L-BFGS-B", jac=True)
        if not result.success:
            raise RuntimeError(result.message)
        return ((b - center) / scale).to_numpy() @ result.x


def tree_risks(train, valid, time, event, seed):
    # Both libraries use negative follow-up times for censored cases.
    signed = np.where(event == 1, time, -time)
    keep = (train.nunique() > 1) & (train.count() >= 15)
    a, b = train.loc[:, keep].to_numpy(), valid.loc[:, keep].to_numpy()
    cat = CatBoostRegressor(loss_function="Cox", iterations=180, depth=4,
                            learning_rate=.04, l2_leaf_reg=5, random_seed=seed,
                            allow_writing_files=False, verbose=False, thread_count=2)
    cat.fit(a, signed)
    xgb = XGBRegressor(objective="survival:cox", n_estimators=130, max_depth=2,
                       learning_rate=.035, min_child_weight=12, reg_lambda=8,
                       subsample=.85, colsample_bytree=.7, tree_method="hist",
                       random_state=seed, n_jobs=2)
    xgb.fit(a, signed)
    return cat.predict(b, prediction_type="RawFormulaVal"), xgb.predict(b, output_margin=True)


def predict_models(train, valid, patients, seed=42):
    time = patients.PROGRESSDAY.to_numpy(dtype=float)
    event = patients.PROGRESS.to_numpy(dtype=int)
    cat, xgb = tree_risks(train, valid, time, event, seed)
    return pd.DataFrame({
        "baseline": ridge_risk(train, valid, time, event, BASE),
        "shared": ridge_risk(train, valid, time, event, SHARED),
        "catboost": cat,
        "xgboost": xgb,
    }, index=valid.index)


def blend(predictions, study):
    # Each domain is scored independently. Convert arbitrary log-risk scales to ranks.
    ranks = predictions[["shared", "catboost", "xgboost"]].groupby(study).rank(pct=True)
    return ranks.mean(axis=1)
