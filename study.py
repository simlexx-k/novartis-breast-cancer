"""Study-specific ensembles. Both are fitted on the labeled registry only."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from models import predict_models, ridge_risk
from ranking import clinical_panel, pair_risk, rank_candidates, scale_panel


def shared_features(x):
    """Keep history, disease burden and early measurements. Avoid protocol metadata."""
    shared = clinical_panel(x).drop(columns=[
        "action_1", "action_2", "SAECOUNT", "CTCCOUNT", "PTMEDREAS_1", "PriorMED_count",
    ])
    # Log elapsed time without encoding consultation frequency or detailed therapy codes.
    shared["stage"] = x.STAGEINIT
    shared["diagnosis_years"] = np.log1p((-x.STAGEINITDAY / 365.25).clip(lower=0))
    shared["prior_systemic"] = (x.PriorMED_count > 0).astype(float)
    shared["prior_radiation"] = (x.PriorRAD_count > 0).astype(float)
    shared["pulse_pressure"] = x.SYSBP_mean - x.DIABP_mean
    shared["ECOG_first"] = x.ECOG_first
    return shared


def null_residual(time, event):
    """Martingale residual against the training fold's Nelson-Aalen hazard."""
    days, group, counts = np.unique(time, return_inverse=True, return_counts=True)
    deaths = np.bincount(group, weights=event, minlength=len(days))
    at_risk = counts[::-1].cumsum()[::-1]
    return event - np.cumsum(deaths / at_risk)[group]


def specialist(train, valid, patients, seed):
    x, y = shared_features(train), shared_features(valid)
    a, b = scale_panel(x, y)
    time = patients.PROGRESSDAY.to_numpy(float)
    event = patients.PROGRESS.to_numpy(int)
    forest = ExtraTreesRegressor(n_estimators=240, min_samples_leaf=16,
                                 max_features=.5, n_jobs=2, random_state=seed)
    forest.fit(a, null_residual(time, event))
    return pd.DataFrame({
        "core_pair": pair_risk(a, b, time, event, quadratic=True),
        "core_cox": ridge_risk(x, y, time, event, list(x.columns)),
        "core_forest": forest.predict(b),
    }, index=valid.index)


def predict_components(train, valid, patients, seed=42):
    if not patients.index.equals(train.index):
        raise ValueError("Patient labels and fitting features must align")
    cox = predict_models(train, valid, patients, seed).drop(columns="baseline")
    panel = rank_candidates(train, valid, patients, seed)
    core = specialist(train, valid, patients, seed)
    return pd.concat([cox, panel, core], axis=1)


def study_candidates(raw, study):
    """Convert each component to a percentile only among its study peers."""
    if not raw.index.equals(study.index) or not study.isin([1, 2]).all():
        raise ValueError("Expected one matching study type (1 or 2) per patient")
    if not np.isfinite(raw.to_numpy()).all():
        raise ValueError("Non-finite model output")
    ranks = raw.groupby(study).rank(pct=True)
    cox = ranks[["shared", "catboost", "xgboost"]].mean(axis=1)
    clinical = ranks[["linear", "quadratic", "horizon", "aft"]].mean(axis=1)
    core = ranks[["core_pair", "core_cox", "core_forest"]].mean(axis=1)
    original = (cox + clinical) / 2
    return pd.DataFrame({
        "v1": original,
        "clinical_heavy": .25 * cox + .75 * clinical,
        "core": core,
        "schedule_free": (clinical + core) / 2,
        "balanced": (original + core) / 2,
    })
