"""Optional SurvivalPFN v0.1 inference using the pinned, offline Kaggle bundle."""
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from ranking import clinical_panel

PFN_DATASET = "leoprovorov/survivalpfn-v01-offline"
PFN_CHECKPOINT = "a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb"
PFN_SOURCE = "7df56d21d84ce02fff3a50faf49a975b7ced19c440e8e3945f3a08bdc050f8dc"


def load_pfn(*, seed=42):
    """Require the same offline source and weights for validation and prediction."""
    import torch
    roots = [Path("/kaggle/input/datasets") / PFN_DATASET,
             Path("/kaggle/input/survivalpfn-v01-offline"), Path("data/survivalpfn")]
    weights = next((p / "survivalpfn_v0.1.pt" for p in roots
                    if (p / "survivalpfn_v0.1.pt").is_file()), None)
    if weights is None:
        raise FileNotFoundError(f"Attach {PFN_DATASET} version 1 or run make pfn-setup locally.")
    folder = weights.resolve().parent / "survivalpfn-inference"
    code = sorted((folder / "survivalpfn").rglob("*.py"))
    digest = hashlib.sha256(b"".join(path.read_bytes() for path in code)).hexdigest()
    if digest != PFN_SOURCE or hashlib.sha256(weights.read_bytes()).hexdigest() != PFN_CHECKPOINT:
        raise ValueError("Unexpected SurvivalPFN bundle. Check dataset version and integrity.")
    sys.path.insert(0, str(folder))
    try:
        import survivalpfn
    finally:
        sys.path.pop(0)
    if Path(survivalpfn.__file__).resolve().parent != (folder / "survivalpfn").resolve():
        raise RuntimeError("A different SurvivalPFN package is already loaded. Restart the kernel.")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    return survivalpfn.SurvivalEstimator(device="cpu", model_path=str(weights.resolve()))


def pfn_features(x):
    """Retain an ordered, compact set of patient measurements without visit counts."""
    out = clinical_panel(x)
    for c in ["MENOSTAT", "STAGEINIT", "RECSTATUS1", "RECSTATUS3", "ECOG_first",
              "ECOG_worst", "QTCFTIME_mean", "HRTRATE_change", "DIABP_mean",
              "pulse_pressure", "PTMEDBRESP_4", "RADIOLOC_3", "SURGERYRESIDIS_1"]:
        out[c] = x[c]
    return out


def pfn_predict(estimator, train, patients, query):
    """Predict shorter time as higher risk, measured from the end of day 99."""
    if not train.index.equals(patients.index) or not train.index.is_unique:
        raise ValueError("PFN context must align with unique fitting patients")
    if not train.index.intersection(query.index).empty:
        raise ValueError("Context and query patients overlap")
    columns = train.columns[train.nunique() > 1]
    duration = patients.PROGRESSDAY.to_numpy(np.float32, copy=True) - 99
    event = patients.PROGRESS.to_numpy(np.float32, copy=True)
    if not (np.isfinite(duration) & (duration > 0)).all() or not np.isin(event, [0, 1]).all():
        raise ValueError("Invalid PFN duration or censoring indicator")
    estimator.fit(X=train[columns].to_numpy(np.float32, copy=True), T=duration, delta=event)
    curve = estimator.predict_event_distribution(query[columns].to_numpy(np.float32, copy=True))
    risk = pd.DataFrame({
        "median": -curve.median().detach().cpu().numpy().reshape(-1),
        "rmst": -curve.rmst().detach().cpu().numpy().reshape(-1),
    }, index=query.index)
    if not np.isfinite(risk.to_numpy()).all():
        raise ValueError("Non-finite SurvivalPFN output")
    return risk


def pfn_blend(base, risk, study, *, weight):
    if not base.index.equals(risk.index) or not base.index.equals(study.index):
        raise ValueError("Misaligned PFN inputs")
    if not 0 <= weight <= 1 or not np.isfinite(base.to_numpy()).all():
        raise ValueError("Invalid blend weight or baseline")
    if not study.isin([1, 2]).all() or not np.isfinite(risk.to_numpy()).all():
        raise ValueError("Invalid study or PFN predictions")
    pfn = risk.groupby(study).rank(pct=True).mean(axis=1)
    return (1 - weight) * base + weight * pfn


def add_pfn(base, train, patients, test, study):
    """Use the exploratory 10% weight from the registry sensitivity analysis."""
    risk = pfn_predict(load_pfn(), pfn_features(train), patients, pfn_features(test))
    return pfn_blend(base, risk, study, weight=.10)
