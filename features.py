"""Day-99 patient features. No population estimates or targets are used here."""
from pathlib import Path

import numpy as np
import pandas as pd

ID = "USUBJID"
TARGETS = ["PROGRESSDAY", "PROGRESS"]
VISITS = {
    "VS": ("VSTESTDAY", ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"]),
    "ECOG": ("ECOGDAY", ["ECOG"]),
    # QRS and PR are structurally missing in the trial.
    "ECG": ("ECGDAY", ["QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT"]),
    "QS1": ("QSDAY", ["SCORE1", "SCORE2", "SCORE3"]),
    "QS2": ("QSDAY", ["SCORE4", "SCORE5"]),
}
HISTORY = {
    "PriorMED": ("PTMEDSTARTDAY", "PTMEDENDDAY", {
        "PTMEDNAM": range(1, 7), "PTMEDSET": [1, 2, 3],
        "PTMEDBRESP": [1, 2, 3, 4], "PTMEDREAS": [1, 2]}),
    "PriorRAD": ("RADIOSTARTDAY", "RADIOENDDAY", {
        "RADIOSET": [1, 2, 3], "RADIOLOC": range(1, 7)}),
    "PriorSUR": ("SURGERYDAY", None, {"SURGERYRESIDIS": [0, 1]}),
}


def read_table(path):
    table = pd.read_csv(path, dtype={ID: str})
    if table[ID].isna().any():
        raise ValueError(f"Missing patient ID in {path}")
    for c in table.columns:
        if c != ID:
            table[c] = pd.to_numeric(table[c])
            if c.endswith("DAY") and c != "PROGRESSDAY" and (table[c] > 99).any():
                raise ValueError(f"Found features after day 99 in {path}: {c}")
    return table


def baseline_features(patients):
    base = patients.drop(columns=TARGETS + ["STUDYTYPE", "ETHNIC", "THERAPY5"],
                         errors="ignore").copy()
    base["HISTGRAD"] = base.HISTGRAD.replace(99, np.nan)
    base["met_sites"] = base.filter(regex=r"^METALOC\d+$").sum(axis=1, min_count=1)
    base["initial_iv"] = base.STAGEINIT.eq(8).astype(float)
    base["diagnosis_log_days"] = np.log1p((-base.STAGEINITDAY).clip(lower=0))
    action = base.pop("AEACNRIB")
    for code in [1, 2]:
        base[f"action_{code}"] = action.eq(code).astype(float)
    groups = ["SAESOC", "SAEHLG", "CTCSOC", "CTCHLG", "MHSOC", "MHHLG", "CMATC"]
    counts = base.filter(regex=r"^(" + "|".join(groups) + r")_").fillna(0)
    base = base.drop(columns=counts.columns)
    for prefix in groups:
        base[f"{prefix}_distinct"] = (counts.filter(regex=f"^{prefix}_") > 0).sum(axis=1)
    return pd.concat([base, counts], axis=1)


def visit_features(name, table):
    day, fields = VISITS[name]
    # Collapse repeat readings before trends so same-day rows cannot imply a change.
    ordered = table.groupby([ID, day], as_index=False, sort=True)[fields].mean()
    groups = ordered.groupby(ID, sort=False)
    first, last = groups[fields].first(), groups[fields].last()
    change = (last - first).where(groups[fields].count() >= 2)
    out = pd.concat([first.add_suffix("_first"), last.add_suffix("_last"),
                     groups[fields].mean().add_suffix("_mean"),
                     change.add_suffix("_change")], axis=1)
    out[f"{name}_visits"] = groups[day].nunique()
    out[f"{name}_last_day"] = groups[day].max()
    if name == "VS":
        out["bmi"] = first.WEIGHT / (first.HEIGHT.replace(0, np.nan) / 100)**2
        out["weight_pct"] = 100 * change.WEIGHT / first.WEIGHT.replace(0, np.nan)
        out["pulse_pressure"] = last.SYSBP - last.DIABP
    if name == "ECOG":
        out["ECOG_worst"] = groups.ECOG.max()
    return out


def prior_features(name, table):
    start, end, codes = HISTORY[name]
    groups = table.groupby(ID, sort=False)
    out = groups[start].agg(["min", "max"]).add_prefix(name + "_start_")
    out[name + "_count"] = groups.size()
    if end:
        out[name + "_end"] = groups[end].max()
        duration = (table[end] - table[start]).clip(lower=0)
        out[name + "_max_duration"] = duration.groupby(table[ID]).max()
    for col, values in codes.items():
        for value in values:
            out[f"{col}_{value}"] = table[col].eq(value).groupby(table[ID]).sum()
    return out


def load_split(root, split):
    root = Path(root)
    patients = read_table(root / f"{split}.csv").set_index(ID)
    if not patients.index.is_unique:
        raise ValueError(f"Duplicate patient IDs in {split}.csv")
    if split == "train":
        if not (patients.PROGRESSDAY > 99).all() or not patients.PROGRESS.isin([0, 1]).all():
            raise ValueError("Invalid event or follow-up time")
    x = baseline_features(patients)
    for name in [*VISITS, *HISTORY]:
        table = read_table(root / split / f"{name}.csv")
        if not table[ID].isin(patients.index).all():
            raise ValueError(f"Unknown {split} patient in {name}")
        block = (visit_features if name in VISITS else prior_features)(name, table)
        block = block.reindex(patients.index)
        count_cols = [name + ("_visits" if name in VISITS else "_count")]
        if name in HISTORY:
            count_cols.extend(c for c in block if c.startswith(tuple(HISTORY[name][2])))
        block[count_cols] = block[count_cols].fillna(0)
        x = x.join(block, validate="one_to_one")
    return patients, x.astype(float)


def without_questionnaires(x):
    """Keep the feature schema fixed while disabling both questionnaire tables."""
    # Cox gets zero columns with zero slope. Tree fits drop all constants.
    reduced = x.copy()
    reduced[x.filter(regex=r"^SCORE|^QS[12]_").columns] = 0.
    return reduced


# Low-dimensional, shared features for ridge Cox. Omit visit timing and frequency.
BASE = [
    "AGEGROUP", "MENOSTAT", "STAGEINIT", "initial_iv", "diagnosis_log_days",
    "HISTGRAD", "met_sites", "LOC", "META", "RECSTATUS1", "RECSTATUS2", "RECSTATUS3",
    *[f"METALOC{i}" for i in range(1, 7)], *[f"THERAPY{i}" for i in range(1, 5)],
    "action_1", "action_2", "SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT",
]
SHARED = BASE + [
    "ECOG_first", "ECOG_last", "ECOG_worst", "ECOG_change", "bmi", "weight_pct",
    "HRTRATE_mean", "HRTRATE_change", "SYSBP_mean", "DIABP_mean", "EGHEARTRAT_mean",
    "QTCFTIME_mean", "PriorMED_count", "PriorRAD_count", "PriorSUR_count",
    "PTMEDREAS_1", "PTMEDBRESP_4", "RADIOLOC_3", "SURGERYRESIDIS_1",
    *[f"PTMEDNAM_{i}" for i in range(1, 7)],
    *[f"SCORE{i}_{stat}" for i in range(1, 6) for stat in ["mean", "change"]],
]
