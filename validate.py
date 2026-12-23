"""Repeated held-out validation. No files from test are used for model selection."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from features import load_split, without_questionnaires
from models import blend, predict_models


def concordance(time, event, risk):
    """Harrell C, including ties between an event and a censored observation."""
    time, event, risk = map(np.asarray, (time, event, risk))
    if not np.isfinite(risk).all():
        raise ValueError("Non-finite prediction")
    pairs = (event[:, None] == 1) & (
        (time[:, None] < time) | ((time[:, None] == time) & (event == 0)))
    i, j = np.nonzero(pairs)
    if not len(i):
        raise ValueError("No comparable pairs")
    return np.mean((risk[i] > risk[j]) + 0.5 * (risk[i] == risk[j]))


def score(patients, risk):
    risk = risk.reindex(patients.index)
    return np.mean([concordance(g.PROGRESSDAY, g.PROGRESS, risk.loc[g.index])
                    for _, g in patients.groupby("STUDYTYPE")])


def validate(patients, x, seeds=(42, 137, 2026)):
    records, held_out = [], []
    no_qs = without_questionnaires(x)
    for seed in seeds:
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (fit, val) in enumerate(folds.split(x, patients.PROGRESS), 1):
            p = patients.iloc[val]
            # Stress test one change to data collection without refitting the models.
            normal = x.iloc[val]
            masked = normal.copy()
            masked[masked.filter(regex=r"^SCORE|^QS[12]_last_day").columns] = np.nan
            masked[["QS1_visits", "QS2_visits"]] = 0
            both = predict_models(x.iloc[fit], pd.concat([normal, masked]),
                                  patients.iloc[fit], seed + fold)
            pred = both.iloc[:len(val)].copy()
            pred["blend"] = blend(pred, p.STUDYTYPE)
            pred["blend_without_qs"] = blend(both.iloc[len(val):], p.STUDYTYPE)
            reduced = predict_models(no_qs.iloc[fit], no_qs.iloc[val],
                                     patients.iloc[fit], seed + fold)
            pred["retrained_without_qs"] = blend(reduced, p.STUDYTYPE)
            row = {col: score(p, pred[col]) for col in pred}
            records.append(dict(seed=seed, fold=fold, **row))
            held_out.append(pred.assign(seed=seed, fold=fold))
            print(seed, fold, {col: round(float(value), 4) for col, value in row.items()}, flush=True)
    return pd.DataFrame(records), pd.concat(held_out)


if __name__ == "__main__":
    out = Path("artifacts")
    out.mkdir(exist_ok=True, mode=0o700)
    patients, x = load_split("data/raw", "train")
    print(f"{len(patients)} patients, {patients.PROGRESS.sum()} events, {x.shape[1]} features")
    folds, oof = validate(patients, x)
    folds.to_csv(out / "folds.csv", index=False)
    oof.to_csv(out / "oof.csv")
    summary = folds.drop(columns=["seed", "fold"]).agg(["mean", "std"]).T
    summary.to_csv(out / "metrics.csv")
    print(summary.round(5))
