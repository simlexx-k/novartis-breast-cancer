"""Paired registry stress tests. No clinical trial outcomes are available."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from features import load_split, without_questionnaires
from study import predict_components, study_candidates
from validate import score


def scenarios(x):
    yield "registry", x
    # Simulate fixed reporting schedules. Keep measured physiology unchanged.
    fixed = x.copy()
    for table, visits, last in [("ECG", 3, 28), ("VS", 5, 84), ("ECOG", 4, 84)]:
        present = x[table + "_visits"] > 0
        fixed.loc[present, table + "_visits"] = visits
        fixed.loc[present, table + "_last_day"] = last
    yield "fixed_schedule", fixed
    # Remove coded event detail and drug actions at inference, retaining disease history.
    uncoded = fixed.copy()
    codes = uncoded.filter(regex=r"^(SAE|CTC|MH|CM|action_)").columns
    uncoded[codes] = 0.
    yield "no_codes", uncoded
    # Alternate observation process: ECG missing for the entire validation group.
    sparse = fixed.copy()
    sparse[sparse.filter(regex=r"^(QTCFTIME|QTINTERV|RRINTERV|EGHEARTRAT|ECG)_").columns] = np.nan
    sparse["ECG_visits"] = 0.
    yield "no_ecg", sparse


def subgroups(x):
    dense = ((x.ECOG_first <= 1) & (x.ECG_visits >= 2) &
             (x.VS_visits >= 3) & (x.ECOG_visits >= 2))
    therapy = (x.ECOG_first <= 1) & (x.THERAPY2 == 1) & (x.MENOSTAT == 2)
    return {"dense": dense, "therapy": therapy}


def evaluate(p, x, seeds):
    x = without_questionnaires(x)
    records, oof = [], []
    for seed in seeds:
        splits = StratifiedKFold(5, shuffle=True, random_state=seed)
        for fold, (fit, val) in enumerate(splits.split(x, p.PROGRESS), 1):
            normal = x.iloc[val]
            variants = dict(scenarios(normal))
            # Score all perturbations with exactly the same fitted models.
            raw = predict_components(x.iloc[fit], pd.concat(variants), p.iloc[fit], seed + fold)
            frames = {name: raw.loc[name] for name in variants}
            for name, mask in subgroups(normal).items():
                frames[name] = frames["registry"].loc[mask]
            for name, frame in frames.items():
                cohort = p.loc[frame.index]
                ranks = study_candidates(frame, cohort.STUDYTYPE)
                values = {col: score(cohort, ranks[col]) for col in ranks}
                records.append(dict(seed=seed, fold=fold, scenario=name, n=len(frame), **values))
                oof.append(ranks.assign(seed=seed, fold=fold, scenario=name))
            print(seed, fold, "complete", flush=True)
    return pd.DataFrame(records), pd.concat(oof)


def report(folds):
    metrics = folds.drop(columns=["seed", "fold", "n"]).groupby("scenario").mean()
    print(metrics.round(5).to_string(), flush=True)


if __name__ == "__main__":
    out = Path("artifacts")
    out.mkdir(exist_ok=True, mode=0o700)
    p, x = load_split("data/raw", "train")
    for label, seeds in [("screen", (42, 137, 2026)), ("check", (811, 2203, 4909))]:
        folds, oof = evaluate(p, x, seeds)
        folds.to_csv(out / f"study_{label}_folds.csv", index=False)
        oof.to_csv(out / f"study_{label}_oof.csv")
        report(folds)
