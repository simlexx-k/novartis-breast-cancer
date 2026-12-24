"""Summarize validation scenarios without treating any as labeled trial data."""
from pathlib import Path

import numpy as np
import pandas as pd

from compare import paired_bootstrap
from features import ID, read_table

OUT = Path("artifacts")


def read_results(split):
    folds = pd.read_csv(OUT / f"study_{split}_folds.csv")
    methods = list(folds.columns[4:])
    oof = pd.read_csv(OUT / f"study_{split}_oof.csv", dtype={ID: str},
                      converters={col: float for col in methods}).set_index(ID)
    return folds, oof, methods


def screen():
    folds, _, methods = read_results("screen")
    means = folds.groupby("scenario")[methods].mean()
    # Five equally weighted sensitivity checks, excluding the full registry.
    selection = means.drop(index="registry").mean().sort_values(ascending=False)
    print("Screening averages across stress tests:")
    print(selection.round(5).to_string())
    return selection.index[0]


def summarize(split, candidate, patients):
    folds, oof, methods = read_results(split)
    results = []
    for scenario, block in folds.groupby("scenario"):
        rows = oof[oof.scenario == scenario]
        cohort = patients.loc[rows.index.unique()]
        data = rows[["seed", "fold"]].assign(baseline=rows.v1, hybrid=rows[candidate])
        delta, (lo, hi) = paired_bootstrap(cohort, data)
        gain = block[candidate] - block.v1
        np.testing.assert_allclose(gain.mean(), delta, atol=1e-10)
        results.append(dict(split=split, scenario=scenario, patients=len(cohort),
                            v1=block.v1.mean(), candidate=block[candidate].mean(),
                            gain=delta, lower=lo, upper=hi, wins=(gain > 0).sum()))
    # How much each patient's rank changes under the artificial recording shifts.
    keys = ["seed", "fold", ID]
    indexed = oof.reset_index().set_index(keys)
    original = indexed[indexed.scenario == "registry"][methods].groupby(level=[0, 1]).rank(pct=True)
    drift = []
    for name in ["fixed_schedule", "no_codes", "no_ecg"]:
        altered = indexed[indexed.scenario == name][methods].groupby(level=[0, 1]).rank(pct=True)
        diff = (altered - original).abs()
        drift.append(diff.mean().rename(name))
    pd.DataFrame(drift).to_csv(OUT / f"study_{split}_drift.csv")
    return pd.DataFrame(results)


if __name__ == "__main__":
    patients = read_table(Path("data/raw/train.csv")).set_index(ID)
    candidate = screen()
    results = pd.concat([summarize(split, candidate, patients) for split in ["screen", "check"]])
    results["method"] = candidate
    results.to_csv(OUT / "study_summary.csv", index=False)
    print(results.round(5).to_string(index=False))
