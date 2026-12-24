"""Descriptive PFN weight and subgroup checks on saved out-of-fold ranks."""
from pathlib import Path
import numpy as np
import pandas as pd

from features import ID, load_split
from compare import paired_bootstrap
from study_experiment import subgroups
from validate import score

OUT = Path("artifacts")


def summarize(p, x, oof, label):
    # Restrict evaluation pairs only. Keep all scores at their original fold ranks.
    groups = {"all": pd.Series(True, index=x.index), **subgroups(x)}
    records = []
    for _, repeat in oof.groupby("seed"):
        if not repeat.index.is_unique or set(repeat.index) != set(p.index):
            raise ValueError("Incomplete PFN out-of-fold predictions")
    for (seed, fold), frame in oof.groupby(["seed", "fold"]):
        for name, mask in groups.items():
            part = frame.loc[mask.reindex(frame.index)]
            cohort = p.loc[part.index]
            base = score(cohort, part.baseline)
            for weight in (0., .10, .25, .50, 1.):
                risk = (1 - weight) * part.baseline + weight * part.pfn
                current = score(cohort, risk)
                records.append(dict(split=label, group=name, seed=seed, fold=fold, weight=weight,
                                    c_index=current, gain=current-base, win=int(current > base)))
    df = pd.DataFrame(records)
    return df.groupby(["split", "group", "weight"], as_index=False).agg(
        c_index=("c_index", "mean"), gain=("gain", "mean"), wins=("win", "sum"))


if __name__ == "__main__":
    patients, features = load_split("data/raw", "train")
    results = []
    exploratory = []
    for split in ["original", "repeat"]:
        oof = pd.read_csv(OUT / f"pfn_{split}_oof.csv", dtype={ID: str},
                          converters={"baseline": float, "pfn": float}).set_index(ID)
        stats = summarize(patients, features, oof, split)
        light = oof.assign(hybrid=.90 * oof.baseline + .10 * oof.pfn)
        delta, (lo, hi) = paired_bootstrap(patients, light)
        row = stats[(stats.group == "all") & (stats.weight == .1)].iloc[0]
        np.testing.assert_allclose(row.gain, delta, atol=1e-10)
        exploratory.append(dict(split=split, weight=.1, c_index=row.c_index, gain=delta,
                                low=lo, high=hi, wins=row.wins))
        actual = stats[(stats.group == "all") & (stats.weight == .25)].c_index.iloc[0]
        expected = pd.read_csv(OUT / f"pfn_{split}_folds.csv").hybrid.mean()
        np.testing.assert_allclose(actual, expected, atol=1e-10)
        results.append(stats)
    report = pd.concat(results)
    report.to_csv(OUT / "pfn_sensitivity.csv", index=False)
    pd.DataFrame(exploratory).to_csv(OUT / "pfn_exploratory.csv", index=False)
    print(report.pivot(index=["split","group"], columns="weight", values="c_index").round(5))
