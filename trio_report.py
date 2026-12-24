"""Compare the Trio and fixed blends on matched registry patients."""
import argparse

import numpy as np
import pandas as pd

from features import ID, read_table
from peak_core import core_ranks
from peak_reference import parse_reference
from peak_report import summarize
from trio_candidate import trio_blend
from trio_experiment import OUT, ROOT, folds
from validate import score

KEYS = ["split", "seed", "fold", ID]


def read_scores(path, names):
    data = pd.read_csv(path, dtype={ID: str}, usecols=[*KEYS, *names],
                       converters={name: float for name in names})
    return data.set_index(KEYS)


def align_scores(patients, trio, peak):
    """Require the exact validation patients for each seed and fold in both runs."""
    expected = pd.MultiIndex.from_tuples(
        [(group, seed, fold, uid) for group, seed, fold, _, val in folds(patients)
         for uid in patients.index[val]], names=KEYS)
    for source in (trio, peak):
        if (not source.index.is_unique or len(source) != len(expected)
                or not expected.isin(source.index).all() or not np.isfinite(source.to_numpy()).all()):
            raise ValueError("Incomplete or mismatched held-out predictions")
    return pd.concat([trio.loc[expected], peak.loc[expected]], axis=1)


def recipes(rows, weights):
    """All rankings are local to one held-out registry fold."""
    study = pd.Series(2, index=rows.index)
    trio = rows.trio.rank(pct=True)
    return pd.DataFrame({
        "baseline": rows.baseline,
        "trio": trio,
        "blend20": trio_blend(rows.baseline, rows.trio, study, .20),
        "blend50": trio_blend(rows.baseline, rows.trio, study, .50),
        "wide_day": rows.wide_day,
        "core": core_ranks(2, weights, rows.wide, trio, horizon=rows.horizon),
        "trial_recipe": rows.trial_recipe.rank(pct=True),
    })


def report(count):
    _, weights = parse_reference()
    patients = read_table(ROOT / "train.csv").set_index(ID)
    trio = read_scores(OUT / f"trio_{count}_oof.csv", ["trio", "trial_recipe"])
    peak = read_scores(OUT / "peak_oof.csv", ["baseline", "wide", "horizon", "wide_day"])
    aligned = align_scores(patients, trio, peak)
    results, held = [], []
    for (group, seed, fold), block in aligned.groupby(level=KEYS[:3], sort=False):
        rows = block.droplevel(KEYS[:3])
        pred = recipes(rows, weights["W_T2"])
        p = patients.loc[pred.index]
        metrics = {name: score(p, pred[name]) for name in pred}
        results.append(dict(split=group, seed=seed, fold=fold, **metrics))
        held.append(pred.assign(seed=seed, fold=fold))
    metrics = pd.DataFrame(results)
    oof = pd.concat(held)
    comparisons = [(name, "baseline") for name in ("trio", "blend20", "blend50", "core")]
    comparisons.extend([("core", "wide_day"), ("trial_recipe", "trio")])
    summary = pd.DataFrame(summarize(patients, metrics, oof, comparisons))
    metrics.to_csv(OUT / f"trio_{count}_folds.csv", index=False)
    summary.to_csv(OUT / f"trio_{count}_summary.csv", index=False)
    print(metrics.drop(columns=["seed", "fold"]).groupby("split").mean().round(5).to_string())
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, choices=[1, 5], default=5)
    report(parser.parse_args().seeds)
