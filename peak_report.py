"""Paired registry comparisons across the six matched V13 experiment seeds."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from compare import paired_bootstrap
from features import ID, read_table
from peak_experiment import OUT
from validate import score


def summarize(patients, folds, scores, comparisons):
    if (folds.duplicated(["seed", "fold"]).any() or len(folds) != 30
            or set(zip(folds.seed, folds.fold)) != set(zip(scores.seed, scores.fold))):
        raise ValueError("Expected all 30 matched folds")
    for model, reference in comparisons:
        pair = scores[["seed", "fold", model, reference]].copy()
        pair.columns = ["seed", "fold", "hybrid", "baseline"]
        if not np.isfinite(pair.to_numpy()).all():
            raise ValueError("Missing or nonfinite score")
        delta, (lo, hi) = paired_bootstrap(patients, pair)
        change = folds[model] - folds[reference]
        np.testing.assert_allclose(delta, change.mean(), atol=1e-10)
        yield dict(model=model, reference=reference, mean=folds[model].mean(),
                   reference_mean=folds[reference].mean(), delta=delta, lo=lo, hi=hi,
                   wins=(change > 0).sum())


def report(pfn=False):
    patients = read_table(Path("data/raw/train.csv")).set_index(ID)
    if pfn:
        paths = [OUT / f"peak_pfn_{label}" for label in ["original", "repeat"]]
        comparisons = [("pfn", "baseline"), ("hybrid", "baseline")]
        output = OUT / "peak_pfn_summary.csv"
    else:
        paths = [OUT / "peak"]
        comparisons = [("wide", "baseline"), ("wide_day", "baseline"), ("hybrid", "baseline"),
                       ("no_qs", "wide"), ("no_qs", "baseline"), ("day100", "wide")]
        output = OUT / "peak_summary.csv"
    folds = pd.concat([pd.read_csv(f"{p}_folds.csv") for p in paths])
    converters = {name: float for pair in comparisons for name in pair}
    scores = pd.concat([pd.read_csv(f"{p}_oof.csv", dtype={ID: str}, converters=converters)
                        for p in paths]).set_index(ID)
    if pfn:
        # Same direct weight as our submitted PFN variant, as a diagnostic only.
        scores["blend10"] = .90 * scores.baseline + .10 * scores.pfn
        keys = ["seed", "fold"]
        by_fold = {key: score(patients.loc[rows.index], rows.blend10)
                   for key, rows in scores.groupby(keys)}
        folds["blend10"] = [by_fold[key] for key in zip(folds.seed, folds.fold)]
        comparisons.append(("blend10", "baseline"))
    result = pd.DataFrame(summarize(patients, folds, scores, comparisons))
    result.to_csv(output, index=False)
    print(result.round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pfn", action="store_true")
    report(parser.parse_args().pfn)
