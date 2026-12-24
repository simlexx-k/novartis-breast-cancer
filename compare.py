"""Paired sensitivity analysis for the registry experiment, conditional on fitted scores."""
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from features import ID, read_table
from ranking import comparable_pairs


def paired_bootstrap(patients, predictions, draws=2000, seed=213, *, cohorts=None):
    """Share each patient draw across all folds and optional overlapping scenarios."""
    if patients.STUDYTYPE.nunique() != 1:
        raise ValueError("This sensitivity analysis assumes one observed study")
    n = len(patients)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=draws).astype(float)
    # The all-ones row should recover the original paired mean difference.
    weights = np.vstack([np.ones(n), weights])
    deltas = []
    groups = ["seed"]
    if cohorts is not None:
        groups.append("scenario")
        if (set(predictions.scenario) != set(cohorts)
                or predictions.groupby("seed").scenario.nunique().ne(len(cohorts)).any()):
            raise ValueError("Every seed must cover all scenarios")
    for _, rows in predictions.groupby(groups):
        expected = patients.index if cohorts is None else cohorts[rows.scenario.iloc[0]]
        if not rows.index.is_unique or set(rows.index) != set(expected):
            raise ValueError("Each patient must have one held-out score in each repeat")
    with threadpool_limits(limits=1, user_api="blas"):
        for _, rows in predictions.groupby([*groups, "fold"]):
            p = patients.loc[rows.index]
            i, j = comparable_pairs(p.PROGRESSDAY.to_numpy(), p.PROGRESS.to_numpy())
            w = weights[:, patients.index.get_indexer(rows.index)]
            comparable = np.zeros((len(rows), len(rows)))
            comparable[i, j] = 1
            delta = np.zeros_like(comparable)
            for model, sign in (("hybrid", 1), ("baseline", -1)):
                risk = rows[model].to_numpy()
                delta[i, j] += sign * .5 * np.sign(risk[i] - risk[j])
            # Each comparable pair receives the product of its patients' counts.
            total = ((w @ comparable) * w).sum(axis=1)
            deltas.append(((w @ delta) * w).sum(axis=1) / total)
    mean_delta = np.mean(deltas, axis=0)
    return mean_delta[0], np.quantile(mean_delta[1:], [.025, .975])


if __name__ == "__main__":
    out = Path("artifacts")
    patients = read_table(Path("data/raw/train.csv")).set_index(ID)
    summary = []
    for label in ["original", "repeat"]:
        folds = pd.read_csv(out / f"{label}_ranking_folds.csv")
        scores = pd.read_csv(out / f"{label}_ranking_oof.csv", dtype={ID: str},
                             converters={"hybrid": float, "baseline": float}).set_index(ID)
        delta, (low, high) = paired_bootstrap(patients, scores)
        np.testing.assert_allclose(delta, (folds.hybrid - folds.baseline).mean(), atol=1e-10)
        summary.append(dict(splits=label, baseline=folds.baseline.mean(),
                            hybrid=folds.hybrid.mean(), difference=delta, lower=low, upper=high,
                            wins=(folds.hybrid > folds.baseline).sum(), folds=len(folds)))
    results = pd.DataFrame(summary)
    results.to_csv(out / "ranking_summary.csv", index=False)
    print(results.round(5).to_string(index=False))
