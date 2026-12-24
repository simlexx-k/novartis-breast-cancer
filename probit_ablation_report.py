"""Compare each omission to all eight, then check the jointly refitted subset."""
import numpy as np
import pandas as pd

from compare import paired_bootstrap
from features import ID, read_table
from probit_ablation import select_interactions
from probit_subset import COMPARISONS
from trio_experiment import OUT, ROOT, SPLITS
from validate import score


def verified_predictions(patients, prefix, columns):
    metrics = pd.read_csv(OUT / f"{prefix}_folds.csv")
    held = pd.read_csv(OUT / f"{prefix}_oof.csv", dtype={ID: str},
                       converters=dict.fromkeys(columns, float)).set_index(ID)
    if "scenario" in metrics:
        metrics = metrics[metrics.scenario == "registry"]
        held = held[held.scenario == "registry"]
    keys = ["split", "seed", "fold"]
    expected = {(split, seed, f) for split, seeds in SPLITS.items() for seed in seeds for f in range(1, 6)}
    indexed = metrics.set_index(keys)
    if len(metrics) != len(expected) or set(indexed.index) != expected:
        raise ValueError("Incomplete fold table")
    groups = held.groupby(keys)
    if set(groups.groups) != expected:
        raise ValueError("Incomplete held-out predictions")
    for key, frame in groups:
        if not frame.index.is_unique:
            raise ValueError("Repeated patient within fold")
        actual = [score(patients.loc[frame.index], frame[k]) for k in columns]
        np.testing.assert_allclose(actual, indexed.loc[key, columns], atol=1e-12, rtol=0)
    return metrics, held


def comparison(patients, metrics, held, left, right):
    """Positive values favor the left-hand model, using identical patient draws."""
    change = metrics[left] - metrics[right]
    delta, (lo, hi) = paired_bootstrap(patients, held.assign(baseline=held[right], hybrid=held[left]))
    np.testing.assert_allclose(delta, change.mean(), atol=1e-12, rtol=0)
    return dict(delta=delta, lower=lo, upper=hi, wins=int((change > 0).sum()),
                seeds_positive=int((change.groupby(metrics.seed).mean() > 0).sum()))


def report():
    p = read_table(ROOT / "train.csv").set_index(ID)
    names = [c for c in pd.read_csv(OUT / "probit_ablation_folds.csv", nrows=0) if c.startswith("omit_")]
    metrics, held = verified_predictions(p, "probit_ablation", [*COMPARISONS[:-1], *names])
    selected = select_interactions(metrics)
    subset, predictions = verified_predictions(p, "probit_subset", COMPARISONS)
    keys = ["split", "seed", "fold", ID]
    cols = COMPARISONS[:-1]
    def controls(frame):
        return frame.reset_index().set_index(keys)[cols].sort_index()
    pd.testing.assert_frame_equal(controls(held), controls(predictions), check_exact=True)
    print("Retained", selected, flush=True)
    results, checks = [], []
    for split in SPLITS:
        current = metrics[metrics.split == split]
        data = held[held.split == split]
        for name in names:
            feature = name.removeprefix("omit_")
            values = comparison(p, current, data, "burden", name)
            results.append(dict(split=split, feature=feature, kept=feature in selected, **values))
        current = subset[subset.split == split]
        data = predictions[predictions.split == split]
        for ref in cols:
            values = comparison(p, current, data, "subset", ref)
            checks.append(dict(split=split, reference=ref, subset=current.subset.mean(),
                               reference_c=current[ref].mean(), **values))
        print(split, "complete", flush=True)
    for key, rows in [("ablation", results), ("subset", checks)]:
        table = pd.DataFrame(rows)
        table.to_csv(OUT / f"probit_{key}_paired.csv", index=False)
        print(table.round(6).to_string(index=False))


if __name__ == "__main__":
    report()
