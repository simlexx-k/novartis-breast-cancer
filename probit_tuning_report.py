"""Choose a Probit variant using original registry folds and report matched deltas."""
import numpy as np
import pandas as pd

from compare import paired_bootstrap
from features import ID, read_table
from probit_tuning import VARIANTS
from probit_tuning_experiment import select_grid
from trio_experiment import OUT, ROOT
from validate import score

KEYS = ["split", "seed", "fold", "scenario"]
MODELS = ["baseline", *VARIANTS]


def combine(held, aft):
    """Subgroups use ranks from their entire registry fold."""
    key = [*KEYS, ID]
    lookup = aft.set_index(key)[["aft12", "aft12_weighted"]]
    if not lookup.index.is_unique or held.duplicated(key).any():
        raise ValueError("Duplicate patient predictions")
    keys = held[key].replace({"scenario": {"dense": "registry", "therapy": "registry"}})
    index = pd.MultiIndex.from_frame(keys)
    if not index.unique().sort_values().equals(lookup.index.sort_values()):
        raise ValueError("Different held-out patients")
    joined = held.copy()
    joined[lookup.columns] = lookup.loc[index].to_numpy()
    if not np.isfinite(joined[MODELS].to_numpy()).all():
        raise ValueError("Nonfinite held-out predictions")
    return joined.set_index(ID)


def report():
    p = read_table(ROOT / "train.csv").set_index(ID)
    grid = pd.read_csv(OUT / "probit_grid.csv")
    if select_grid(grid) != ("torch", .015, VARIANTS["reweighted"][0]):
        raise ValueError("Update the frozen notebook parameters to match the original grid winner")
    held = pd.read_csv(OUT / "probit_tuned_oof.csv", dtype={ID: str},
                       converters=dict.fromkeys(["baseline", "reweighted", "bagged"], float))
    aft = pd.read_csv(OUT / "probit_aft_oof.csv", dtype={ID: str},
                      converters=dict.fromkeys(["aft12", "aft12_weighted"], float))
    data = combine(held, aft)
    rows = []
    for label, frame in data.groupby(KEYS):
        values = {name: score(p.loc[frame.index], frame[name]) for name in MODELS}
        rows.append(dict(zip(KEYS, label)) | values)
    metrics = pd.DataFrame(rows).set_index(KEYS).sort_index()
    ref = pd.read_csv(OUT / "probit_folds.csv")
    ref = ref[(ref.branch == "trial") & (ref.scenario != "fixed_schedule")].set_index(KEYS)
    if len(metrics) != 150 or not metrics.index.equals(ref.sort_index().index):
        raise ValueError("Expected the same five scenarios for each of 30 folds as original Probit")
    np.testing.assert_allclose(metrics.baseline, ref.loc[metrics.index, "p100"], atol=1e-12, rtol=0)
    metrics.to_csv(OUT / "probit_tuning_comparison.csv")
    summary = metrics.groupby(["split", "scenario"]).mean()
    winner = summary.loc[("original", "registry")].idxmax()
    summary.to_csv(OUT / "probit_tuning_summary.csv")
    print(summary.round(6).to_string(), flush=True)
    print("Chosen on original registry", winner, flush=True)
    results = []
    for split, group in data[data.scenario == "registry"].groupby("split"):
        current = metrics.loc[split].xs("registry", level="scenario")
        for variant in MODELS[1:]:
            delta = current[variant] - current.baseline
            estimate, (lo, hi) = paired_bootstrap(p, group.assign(hybrid=group[variant]))
            np.testing.assert_allclose(estimate, delta.mean(), atol=1e-12)
            results.append(dict(split=split, variant=variant, chosen=variant == winner,
                                delta=estimate, lower=lo, upper=hi, wins=(delta > 0).sum()))
    paired = pd.DataFrame(results)
    print(paired.round(6).to_string(index=False))
    paired.to_csv(OUT / "probit_tuning_paired.csv", index=False)


if __name__ == "__main__":
    report()
