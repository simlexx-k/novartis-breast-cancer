"""Paired comparisons against both the submitted ensemble and a solver control."""
import numpy as np
import pandas as pd

from compare import paired_bootstrap
from features import ID, read_table
from probit_feature_experiment import KEYS, MODELS, select_variant
from trio_experiment import OUT, ROOT
from validate import score


def report():
    patients = read_table(ROOT / "train.csv").set_index(ID)
    data = pd.read_csv(OUT / "probit_feature_oof.csv", dtype={ID: str},
                       converters=dict.fromkeys(MODELS, float)).set_index(ID)
    metrics = pd.read_csv(OUT / "probit_feature_folds.csv")
    winner = select_variant(metrics)
    metrics = metrics.set_index(KEYS).sort_index()
    ref = pd.read_csv(OUT / "probit_folds.csv")
    ref = ref[(ref.branch == "trial") & (ref.scenario != "fixed_schedule")].set_index(KEYS).sort_index()
    if len(metrics) != 150 or not metrics.index.equals(ref.index):
        raise ValueError("Expected all five baseline scenarios and 30 matching folds")
    np.testing.assert_allclose(metrics.baseline, ref.p100, rtol=0, atol=1e-12)
    if data.groupby(KEYS).ngroups != len(metrics):
        raise ValueError("Missing held-out folds")
    for key, group in data.groupby(KEYS):
        if not group.index.is_unique:
            raise ValueError("Duplicate patient in a fold")
        recalculated = [score(patients.loc[group.index], group[k]) for k in MODELS]
        np.testing.assert_allclose(metrics.loc[key, MODELS], recalculated, rtol=0, atol=1e-12)
    summary = metrics.groupby(["split", "scenario"]).mean()
    summary.to_csv(OUT / "probit_feature_summary.csv")
    print(summary.round(6).to_string(), flush=True)
    print("Selected on original registry folds", winner, flush=True)
    results = []
    for split, group in data[data.scenario == "registry"].groupby("split"):
        current = metrics.loc[split].xs("registry", level="scenario")
        for base in ("baseline", "control"):
            change = current[winner] - current[base]
            paired = group.assign(baseline=group[base], hybrid=group[winner])
            delta, (lo, hi) = paired_bootstrap(patients, paired)
            np.testing.assert_allclose(delta, change.mean(), atol=1e-12)
            results.append(dict(split=split, reference=base, candidate=winner, delta=delta,
                                lower=lo, upper=hi, wins=(change > 0).sum()))
    paired = pd.DataFrame(results)
    paired.to_csv(OUT / "probit_feature_paired.csv", index=False)
    print(paired.round(6).to_string(index=False))


if __name__ == "__main__":
    report()
