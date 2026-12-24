"""Select a trial recipe on original splits and evaluate it on reshuffled splits."""
import numpy as np
import pandas as pd

from compare import paired_bootstrap
from features import ID, read_table
from trial_branch import TRIAL_WEIGHTS, trial_risk
from trial_shift import SCENARIOS
from trio_experiment import OUT, ROOT, folds
from validate import score

KEYS = ["seed", "fold", ID]
CHECKS = (*SCENARIOS[1:], "dense", "therapy")


def inputs(patients):
    casts = dict.fromkeys(SCENARIOS, float)
    table = pd.read_csv(OUT / "trial_inputs.csv", dtype={ID: str},
                        converters=dict(casts, pfn=float, opponent=float)).set_index(KEYS)
    trio = pd.read_csv(OUT / "trial_trio_shifts.csv", dtype={ID: str}, converters=casts).set_index(KEYS)
    expected = pd.MultiIndex.from_tuples(
        [(seed, fold, uid) for _, seed, fold, _, val in folds(patients)
         for uid in patients.index[val]], names=KEYS)
    for frame in (table, trio):
        if not frame.index.is_unique or not frame.index.sort_values().equals(expected.sort_values()):
            raise ValueError("Missing or mismatched held-out scores")
    return table.join(trio.add_prefix("trio_"))


def evaluate(patients, data):
    summaries, predictions = [], []
    for (seed, fold), block in data.groupby(level=["seed", "fold"]):
        rows = block.droplevel(["seed", "fold"])
        frames = {}
        for scenario in SCENARIOS:
            parts = rows[["opponent", "pfn"]].assign(baseline=rows[scenario],
                                                      trio=rows[f"trio_{scenario}"])
            frames[scenario] = pd.DataFrame({k: trial_risk(parts, k) for k in TRIAL_WEIGHTS})
        # Preserve ranks within each validation fold. Restrict comparable pairs only.
        for key in ("dense", "therapy"):
            frames[key] = frames["registry"].loc[rows[key]]
        for scenario, frame in frames.items():
            label = dict(split=rows.split.iloc[0], seed=seed, fold=fold, scenario=scenario)
            p = patients.loc[frame.index]
            values = {k: score(p, frame[k]) for k in frame}
            summaries.append(dict(**label, **values))
            predictions.append(frame.assign(**label))
    return pd.DataFrame(summaries), pd.concat(predictions)


def select(metrics):
    checks = metrics[metrics.scenario.isin(CHECKS)]
    means = checks.groupby("split")[list(TRIAL_WEIGHTS)].mean()
    return means.loc["original"].idxmax(), means


def compare(patients, metrics, predictions, candidate):
    result = []
    for scenario in ("registry", *CHECKS):
        block = metrics[metrics.scenario == scenario]
        rows = predictions[predictions.scenario == scenario]
        pair = rows[["seed", "fold", "baseline"]].assign(hybrid=rows[candidate])
        cohort = patients.loc[rows.index.unique()]
        delta, (lo, hi) = paired_bootstrap(cohort, pair)
        gain = block[candidate] - block.baseline
        np.testing.assert_allclose(delta, gain.mean(), atol=1e-10)
        result.append(dict(scenario=scenario, patients=len(cohort), recipe=candidate,
                           baseline=block.baseline.mean(), candidate=block[candidate].mean(),
                           gain=delta, lower=lo, upper=hi, wins=int((gain > 0).sum()),
                           original=gain[block.split == "original"].mean(),
                           repeat=gain[block.split == "repeat"].mean()))
    return pd.DataFrame(result)


def drift(predictions):
    ranks = {}
    for scenario in SCENARIOS:
        block = predictions[predictions.scenario == scenario].reset_index().set_index(KEYS)
        ranks[scenario] = block[list(TRIAL_WEIGHTS)].groupby(level=[0, 1]).rank(pct=True)
    base = ranks.pop("registry")
    return pd.DataFrame({name: (risk - base).abs().mean() for name, risk in ranks.items()}).T


if __name__ == "__main__":
    patients = read_table(ROOT / "train.csv").set_index(ID)
    metrics, predictions = evaluate(patients, inputs(patients))
    candidate, means = select(metrics)
    print("Five stress tests", means.round(5).to_string(), "Selected", candidate, sep="\n", flush=True)
    metrics.to_csv(OUT / "trial_folds.csv", index=False)
    means.to_csv(OUT / "trial_screen.csv")
    changes = drift(predictions)
    changes.to_csv(OUT / "trial_drift.csv")
    print(changes.round(5).to_string(), flush=True)
    summary = compare(patients, metrics, predictions, candidate)
    summary.to_csv(OUT / "trial_summary.csv", index=False)
    print(summary.round(5).to_string(index=False))
