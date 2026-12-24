"""Test fixed V13 Probit weights against both recipes from submission 60352060."""
import numpy as np
import pandas as pd

from compare import paired_bootstrap
from features import ID, read_table
from probit import FAMILY_WEIGHTS, blend_probit
from trial_branch import trial_risk
from trial_report import CHECKS, KEYS, inputs
from trial_shift import SCENARIOS
from trio_candidate import trio_blend
from trio_experiment import OUT, ROOT
from validate import score

BLENDS = {"baseline": 0., "p05": .05, "p10": .10, "p20": .20}
EXPLORATORY = {"p35": .35, "p50": .50, "p65": .65, "p80": .80, "p100": 1.}
SHIFTS = ("registry", "no_codes", "no_ecg")


def matched_inputs(patients):
    panel = inputs(patients)
    trio = pd.read_csv(OUT / "trio_5_oof.csv", dtype={ID: str},
                       converters={"trio": float}).set_index(KEYS)
    pred = pd.read_csv(OUT / "probit_oof.csv", dtype={ID: str},
                       converters=dict.fromkeys([*FAMILY_WEIGHTS, "probit"], float))
    if set(pred.scenario) != set(SHIFTS):
        raise ValueError("Expected original, uncoded and ECG-free predictions")
    for block in [trio, *(rows.set_index(KEYS) for _, rows in pred.groupby("scenario"))]:
        if not block.index.is_unique or not panel.index.sort_values().equals(block.index.sort_values()):
            raise ValueError("Mismatched validation patients")
    scores = pred.set_index([*KEYS, "scenario"]).probit.unstack()
    raw = pred[pred.scenario == "registry"].set_index(KEYS)[list(FAMILY_WEIGHTS)]
    return panel.join(trio.trio).join(scores.add_prefix("probit_")).join(raw)


def score_blends(base, probit):
    return pd.DataFrame({name: blend_probit(base, probit, w)
                         for name, w in (BLENDS | EXPLORATORY).items()})


def fold_predictions(rows):
    # Fixed schedules affect neither the values nor dates used to derive v3 physiology.
    normal = rows.probit_registry
    registry = trio_blend(rows.registry, rows.trio, pd.Series(2, index=rows.index))
    yield "registry", "registry", score_blends(registry, normal)
    for scenario in SCENARIOS:
        parts = rows[["pfn"]].assign(baseline=rows[scenario], trio=rows[f"trio_{scenario}"])
        trial = trial_risk(parts, "with_pfn")
        risk = normal if scenario == "fixed_schedule" else rows[f"probit_{scenario}"]
        pred = score_blends(trial, risk)
        yield "trial", scenario, pred
        if scenario == "registry":
            for key in ("dense", "therapy"):
                yield "trial", key, pred.loc[rows[key]]


def evaluate(patients, data):
    summaries, predictions, families = [], [], []
    for (seed, fold), block in data.groupby(level=["seed", "fold"]):
        rows = block.droplevel(["seed", "fold"])
        label = dict(split=rows.split.iloc[0], seed=seed, fold=fold)
        raw = rows[list(FAMILY_WEIGHTS)]
        plain = (raw.rank(pct=True) * pd.Series(FAMILY_WEIGHTS)).sum(axis=1)
        diagnostic = raw.assign(plain=plain, probit=rows.probit_registry)
        p = patients.loc[rows.index]
        families.append(dict(**label, **{k: score(p, diagnostic[k]) for k in diagnostic}))
        for branch, scenario, pred in fold_predictions(rows):
            info = dict(**label, branch=branch, scenario=scenario)
            y = patients.loc[pred.index]
            summaries.append(dict(**info, **{k: score(y, pred[k]) for k in pred}))
            predictions.append(pred.assign(**info))
    return pd.DataFrame(summaries), pd.concat(predictions), pd.DataFrame(families)


def selection_scores(metrics):
    registry = metrics.branch == "registry"
    trial = (metrics.branch == "trial") & metrics.scenario.isin(CHECKS)
    return metrics.loc[registry | trial]


def report(patients, metrics, predictions, data):
    summary = []
    for branch, block in selection_scores(metrics).groupby("branch"):
        first = block[block.split == "original"]
        winner = first[list(BLENDS)].mean().idxmax()
        groups = {"registry": patients.index} if branch == "registry" else {
            name: patients.index if name in SCENARIOS else data[data[name]].index.unique(ID)
            for name in CHECKS}
        for split, scores in block.groupby("split"):
            mask = (predictions.branch == branch) & (predictions.split == split)
            held = predictions[mask & predictions.scenario.isin(groups)]
            # The 100% run is exploratory. Keep it out of the original weight selection.
            for name, weight in (BLENDS | {"p100": 1.}).items():
                change = scores[name] - scores.baseline
                delta = lo = hi = 0.
                if weight:
                    pair = held[["seed", "fold", "scenario", "baseline"]].assign(hybrid=held[name])
                    delta, (lo, hi) = paired_bootstrap(patients, pair, cohorts=groups)
                    np.testing.assert_allclose(delta, change.mean(), atol=1e-10)
                by_fold = change.groupby([scores.seed, scores.fold]).mean()
                summary.append(dict(branch=branch, split=split, weight=weight, selected=name == winner,
                                    exploratory=name in EXPLORATORY,
                                    score=scores[name].mean(), delta=delta, lower=lo, upper=hi,
                                    wins=int((by_fold > 0).sum())))
    return pd.DataFrame(summary)


if __name__ == "__main__":
    patients = read_table(ROOT / "train.csv").set_index(ID)
    data = matched_inputs(patients)
    metrics, predictions, families = evaluate(patients, data)
    metrics.to_csv(OUT / "probit_folds.csv", index=False)
    families.to_csv(OUT / "probit_families.csv", index=False)
    extra = selection_scores(metrics).groupby(["branch", "split"])[list(EXPLORATORY)].mean()
    extra.to_csv(OUT / "probit_exploratory.csv")
    print("Exploratory weights", extra.round(6).to_string(), sep="\n")
    print(families.groupby("split").mean()[[*FAMILY_WEIGHTS, "plain", "probit"]].round(6).to_string())
    print(metrics.groupby(["branch", "split", "scenario"])[list(BLENDS)].mean().round(6).to_string(), flush=True)
    summary = report(patients, metrics, predictions, data)
    summary.to_csv(OUT / "probit_summary.csv", index=False)
    print(summary.round(6).to_string(index=False))
