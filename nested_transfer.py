"""Research-only nested registry transfer benchmark; never reads test patients.

Choose a fixed Probit/core-Cox rank blend on source-only inner folds, then
evaluate against a completely held-out proxy population. The outer groups
overlap between experiments; they are not independent clinical trial cohorts.
"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

WEIGHTS = (0., .10, .25, .50)
SCENARIOS = ("normal", "scheduled", "no_qs")
DOMAINS = ("monitored", "surveys", "therapy2")
INNER_SEED = 9371
MIN_GAIN = .001


def holdouts(proxy, domains=DOMAINS):
    """Hold out BOTH sides of each predeclared proxy, one at a time."""
    if not proxy.index.is_unique:
        raise ValueError("Duplicate patient IDs")
    for name in domains:
        if proxy[name].isna().any() or not proxy[name].isin([True, False]).all():
            raise ValueError(f"Invalid domain {name}")
        for value in (False, True):
            mask = proxy[name].to_numpy(dtype=bool) == value
            if not mask.any() or mask.all():
                raise ValueError(f"Empty source or target for {name}={value}")
            yield f"{name}={int(value)}", np.flatnonzero(~mask), np.flatnonzero(mask)


def blend_scores(base, core, weights=WEIGHTS):
    """Rank both scores within the same held-out population; larger = riskier."""
    if (not base.index.equals(core.index) or not base.index.is_unique
            or not np.isfinite(base).all() or not np.isfinite(core).all()):
        raise ValueError("Invalid or misaligned component predictions")
    if not weights or any(not 0 <= w <= 1 for w in weights):
        raise ValueError("Invalid weights")
    # Preserve the submitted Probit ordering and its published numeric ranks.
    if not base.between(0, 1).all():
        raise ValueError("Expected Probit ranks in [0,1]")
    ranks = core.rank(pct=True)
    return pd.DataFrame({w: (1-w)*base + w*ranks for w in weights}, index=base.index)


def select_weight(inner, min_gain=MIN_GAIN):
    """Select on worst mean scenario gain vs Probit, not on outer outcomes.

    A nonzero weight must improve *every* inner scenario by at least min_gain.
    Prefer the smaller core weight on ties. Otherwise keep Probit untouched.
    """
    needed = {"fold", "scenario", "weight", "c_index"}
    if not needed.issubset(inner) or inner.empty:
        raise ValueError("Missing inner scores")
    if inner.duplicated(["fold", "scenario", "weight"]).any():
        raise ValueError("Duplicate inner evaluations")
    if not np.isfinite(inner.c_index).all() or not inner.c_index.between(0, 1).all():
        raise ValueError("Invalid inner C-index")
    pivot = inner.pivot(index=["fold", "scenario"], columns="weight", values="c_index")
    if (set(pivot.columns) != set(WEIGHTS) or pivot.isna().any().any()
            or set(pivot.index.get_level_values("scenario")) != set(SCENARIOS)
            or any(set(g.index.get_level_values("scenario")) != set(SCENARIOS)
                   for _, g in pivot.groupby(level="fold"))):
        raise ValueError("Unmatched inner score grid")
    gain = pivot.sub(pivot[0.], axis=0).groupby(level="scenario").mean()
    worst = gain.min(axis=0)
    eligible = [w for w in WEIGHTS if w and worst[w] >= min_gain]
    chosen = max(eligible, key=lambda w: (worst[w], -w)) if eligible else 0.
    return chosen, worst


def run_nested(patients, proxy, predict, score, *, domains=DOMAINS, n_splits=3):
    """Predict callback gets fitting/evaluation indices, never target outcomes.

    The callback must refit components on `fit` and return per-scenario
    risk frames indexed by the validation patients, with columns base/core.
    Only the scoring callback is used to inspect evaluation outcomes.
    """
    if not patients.index.equals(proxy.index) or not patients.index.is_unique:
        raise ValueError("Misaligned patients and proxy groups")
    if not patients.PROGRESS.isin([0,1]).all() or not patients.STUDYTYPE.eq(2).all():
        raise ValueError("Expected labeled registry-only patients")
    inner_records, outer_records, choices = [], [], []

    def evaluate(fit, val, meta):
        if np.intersect1d(fit, val).size:
            raise ValueError("Overlapping fitting and validation patients")
        predictions = predict(fit, val)
        if set(predictions) != set(SCENARIOS):
            raise ValueError("Unexpected prediction scenarios")
        rows = []
        for scenario in SCENARIOS:
            frame = predictions[scenario]
            y = patients.iloc[val]
            if not frame.index.equals(y.index):
                raise ValueError("Prediction IDs must match held-out patients")
            for weight, risk in blend_scores(frame.base, frame.core).items():
                rows.append(dict(**meta, scenario=scenario, weight=weight,
                                 n=len(y), events=int(y.PROGRESS.sum()),
                                 c_index=float(score(y, risk))))
        return rows

    for name, source, target in holdouts(proxy, domains):
        # Stratify only on outcomes in the allowed source cohort.
        labels = patients.PROGRESS.iloc[source]
        if labels.value_counts().reindex([0,1], fill_value=0).min() < n_splits:
            raise ValueError(f"Insufficient source events/censoring in {name}")
        cv = StratifiedKFold(n_splits, shuffle=True, random_state=INNER_SEED)
        inner = []
        for fold, (i,j) in enumerate(cv.split(source, labels), 1):
            inner += evaluate(source[i], source[j], dict(domain=name, fold=fold))
        chosen, worst = select_weight(pd.DataFrame(inner))
        inner_records += inner
        choices.append(dict(domain=name, source_n=len(source), target_n=len(target),
                            chosen_weight=chosen, **{f"worst_gain_{w:g}": worst[w] for w in WEIGHTS}))
        # Evaluate every frozen weight for diagnosis only; selection is already locked.
        outer = evaluate(source, target, dict(domain=name, chosen_weight=chosen))
        for row in outer:
            row["selected"] = row["weight"] == chosen
        outer_records += outer
        print(name, "chosen core weight", chosen, "target n", len(target), flush=True)
    return pd.DataFrame(inner_records), pd.DataFrame(outer_records), pd.DataFrame(choices)


def summarize(outer):
    selected = outer.loc[outer.selected].set_index(["domain", "scenario"])
    baseline = outer.loc[outer.weight.eq(0)].set_index(["domain", "scenario"])
    if not selected.index.is_unique or not baseline.index.is_unique or set(selected.index) != set(baseline.index):
        raise ValueError("Unmatched selected and baseline scores")
    out = selected[["n", "events", "chosen_weight", "c_index"]].rename(columns={"c_index":"selected_c"})
    out["probit_c"] = baseline.c_index
    out["gain"] = out.selected_c - out.probit_c
    return out.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    # Heavy imports only for the real experiment: the protocol tests use a fake predictor.
    from domain import domain_views, fit_panel
    from peak_reference import load_probit
    from probit import predict_families, probit_ranks
    from transfer_checks import mask_questionnaires
    from trio_experiment import single_thread
    from validate import score

    module = load_probit()
    module.torch.set_num_threads(1)
    module.CatBoostRegressor = single_thread(module.CatBoostRegressor)
    p, proxy, views = domain_views(module, args.root, "train")
    views["no_qs"] = mask_questionnaires(views["normal"])

    def predict(fit, val):
        # The core panel excludes questionnaire features; its scheduled query
        # is identical across these scenarios. Refit it once for this split.
        panel, _ = fit_panel(views["scheduled"].iloc[fit], p.iloc[fit],
                             proxy.iloc[fit], views["scheduled"].iloc[val])
        query = pd.concat([views[name].iloc[val] for name in SCENARIOS])
        raw = predict_families(module, views["normal"].iloc[fit], p.iloc[fit], query)
        result = {}
        for i, name in enumerate(SCENARIOS):
            scores = raw.iloc[i*len(val):(i+1)*len(val)]
            result[name] = pd.DataFrame({"base": probit_ranks(module, scores), "core": panel.core})
        return result

    inner, outer, choices = run_nested(p, proxy, predict, score)
    comparison = summarize(outer)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    for name, frame in (("inner", inner), ("outer", outer), ("choices", choices), ("summary", comparison)):
        frame.to_csv(args.out / f"nested_transfer_{name}.csv", index=False)
    print(comparison.round(6).to_string(index=False))
    print("Descriptive mean/min gain (correlated proxy groups; not a trial score):",
          comparison.gain.mean(), comparison.gain.min())


if __name__ == "__main__":
    main()
