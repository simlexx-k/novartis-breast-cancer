"""Matched validation of extra features in Probit's polynomial rankers."""
from time import perf_counter

import numpy as np
import pandas as pd

from features import ID, read_table
from peak_reference import load_probit
from probit import FAMILY_WEIGHTS, features_v3, predict_families, probit_ranks
from probit_features import FEATURE_VARIANTS, extra_features, feature_kernels
from probit_tuning_experiment import load_cache
from trio_experiment import OUT, ROOT, SPLITS, folds, single_thread
from validate import score

MODELS = ["baseline", "control", *FEATURE_VARIANTS]
KEYS = ["split", "seed", "fold", "scenario"]


def select_variant(metrics):
    original = metrics[(metrics.split == "original") & (metrics.scenario == "registry")]
    expected = {(seed, fold) for seed in SPLITS["original"] for fold in range(1, 6)}
    if (len(original) != 15 or set(zip(original.seed, original.fold)) != expected
            or not np.isfinite(original[list(FEATURE_VARIANTS)].to_numpy()).all()):
        raise ValueError("Expected 15 original registry folds")
    return original[list(FEATURE_VARIANTS)].mean().idxmax()


def run():
    m = load_probit()
    m.torch.set_num_threads(1)
    patients = read_table(ROOT / "train.csv").set_index(ID)
    frames = features_v3(m, ROOT, "train", stress=True)
    extra = extra_features(ROOT, "train", frames["registry"])
    print(extra.agg(["count", "nunique"]).T, flush=True)
    views = {name: x.join(extra) for name, x in frames.items()}
    cache = load_cache()
    masks = pd.read_csv(OUT / "trial_inputs.csv", dtype={ID: str}).set_index(["seed", "fold", ID]).sort_index()
    if not cache.index.is_unique or not masks.index.is_unique:
        raise ValueError("Duplicate held-out rows")
    rows, held = [], []
    winner = None
    for split, seed, fold, i, j in folds(patients):
        if split == "repeat" and winner is None:
            winner = select_variant(pd.DataFrame(rows))
            print("Selected on original folds", winner, flush=True)
        start = perf_counter()
        val = patients.index[j]
        query = pd.concat([x.iloc[j] for x in views.values()])
        predictions = dict(feature_kernels(m, views["registry"].iloc[i], patients.iloc[i],
                                           query, MODELS[1:]))
        for n, scenario in enumerate(views):
            raw = cache.loc[seed, fold, scenario].loc[val]
            base = raw[list(FAMILY_WEIGHTS)]
            scores = pd.DataFrame({"baseline": probit_ranks(m, base)})
            np.testing.assert_array_equal(scores.baseline, raw.probit)
            for variant, pred in predictions.items():
                block = pred.iloc[n*len(j):(n+1)*len(j)]
                if not block.index.equals(val):
                    raise ValueError("Misaligned kernel output")
                scores[variant] = probit_ranks(m, base.assign(kernel=block.kernel, gap=block.gap))
            groups = {scenario: scores}
            if scenario == "registry":
                for key in ("dense", "therapy"):
                    groups[key] = scores.loc[masks.loc[seed, fold].loc[val, key]]
            for name, group in groups.items():
                meta = dict(split=split, seed=seed, fold=fold, scenario=name)
                y = patients.loc[group.index]
                rows.append(dict(**meta, **{k: score(y, group[k]) for k in MODELS}))
                held.append(group.assign(**meta))
        print(split, seed, fold, round(perf_counter()-start, 2), flush=True)
        pd.DataFrame(rows).to_csv(OUT / "probit_feature_folds.csv", index=False)
    pd.concat(held).to_csv(OUT / "probit_feature_oof.csv")


def treatment_holdouts(interactions=None):
    """Refit both controls and the chosen variant after removing a whole therapy group."""
    m = load_probit()
    m.torch.set_num_threads(1)
    m.CatBoostRegressor = single_thread(m.CatBoostRegressor)
    p = read_table(ROOT / "train.csv").set_index(ID)
    x = features_v3(m, ROOT, "train")
    x = x.join(extra_features(ROOT, "train", x))
    winner = select_variant(pd.read_csv(OUT / "probit_feature_folds.csv"))
    results = []
    for key in ("THERAPY1", "THERAPY2"):
        held = p[key].eq(1)
        train, y, query = x.loc[~held], p.loc[~held], x.loc[held]
        raw = predict_families(m, train, y, query)
        values = {"baseline": score(p.loc[held], probit_ranks(m, raw))}
        for name, pred in feature_kernels(m, train, y, query, ["control", winner]):
            risk = probit_ranks(m, raw.assign(kernel=pred.kernel, gap=pred.gap))
            values[name] = score(p.loc[held], risk)
        if interactions is not None:
            _, pred = next(feature_kernels(m, train, y, query, ["subset"],
                                           subsets={"subset": interactions}))
            values["subset"] = score(p.loc[held], probit_ranks(m, raw.assign(
                kernel=pred.kernel, gap=pred.gap)))
        results.append(dict(group=key, patients=len(query), **values))
    summary = pd.DataFrame(results)
    prefix = "probit_feature" if interactions is None else "probit_subset"
    summary.to_csv(OUT / f"{prefix}_treatment.csv", index=False)
    print(summary.round(6).to_string(index=False))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdouts", action="store_true")
    if parser.parse_args().holdouts:
        treatment_holdouts()
    else:
        run()
