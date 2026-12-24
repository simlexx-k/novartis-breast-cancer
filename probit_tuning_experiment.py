"""Matched outer validation for the Probit kernel tuning experiment."""
import argparse
from time import perf_counter

import numpy as np
import pandas as pd

from features import ID, read_table
from peak_reference import load_probit
from probit import FAMILY_WEIGHTS, features_v3, probit_ranks
from probit_tuning import bagged_kernels, kernel_path, tuned_ranks
from trio_experiment import OUT, ROOT, SPLITS, folds
from validate import score

PENALTIES = (.005, .015, .045, .135)
AFT_SHARES = (.1, .2, .3, .4)


def tuning_grid(m, x, p, cache):
    rows = []
    for split, seed, fold, fit, val in folds(p):
        if split != "original":
            continue
        start = perf_counter()
        train = x.iloc[fit]
        valid = p.iloc[val]
        raw = cache.loc[seed, fold, "registry"].loc[valid.index]
        cols = m.select_usable_c3(train)
        paths = kernel_path(m, train[cols], p.iloc[fit], x.iloc[val][cols], PENALTIES)
        for penalty, kernels in [(None, raw), *paths.items()]:
            current = raw.assign(kernel=kernels.kernel, gap=kernels.gap)
            for share in AFT_SHARES:
                c = score(valid, tuned_ranks(m, current, share))
                rows.append(dict(seed=seed, fold=fold, solver="torch" if penalty is None else "scipy",
                                 l2=penalty or .015, aft=share, c=c))
        print(seed, fold, round(perf_counter()-start, 2), flush=True)
    grid = pd.DataFrame(rows)
    grid.to_csv(OUT / "probit_grid.csv", index=False)
    print(grid.groupby(["solver", "l2", "aft"]).c.mean().unstack().round(6))


def load_cache():
    return pd.read_csv(OUT / "probit_oof.csv", dtype={ID: str},
                       converters=dict.fromkeys([*FAMILY_WEIGHTS, "probit"], float)
                       ).set_index(["seed", "fold", "scenario", ID]).sort_index()


def select_grid(grid):
    options = [("torch", .015), *(("scipy", penalty) for penalty in PENALTIES)]
    expected = {(seed, fold, solver, l2, share)
                for seed in SPLITS["original"] for fold in range(1, 6)
                for solver, l2 in options for share in AFT_SHARES}
    observed = set(grid[["seed", "fold", "solver", "l2", "aft"]].itertuples(index=False, name=None))
    if len(grid) != len(expected) or observed != expected or not grid.c.between(0, 1).all():
        raise ValueError("Incomplete original grid")
    return grid.groupby(["solver", "l2", "aft"]).c.mean().idxmax()


def evaluate(m, frames, p, cache, solver, l2, share):
    keys = ["seed", "fold", ID]
    masks = pd.read_csv(OUT / "trial_inputs.csv", dtype={ID: str}).set_index(keys).sort_index()
    if not cache.index.is_unique or not masks.index.is_unique:
        raise ValueError("Duplicate held-out rows")
    records, held = [], []
    for split, seed, fold, fit, val in folds(p):
        start = perf_counter()
        train = frames["registry"].iloc[fit]
        valid = p.index[val]
        cols = m.select_usable_c3(train)
        query = pd.concat([frame.iloc[val][cols] for frame in frames.values()])
        if solver == "scipy":
            full = kernel_path(m, train[cols], p.iloc[fit], query, [l2])[l2]
        bags = bagged_kernels(m, train[cols], p.iloc[fit], query, l2)
        for n, name in enumerate(frames):
            block = slice(n * len(val), (n + 1) * len(val))
            raw = cache.loc[seed, fold, name].loc[valid]
            np.testing.assert_array_equal(probit_ranks(m, raw[list(FAMILY_WEIGHTS)]), raw.probit)
            scores = pd.DataFrame(dict(baseline=raw.probit, reweighted=tuned_ranks(m, raw, share)))
            if solver == "scipy":
                raw = raw.assign(**{k: full.iloc[block][k] for k in full})
            scores["tuned"] = tuned_ranks(m, raw, share)
            scores["bagged"] = tuned_ranks(m, raw, share, [b.iloc[block] for b in bags])
            groups = {name: scores}
            if name == "registry":
                for subgroup in ("dense", "therapy"):
                    groups[subgroup] = scores.loc[masks.loc[seed, fold].loc[valid, subgroup]]
            for scenario, predictions in groups.items():
                info = dict(split=split, seed=seed, fold=fold, scenario=scenario)
                y = p.loc[predictions.index]
                records.append(dict(**info, **{k: score(y, predictions[k]) for k in scores}))
                held.append(predictions.assign(**info))
        print(split, seed, fold, round(perf_counter()-start, 2), flush=True)
        pd.DataFrame(records).to_csv(OUT / "probit_tuned_folds.csv", index=False)
    pd.concat(held).to_csv(OUT / "probit_tuned_oof.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", action="store_true")
    args = parser.parse_args()
    module = load_probit()
    module.torch.set_num_threads(1)
    patients = read_table(ROOT / "train.csv").set_index(ID)
    views = features_v3(module, ROOT, "train", stress=not args.grid)
    data = load_cache()
    if args.grid:
        tuning_grid(module, views, patients, data)
    else:
        choice = select_grid(pd.read_csv(OUT / "probit_grid.csv"))
        print("Selected solver, L2 and AFT share", choice, flush=True)
        evaluate(module, views, patients, data, *choice)
