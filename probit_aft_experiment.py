"""Compare V13's full CatBoost refit with the four-seed fit on identical folds."""
from time import perf_counter

import pandas as pd

from features import ID, read_table
from peak_reference import load_probit
from probit import REFIT_SEEDS, features_v3
from probit_tuning import tuned_ranks
from probit_tuning_experiment import load_cache, select_grid
from trio_experiment import OUT, ROOT, folds, single_thread


def evaluate_aft(m, frames, p, cache, share):
    held = []
    for split, seed, fold, fit, val in folds(p):
        start = perf_counter()
        train = frames["registry"].iloc[fit]
        cols = m.select_usable_c3(train)
        valid = p.index[val]
        query = pd.concat([frame.iloc[val][cols] for frame in frames.values()])
        y = p.iloc[fit]
        if not train.index.equals(y.index) or not train.index.intersection(query.index).empty:
            raise ValueError("Misaligned or overlapping patients")
        model = m.MultiScaleCatAFT(seeds=REFIT_SEEDS)
        model.fit(train[cols], y.PROGRESSDAY.to_numpy(float), y.PROGRESS.to_numpy(int))
        result = model.predict(query)
        for n, name in enumerate(frames):
            raw = cache.loc[seed, fold, name].loc[valid]
            aft = result[n * len(val):(n + 1) * len(val)]
            pred = raw.assign(aft=aft)
            scores = pd.DataFrame(dict(aft12=tuned_ranks(m, pred, .30),
                                       aft12_weighted=tuned_ranks(m, pred, share)))
            held.append(scores.assign(split=split, seed=seed, fold=fold, scenario=name))
        print(split, seed, fold, round(perf_counter()-start, 2), flush=True)
        pd.concat(held).to_csv(OUT / "probit_aft_oof.csv")


if __name__ == "__main__":
    module = load_probit()
    module.CatBoostRegressor = single_thread(module.CatBoostRegressor)
    patients = read_table(ROOT / "train.csv").set_index(ID)
    views = features_v3(module, ROOT, "train", stress=True)
    _, share = select_grid(pd.read_csv(OUT / "probit_grid.csv"))
    evaluate_aft(module, views, patients, load_cache(), share)
