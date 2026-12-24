"""Fit V13's Probit rankers once per matched fold, scoring all shifts together."""
from time import perf_counter

import pandas as pd

from features import ID, read_table
from peak_reference import load_probit
from probit import features_v3, predict_families, probit_ranks
from trio_experiment import OUT, ROOT, folds, single_thread


def run():
    module = load_probit()
    module.torch.set_num_threads(2)
    module.CatBoostRegressor = single_thread(module.CatBoostRegressor)
    p = read_table(ROOT / "train.csv").set_index(ID)
    frames = features_v3(module, ROOT, "train", stress=True)
    x = frames["registry"]
    if not x.index.equals(p.index):
        raise ValueError("Mismatched training features")
    results = []
    for split, seed, fold, fit, val in folds(p):
        start = perf_counter()
        valid = pd.concat([frame.iloc[val] for frame in frames.values()])
        raw = predict_families(module, x.iloc[fit], p.iloc[fit], valid)
        for i, name in enumerate(frames):
            block = raw.iloc[i * len(val):(i + 1) * len(val)]
            pred = probit_ranks(module, block)
            results.append(block.assign(probit=pred, split=split, seed=seed, fold=fold, scenario=name))
        print(seed, fold, len(module.select_usable_c3(x.iloc[fit])), "fields",
              f"{perf_counter()-start:.1f}s", flush=True)
    pd.concat(results).to_csv(OUT / "probit_oof.csv")


if __name__ == "__main__":
    run()
