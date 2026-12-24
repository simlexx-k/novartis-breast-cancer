"""Refit the interaction subset chosen by original-fold removal tests."""
import numpy as np
import pandas as pd

from features import ID, read_table
from peak_reference import load_probit
from probit import features_v3
from probit_ablation import feature_cache, rank_with_kernels, selected_features
from probit_features import burden_features, feature_kernels
from probit_tuning_experiment import load_cache
from trio_experiment import OUT, ROOT, folds
from validate import score

COMPARISONS = ["baseline", "control", "burden", "subset"]
KEYS = ["split", "seed", "fold", "scenario"]


def run():
    selected = selected_features()
    print("Refitting", selected, flush=True)
    m = load_probit()
    m.torch.set_num_threads(1)
    p = read_table(ROOT / "train.csv").set_index(ID)
    frames = features_v3(m, ROOT, "train", stress=True)
    frames = {name: x.join(burden_features(x)) for name, x in frames.items()}
    cache, ref = load_cache(), feature_cache()
    if not cache.index.is_unique or not all(x.index.equals(p.index) for x in frames.values()):
        raise ValueError("Invalid baseline cache or feature alignment")
    rows, held = [], []
    for split, seed, fold, i, j in folds(p):
        val = p.index[j]
        query = pd.concat([frame.iloc[j] for frame in frames.values()])
        _, pred = next(feature_kernels(m, frames["registry"].iloc[i], p.iloc[i], query,
                                       ["subset"], subsets={"subset": selected}))
        for n, scenario in enumerate(frames):
            raw = cache.loc[seed, fold, scenario].loc[val]
            block = pred.iloc[n*len(j):(n+1)*len(j)]
            ranks = rank_with_kernels(m, raw, block)
            groups = [scenario]
            if scenario == "registry":
                groups.extend(["dense", "therapy"])
            for name in groups:
                scores = ref.loc[seed, fold, name].copy()
                if name == scenario and set(scores.index) != set(val):
                    raise ValueError("Mismatched reference fold")
                scores["subset"] = ranks.loc[scores.index]
                meta = dict(split=split, seed=seed, fold=fold, scenario=name)
                y = p.loc[scores.index]
                rows.append(dict(**meta, **{k: score(y, scores[k]) for k in COMPARISONS}))
                held.append(scores.assign(**meta))
        print(split, seed, fold, flush=True)
    metrics = pd.DataFrame(rows).set_index(KEYS).sort_index()
    prior = pd.read_csv(OUT / "probit_feature_folds.csv").set_index(KEYS).sort_index()
    if not metrics.index.equals(prior.index) or len(metrics) != 150:
        raise ValueError("Expected five matched scenarios on all 30 folds")
    refs = COMPARISONS[:-1]
    np.testing.assert_allclose(metrics[refs], prior[refs], atol=1e-12, rtol=0)
    metrics.to_csv(OUT / "probit_subset_folds.csv")
    pd.concat(held).to_csv(OUT / "probit_subset_oof.csv")
    print(metrics.groupby(["split", "scenario"]).mean().round(6))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdouts", action="store_true")
    if parser.parse_args().holdouts:
        from probit_feature_experiment import treatment_holdouts
        treatment_holdouts(selected_features())
    else:
        run()
