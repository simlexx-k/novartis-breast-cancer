"""Measure the contribution of each disease-site interaction by refitting both kernels."""
from time import perf_counter

import numpy as np
import pandas as pd

from features import ID, read_table
from peak_reference import load_probit
from probit import FAMILY_WEIGHTS, features_v3, probit_ranks
from probit_features import burden_features, feature_kernels
from probit_tuning_experiment import load_cache
from trio_experiment import OUT, ROOT, SPLITS, folds
from validate import score


def omissions(columns):
    if len(set(columns)) != len(columns) or len(columns) != 8:
        raise ValueError("Expected eight distinct disease-site interactions")
    return {"omit_" + k: tuple(c for c in columns if c != k) for k in columns}


def select_interactions(metrics):
    """Keep positive mean contributions replicated on >=2 original split seeds."""
    original = metrics[metrics.split == "original"].set_index(["seed", "fold"])
    expected = pd.MultiIndex.from_product([SPLITS["original"], range(1, 6)])
    if not original.sort_index().index.equals(expected):
        raise ValueError("Incomplete original splits")
    omitted = original.filter(regex="^omit_")
    gains = omitted.rsub(original.burden, axis=0)
    if gains.shape[1] != 8 or not np.isfinite(gains.to_numpy()).all():
        raise ValueError("Expected eight complete removal comparisons")
    stable = (gains.groupby(level="seed").mean() > 0).sum() >= 2
    return tuple(k.removeprefix("omit_") for k in gains if stable[k] and gains[k].mean() > 0)


def selected_features():
    return select_interactions(pd.read_csv(OUT / "probit_ablation_folds.csv"))


def feature_cache():
    ref = pd.read_csv(OUT / "probit_feature_oof.csv", dtype={ID: str},
                      converters=dict.fromkeys(["baseline", "control", "burden"], float))
    ref = ref.set_index(["seed", "fold", "scenario", ID]).sort_index()
    if not ref.index.is_unique:
        raise ValueError("Duplicate patient predictions")
    return ref[["baseline", "control", "burden"]]


def rank_with_kernels(m, raw, pred):
    if not pred.index.equals(raw.index):
        raise ValueError("Misaligned kernel scores")
    return probit_ranks(m, raw[list(FAMILY_WEIGHTS)].assign(kernel=pred.kernel, gap=pred.gap))


def run():
    m = load_probit()
    m.torch.set_num_threads(1)
    p = read_table(ROOT / "train.csv").set_index(ID)
    x = features_v3(m, ROOT, "train")
    extra = burden_features(x)
    x = x.join(extra)
    subsets = omissions(extra.columns)
    cache, ref = load_cache(), feature_cache()
    if not x.index.equals(p.index) or not cache.index.is_unique:
        raise ValueError("Misaligned training patients or duplicated controls")
    rows, held = [], []
    selected = None
    for split, seed, fold, i, j in folds(p):
        if split == "repeat" and selected is None:
            selected = select_interactions(pd.DataFrame(rows))
            print("Original selection", selected, flush=True)
        start = perf_counter()
        y = p.iloc[j]
        raw = cache.loc[seed, fold, "registry"].loc[y.index]
        scores = ref.loc[seed, fold, "registry"].loc[y.index].copy()
        np.testing.assert_array_equal(scores.baseline, raw.probit)
        # Reproduce the full fit before applying the first omission in each split.
        variants = dict(subsets)
        if fold == 1:
            variants["full"] = tuple(extra.columns)
        for name, pred in feature_kernels(m, x.iloc[i], p.iloc[i], x.iloc[j], variants, subsets=variants):
            risk = rank_with_kernels(m, raw, pred)
            if name == "full":
                np.testing.assert_array_equal(risk, scores.burden)
            else:
                scores[name] = risk
        meta = dict(split=split, seed=seed, fold=fold)
        rows.append(dict(**meta, **{k: score(y, scores[k]) for k in scores}))
        held.append(scores.assign(**meta))
        print(split, seed, fold, round(perf_counter()-start, 2), flush=True)
        pd.DataFrame(rows).to_csv(OUT / "probit_ablation_folds.csv", index=False)
    pd.concat(held).to_csv(OUT / "probit_ablation_oof.csv")


if __name__ == "__main__":
    run()
