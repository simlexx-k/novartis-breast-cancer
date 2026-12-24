"""Matched forest and history ablations. Writes only private fold predictions."""
from time import perf_counter
import numpy as np
import pandas as pd

from features import ID, read_table
from oblique import forest_risk, treatment_history
from peak_reference import load_probit
from probit import FAMILY_WEIGHTS, features_v3, probit_ranks
from transfer import CLINICAL, trial_components, trial_scores
from trio_experiment import ROOT, OUT, folds

KEYS = ["seed","fold","scenario",ID]


def forest_predictions(module, train, labels, valid, history):
    if (not train.index.equals(labels.index) or not train.index.is_unique or not valid.index.is_unique
            or len(train.index.intersection(valid.index))):
        raise ValueError("Invalid training or evaluation IDs")
    cols = [c for c in CLINICAL if c in train and train[c].nunique() > 1]
    out = {}
    for name, extra in [("forest", []), ("history", history)]:
        keep = cols + [c for c in extra if train[c].nunique() > 1]
        state = module.prep_fit(train[keep])
        a,b = module.prep_apply(state, train), module.prep_apply(state, valid)
        out[name] = forest_risk(a, labels.PROGRESSDAY-99, labels.PROGRESS, b)
    return pd.DataFrame(out,index=valid.index).rank(pct=True)


def augment(module, x, p, extra, queries):
    if (not x.index.equals(p.index) or not x.index.is_unique
            or len(x.index.intersection(queries.index))):
        raise ValueError("Invalid fitting patients or overlapping queries")
    cols = module.select_usable_c3(x) + [c for c in extra if x[c].nunique() > 1]
    pred = {}
    for name, alpha in [("kernel",0.), ("gap",.35)]:
        ranker = module.Poly2KernelPairwise(alpha=alpha)
        ranker.fit(x[cols],p.PROGRESSDAY.to_numpy(float),p.PROGRESS.to_numpy(int))
        pred[name] = ranker.predict(queries[cols])
    return pd.DataFrame(pred,index=queries.index)


def run():
    m = load_probit()
    m.torch.set_num_threads(1)
    p = read_table(ROOT / "train.csv").set_index(ID)
    hx = treatment_history(read_table(ROOT / "train/PriorMED.csv"),p.index)
    views = {name: df.join(hx) for name,df in features_v3(m, ROOT, "train",stress=True).items()}
    x = views["registry"]
    if not all(df.index.equals(p.index) for df in views.values()):
        raise ValueError("Feature rows must match the registry")
    control = pd.read_csv(OUT / "probit_oof.csv",dtype={ID:str},
                           converters=dict.fromkeys([*FAMILY_WEIGHTS,"probit"],float)).set_index(KEYS).sort_index()
    if not control.index.is_unique:
        raise ValueError("Duplicate control predictions")
    records = []
    for split,seed,fold,i,j in folds(p):
        start = perf_counter()
        train, fit, valid = x.iloc[i],p.iloc[i],x.iloc[j]
        components = trial_components(m,train,fit,valid)
        forest = forest_predictions(m,train,fit,valid,hx.columns)
        query = pd.concat([view.iloc[j] for view in views.values()])
        update = augment(m,train,fit,hx.columns,query)
        for n,name in enumerate(views):
            block = control.loc[(seed,fold,name)].loc[valid.index]
            raw = block[list(FAMILY_WEIGHTS)].copy()
            np.testing.assert_array_equal(probit_ranks(m,raw),block.probit)
            raw[["kernel","gap"]] = update.iloc[n*len(j):(n+1)*len(j)]
            combined = trial_scores(block.probit,components).combined
            records.append(forest.assign(probit=block.probit, combined=combined, enhanced=probit_ranks(m,raw),
                                         split=split, seed=seed, fold=fold, scenario=name))
        print(split,seed,fold,round(perf_counter()-start,1),flush=True)
    pd.concat(records).to_csv(OUT/"oblique_oof.csv")


if __name__ == "__main__":
    run()
