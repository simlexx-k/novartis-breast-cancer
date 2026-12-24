"""Check routing against matched controls, with patients shared across repeats."""
import numpy as np
import pandas as pd

from compare import paired_bootstrap
from features import ID, read_table
from mixture import EXPERTS
from mixture_experiment import METRICS
from transfer_experiment import CHECKS
from trio_experiment import ROOT, OUT


def report():
    p = read_table(ROOT/"train.csv").set_index(ID)
    folds = pd.read_csv(OUT/"mixture_folds.csv")
    keys = ["split","seed","fold","scenario"]
    ref = pd.read_csv(OUT/"domain_folds.csv").set_index(keys)
    metrics = folds.set_index(keys)
    if not metrics.index.is_unique or set(metrics.index) != set(ref.index):
        raise ValueError("Incomplete fold results")
    np.testing.assert_allclose(metrics[["probit","combined","fixed_core"]],
                               ref.loc[metrics.index,["probit","combined","core"]],rtol=0,atol=1e-12)
    means = folds.groupby("split")[METRICS].mean()
    means.T.to_csv(OUT/"mixture_summary.csv")
    print(means.T.round(6).to_string())
    print(folds.groupby(["split","scenario"])[METRICS].mean().round(6).to_string())
    weights = pd.read_csv(OUT/"mixture_weights.csv",dtype={ID:str})
    if weights.duplicated(["seed",ID]).any() or len(weights)!=6*len(p):
        raise ValueError("Mismatched routing weights")
    np.testing.assert_allclose(weights[EXPERTS].sum(axis=1),1,rtol=0,atol=1e-12)
    print(weights[EXPERTS].describe().round(4).to_string(),flush=True)
    held = pd.read_csv(OUT/"mixture_oof.csv",dtype={ID:str},
                       converters=dict.fromkeys(METRICS,float)).set_index(ID)
    mask = pd.read_csv(OUT/"trial_inputs.csv",dtype={ID:str})
    groups = {s:p.index if s not in ["therapy","dense"] else mask.loc[mask[s],ID].unique()
              for s in CHECKS}
    changes = []
    for split,g in held.groupby("split"):
        by_fold = folds[folds.split==split].groupby(["seed","fold"])[METRICS].mean()
        for base in ["constant","fixed_core","probit","combined","equal"]:
            pair = g.assign(baseline=g[base],hybrid=g.adaptive)
            diff,(lo,hi) = paired_bootstrap(p,pair,cohorts=groups)
            np.testing.assert_allclose(diff,means.loc[split,"adaptive"]-means.loc[split,base],atol=1e-12)
            changes.append(dict(split=split,base=base,delta=diff,low=lo,high=hi,
                                wins=int((by_fold.adaptive>by_fold[base]).sum())))
    pd.DataFrame(changes).to_csv(OUT/"mixture_paired.csv",index=False)
    print(pd.DataFrame(changes).round(6).to_string(index=False))
    extra = pd.read_csv(OUT/"mixture_holdouts.csv")
    print(extra.groupby([extra.group.str.replace(r"schedule\d","schedule",regex=True),
                         "scenario"])[METRICS].mean().round(6).to_string())


if __name__ == "__main__":
    report()
