"""Forest and prior-treatment comparisons on matched validation patients."""
import numpy as np
import pandas as pd

from compare import paired_bootstrap
from features import ID, read_table
from oblique_experiment import KEYS
from transfer_experiment import CHECKS, periods
from trio_experiment import OUT, ROOT, folds
from validate import score

CANDIDATES = ["forest20", "history20", "enhanced", "joint", "transfer20"]
FIELDS = ["probit", "combined", "forest", "history", "enhanced"]


def recipes(frame):
    if not frame.index.is_unique or not frame[FIELDS].apply(lambda s: s.between(0, 1)).all().all():
        raise ValueError("Missing, duplicate, or out-of-range held-out scores")
    return frame[FIELDS].assign(
        forest20=.8*frame.probit+.2*frame.forest,
        history20=.8*frame.probit+.2*frame.history,
        joint=.8*frame.enhanced+.2*frame.history,
        transfer20=.8*frame.combined+.2*frame.history,
    )


def evaluate(p, inputs, masks, history_ids):
    records, held = [], []
    if not inputs.index.is_unique or not masks.index.is_unique:
        raise ValueError("Duplicate fold scores")
    for split, seed, fold, _, j in folds(p):
        label = dict(split=split,seed=seed,fold=fold)
        val = p.index[j]
        for name in CHECKS:
            key = "registry" if name in ["dense","therapy"] else name
            raw = inputs.loc[(seed,fold,key)]
            if set(val) != set(raw.index) or not raw.split.eq(split).all():
                raise ValueError("Mismatched held-out patients or splits")
            scores = recipes(raw.loc[val])
            if key != name:
                scores = scores.loc[masks.loc[(seed,fold)].loc[val,name]]
            y = p.loc[scores.index]
            held.append(scores.assign(**label,scenario=name))
            records.append(dict(**label,scenario=name,**{k:score(y,scores[k]) for k in scores}))
            if name == "registry":
                for window, values in periods(y,scores):
                    records.append(dict(**label,scenario=window,**values))
                # Diagnostic only. Restrict pairs to patients with informative
                # treatment histories after ranking the entire held-out fold.
                for subgroup, members in history_ids.items():
                    sub = y.loc[y.index.isin(members)]
                    records.append(dict(**label,scenario=subgroup,
                                        **{k:score(sub,scores[k]) for k in scores}))
    return pd.DataFrame(records),pd.concat(held)


def report():
    p = read_table(ROOT/"train.csv").set_index(ID)
    masks = pd.read_csv(OUT/"trial_inputs.csv",dtype={ID:str}).set_index(["seed","fold",ID]).sort_index()
    data = pd.read_csv(OUT/"oblique_oof.csv",dtype={ID:str},
                       converters=dict.fromkeys(FIELDS,float)).set_index(KEYS).sort_index()
    prior = read_table(ROOT/"train/PriorMED.csv")
    known = prior.PTMEDREAS.notna() | prior.PTMEDBRESP.notna()
    history_ids = {"prior": prior[ID].unique(), "documented": prior.loc[known,ID].unique()}
    metrics, held = evaluate(p,data,masks,history_ids)
    keys = ["split","seed","fold","scenario"]
    previous = pd.read_csv(OUT/"transfer_folds.csv").set_index(keys)
    ref = metrics[~metrics.scenario.isin(history_ids)].set_index(keys)[["probit","combined"]]
    np.testing.assert_allclose(ref, previous.loc[ref.index,ref.columns],atol=1e-12,rtol=0)
    metrics.to_csv(OUT/"oblique_folds.csv",index=False)
    names = ["probit","combined","forest","history",*CANDIDATES]
    screen = metrics[metrics.scenario.isin(CHECKS)].groupby("split")[names].mean()
    best = screen.loc["original",CANDIDATES].idxmax()
    print("Selection and reshuffled checks",screen.T.round(6),sep="\n",flush=True)
    print(metrics.groupby(["split","scenario"])[names].mean().round(6).to_string(),flush=True)
    print("Strongest new recipe on original splits",best,flush=True)
    screen.T.to_csv(OUT/"oblique_summary.csv")
    groups = {s: p.index if s not in ["therapy","dense"] else masks[masks[s]].index.unique(ID)
              for s in CHECKS}
    report = []
    for split,g in held.groupby("split"):
        for base in ["probit","combined"]:
            pair = g.assign(baseline=g[base],hybrid=g[best])
            delta, (lo,hi) = paired_bootstrap(p,pair,cohorts=groups)
            np.testing.assert_allclose(delta,screen.loc[split,best]-screen.loc[split,base],atol=1e-12)
            report.append(dict(split=split,base=base,recipe=best,delta=delta,low=lo,high=hi))
    print(pd.DataFrame(report).round(6).to_string(index=False),flush=True)
    pd.DataFrame(report).to_csv(OUT/"oblique_paired.csv",index=False)
    h = pd.read_csv(OUT/"oblique_holdout.csv",dtype={ID:str},converters=dict.fromkeys(FIELDS,float))
    checks = []
    for group,block in h.groupby("group"):
        scores = recipes(block.set_index(ID))
        if set(scores.index) != set(p.index[p[group].eq(1)]):
            raise ValueError("Mismatched treatment group")
        checks.append(dict(group=group,**{k:score(p.loc[scores.index],scores[k]) for k in scores}))
    print(pd.DataFrame(checks).round(6).to_string(index=False))
    pd.DataFrame(checks).to_csv(OUT/"oblique_groups.csv",index=False)


if __name__ == "__main__":
    report()
