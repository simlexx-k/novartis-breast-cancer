"""Replay the exact V17 branch corrections on held-out registry predictions."""
from pathlib import Path

import numpy as np
import pandas as pd

from features import ID, read_table
from nested_transfer import holdouts
from trio_experiment import folds
from v15_report import credits
from v16 import GATES
from v17 import history_for, mix, train_proxy
from v17_compare import load_blocks, trial_slice

COLUMNS = ["probit", "registry50", "two_tail", "gate"]


def replay(frame, episodes, chosen):
    n = episodes.loc[frame.index]
    if n.isna().any() or not n.ge(0).all() or not frame.probit.between(0,1).all():
        raise ValueError("Invalid history or baseline")

    def fixed(name):
        if name == "probit":
            return frame.probit
        two, tail = GATES[name]
        alpha = np.select([n.eq(2), n.gt(2)], [two, tail], default=0.)
        return frame.probit + alpha*(frame.sequence-frame.probit)

    if not np.allclose(frame.gate, fixed(chosen), rtol=0, atol=1e-12):
        raise ValueError("Cannot reproduce saved gate. Check data and selection.csv")
    return frame.assign(registry50=mix(frame.sequence,frame.interaction,.5),
                        two_tail=fixed("two_tail"))[COLUMNS]


def evaluate(y, frame, episodes):
    i,j,c = credits(y,frame,COLUMNS)
    n = episodes.loc[y.index].clip(upper=3).to_numpy()
    a,b = np.minimum(n[i],n[j]),np.maximum(n[i],n[j])
    masks = {"all": np.ones(len(i),bool)}
    for low in range(4):
        for high in range(low,4):
            masks[f"{low}-{high}"] = (a==low)&(b==high)
    for group,mask in masks.items():
        if not mask.any():
            continue
        row = c[mask]
        delta = row[:,2]-row[:,0]
        yield dict(group=group,pairs=len(row),**dict(zip(COLUMNS,row.mean(0))),
                   registry_gain=(row[:,1]-row[:,0]).mean(),tail_gain=delta.mean(),
                   adaptive_gain=(row[:,3]-row[:,0]).mean(),
                   better=int((delta>0).sum()),worse=int((delta<0).sum()),
                   net_credit=float(delta.sum()))


def run(root=Path("data/raw"), source=Path("artifacts/v16"), dest=Path("artifacts/audit_v17")):
    p = read_table(root/"train.csv").set_index(ID)
    if not p.index.is_unique or not p.STUDYTYPE.eq(2).all():
        raise ValueError("Expected unique registry patients")
    episodes = history_for(root,"train",p).episodes
    subset = trial_slice(root,p)
    jobs = [(s,150,k,a,b) for k,(s,a,b) in enumerate(holdouts(train_proxy(root,p)),1)]
    records = []
    for name, grid in [("full",folds(p)),("domains",jobs)]:
        sel = pd.read_csv(source/name/"selection.csv")
        choices = sel.loc[sel.group.eq("all")].set_index(["split","seed","fold"]).chosen_gate
        if not choices.index.is_unique:
            raise ValueError("Repeated selection records")
        for key,f in load_blocks(source/name/"oof.csv",p,grid):
            s,n,k = key
            chosen = choices.loc[key]
            scores = replay(f,episodes,chosen)
            views = {s:p.loc[f.index]}
            if name=="full":
                views["eligible_"+s] = subset.loc[subset.index.intersection(f.index)]
            for label,y in views.items():
                if not y.PROGRESS.sum() or len(y)<2:
                    continue
                records.extend(dict(split=label,seed=n,fold=k,chosen=chosen,**r)
                               for r in evaluate(y,scores.loc[y.index],episodes))
    detail = pd.DataFrame(records)
    overall = detail.loc[detail.group.eq("all")]
    summary = overall.groupby("split")[COLUMNS+["registry_gain","tail_gain","adaptive_gain"]].mean()
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    detail.to_csv(dest/"pairs.csv",index=False)
    summary.to_csv(dest/"summary.csv")
    choices = pd.crosstab(overall.split,overall.chosen)
    choices.to_csv(dest/"choices.csv")
    print(summary.to_string(float_format=lambda x:f"{x:.7f}"))
    print(choices.to_string())
    return summary


if __name__=="__main__":
    run()
