"""Retrospective landmark checks. Never route predictions using future outcomes."""
from pathlib import Path

import numpy as np
import pandas as pd

from features import ID, read_table
from trio_experiment import folds
from v15_report import credits
from v17_compare import load_blocks

LANDMARKS = (99,365,730,1095)


def evaluate(y, frame):
    sites = y.filter(regex=r"^METALOC\d+$")
    if sites.empty:
        raise ValueError("Missing site data")
    signals = {"grade3":y.HISTGRAD.where(y.HISTGRAD.isin([1,2,3])).map({1:0.,2:0.,3:1.}),
               "site_count":sites.where(sites.isin([0,1])).sum(axis=1,min_count=len(sites.columns))}
    scores = frame[["probit","sequence","interaction"]].copy()
    scores["registry50"] = .5*(scores.sequence+scores.interaction)
    for day in LANDMARKS:
        risk = y.loc[y.PROGRESSDAY.gt(day)]
        if len(risk)<2 or not risk.PROGRESS.sum():
            continue
        for name,signal in signals.items():
            subset = risk.loc[signal.loc[risk.index].notna()]
            if len(subset)<2 or not subset.PROGRESS.sum():
                continue
            block = scores.loc[subset.index].assign(marker=signal.loc[subset.index])
            if subset.PROGRESSDAY.nunique()==1 and subset.PROGRESS.eq(1).all():
                continue
            i,j,c = credits(subset,block,list(block))
            different = c[:,-1]!=.5
            yield dict(day=day,signal=name,at_risk=len(risk),known=len(subset),
                       events=int(subset.PROGRESS.sum()),pairs=len(i),distinct=int(different.sum()),
                       marker_order=c[different,-1].mean() if different.any() else np.nan,
                       **dict(zip(scores,c[:,:-1].mean(0))),
                       registry_gain=(c[:,3]-c[:,0]).mean())


def run():
    p = read_table(Path("data/raw/train.csv")).set_index(ID)
    if not p.index.is_unique or not p.STUDYTYPE.eq(2).all() or not p.PROGRESSDAY.gt(99).all():
        raise ValueError("Expected registry patients at the day-99 landmark")
    rows = []
    for (split,seed,fold),frame in load_blocks(Path("artifacts/v16/full/oof.csv"),p,folds(p)):
        rows.extend(dict(split=split,seed=seed,fold=fold,**row)
                    for row in evaluate(p.loc[frame.index],frame))
    detail = pd.DataFrame(rows)
    summary = detail.groupby(["split","day","signal"]).agg(
        folds=("fold","size"),mean_known=("known","mean"),mean_events=("events","mean"),
        mean_distinct_pairs=("distinct","mean"),informative_folds=("marker_order","count"),
        marker_order=("marker_order","mean"),probit=("probit","mean"),
        registry50=("registry50","mean"),gain=("registry_gain","mean"))
    dest = Path("artifacts/v18")
    dest.mkdir(parents=True,exist_ok=True)
    detail.to_csv(dest/"v18c_folds.csv",index=False)
    summary.to_csv(dest/"v18c_summary.csv")
    print(summary.to_string())


if __name__=="__main__":
    run()
