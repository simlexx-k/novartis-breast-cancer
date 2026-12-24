"""Study-specific day-99 risk scores. No test labels or leaderboard inputs."""
from pathlib import Path

import numpy as np
import pandas as pd

from features import ID, VISITS, read_table
from probit import features_v3, predict_families, probit_ranks
from v14 import trajectory
from v16 import interactions, fit


def mix(left, right, weight):
    if not 0 <= weight <= 1 or not left.index.equals(right.index):
        raise ValueError("Invalid weight or patient alignment")
    return (1-weight)*left + weight*right


def route(scores, study, registry, trial):
    if (not study.index.is_unique or not scores.index.equals(study.index)
            or not study.isin([1,2]).all() or not np.isfinite(scores.to_numpy()).all()):
        raise ValueError("Invalid study or scores")
    risk = pd.Series(index=study.index, dtype=float)
    for code, a, b, weight in [(1,"probit","gate",trial),(2,"sequence","interaction",registry)]:
        group = scores.loc[study.eq(code)]
        if len(group):
            risk.loc[group.index] = mix(group[a],group[b],weight).rank(pct=True)
    return risk


def study_ranks(module, raw, study):
    if not raw.index.equals(study.index):
        raise ValueError("Mismatched query order")
    return pd.concat([probit_ranks(module, block) for _,block in raw.groupby(study)]).loc[raw.index]


def history_for(root, split, patients):
    sites = patients.filter(regex=r"^METALOC\d+$")
    if sites.empty:
        raise ValueError("Missing metastatic site indicators")
    return trajectory(read_table(root/split/"PriorMED.csv"), sites.sum(axis=1,min_count=1))


def train_proxy(root, p):
    counts = {}
    for key,(day,_) in VISITS.items():
        tab = read_table(root/"train"/f"{key}.csv")
        counts[key] = tab.groupby(ID)[day].nunique().reindex(p.index,fill_value=0)
    return pd.DataFrame(dict(monitored=(counts["VS"]>=3)&(counts["ECG"]>=2)&(counts["ECOG"]>=2),
                             surveys=(counts["QS1"]>0)|(counts["QS2"]>0),
                             therapy2=p.THERAPY2.eq(1)),index=p.index)


def submit(root, module, registry, trial, output):
    p = read_table(root/"train.csv").set_index(ID)
    q = read_table(root/"test.csv").set_index(ID)
    template = read_table(root/"sample_submission.csv")
    if (not p.index.is_unique or not q.index.is_unique or len(p.index.intersection(q.index))
            or not p.STUDYTYPE.eq(2).all() or not q.STUDYTYPE.isin([1,2]).all()
            or not p.PROGRESS.isin([0,1]).all() or not p.PROGRESSDAY.gt(99).all()
            or not template[ID].is_unique or set(template[ID]) != set(q.index)
            or list(template.columns) != [ID,"prediction"]):
        raise ValueError("Invalid training, test or sample submission rows")
    x = features_v3(module,root,"train")
    z = features_v3(module,root,"test")
    hist = pd.concat([interactions(history_for(root,s,t),f)
                      for s,t,f in [("train",p,x),("test",q,z)]])
    proxy = train_proxy(root,p)

    def predict(a,b):
        # Keep training columns independent of the test schema.
        if b.equals(q.index):
            raw = predict_families(module,x.loc[a],p.loc[a],z)
            return study_ranks(module,raw,q.STUDYTYPE)
        return probit_ranks(module,predict_families(module,x.loc[a],p.loc[a],x.loc[b]))

    scores, choices = fit(p,q.index,hist,proxy,predict,17017)
    print("Full-training gate:", choices.chosen_gate.iloc[0])
    ranks = route(scores,q.STUDYTYPE,registry,trial)
    template["prediction"] = template[ID].map(ranks)
    if not template.prediction.between(0,1).all():
        raise ValueError("Invalid predictions")
    template.to_csv(output,index=False)
