"""Compare V17 recipes using existing, matched V16 out-of-fold files."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import ID, read_table
from nested_transfer import holdouts
from trio_experiment import folds
from v15_report import credits, bootstrap
from v17 import mix, train_proxy

GRID = (0., .25, .5, .75, 1.)
NAMES = ["probit","sequence","gate","interaction"]
DEST = Path("artifacts/v17")


def load_blocks(path, p, jobs):
    f = pd.read_csv(path, dtype={ID:str}, converters={name: float for name in NAMES})
    keys = ["split","seed","fold"]
    blocks = {k:b.set_index(ID) for k,b in f.groupby(keys)}
    expected = {(s,n,k):p.index[b] for s,n,k,_,b in jobs}
    if set(blocks)!=set(expected) or f[keys].isna().any().any():
        raise ValueError(f"Incomplete split grid in {path}")
    for key, ids in expected.items():
        b = blocks[key]
        if not b.index.is_unique or set(b.index)!=set(ids):
            raise ValueError(f"Stale predictions for {key}")
        yield key,b.loc[ids,NAMES]


def recipes(frame):
    out = frame.copy()
    for prefix,a,b in [("registry","sequence","interaction"),("trial","probit","gate")]:
        for w in GRID:
            out[f"{prefix}_{int(100*w)}"] = mix(frame[a],frame[b],w)
    return out


def choose(summary, domains):
    reg = summary.loc["original"]
    # A tie favours the simpler endpoint. Trial proxies are correlated.
    registry = max(GRID,key=lambda w:reg[f"registry_{int(100*w)}"])
    def criterion(w):
        gain = domains[f"trial_{int(100*w)}"] - domains.probit
        return gain.min(), gain.mean()
    trial = max(GRID,key=criterion)
    return {"registry":registry,"trial":trial}


def trial_slice(root,p):
    """Exploratory eligibility sensitivity based on Guerrero Juarez's public v3."""
    eco = read_table(root/"train"/"ECOG.csv").dropna(subset=["ECOGDAY","ECOG"])
    first = eco.groupby([ID,"ECOGDAY"]).ECOG.median().groupby(level=0).first()
    sub = p.loc[p.THERAPY2.eq(1) & first.reindex(p.index).isin([0,1])].copy()
    sub.loc[sub.PROGRESSDAY>1155,"PROGRESS"] = 0
    sub["PROGRESSDAY"] = sub.PROGRESSDAY.clip(upper=1155)
    return sub


def compare(root=Path("data/raw"), dest=DEST, draws=2000, source=Path("artifacts/v16")):
    p = read_table(root/"train.csv").set_index(ID)
    if not p.index.is_unique or not p.STUDYTYPE.eq(2).all():
        raise ValueError("Expected unique registry patients")
    proxy = train_proxy(root,p)
    sliced = trial_slice(root,p)
    sensitivity = []
    jobs = [(s,150,k,a,b) for k,(s,a,b) in enumerate(holdouts(proxy),1)]
    records, matched, flips = [], {}, []
    for name, splits in [("full",folds(p)),("domains",jobs)]:
        for (s,n,k),frame in load_blocks(source/name/"oof.csv",p,splits):
            r = recipes(frame)
            _,_,c = credits(p.loc[r.index],r,list(r))
            records.append(dict(split=s,seed=n,fold=k,**dict(zip(r,c.mean(0)))))
            if name=="full":
                subset = sliced.loc[sliced.index.intersection(r.index)]
                if subset.PROGRESS.sum() and len(subset)>1:
                    _,_,sc = credits(subset,r.loc[subset.index],list(r))
                    sensitivity.append(dict(split=s,seed=n,fold=k,patients=len(subset),
                                            events=subset.PROGRESS.sum(),**dict(zip(r,sc.mean(0)))))
            matched.setdefault(s,[]).append(r)
            for a,b in [(1,3),(0,2)]:
                d = c[:,b]-c[:,a]
                flips.append(dict(split=s,seed=n,fold=k,left=NAMES[a],right=NAMES[b],
                                  pairs=len(d),better=int((d>0).sum()),worse=int((d<0).sum()),
                                  net_gain=d.mean(),spearman=frame.iloc[:,a].corr(frame.iloc[:,b],method="spearman")))
    detail = pd.DataFrame(records)
    summary = detail.groupby("split")[list(r)].mean()
    config = choose(summary,summary.drop(index=["original","repeat"]))
    dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(sensitivity).to_csv(dest/"trial_slice.csv",index=False)
    detail.to_csv(dest/"folds.csv",index=False)
    summary.to_csv(dest/"summary.csv")
    pd.DataFrame(flips).to_csv(dest/"disagreement.csv",index=False)
    intervals = []
    for s,frames in matched.items():
        w = config["registry" if s in ("original","repeat") else "trial"]
        key = ("registry_" if s in ("original","repeat") else "trial_")+str(int(100*w))
        refs = ["probit","sequence","interaction"] if s in ("original","repeat") else ["probit","gate"]
        for ref in refs:
            intervals.append(bootstrap(p,frames,draws,[ref,key]).assign(split=s))
    pd.concat(intervals).to_csv(dest/"paired.csv",index=False)
    (dest/"weights.json").write_text(json.dumps(config,indent=2))
    print(summary.to_string(),config,sep="\n")
    return config


if __name__ == "__main__":
    compare()
