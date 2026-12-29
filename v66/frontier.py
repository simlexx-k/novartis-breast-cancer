"""Retrospective comparison of V66 to the cached V20 registry reference."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from v63.__main__ import _build_cache_index, V46_FULL_DIR
from v63.panel import ID
from v64.model import pairs
from v20.inference import COMPACT, weighted_ranks

DEST = Path("artifacts/v66/full")


def cached(path, digest, ids, name):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("V46 component checksum mismatch")
    frame = pd.read_csv(path,dtype={ID:str},converters={name:float}).set_index(ID)
    if not frame.index.is_unique or set(frame.index)!=set(ids):
        raise ValueError("Reference partition mismatch")
    return frame.loc[ids,name]


def compare(t,e,base,new):
    i,j = pairs(t,e)
    a,b = rankdata(base),rankdata(new)
    def credit(scores):
        return (scores[i]>scores[j])+.5*(scores[i]==scores[j])
    before,after = credit(a),credit(b)
    blend = credit(4*a+b)
    near = np.abs(a[i]-a[j]) < .10*len(a)
    # Perfect hindsight on each pair can imply inconsistent patient orderings.
    best = np.maximum(before,after)
    missed = 1-best
    close_both = near & (np.abs(b[i]-b[j]) < .10*len(b))
    late = t[i] > 99+365
    return dict(v20=before.mean(), v66=after.mean(), rho=spearmanr(a,b).statistic,
                blend20=blend.mean(), gain=(blend-before).mean(),
                potential_gain=(best-before).mean(), potential_loss=(best-after).mean(),
                hindsight=best.mean(), near_v20=before[near].mean(), near_v66=after[near].mean(),
                agreement_error=missed.mean(), missed_near_both=(missed*close_both).mean(),
                late_share=late.mean(), missed_late=(missed*late).mean(),
                missed_late_far=(missed*late*(~near)).mean())


def run():
    p = pd.read_csv("data/raw/train.csv",dtype={ID:str},usecols=[ID,"PROGRESSDAY","PROGRESS"]).set_index(ID)
    ref,reg = _build_cache_index("reference"),_build_cache_index("registry")
    results = []
    for domain in (False,True):
        old = pd.read_csv(V46_FULL_DIR/("domain_holdouts.csv" if domain else "folds.csv"))
        preds = pd.read_csv(DEST/("domain_predictions.csv" if domain else "oof.csv"),dtype={ID:str}).set_index(ID)
        for row in old.itertuples():
            if domain:
                key = (row.domain,0,0)
                block = preds[preds.split==row.domain]
            else:
                key = (row.split,row.seed,row.fold)
                block = preds[(preds.seed==row.seed)&(preds.fold==row.fold)]
            ids = block.index
            y = p.loc[ids]
            a = cached(reg[row.registry_sha256],row.registry_sha256,ids,"registry")
            b = cached(ref[row.reference_sha256],row.reference_sha256,ids,"Compact_IPCW_P")
            base = weighted_ranks(pd.DataFrame({"registry":a, COMPACT:b}),{"registry":.46,COMPACT:.54})
            summary = compare(y.PROGRESSDAY.to_numpy(),y.PROGRESS.to_numpy(),base,block.v66)
            if abs(summary["v20"]-row.v20)>1e-12:
                raise ValueError("V20 score mismatch")
            results.append(dict(split=key[0],seed=key[1],fold=key[2],**summary))
    data = pd.DataFrame(results)
    data.to_csv(DEST/"frontier.csv",index=False)
    for label,sub in data.groupby(data.seed.eq(0)):
        means = sub.mean(numeric_only=True)
        print("domains" if label else "folds",len(sub),"wins",(sub.gain>0).sum())
        print(means.round(6))
        print("Fraction of recoverable credit needed for .70 with no damage",
              (.7-means.v20)/means.potential_gain)


if __name__=="__main__":
    run()
