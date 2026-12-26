"""Offline SurvivalPFN context ensemble with fixed trial-only correction."""
import hashlib
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd

PFN_CHECKPOINT="a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb"
PFN_SOURCE="7df56d21d84ce02fff3a50faf49a975b7ced19c440e8e3945f3a08bdc050f8dc"
CONTEXT_FRACTION=.85
CONTEXT_SEEDS=(23041,23073)
CONTROL_SEED=19
PRIMARY_WEIGHT=.10
MEMBERS=("compact","compact_0","compact_1","stable_0","stable_1")
SCORES=(*MEMBERS,"compact_bag","stable_bag","ensemble")


def locate_bundle(folder=None):
    roots=([Path(folder)] if folder is not None else [Path("data/survivalpfn"),
          Path("/kaggle/input/datasets/leoprovorov/survivalpfn-v01-offline"),
          Path("/kaggle/input/survivalpfn-v01-offline")])
    for root in roots:
        if (root/"survivalpfn_v0.1.pt").is_file():
            return root.resolve()
    raise FileNotFoundError("Pinned SurvivalPFN v0.1 version 1 missing. Run make pfn-setup or use --bundle.")


def verify_bundle(root):
    root=Path(root).resolve()
    checkpoint=root/"survivalpfn_v0.1.pt"
    code=sorted((root/"survivalpfn-inference"/"survivalpfn").rglob("*.py"))
    if (not code or not checkpoint.is_file() or hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=PFN_CHECKPOINT
            or hashlib.sha256(b"".join(p.read_bytes() for p in code)).hexdigest()!=PFN_SOURCE):
        raise ValueError("Unexpected SurvivalPFN bundle; require dataset version 1")
    return checkpoint


def make_factory(bundle):
    """Check hashes and import offline estimator once. Fresh estimator per outer fit."""
    checkpoint=verify_bundle(bundle)
    import torch
    folder=checkpoint.parent/"survivalpfn-inference"
    sys.path.insert(0,str(folder))
    try:
        import survivalpfn
    finally:
        sys.path.pop(0)
    if Path(survivalpfn.__file__).resolve().parent!=(folder/"survivalpfn").resolve():
        raise RuntimeError("Another SurvivalPFN package is loaded; restart Python")
    torch.set_num_threads(2)
    def reset(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
    def factory():
        reset(CONTROL_SEED)
        estimator=survivalpfn.SurvivalEstimator(device="cpu",model_path=str(checkpoint))
        return estimator,reset
    return factory


def take(views,ids):
    return {k:x.loc[ids] for k,x in views.items()}


def context_ids(y,seed):
    # Preserve approximate censor/event and observed follow-up composition
    # using only the fit patients' labels; not a target-domain reweighting.
    t=y.PROGRESSDAY.to_numpy(float)-99
    e=y.PROGRESS.to_numpy(int)
    if not (np.isfinite(t)&(t>0)).all() or not np.isin(e,[0,1]).all():
        raise ValueError("Invalid survival context")
    bins=np.searchsorted([180,365,730],t,side="right")
    strata=e*4+bins
    rng=np.random.default_rng(seed)
    keep=[]
    for s in np.unique(strata):
        pos=np.flatnonzero(strata==s)
        n=max(1,int(np.floor(CONTEXT_FRACTION*len(pos))))
        keep.extend(rng.choice(pos,n,replace=False).tolist())
    # Keep original ordering (different subsets, no extra order perturbation).
    return y.index[np.sort(keep)]


def pfn_predict(estimator,reset,train,y,query,seed):
    if (not train.index.equals(y.index) or not train.index.is_unique or not query.index.is_unique
            or len(train.index.intersection(query.index)) or not train.columns.is_unique):
        raise ValueError("Invalid PFN context/query alignment")
    t=y.PROGRESSDAY.to_numpy(np.float32,copy=True)-99
    e=y.PROGRESS.to_numpy(np.float32,copy=True)
    if not (np.isfinite(t)&(t>0)).all() or not np.isin(e,[0,1]).all() or len(np.unique(e))!=2:
        raise ValueError("Invalid progression/censoring labels")
    # Match the prior peak_pfn control: retain only training nonconstant fields.
    cols=train.columns[train.nunique(dropna=True)>1]
    if len(cols)<2:
        raise ValueError("Insufficient usable PFN features")
    x=train[cols].to_numpy(np.float32,copy=True)
    z=query.reindex(columns=cols).to_numpy(np.float32,copy=True)
    reset(seed)
    estimator.fit(X=x,T=t,delta=e)
    curve=estimator.predict_event_distribution(z)
    raw=pd.DataFrame({"median":-curve.median().detach().cpu().numpy().reshape(-1),
                      "rmst":-curve.rmst().detach().cpu().numpy().reshape(-1)},index=query.index)
    if not np.isfinite(raw.to_numpy()).all():
        raise ValueError("Nonfinite PFN output")
    return raw.rank(pct=True).mean(axis=1),len(cols)


def fit(factory,views,y,query):
    if (set(views)!={"compact","stable"} or set(query)!=set(views)
            or not y.index.is_unique or not query["compact"].index.is_unique
            or not y.STUDYTYPE.eq(2).all()
            or any(not x.index.equals(y.index) for x in views.values())
            or any(not x.index.equals(query["compact"].index) for x in query.values())):
        raise ValueError("Invalid PFN views")
    estimator,reset=factory()
    scores=pd.DataFrame(index=query["compact"].index)
    info={}
    scores["compact"],n=pfn_predict(estimator,reset,views["compact"],y,query["compact"],CONTROL_SEED)
    info["compact_features"]=n
    # Shared subsets in both representations: isolate feature-view variation.
    for k,seed in enumerate(CONTEXT_SEEDS):
        ids=context_ids(y,seed)
        info[f"context_{k}_patients"]=len(ids)
        info[f"context_{k}_events"]=int(y.loc[ids,"PROGRESS"].sum())
        for view in ("compact","stable"):
            name=f"{view}_{k}"
            scores[name],n=pfn_predict(estimator,reset,views[view].loc[ids],y.loc[ids],query[view],seed)
            info[name+"_features"]=n
    scores["compact_bag"]=scores[["compact_0","compact_1"]].rank(pct=True).mean(axis=1)
    scores["stable_bag"]=scores[["stable_0","stable_1"]].rank(pct=True).mean(axis=1)
    scores["ensemble"]=.5*scores.compact_bag.rank(pct=True)+.5*scores.stable_bag.rank(pct=True)
    return scores.loc[:,list(SCORES)],info


def blend(base,head):
    if (not base.index.equals(head.index) or not base.index.is_unique
            or not base.between(0,1).all() or not np.isfinite(head).all()):
        raise ValueError("Invalid blend inputs")
    return ((1-PRIMARY_WEIGHT)*base.rank(pct=True)+PRIMARY_WEIGHT*head.rank(pct=True)).round(12)


def route(base,study,head):
    if (not base.index.is_unique or not study.index.is_unique or set(base.index)!=set(study.index)
            or not study.isin([1,2]).all() or not base.between(0,1).all()
            or not head.index.is_unique or set(head.index)!=set(study.index[study.eq(1)])):
        raise ValueError("Invalid trial routing")
    trial=study.index[study.eq(1)]
    out=base.copy()
    if len(trial):
        out.loc[trial]=blend(base.loc[trial],head.loc[trial])
    reg=study.index[study.eq(2)]
    if not out.loc[reg].equals(base.loc[reg]):
        raise ValueError("Registry changed")
    return out
