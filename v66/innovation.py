"""Exploratory V66b. Rank patients using unexpected changes between visit windows."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

import numpy as np
import pandas as pd
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from v63.panel import LANDMARK, FitFoldScaler
from v64.benchmark import jobs, add_reference
from v64.model import pairs, concordance
from v65.student import PANEL
from .encoder import fit_stats, apply_stats
from .panel import panel
from .model import comparison_graph, horizon_target, heads, combine
from .benchmark import paired


def loo_residual(x, y, z, target, penalty):
    """Leave each observed training response out using ridge leverage."""
    keep = np.isfinite(y)
    if keep.sum()<20:
        return np.zeros(len(y)), np.zeros(len(target))
    design = x[keep]
    reg = penalty*np.eye(x.shape[1])
    reg[0,0] = 0.  # Unpenalized intercept
    operator = solve(design.T@design+reg,design.T,assume_a="pos")
    coef = operator@y[keep]
    leverage = np.einsum("ij,ji->i",design,operator)
    residual = np.zeros(len(y))
    residual[keep] = (y[keep]-design@coef)/np.maximum(1.-leverage,1e-8)
    return residual, np.where(np.isfinite(target),target-z@coef,0.)


def innovations(train, query):
    # Only baseline disease fields and the earlier visit window enter the predictor.
    cols = [c for c in train if c.startswith(("disease__","early__"))]
    stats = fit_stats(train[cols])
    x = np.column_stack([np.ones(len(train)),apply_stats(train,stats)[0]])
    z = np.column_stack([np.ones(len(query)),apply_stats(query,stats)[0]])
    left, right, diagnostics = [], [], {}
    for col in train:
        if not col.startswith("later__"):
            continue
        earlier = col.replace("later__","early__")
        def change(frame):
            a, b = frame[earlier],frame[col]
            return (100*(b/a-1) if col=="later__WEIGHT" else b-a).to_numpy(float)
        y, target = change(train), change(query)
        valid = np.isfinite(y)
        if valid.sum()<30:
            continue
        lo, hi = np.quantile(y[valid],[.01,.99])
        if lo==hi:
            continue
        y, target = np.clip(y,lo,hi), np.clip(target,lo,hi)
        u,v = loo_residual(x,y,z,target,.35*valid.sum())
        scale = max(np.std(u[valid]),1e-6)
        left.append(np.clip(u/scale,-3.,3.))
        right.append(np.clip(v/scale,-3.,3.))
        err = np.nansum((target-np.nanmean(y))**2)
        if err>0:
            diagnostics[col] = 1.-(v@v)/err
    if not left:
        raise ValueError("No supported visit change")
    return np.column_stack(left),np.column_stack(right),diagnostics


def evaluate(args):
    p,x,enc,job = args
    split,seed,fold,a,b = job
    train, held = p.iloc[a],p.iloc[b]
    with threadpool_limits(limits=1):
        u,v,diag = innovations(enc.iloc[a],enc.iloc[b])
        scaler = FitFoldScaler(PANEL,add_miss_flags=False).fit(x.iloc[a])
        src, dst = scaler.transform(x.iloc[a]),scaler.transform(x.iloc[b])
        t,e = train.PROGRESSDAY.to_numpy()-LANDMARK,train.PROGRESS.to_numpy()
        graph, target = comparison_graph(t,e),horizon_target(t,e)
        risk = combine({
            "compact":heads(src,dst,graph,target),
            "v66b":heads(np.column_stack([src,u]),np.column_stack([dst,v]),graph,target)
        },held.STUDYTYPE)
        ij = pairs(held.PROGRESSDAY.to_numpy(),held.PROGRESS.to_numpy())
        row = dict(split=split,seed=seed,fold=fold,fit_n=len(a),target_n=len(b),pairs=len(ij[0]))
        row.update({c:concordance(ij,risk[c]) for c in risk})
        row.update(diag)
    return row,risk.assign(split=split,seed=seed,fold=fold)


def run():
    p,x,enc,_,flags = panel()
    dest = Path("artifacts/v66/innovation")
    dest.mkdir(parents=True,exist_ok=True)
    work = list(jobs(p,flags,True))
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context("spawn")) as pool:
        data = list(pool.map(evaluate,((p,x,enc,j) for j in work)))
    folds = pd.DataFrame([r for r,_ in data if r["seed"]])
    domains = pd.DataFrame([r for r,_ in data if not r["seed"]])
    oof = pd.concat([o for r,o in data if r["seed"]])
    add_reference(oof,folds,domains,p)
    folds.to_csv(dest/"folds.csv",index=False)
    domains.to_csv(dest/"domain_holdouts.csv",index=False)
    oof.to_csv(dest/"oof.csv")
    with threadpool_limits(limits=1):
        comparisons, near = paired(p,oof,2000,primary="v66b",names=("compact","v63_noqs"))
    comparisons.to_csv(dest/"paired.csv",index=False)
    near.to_csv(dest/"near.csv",index=False)
    print(pd.concat([folds.mean(numeric_only=True),domains.mean(numeric_only=True)],axis=1))
    print(comparisons)


if __name__=="__main__":
    run()
