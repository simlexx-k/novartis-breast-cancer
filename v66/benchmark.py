"""Outer comparisons with source-only pretraining and patient-level resampling."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from v63.panel import LABELS, ID
from v64.benchmark import jobs, add_reference
from v64.model import pairs, concordance
from .panel import panel
from .model import predict


def evaluate(args):
    p, x, enc, aux, job = args
    split, seed, fold, a, b = job
    risk, diag = predict(x.iloc[a],enc.iloc[a],aux.iloc[a],p.iloc[a][LABELS],
                         x.iloc[b],enc.iloc[b],p.STUDYTYPE.iloc[b],controls=True)
    held = p.iloc[b]
    ij = pairs(held.PROGRESSDAY.to_numpy(), held.PROGRESS.to_numpy())
    row = dict(split=split,seed=seed,fold=fold,fit_n=len(a),target_n=len(b),pairs=len(ij[0]))
    row.update({name:concordance(ij,risk[name]) for name in risk})
    row.update(diag)
    return row, risk.assign(split=split,seed=seed,fold=fold)


def paired(p, oof, draws, primary="v66", names=("raw","random","v63_noqs")):
    rng = np.random.default_rng(66026)
    mult = rng.multinomial(len(p),np.full(len(p),1/len(p)),size=draws).astype(float)
    deltas, samples, close = [], [], []
    for (seed,fold), block in oof.groupby(["seed","fold"]):
        held = p.loc[block.index]
        i,j = pairs(held.PROGRESSDAY.to_numpy(),held.PROGRESS.to_numpy())
        ranks = rankdata(block.v63_noqs)
        near = np.abs(ranks[i]-ranks[j]) < .1*len(held)
        def credit(col):
            pred = block[col].to_numpy()
            return (pred[i]>pred[j])+.5*(pred[i]==pred[j])
        close.append(dict(seed=seed,fold=fold,n=near.sum(),
                          **{c:credit(c)[near].mean() for c in [primary,*names]}))
        diff = np.array([credit(primary)-credit(c) for c in names])
        deltas.append(diff.mean(1))
        mat = np.zeros((len(names)+1,len(block),len(block)))
        mat[0,i,j] = 1.
        mat[1:,i,j] = diff
        w = np.ascontiguousarray(mult[:,p.index.get_indexer(block.index)])
        totals = np.array([((w @ m)*w).sum(1) for m in mat])
        samples.append(totals[1:]/totals[0])
    lo,hi = np.quantile(np.mean(samples,axis=0),[.025,.975],axis=1)
    return (pd.DataFrame(dict(reference=names,gain=np.mean(deltas,0),lo=lo,hi=hi,
                              wins=(np.asarray(deltas)>0).sum(0),folds=len(deltas))),
            pd.DataFrame(close))


def run(mode, workers=4, draws=2000):
    start = time.monotonic()
    p,x,enc,aux,flags = panel()
    todo = list(jobs(p,flags,mode=="full"))
    dest = Path("artifacts/v66")/mode
    dest.mkdir(parents=True,exist_ok=True)
    rows, outputs = [], []
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        for row,out in pool.map(evaluate, ((p,x,enc,aux,job) for job in todo)):
            rows.append(row)
            outputs.append(out)
            print(f"{len(rows)}/{len(todo)} {row['split']} {row['seed']} {row['fold']} "
                  f"v66={row['v66']:.5f} raw={row['raw']:.5f} {time.monotonic()-start:.1f}s",flush=True)
    folds = pd.DataFrame([r for r in rows if r["seed"]])
    domains = pd.DataFrame([r for r in rows if not r["seed"]])
    oof = pd.concat([o for o in outputs if o.seed.iloc[0]])
    add_reference(oof,folds,domains,p)
    if "v63_noqs" not in folds:
        raise FileNotFoundError("V63 full results required for matched evaluation")
    folds.to_csv(dest/"folds.csv",index=False)
    oof.to_csv(dest/"oof.csv")
    summary = folds.groupby("split",sort=False).mean().loc[:,"v66_kernel":]
    summary.loc["overall"] = folds.loc[:,"v66_kernel":].mean()
    if mode=="full":
        domains.to_csv(dest/"domain_holdouts.csv",index=False)
        pd.concat([o for o in outputs if not o.seed.iloc[0]]).to_csv(dest/"domain_predictions.csv")
        summary.loc["domains"] = domains.loc[:,"v66_kernel":].mean()
        with threadpool_limits(limits=1):
            ci, near = paired(p,oof,draws)
        ci.to_csv(dest/"paired.csv",index=False)
        near.to_csv(dest/"near.csv",index=False)
        print(ci.to_string(index=False))
    summary.to_csv(dest/"summary.csv")
    print(summary.round(5).to_string())
    meta = dict(folds=len(folds),domains=len(domains),seconds=round(time.monotonic()-start,2),
                draws=draws if mode=="full" else 0,registry_c=folds.v66.mean(),
                gap_to_070=.70-folds.v66.mean(),submitted=False)
    (dest/"run.json").write_text(json.dumps(meta,indent=2)+"\n")
