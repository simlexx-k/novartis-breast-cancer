"""Staged strictly nested V30 experiment; never train on outer-validation ranks."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from v20 import search
from v20.report import bootstrap
from v23 import __main__ as prior
from v23 import panel as stable, runtime as pfn
from v24 import runtime as reader
from v24.instrument import fold_source, checked_source
from v25 import panel
from v27 import __main__ as v27
from v28 import __main__ as v28
from v26 import metrics
from . import runtime, worker

PROTOCOL="v30_nested_bounded_residual_v1"
MIN_GAIN=.002
QUICK_GAIN=.001
MIN_WINS=12
DRAWS=2000
DOMAINS=panel.DOMAINS
COLUMNS=("trial_reference","v27_primary","v30_primary")
FILES=("choice.json","folds.csv","summary.csv","oof.csv","models.json")
EXPECTED={(s,n,k) for s,seeds in search.SEEDS.items() for n in seeds for k in range(1,6)}


def arguments(a):
    v27.arguments(a)
    a.add_argument("--v27-results",type=Path,default=Path("artifacts/v27/full"))
    a.add_argument("--results-root",type=Path,default=Path("artifacts/v30"))
    a.add_argument("--cache",type=Path,default=Path("artifacts/v30/cache"))
    a.add_argument("--bundle",type=Path)


def check_paths(args):
    # Preserve every prior input/result, including V27's exact caches.
    paths=("screen_result","quick_result","v27_results","v26_results","v25_results",
           "v24_results","v24_cache","v23_results","v23_cache","root","oof","choice","source")
    for dest in (args.results_root.resolve(),args.cache.resolve()):
        for name in paths:
            q=getattr(args,name).resolve()
            if q==dest or q in dest.parents or dest in q.parents:
                raise ValueError("V30 output overlaps upstream "+name)
    for mode in ("smoke","quick","full","domain"):
        d=(args.results_root/mode).resolve();c=args.cache.resolve()
        if d==c or d in c.parents or c in d.parents:
            raise ValueError("V30 cache must not overlap a results stage")


def load(args):
    import features as engine
    p,exact,core28=v28.load_inputs(args)
    y,flags,x=panel.load(engine,stable,args.root,"train")
    if not p.index.equals(y.index) or not p[["PROGRESSDAY","PROGRESS","STUDYTYPE"]].equals(y[["PROGRESSDAY","PROGRESS","STUDYTYPE"]]):
        raise ValueError("V30 labels differ from V27 registry")
    source=fold_source(checked_source(args.source.read_text()))
    bundle=pfn.locate_bundle(args.bundle);pfn.verify_bundle(bundle)
    here=Path(__file__).parent
    core=dict(protocol=PROTOCOL,v27_signature=core28["v27_signature"],
        v27_manifest_sha256=core28["v27_manifest_sha256"],exact_capture_hashes=core28["exact_capture_hashes"],
        train_files=prior.train_hashes(engine,args.root),script_sha256=worker.key_of(source),
        checkpoint=pfn.PFN_CHECKPOINT,pfn_source=pfn.PFN_SOURCE,
        code={q.name:search.digest(q) for q in sorted(here.glob("*.py")) if not q.name.startswith("test_")},
        feature_sources={name:search.digest(Path(module.__file__)) for name,module in
            (("engine",engine),("stable",stable),("panel",panel))},
        config=dict(inner_folds=runtime.INNER_FOLDS,seed=runtime.INNER_SEED,max_delta=runtime.MAX_DELTA,
            ridge=runtime.RIDGE,scale=runtime.SCALE,margin=runtime.PAIR_MARGIN,min_gain=MIN_GAIN,
            quick_gain=QUICK_GAIN,min_wins=MIN_WINS,draws=DRAWS))
    sig=prior.key_of(core)
    def inner(y, label, allow_fit):
        return worker.inner(engine,args.root,source,bundle,y,args.cache,sig,reader,runtime,allow_fit,label)
    def outer(a,v,allow_fit):
        f,hit,h=worker.capture(engine,args.root,source,bundle,a,v,y.index,args.cache,sig,reader,allow_fit)
        return f,h
    return y,flags,x,exact,core,inner,outer


def subset(exact,mode):
    if mode=="smoke": return [(b,f) for b,f in exact if b.key[1] in (42,713) and b.key[2]==1]
    if mode=="quick": return [(b,f) for b,f in exact if b.key[1] in (42,713)]
    if mode=="full": return exact
    raise ValueError("Unexpected normal stage")


def gate(folds,paired,mode):
    keys=set(zip(folds.split,folds.seed,folds.fold))
    expected=EXPECTED if mode=="full" else {k for k in EXPECTED if k[1] in (42,713) and (mode=="quick" or k[2]==1)}
    if len(folds)!=len(expected) or keys!=expected:
        raise ValueError("Incomplete V30 fold grid")
    d=folds.assign(gain=folds.v30_primary-folds.v27_primary)
    gains=d.groupby("split").gain.mean()
    wins=d.groupby("split").gain.agg(lambda g:int((g>0).sum()))
    seed=d.groupby(["split","seed"]).gain.mean()
    lowers={}
    if paired is not None:
        for s in search.SEEDS:
            z=paired.loc[paired.split.eq(s)&paired.baseline.eq("v27_primary")]
            if len(z)!=1: raise ValueError("Missing V30 paired comparison")
            r=z.iloc[0]
            if (not np.isfinite([r.gain,r.lower,r.upper,r.draws]).all()
                    or not np.isclose(r.gain,gains[s],atol=1e-12,rtol=0)
                    or int(r.wins)!=wins[s] or int(r.folds)!=15):
                raise ValueError("V30 paired report differs from folds")
            if r.draws>=DRAWS: lowers[s]=float(r.lower)
    checks=dict(full_grid=mode=="full",material_gain=bool(gains.ge(MIN_GAIN).all()),
        seed_consistency=len(seed)==6 and bool(seed.gt(0).all()),
        fold_consistency=bool(wins.ge(MIN_WINS).all()),
        conditional_intervals=set(lowers)==set(search.SEEDS) and min(lowers.values(),default=-1)>0)
    return dict(protocol=PROTOCOL,mode=mode,folds=len(folds),promote=False,
        quick_ready=bool(mode=="quick" and gains.ge(QUICK_GAIN).all() and wins.ge(3).all()),
        full_ready=bool(mode=="full" and all(checks.values())),checks=checks,
        gain=gains.to_dict(),wins={s:int(w) for s,w in wins.items()},conditional_lower=lowers,
        seed_gain={f"{s}/{n}":float(g) for (s,n),g in seed.items()},
        note="Strictly nested residual on reused labeled registry outcomes; not independent trial validation. Domain transport gate still required.")


def domain_gate(folds):
    keys={f"{c}={int(v)}" for c in DOMAINS for v in (False,True)}
    if len(folds)!=6 or set(folds.domain)!=keys: raise ValueError("Incomplete V30 domain grid")
    d=folds.v30_primary-folds.v27_primary
    checks=dict(full_domain_grid=True,mean_gain=bool(d.mean()>0),worst_gain=bool(d.min()>=-.005),
        four_domain_wins=bool((d>0).sum()>=4))
    return dict(protocol=PROTOCOL,mode="domain",folds=6,promote=bool(all(checks.values())),
        checks=checks,mean_domain_gain=float(d.mean()),worst_domain_gain=float(d.min()),
        domain_gain=dict(zip(folds.domain,map(float,d))),wins=int((d>0).sum()),
        note="Whole registry environment holdouts, not labeled clinical trial validation; requires passing V30 full gate.")


def normal(p,x,exact,inner,mode,allow_fit,progress=True):
    rows=[];out=[];models={};hashes={};boot={}
    for b,f in subset(exact,mode):
        start=perf_counter();s,n,k=b.key;label=f"{s}/{n}/{k}"
        v=b.frame.index;a=p.index[~p.index.isin(v)]
        print("outer",label,"starting",flush=True) if progress else None
        frames,h=inner(p.loc[a],label,allow_fit)
        model=runtime.fit(p.loc[a],x.loc[a],frames)
        sc=runtime.predict(f,x.loc[v],model)
        if not np.array_equal(sc.v27_primary,v27.risk_scores(f.reference,f[v27.HEAD]).v27_primary):
            raise ValueError("V30 incumbent parity differs")
        vals=sc.loc[:,list(COLUMNS)]
        c=metrics.credits(b.i,b.j,vals)
        pos=p.index.get_indexer(v);boot.setdefault(s,[]).append((pos[b.i],pos[b.j],c))
        meta=dict(split=s,seed=n,fold=k)
        rows.append(dict(**meta,pairs=len(c),**dict(zip(COLUMNS,c.mean(0))),
            residual_mean_abs=float(sc.residual.abs().mean()),
            residual_max_abs=float(sc.residual.abs().max())))
        out.append(vals.assign(**meta));models[label]=model;hashes[label]=h
        if progress:
            print(mode,s,n,k,"V27",round(c[:,1].mean(),6),"V30",round(c[:,2].mean(),6),
                "gain",round((c[:,2]-c[:,1]).mean(),6),f"{perf_counter()-start:.1f}s",flush=True)
    folds=pd.DataFrame(rows);summary=folds.groupby("split")[list(COLUMNS)].mean()
    paired=bootstrap(p,boot,list(COLUMNS),DRAWS) if mode=="full" else None
    result=gate(folds,paired,mode)
    return folds,summary,pd.concat(out),models,hashes,paired,result


def domain(p,flags,x,inner,outer,allow_fit,progress=True):
    rows=[];out=[];models={};hashes={}
    for col in DOMAINS:
        for value in (False,True):
            label=f"{col}={int(value)}";v=p.index[flags[col].eq(value)];a=p.index[~flags[col].eq(value)]
            if not len(v) or not len(a): raise ValueError("Empty V30 domain holdout")
            if progress: print("domain",label,"starting",flush=True)
            f,h0=outer(a,v,allow_fit)
            frames,h=inner(p.loc[a],label,allow_fit)
            model=runtime.fit(p.loc[a],x.loc[a],frames)
            sc=runtime.predict(f,x.loc[v],model);vals=sc.loc[:,list(COLUMNS)]
            i,j=search.pairs(p.loc[v]);c=metrics.credits(i,j,vals)
            rows.append(dict(domain=label,fit_n=len(a),target_n=len(v),pairs=len(c),
                **dict(zip(COLUMNS,c.mean(0)))))
            out.append(vals.assign(domain=label));models[label]=model;hashes[label]={"outer":h0,**h}
            if progress: print("domain",label,"V27",round(c[:,1].mean(),6),"V30",round(c[:,2].mean(),6),
                               "gain",round((c[:,2]-c[:,1]).mean(),6),flush=True)
    folds=pd.DataFrame(rows);summary=folds.set_index("domain")[list(COLUMNS)]
    return folds,summary,pd.concat(out),models,hashes,None,domain_gate(folds)


def compute(state,mode,allow_fit,progress=True):
    p,flags,x,exact,core,inner,outer=state
    with threadpool_limits(limits=1):
        return (domain(p,flags,x,inner,outer,allow_fit,progress) if mode=="domain"
                else normal(p,x,exact,inner,mode,allow_fit,progress))


def files_for(mode): return (*FILES,"paired.csv") if mode=="full" else FILES


def save(dest,core,mode,data):
    folds,summary,oof,models,hashes,paired,result=data
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    (dest/"manifest.json").unlink(missing_ok=True)
    folds.to_csv(dest/"folds.csv",index=False);summary.to_csv(dest/"summary.csv")
    oof.to_csv(dest/"oof.csv",index_label=runtime.ID)
    (dest/"models.json").write_text(json.dumps(models,indent=2))
    (dest/"choice.json").write_text(json.dumps(result,indent=2))
    if paired is not None: paired.to_csv(dest/"paired.csv",index=False)
    manifest=dict(**core,signature=prior.key_of(core),mode=mode,nested_hashes=hashes,
                  result_hashes={n:search.digest(dest/n) for n in files_for(mode)})
    (dest/"manifest.json").write_text(json.dumps(manifest,indent=2))


def verify_stage(state,dest,mode,require_pass=True):
    core=state[4];m=json.loads((dest/"manifest.json").read_text())
    if (any(m.get(k)!=v for k,v in core.items()) or m["signature"]!=prior.key_of(core)
            or m["mode"]!=mode or set(m["result_hashes"])!=set(files_for(mode))
            or any(search.digest(dest/n)!=h for n,h in m["result_hashes"].items())):
        raise ValueError("Changed/incomplete V30 stage "+mode)
    decision=json.loads((dest/"choice.json").read_text())
    key={"quick":"quick_ready","full":"full_ready","domain":"promote"}.get(mode)
    if require_pass and key and not decision.get(key): raise ValueError("V30 stage failed: "+mode)
    # Refit only the inexpensive residual and reproduce ranks/intervals, NOT
    # the expensive exact workers. Missing cache entries are a hard error.
    f,s,o,models,hashes,paired,result=compute(state,mode,False,False)
    if hashes!=m["nested_hashes"] or result["checks"]!=decision.get("checks") or result["mode"]!=decision.get("mode"):
        raise ValueError("V30 reconstructed stage differs")
    if require_pass and key and not result[key]: raise ValueError("Recomputed V30 gate failed: "+mode)
    saved=pd.read_csv(dest/"oof.csv",dtype={runtime.ID:str},converters={c:float for c in COLUMNS}).set_index(runtime.ID)
    if (not saved.index.equals(o.index) or list(saved)!=list(o)
            or not np.array_equal(saved[list(COLUMNS)].to_numpy(),o[list(COLUMNS)].to_numpy())
            or not saved.drop(columns=list(COLUMNS)).equals(o.drop(columns=list(COLUMNS)))):
        raise ValueError("V30 reconstructed OOF ranks differ")
    # Reconstruct reported aggregates, not just the gate.
    fold_saved=pd.read_csv(dest/"folds.csv")
    pd.testing.assert_frame_equal(fold_saved,f,check_exact=False,atol=1e-12,rtol=0)
    summary_saved=pd.read_csv(dest/"summary.csv",index_col=0)
    pd.testing.assert_frame_equal(summary_saved,s,check_exact=False,atol=1e-12,rtol=0)
    if paired is not None:
        pd.testing.assert_frame_equal(pd.read_csv(dest/"paired.csv"),paired,check_exact=False,atol=1e-12,rtol=0)
    return result


def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("mode",choices=("smoke","quick","full","domain"))
    arguments(a);args=a.parse_args();os.umask(0o077);check_paths(args)
    state=load(args);dest=args.results_root/args.mode
    if args.mode=="quick": verify_stage(state,args.results_root/"smoke","smoke")
    if args.mode=="full": verify_stage(state,args.results_root/"quick","quick")
    if args.mode=="domain": verify_stage(state,args.results_root/"full","full")
    print("Verified V27 exact outer folds. V30 inner cross-fits exclude every outer validation patient.",flush=True)
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    for f in ("manifest.json","choice.json"): (dest/f).unlink(missing_ok=True)
    data=compute(state,args.mode,True);save(dest,state[4],args.mode,data)
    print(data[1].round(6).to_string(),flush=True);print(json.dumps(data[-1],indent=2),flush=True)


if __name__=="__main__":main()
