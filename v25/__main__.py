"""V25 fixed robust survival head: cached approximate screen, exact gated replay."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from v20.search import digest,load_blocks,pairs
from v20.report import bootstrap
from v23 import __main__ as prior
from v23 import panel as stable
from v23 import runtime as pfn
from v24 import __main__ as v24
from v24.instrument import checked_source,REFERENCE_SHA
from v24.replay import capture_path,proxy_replay,SHARED
from v24.runtime import read_capture
from . import panel,model

PROTOCOL="v25_stratified_nonlinear_cox_v1"
MIN_GAIN=.002
MIN_DRAWS=2000
V24_RESULTS=Path("artifacts/v24/screen-full")
CACHE=Path("artifacts/v25/cache")
COLUMNS=("trial_reference","pooled","robust","pooled_blend","v25_primary")


def code_hashes(engine):
    root=Path(__file__).resolve().parent.parent
    paths=[p for p in (root/"v25").glob("*.py") if not p.name.startswith("test_")]
    paths.extend([Path(engine.__file__),root/"v23"/"panel.py",root/"v20"/"search.py",
                  root/"v20"/"report.py",root/"build_v18.py"])
    return {str(p.resolve().relative_to(root)):digest(p) for p in sorted(paths)}


def baseline_manifest(engine,root,oof,choice,v23results,v24results):
    m=v24.load_prior(root,oof,choice,v23results,engine)
    expected=dict(protocol=v24.PROTOCOL,reference_sha=REFERENCE_SHA,
        checkpoint_sha=pfn.PFN_CHECKPOINT,pfn_source_sha=pfn.PFN_SOURCE,
        train_files=m["train_files"],v23_signature=m["signature"],
        v23_manifest_sha256=digest(v23results/"manifest.json"),v19_oof_sha256=digest(oof),
        v20_choice_sha256=digest(choice),code=v24.code_hashes(),versions=v24.versions())
    base=json.loads((v24results/"manifest.json").read_text())
    c=json.loads((v24results/"choice.json").read_text())
    if (any(base[k]!=v for k,v in expected.items()) or base["signature"]!=prior.key_of(expected)
            or base["mode"]!="screen-full" or c["mode"]!="screen-full" or c["folds"]!=30
            or c["protocol"]!=v24.PROTOCOL or base["choice_sha256"]!=digest(v24results/"choice.json")):
        raise ValueError("Stale/incomplete V24 screen-full reference provenance")
    return base


def provenance(engine,root,source_path,oof,choice,v23results,v24results):
    checked_source(source_path.read_text())
    base=baseline_manifest(engine,root,oof,choice,v23results,v24results)
    return dict(protocol=PROTOCOL,reference_sha=REFERENCE_SHA,train_files=prior.train_hashes(engine,root),
        v24_signature=base["signature"],v24_manifest_sha256=digest(v24results/"manifest.json"),
        v24_oof_sha256=digest(v24results/"oof.csv"),v19_oof_sha256=digest(oof),
        code=code_hashes(engine),versions=v24.versions(),primary_weight=model.PRIMARY_WEIGHT,
        pooled_weight=model.POOLED_WEIGHT,temperature=model.TEMPERATURE,ridge=model.RIDGE)


def cached_fit(x,p,flags,a,v,cache,signature,force=False):
    if (not a.is_unique or not v.is_unique or len(a.intersection(v)) or
            set(a).union(v)!=set(p.index)):
        raise ValueError("Invalid fold split")
    cache.mkdir(mode=0o700,parents=True,exist_ok=True)
    key=prior.key_of(dict(signature=signature,fit=a.tolist(),query=v.tolist()))
    path=cache/f"{key}.npz"
    if path.is_file() and not force:
        with np.load(path,allow_pickle=False) as f:
            if (str(f["key"])!=key or f["ids"].tolist()!=v.tolist() or
                    f["columns"].tolist()!=list(model.SCORES)):
                raise ValueError("Stale V25 fit cache")
            pred=pd.DataFrame(f["scores"],index=v,columns=model.SCORES)
            info=json.loads(str(f["info"]))
        hit=True
    else:
        pred,info=model.fit(x.loc[a],p.loc[a],flags.loc[a],x.loc[v])
        hit=False
        if not force:
            tmp=path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,key=np.array(key),ids=np.array(v.tolist(),dtype=str),
                columns=np.array(model.SCORES),scores=pred.to_numpy(float),info=np.array(json.dumps(info)))
            tmp.replace(path)
    if not pred.index.equals(v) or not pred.apply(lambda s:s.between(0,1)).all().all():
        raise ValueError("Invalid V25 head cache")
    return pred,info,hit


def screen_references(v24results,cache,signature,p,blocks):
    """Crosscheck every saved trial reference with the verified V24 captures."""
    f=pd.read_csv(v24results/"oof.csv",dtype={panel.ID:str},
                  converters={"trial_reference":float})
    keys=["split","seed","fold"]
    if f.duplicated(["split","seed",panel.ID]).any():
        raise ValueError("Duplicate V24 OOF patients")
    saved={k:b.set_index(panel.ID) for k,b in f.groupby(keys,sort=False)}
    if set(saved)!={b.key for b in blocks}:
        raise ValueError("V24 screen fold mismatch")
    refs={}
    for b in blocks:
        v=b.frame.index;a=p.index[~p.index.isin(v)]
        s=saved[b.key]
        if not s.index.is_unique or set(s.index)!=set(v):
            raise ValueError("V24 screen patient mismatch")
        ref=read_capture(capture_path(cache,signature,a,v,"screen"),v).reference
        if not np.array_equal(ref.to_numpy(),s.loc[v,"trial_reference"].to_numpy(float)):
            raise ValueError("V24 screen CSV differs from captured trial reference")
        refs[b.key]=ref
    return refs


def credits(i,j,f):
    x=f.to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError("Invalid risk score")
    return (x[i]>x[j]).astype(float)+.5*(x[i]==x[j])


def domains(p,flags,x,cache,signature):
    rows=[]
    for name,a,v in prior.holdouts(flags):
        start=perf_counter()
        pred,info,hit=cached_fit(x,p,flags,a,v,cache,signature)
        i,j=pairs(p.loc[v]);c=credits(i,j,pred).mean(0)
        rows.append(dict(domain=name,fit_n=len(a),target_n=len(v),pairs=len(i),
                         pooled=c[0],robust=c[1],gain=c[1]-c[0],cache_hit=hit,
                         environments=len(info["environments"])))
        print("domain",name,"pooled",round(c[0],6),"robust",round(c[1],6),f"{perf_counter()-start:.1f}s",flush=True)
    return pd.DataFrame(rows)


def gate(summary,paired,domain,mode,n,draws,repeatable):
    gain=summary.v25_primary-summary.trial_reference
    robust_gain=summary.v25_primary-summary.pooled_blend
    lowers={}
    for split in ("original","repeat"):
        if paired is not None:
            row=paired.loc[paired.split.eq(split)&paired.baseline.eq("trial_reference")]
            if len(row)==1 and int(row.iloc[0].draws)>=MIN_DRAWS:
                lowers[split]=float(row.iloc[0].lower)
    checks=dict(full_grid=n==30,
        repeatability=bool(repeatable),
        material_gain=set(gain.index)=={"original","repeat"} and bool((gain>=MIN_GAIN).all()),
        conditional_intervals=draws>=MIN_DRAWS and len(lowers)==2 and min(lowers.values())>0,
        robust_vs_pooled=set(robust_gain.index)=={"original","repeat"} and bool((robust_gain>=0).all()),
        domain_transport=len(domain)==6 and domain.gain.mean()>=0 and domain.gain.min()>=-.015)
    ready=all(checks.values())
    return dict(protocol=PROTOCOL,mode=mode,folds=n,primary_weight=model.PRIMARY_WEIGHT,
        screen_ready=bool(ready and mode=="screen"),promote=bool(ready and mode=="full"),
        checks={**{k:bool(v) for k,v in checks.items()},"exact_reference":mode=="full"},
        gain_over_trial_reference=gain.to_dict(),gain_over_pooled_blend=robust_gain.to_dict(),
        conditional_lower=lowers,mean_domain_gain=float(domain.gain.mean()),worst_domain_gain=float(domain.gain.min()),
        note="Registry outcomes with trial routing; not independent labeled trial validation.")


def evaluate(p,flags,x,blocks,references,domain,dest,cache,signature,mode,draws):
    rows=[];oof=[];boot={};repeatable=False;details=[];corr=[]
    for k,b in enumerate(blocks):
        start=perf_counter()
        v=b.frame.index;a=p.index[~p.index.isin(v)]
        pred,info,hit=cached_fit(x,p,flags,a,v,cache,signature)
        if k==0:
            again,_,_=cached_fit(x,p,flags,a,v,cache,signature,force=True)
            repeatable=bool(np.array_equal(pred.to_numpy(),again.to_numpy()))
            if not repeatable:
                raise ValueError("V25 fresh prediction ranks differ")
        ref=references(b,a,v)
        if not ref.index.equals(v):
            raise ValueError("Trial reference misaligned")
        scores=pd.DataFrame(dict(trial_reference=ref,pooled=pred.pooled,robust=pred.robust,
            pooled_blend=model.blend(ref,pred.pooled),v25_primary=model.blend(ref,pred.robust)),index=v)
        scores=scores.loc[:,list(COLUMNS)]
        corr.append(scores.corr(method="spearman").to_numpy())
        c=credits(b.i,b.j,scores);pos=p.index.get_indexer(v)
        s,n,fold=b.key;meta=dict(split=s,seed=n,fold=fold)
        rows.append(dict(**meta,pairs=len(b.i),cache_hit=hit,**dict(zip(COLUMNS,c.mean(0)))))
        oof.append(scores.assign(**meta))
        details.append(dict(**meta,**info))
        boot.setdefault(s,[]).append((pos[b.i],pos[b.j],c))
        print(mode,s,n,fold,"cache" if hit else "fit","ref",round(c[:,0].mean(),6),
              "robust",round(c[:,2].mean(),6),"primary",round(c[:,-1].mean(),6),f"{perf_counter()-start:.1f}s",flush=True)
    folds=pd.DataFrame(rows);folds.to_csv(dest/"folds.csv",index=False)
    pd.concat(oof).to_csv(dest/"oof.csv",index_label=panel.ID)
    pd.DataFrame(np.mean(corr,axis=0),index=COLUMNS,columns=COLUMNS).to_csv(dest/"correlations.csv")
    (dest/"fit_diagnostics.json").write_text(json.dumps(details,indent=2))
    summary=folds.groupby("split")[list(COLUMNS)].mean()
    summary.to_csv(dest/"summary.csv")
    paired=bootstrap(p,boot,list(COLUMNS),draws) if draws else None
    if paired is not None:
        paired.to_csv(dest/"paired.csv",index=False)
    else:
        (dest/"paired.csv").unlink(missing_ok=True)
    print(summary.round(6).to_string(),flush=True)
    return gate(summary,paired,domain,mode,len(blocks),draws,repeatable)


def validate_result(dest,core,mode,require_pass=True):
    m=json.loads((dest/"manifest.json").read_text())
    c=json.loads((dest/"choice.json").read_text())
    if (any(m[k]!=v for k,v in core.items()) or m["signature"]!=prior.key_of(core)
            or m["mode"]!=mode or c["mode"]!=mode or c["protocol"]!=PROTOCOL
            or c["folds"]!=30 or m["draws"]<MIN_DRAWS
            or c["primary_weight"]!=model.PRIMARY_WEIGHT
            or set(m["result_hashes"])!={"choice.json","summary.csv","paired.csv","domain_holdouts.csv","folds.csv","oof.csv"}
            or any(digest(dest/name)!=h for name,h in m["result_hashes"].items())):
        raise ValueError("Stale, modified or incomplete V25 results")
    expected={"full_grid","repeatability","material_gain","conditional_intervals","robust_vs_pooled","domain_transport","exact_reference"}
    if set(c["checks"])!=expected:
        raise ValueError("Unexpected gate fields")
    key="screen_ready" if mode=="screen" else "promote"
    if require_pass and (not c[key] or not all(v for k,v in c["checks"].items() if k!="exact_reference")
            or c["checks"]["exact_reference"]!=(mode=="full")):
        raise ValueError("V25 did not pass the fixed gate; retain V18B")
    return c


def run(mode,root,source_path,oof,choice,v23results,v24results,v24cache,bundle,dest,cache,screen_result,draws):
    import features as engine
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    for name in ("choice.json","manifest.json"):
        (dest/name).unlink(missing_ok=True)
    core=provenance(engine,root,source_path,oof,choice,v23results,v24results)
    signature=prior.key_of(core)
    if mode=="full":
        validate_result(screen_result,core,"screen")
    p,flags,x=panel.load(engine,stable,root,"train")
    labels,blocks=load_blocks(oof,root/"train.csv")
    if not p.index.equals(labels.index) or not p[labels.columns].equals(labels):
        raise ValueError("V19 labels/patient order differ")
    refs=screen_references(v24results,v24cache,core["v24_signature"],p,blocks)
    print("Verified V24 screen trial reference grid and V25 provenance",signature[:12],flush=True)
    # Optional real test covariate audit. It does not fit or pick the head.
    if (root/"test.csv").is_file():
        q,_,qx=panel.load(engine,stable,root,"test")
        trial=q.index[q.STUDYTYPE.eq(1)]
        if len(p.index.intersection(q.index)): raise ValueError("Train/query overlap")
        if len(trial):
            panel.shift_report(x,qx.loc[trial]).to_csv(dest/"unlabeled_trial_shift.csv",index=False)
            print("Unlabeled trial covariate audit:",len(trial),"patients; diagnostic only",flush=True)
    domain=domains(p,flags,x,cache,signature)
    domain.to_csv(dest/"domain_holdouts.csv",index=False)
    if mode=="screen":
        def reference(b,a,v): return refs[b.key]
    else:
        source=checked_source(source_path.read_text())
        bundle=pfn.locate_bundle(bundle);pfn.verify_bundle(bundle)
        if mode=="smoke":
            blocks=[next(b for b in blocks if b.key[0]==s) for s in ("original","repeat")]
        def reference(b,a,v):
            shared=b.frame[["only_"+c for c in SHARED]].rename(columns={"only_"+c:c for c in SHARED})
            print("Exact V24 reference replay",*b.key,flush=True)
            f,_=proxy_replay(engine,root,source,bundle,a,v,v24cache,core["v24_signature"],"exact",shared)
            return f.reference
    result=evaluate(p,flags,x,blocks,reference,domain,dest,cache,signature,mode,draws)
    print("V25 gate:",result,flush=True)
    (dest/"choice.json").write_text(json.dumps(result,indent=2))
    hashes={n:digest(dest/n) for n in ("choice.json","summary.csv","paired.csv","domain_holdouts.csv","folds.csv","oof.csv") if (dest/n).is_file()}
    (dest/"manifest.json").write_text(json.dumps(dict(**core,signature=signature,mode=mode,draws=draws,
        result_hashes=hashes),indent=2))


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("mode",choices=("screen","smoke","full"))
    a.add_argument("--root",type=Path,default=Path("data/raw"))
    a.add_argument("--source",type=Path,default=prior.DEFAULT_SOURCE)
    a.add_argument("--oof",type=Path,default=prior.DEFAULT_OOF)
    a.add_argument("--choice",type=Path,default=prior.DEFAULT_CHOICE)
    a.add_argument("--v23-results",type=Path,default=v24.PRIOR_RESULTS)
    a.add_argument("--v24-results",type=Path,default=V24_RESULTS)
    a.add_argument("--v24-cache",type=Path,default=v24.CACHE)
    a.add_argument("--bundle",type=Path)
    a.add_argument("--dest",type=Path)
    a.add_argument("--cache",type=Path,default=CACHE)
    a.add_argument("--screen-result",type=Path,default=Path("artifacts/v25/screen"))
    a.add_argument("--draws",type=int)
    args=a.parse_args()
    draws=args.draws if args.draws is not None else (0 if args.mode=="smoke" else MIN_DRAWS)
    if draws<0: a.error("--draws must be nonnegative")
    # Small tabular optimizations benefit from single-thread BLAS; keep baseline
    # subprocess replay's environment inherited exactly from the caller.
    os.umask(0o077)
    with threadpool_limits(limits=1):
        run(args.mode,args.root,args.source,args.oof,args.choice,args.v23_results,args.v24_results,
            args.v24_cache,args.bundle,args.dest or Path("artifacts/v25")/args.mode,args.cache,args.screen_result,draws)


if __name__=="__main__": main()
