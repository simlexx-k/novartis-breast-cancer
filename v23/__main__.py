"""Cached matched registry proxy checks and true PFN group-exclusion refits."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd

from v20.inference import checked_weights,weighted_ranks
from v20.search import digest,load_blocks,pairs
from v20.report import bootstrap
from v21.__main__ import fixed_v20

from .panel import (REFERENCE_SHA,WIDE_SHA,ID,DOMAINS,load,source_files,wide_module,wide_source)
from .runtime import (PFN_CHECKPOINT,PFN_SOURCE,PRIMARY_WEIGHT,CONTEXT_FRACTION,CONTEXT_SEEDS,
                      SCORES,fit,take,blend,locate_bundle,verify_bundle,make_factory)

PROTOCOL="v23_fixed_pfn_context_trial_v1"
DEFAULT_SOURCE=Path("artifacts/research/peak/novartis-bc-v13-peak-072.py")
DEFAULT_OOF=Path("artifacts/v19/full/oof.csv")
DEFAULT_CHOICE=Path("artifacts/v20/full/choice.json")
DEFAULT_CACHE=Path("artifacts/v23/cache")
MIN_DRAWS=2000
MIN_GAIN=.0005
MIN_COMPACT_GAIN=.00025
MAX_DOMAIN_LOSS=.015


def train_hashes(engine,root):
    return {str(p.relative_to(root)):digest(p) for p in source_files(engine,root,"train")}


def code_hashes(engine):
    here=Path(__file__).resolve().parent
    root=here.parent
    paths=[here/n for n in ("panel.py","runtime.py","__main__.py","build.py")]
    paths += [Path(engine.__file__),root/"v20"/"search.py",root/"v20"/"inference.py",
              root/"v20"/"report.py",root/"v21"/"__main__.py",root/"build_v18.py"]
    return {str(p.resolve().relative_to(root)):digest(p) for p in paths}


def versions():
    d={"python":platform.python_version()}
    for name in ("torch","numpy","pandas","scipy","scikit-learn"):
        d[name]=importlib.metadata.version(name)
    return d


def key_of(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def cached_fit(factory,views,p,fit_ids,val_ids,cache,signature,force=False):
    if (not fit_ids.is_unique or not val_ids.is_unique or len(fit_ids.intersection(val_ids))
            or set(fit_ids).union(val_ids)!=set(p.index)):
        raise ValueError("Invalid fit/query split")
    key=key_of(dict(signature=signature,fit=fit_ids.tolist(),query=val_ids.tolist()))
    cache.mkdir(mode=0o700,parents=True,exist_ok=True)
    path=cache/f"{key}.npz"
    if path.is_file() and not force:
        with np.load(path,allow_pickle=False) as data:
            ids=pd.Index(data["ids"].astype(str),name=ID)
            if not ids.equals(val_ids) or list(data["columns"])!=list(SCORES) or str(data["key"])!=key:
                raise ValueError("Mismatched PFN cache")
            pred=pd.DataFrame(data["scores"],index=val_ids,columns=SCORES)
            info=json.loads(str(data["info"]))
        if not np.isfinite(pred.to_numpy()).all() or not ((pred>0)&(pred<=1)).all().all():
            raise ValueError("Invalid cached ranks")
        return pred,info,True
    pred,info=fit(factory,take(views,fit_ids),p.loc[fit_ids],take(views,val_ids))
    pred=pred.loc[:,SCORES]
    if not pred.index.equals(val_ids) or not ((pred>0)&(pred<=1)).all().all():
        raise ValueError("Invalid fitted rankings")
    if not force:
        tmp=path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,ids=np.array(val_ids.astype(str),dtype=str),columns=np.array(SCORES),
                            scores=pred.to_numpy(float),key=np.array(key),info=np.array(json.dumps(info)))
        tmp.replace(path)
    return pred,info,False


def credit(i,j,f):
    x=f.to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite score")
    return (x[i]>x[j]).astype(float)+.5*(x[i]==x[j])


def holdouts(flags):
    for k in DOMAINS:
        for val in (0,1):
            mask=flags[k].eq(bool(val))
            if min(mask.sum(),(~mask).sum())<15:
                raise ValueError(f"Insufficient domain {k}={val}")
            yield f"{k}={val}",flags.index[~mask],flags.index[mask]


def gate(summary,domain,paired,mode,n,draws,parity):
    gain=summary.proxy_primary-summary.registry_reference
    compact_gain=summary.proxy_primary-summary.proxy_compact
    lowers={}
    if paired is not None:
        for s in ("original","repeat"):
            for control in ("registry_reference","proxy_compact"):
                row=paired.loc[paired.split.eq(s)&paired.baseline.eq(control)]
                if len(row)==1:
                    lowers[f"{s}:{control}"]=float(row.iloc[0].lower)
    d=domain.ensemble-domain.compact if domain is not None else pd.Series(dtype=float)
    checks=dict(full_grid=mode=="full" and n==30,repeatability=parity,
        positive_reference_gain=bool((gain>=MIN_GAIN).all()),
        positive_compact_proxy_gain=bool((compact_gain>=MIN_COMPACT_GAIN).all()),
        conditional_intervals=draws>=MIN_DRAWS and len(lowers)==4 and min(lowers.values())>0,
        domain_transport=len(d)==6 and d.mean()>=0 and d.min()>=-MAX_DOMAIN_LOSS)
    return dict(protocol=PROTOCOL,promote=bool(all(checks.values())),folds=n,primary_weight=PRIMARY_WEIGHT,
        checks={k:bool(v) for k,v in checks.items()},gain_over_registry_proxy=gain.to_dict(),
        gain_over_compact_proxy=compact_gain.to_dict(),conditional_lower=lowers,
        mean_domain_gain=float(d.mean()) if len(d) else None,worst_domain_gain=float(d.min()) if len(d) else None)


def evaluate(factory,p,flags,views,blocks,weights,dest,cache,signature,mode,draws):
    if mode=="smoke":
        blocks=[next(b for b in blocks if b.key[0]==s) for s in ("original","repeat")]
    elif mode=="quick":
        blocks=[b for b in blocks if b.key[1] in (42,713)]
    rows=[];oof=[];details=[];boot={}
    cols=["registry_reference","registry_v20","compact","compact_bag","stable_bag","ensemble","proxy_compact","proxy_primary"]
    parity=False
    for num,b in enumerate(blocks):
        start=perf_counter()
        s,n,k=b.key;v=b.frame.index;a=p.index[~p.index.isin(v)]
        pred,info,hit=cached_fit(factory,views,p,a,v,cache,signature)
        if num==0:
            again,_,_=cached_fit(factory,views,p,a,v,cache,signature,force=True)
            diff=float(np.max(np.abs(again.to_numpy()-pred.to_numpy())))
            parity=bool(np.array_equal(again.to_numpy(),pred.to_numpy()))
            (dest/"repeatability.json").write_text(json.dumps(dict(passed=parity,max_rank_difference=diff,
                split=s,seed=n,fold=k,fresh_refit=True),indent=2))
            print("Fresh PFN repeatability",parity,"max rank difference",diff,flush=True)
        f=pd.DataFrame(dict(registry_reference=b.frame.reference,registry_v20=weighted_ranks(b.frame,weights)),index=v)
        f=f.join(pred)
        f["proxy_compact"]=blend(f.registry_reference,f.compact)
        f["proxy_primary"]=blend(f.registry_reference,f.ensemble)
        f=f.loc[:,cols]
        c=credit(b.i,b.j,f)
        pos=p.index.get_indexer(v)
        boot.setdefault(s,[]).append((pos[b.i],pos[b.j],c))
        meta=dict(split=s,seed=n,fold=k)
        rows.append(dict(**meta,pairs=len(b.i),**dict(zip(cols,c.mean(0)))))
        oof.append(f.assign(**meta))
        details.append(dict(**meta,cache_hit=hit,**info))
        print(s,n,k,"cache" if hit else "fit","compact",round(c[:,2].mean(),5),
              "ensemble",round(c[:,5].mean(),5),"proxy",round(c[:,-1].mean(),5),
              f"{perf_counter()-start:.1f}s",flush=True)
    folds=pd.DataFrame(rows)
    folds.to_csv(dest/"folds.csv",index=False)
    pd.concat(oof).to_csv(dest/"oof.csv",index_label=ID)
    (dest/"fit_diagnostics.json").write_text(json.dumps(details,indent=2))
    summary=folds.groupby("split")[cols].mean()
    summary.to_csv(dest/"summary.csv")
    paired=bootstrap(p,boot,cols,draws) if draws else None
    if paired is not None:
        paired.to_csv(dest/"paired.csv",index=False)
    else:
        (dest/"paired.csv").unlink(missing_ok=True)
    domain=None
    if mode!="smoke":
        domains=[]
        for name,a,v in holdouts(flags):
            start=perf_counter()
            pred,info,hit=cached_fit(factory,views,p,a,v,cache,signature)
            i,j=pairs(p.loc[v])
            keep=["compact","compact_bag","stable_bag","ensemble"]
            if len(i)<50:
                raise ValueError(f"Insufficient comparable pairs in {name}")
            c=credit(i,j,pred[keep]).mean(0)
            domains.append(dict(domain=name,fit_n=len(a),target_n=len(v),pairs=len(i),
                                **dict(zip(keep,c)),cache_hit=hit))
            print("domain",name,"compact",round(c[0],5),"ensemble",round(c[-1],5),
                "cache" if hit else "fit",f"{perf_counter()-start:.1f}s",flush=True)
        domain=pd.DataFrame(domains)
        domain["gain"]=domain.ensemble-domain.compact
        domain.to_csv(dest/"domain_holdouts.csv",index=False)
    else:
        (dest/"domain_holdouts.csv").unlink(missing_ok=True)
    print(summary.round(6).to_string(),flush=True)
    if domain is not None:
        print(domain.round(6).to_string(index=False),flush=True)
    return gate(summary,domain,paired,mode,len(blocks),draws,parity)


def run(mode,root,source,oof,choice,bundle,dest,cache,draws):
    import features as engine
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    for n in ("choice.json","manifest.json"):
        (dest/n).unlink(missing_ok=True)
    body=wide_source(source.read_text())
    wide=wide_module(body)
    bundle=locate_bundle(bundle)
    verify_bundle(bundle)
    p,flags,views=load(engine,wide,root,"train")
    labels,blocks=load_blocks(oof,root/"train.csv")
    if not p.index.equals(labels.index) or not p[labels.columns].equals(labels):
        raise ValueError("Cached label/ID mismatch")
    weights=checked_weights(fixed_v20(choice,oof,root/"train.csv"))
    core=dict(protocol=PROTOCOL,reference_sha=REFERENCE_SHA,wide_sha=WIDE_SHA,
              checkpoint_sha=PFN_CHECKPOINT,pfn_source_sha=PFN_SOURCE,train_files=train_hashes(engine,root),
              code=code_hashes(engine),versions=versions(),primary_weight=PRIMARY_WEIGHT,
              context_fraction=CONTEXT_FRACTION,context_seeds=list(CONTEXT_SEEDS))
    signature=key_of(core)
    print("Pinned PFN bundle verified; train patients",len(p),"views",
          {k:x.shape[1] for k,x in views.items()},"cache signature",signature[:12],flush=True)
    factory=make_factory(bundle)
    manifest=dict(**core,mode=mode,draws=draws,patients=len(p),signature=signature,
                  v19_oof_sha256=digest(oof),v20_choice_sha256=digest(choice),weights=weights,
                  note="Registry proxies only: no trial outcomes, no external validation.")
    if mode!="audit":
        result=evaluate(factory,p,flags,views,blocks,weights,dest,cache,signature,mode,draws)
        (dest/"choice.json").write_text(json.dumps(result,indent=2))
        manifest["choice_sha256"]=digest(dest/"choice.json")
        print("Promotion gate:",result,flush=True)
    (dest/"manifest.json").write_text(json.dumps(manifest,indent=2))


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("mode",choices=("audit","smoke","quick","full"))
    a.add_argument("--root",type=Path,default=Path("data/raw"))
    a.add_argument("--source",type=Path,default=DEFAULT_SOURCE)
    a.add_argument("--oof",type=Path,default=DEFAULT_OOF)
    a.add_argument("--choice",type=Path,default=DEFAULT_CHOICE)
    a.add_argument("--bundle",type=Path)
    a.add_argument("--cache",type=Path,default=DEFAULT_CACHE)
    a.add_argument("--dest",type=Path)
    a.add_argument("--draws",type=int)
    args=a.parse_args()
    if args.draws is not None and args.draws<0:
        a.error("--draws must be nonnegative")
    os.umask(0o077)
    run(args.mode,args.root,args.source,args.oof,args.choice,args.bundle,
        args.dest or Path("artifacts/v23")/args.mode,args.cache,
        args.draws if args.draws is not None else (MIN_DRAWS if args.mode=="full" else 0))


if __name__=="__main__":
    main()
