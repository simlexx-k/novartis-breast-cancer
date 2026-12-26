"""Direct trial Day-100 replacement: matched exact replays, cached V23 PFN."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from v20.search import digest,load_blocks,pairs
from v20.report import bootstrap
from v23 import __main__ as prior
from v23 import panel as p23
from v23 import runtime as r23

from .instrument import (REFERENCE_SHA,checked_source,capture_source,fold_source,screening_source)
from .runtime import ID,DAY,rank,read_capture,verify,replacement
from .replay import SHARED,proxy_replay,capture_path

PROTOCOL="v24_exact_day100_pfn_replacement_v1"
MIN_GAIN=.0005
MIN_DRAWS=2000
PRIOR_RESULTS=Path("artifacts/v23/full")
CACHE=Path("artifacts/v24/cache")
EXACT_MODES=("smoke","quick","full")
COLUMNS=("trial_reference","day100_original","day100_replaced","original_pfn","enhanced_pfn",
         "v23_final_proxy","v24_direct")


def code_hashes():
    here=Path(__file__).resolve().parent
    return {p.name:digest(p) for p in sorted(here.glob("*.py")) if not p.name.startswith("test_")}


def versions():
    d=prior.versions()
    for pkg in ("catboost","xgboost"):
        # The local project may install the CPU-only distribution.
        try:
            d[pkg]=importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            try:
                d[pkg]=importlib.metadata.version(pkg+"-cpu")
            except importlib.metadata.PackageNotFoundError:
                d[pkg]="not-installed"
    return d


def load_prior(root,oof,choice,results,engine):
    m=json.loads((results/"manifest.json").read_text())
    c=json.loads((results/"choice.json").read_text())
    expected=dict(protocol=prior.PROTOCOL,reference_sha=REFERENCE_SHA,wide_sha=p23.WIDE_SHA,
        checkpoint_sha=r23.PFN_CHECKPOINT,pfn_source_sha=r23.PFN_SOURCE,
        train_files=prior.train_hashes(engine,root),code=prior.code_hashes(engine),
        versions=prior.versions(),primary_weight=r23.PRIMARY_WEIGHT,
        context_fraction=r23.CONTEXT_FRACTION,context_seeds=list(r23.CONTEXT_SEEDS))
    if (any(m[k]!=v for k,v in expected.items()) or m["signature"]!=prior.key_of(expected)
            or m["mode"]!="full" or c["protocol"]!=prior.PROTOCOL or c["folds"]!=30
            or m["choice_sha256"]!=digest(results/"choice.json")
            or m["v19_oof_sha256"]!=digest(oof) or m["v20_choice_sha256"]!=digest(choice)
            or not c["checks"]["repeatability"] or not c["checks"]["full_grid"]):
        raise ValueError("Stale/incomplete V23 component provenance")
    # V23 final correction failed its own gate. Use its fixed component
    # experiment only, not a failed-gate notebook override.
    return m


def load_pfn_cache(p,views,a,v,cache,signature):
    def missing():
        raise FileNotFoundError("Missing V23 fitted context cache. Run V23 full with the original inputs first.")
    pred,_,hit=prior.cached_fit(missing,views,p,a,v,cache,signature)
    if not hit:
        raise ValueError("Expected previously fitted V23 context predictions")
    return pred


def verify_query_views(engine,wide,root,views):
    # Study-routing change must not change the inputs to the cached PFN.
    # This checks the entire eligible cohort with only the study code flipped.
    # The context experiment already uses per-patient features before slicing.
    base=engine.read_table(root/"train.csv").drop(columns=engine.TARGETS)
    base["STUDYTYPE"]=1
    tabs={k:engine.read_table(root/"train"/f"{k}.csv") for k in (*engine.VISITS,*engine.HISTORY)}
    raw=wide.compact_features(base,tabs)
    p=base.set_index(ID)
    if not (raw.index.equals(base.index) or raw.index.equals(p.index)):
        raise ValueError("Proxy compact patient order changed")
    compact=raw.set_axis(p.index).astype(float).replace([np.inf,-np.inf],np.nan)
    stable=p23.stable_panel(engine,p,tabs)
    for name,alt in (("compact",compact),("stable",stable)):
        try:
            pd.testing.assert_frame_equal(views[name],alt,check_exact=True)
        except AssertionError as exc:
            raise ValueError(f"Study relabeling changes the {name} PFN inputs; cached V23 heads cannot be used") from exc


def ccredit(i,j,f):
    x=f.to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError("Invalid scores")
    return (x[i]>x[j]).astype(float)+.5*(x[i]==x[j])


def domain_component(p,flags,views,v23cache,signature):
    rows=[]
    for name,a,v in prior.holdouts(flags):
        head=load_pfn_cache(p,views,a,v,v23cache,signature)
        i,j=pairs(p.loc[v])
        if len(i)<50:
            raise ValueError("Insufficient domain comparable pairs")
        scores=ccredit(i,j,head[["compact","ensemble"]]).mean(0)
        rows.append(dict(domain=name,fit_n=len(a),target_n=len(v),pairs=len(i),
                         compact=scores[0],ensemble=scores[1],gain=scores[1]-scores[0]))
    return pd.DataFrame(rows)


def gate(summary,paired,domains,mode,count,draws):
    gain=summary.v24_direct-summary.trial_reference
    lowers={}
    if paired is not None:
        for s in ("original","repeat"):
            row=paired.loc[paired.split.eq(s)&paired.baseline.eq("trial_reference")]
            if len(row)==1:
                lowers[s]=float(row.iloc[0].lower)
    checks=dict(exact_full_grid=mode=="full" and count==30,
        positive_both=bool((gain>=MIN_GAIN).all()),
        conditional_intervals=draws>=MIN_DRAWS and set(lowers)=={"original","repeat"} and min(lowers.values())>0,
        pfn_domain_component=len(domains)==6 and domains.gain.mean()>=0 and domains.gain.min()>=-.015)
    return dict(protocol=PROTOCOL,promote=bool(all(checks.values())),mode=mode,folds=count,
        checks={k:bool(v) for k,v in checks.items()},gain_over_trial_recipe_proxy=gain.to_dict(),
        conditional_lower=lowers,pfn_mean_domain_gain=float(domains.gain.mean()),pfn_worst_domain_gain=float(domains.gain.min()),
        note="Trial-route registry proxy, not labeled trial validation.")


def compare_screen(cache,signature,a,v,frame,head,kind,meta):
    other=capture_path(cache,signature,a,v,"exact" if kind=="screen" else "screen")
    if not other.is_file():
        return None
    f_other=read_capture(other,v)
    exact,screen=(f_other,frame) if kind=="screen" else (frame,f_other)
    x,_=replacement(exact,head);z,_=replacement(screen,head)
    return dict(**meta,probit_exact=bool(np.array_equal(exact[SHARED[0]],screen[SHARED[0]])),
        hazard_exact=bool(np.array_equal(exact[SHARED[1]],screen[SHARED[1]])),
        reference_exact=bool(np.array_equal(exact.reference,screen.reference)),
        candidate_exact=bool(np.array_equal(x,z)),
        ref_mean_absolute_difference=float((exact.reference-screen.reference).abs().mean()),
        candidate_mean_absolute_difference=float((x-z).abs().mean()))


def evaluate(engine,root,source,bundle,p,views,blocks,domains,dest,cache,signature,
             v23cache,v23signature,mode,draws,replayer=proxy_replay):
    kind="exact" if mode in EXACT_MODES else "screen"
    if mode=="smoke":
        blocks=[next(b for b in blocks if b.key[0]==s) for s in ("original","repeat")]
    elif mode in ("quick","screen"):
        blocks=[b for b in blocks if b.key[1] in (42,713)]
    rows=[];oof=[];boot={};comparisons=[]
    for b in blocks:
        start=perf_counter()
        s,n,k=b.key;v=b.frame.index;a=p.index[~p.index.isin(v)]
        head=load_pfn_cache(p,views,a,v,v23cache,v23signature).ensemble
        shared=b.frame[["only_"+x for x in SHARED]].rename(columns={"only_"+x:x for x in SHARED})
        print(kind,s,n,k,"starting",flush=True)
        f,hit=replayer(engine,root,source,bundle,a,v,cache,signature,kind,shared)
        verify(f)
        new,day=replacement(f,head)
        # The V23 final correction is a diagnostic only, not selected here.
        scores=pd.DataFrame(dict(trial_reference=f.reference,day100_original=f[DAY],
            day100_replaced=day,original_pfn=f.spfn_t1,enhanced_pfn=head,
            v23_final_proxy=r23.blend(f.reference,head),v24_direct=new),index=v)
        scores=scores.loc[:,list(COLUMNS)]
        c=ccredit(b.i,b.j,scores)
        pos=p.index.get_indexer(v)
        boot.setdefault(s,[]).append((pos[b.i],pos[b.j],c))
        meta=dict(split=s,seed=n,fold=k)
        rows.append(dict(**meta,pairs=len(b.i),cache_hit=hit,**dict(zip(COLUMNS,c.mean(0)))))
        oof.append(scores.assign(**meta))
        comparison=compare_screen(cache,signature,a,v,f,head,kind,meta)
        if comparison is not None:
            comparisons.append(comparison)
        print(kind,s,n,k,"cache" if hit else "fit","reference",round(c[:,0].mean(),6),
            "direct",round(c[:,-1].mean(),6),f"{perf_counter()-start:.1f}s",flush=True)
    folds=pd.DataFrame(rows)
    folds.to_csv(dest/"folds.csv",index=False)
    pd.concat(oof).to_csv(dest/"oof.csv",index_label=ID)
    if comparisons:
        pd.DataFrame(comparisons).to_csv(dest/"screen_comparison.csv",index=False)
    else:
        (dest/"screen_comparison.csv").unlink(missing_ok=True)
    summary=folds.groupby("split")[list(COLUMNS)].mean()
    summary.to_csv(dest/"summary.csv")
    paired=bootstrap(p,boot,list(COLUMNS),draws) if draws else None
    if paired is not None:
        paired.to_csv(dest/"paired.csv",index=False)
    else:
        (dest/"paired.csv").unlink(missing_ok=True)
    print(summary.round(6).to_string(),flush=True)
    result=gate(summary,paired,domains,mode,len(blocks),draws)
    print("Promotion gate:",result,flush=True)
    return result


def run(mode,root,source_path,oof,choice,v23results,v23cache,bundle,dest,cache,draws):
    import features as engine
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    for name in ("choice.json","manifest.json"):
        (dest/name).unlink(missing_ok=True)
    source=checked_source(source_path.read_text())
    # Audit all exact markers before expensive refits.
    capture_source(source);fold_source(source);screening_source(source)
    bundle=r23.locate_bundle(bundle)
    r23.verify_bundle(bundle)
    m=load_prior(root,oof,choice,v23results,engine)
    wide=p23.wide_module(p23.wide_source(source))
    p,flags,views=p23.load(engine,wide,root,"train")
    verify_query_views(engine,wide,root,views)
    labels,blocks=load_blocks(oof,root/"train.csv")
    if not p.index.equals(labels.index) or not p[labels.columns].equals(labels):
        raise ValueError("V19 label/ID mismatch")
    # Check every cached V23 prediction, including true PFN holdouts,
    # before starting any reference replay.
    for b in blocks:
        v=b.frame.index;a=p.index[~p.index.isin(v)]
        load_pfn_cache(p,views,a,v,v23cache,m["signature"])
    domains=domain_component(p,flags,views,v23cache,m["signature"])
    domains.to_csv(dest/"pfn_domain_holdouts.csv",index=False)
    core=dict(protocol=PROTOCOL,reference_sha=REFERENCE_SHA,checkpoint_sha=r23.PFN_CHECKPOINT,
        pfn_source_sha=r23.PFN_SOURCE,train_files=m["train_files"],v23_signature=m["signature"],
        v23_manifest_sha256=digest(v23results/"manifest.json"),v19_oof_sha256=digest(oof),
        v20_choice_sha256=digest(choice),code=code_hashes(),versions=versions())
    signature=prior.key_of(core)
    manifest=dict(**core,signature=signature,mode=mode,draws=draws,
        note="Screen uses cached registry Probit/hazard; exact replays refit all trial terms with proxy study routing.")
    print("Verified PFN feature invariance to study relabeling, all 30 V23 context caches and six PFN holdouts. Source hooks: PASS.",flush=True)
    print(domains.round(6).to_string(index=False),flush=True)
    print("V24 cache signature:",signature[:12],flush=True)
    if mode!="audit":
        result=evaluate(engine,root,source,bundle,p,views,blocks,domains,dest,cache,signature,
                        v23cache,m["signature"],mode,draws)
        (dest/"choice.json").write_text(json.dumps(result,indent=2))
        manifest["choice_sha256"]=digest(dest/"choice.json")
    (dest/"manifest.json").write_text(json.dumps(manifest,indent=2))


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("mode",choices=("audit","screen","screen-full","smoke","quick","full"))
    a.add_argument("--root",type=Path,default=Path("data/raw"))
    a.add_argument("--source",type=Path,default=prior.DEFAULT_SOURCE)
    a.add_argument("--oof",type=Path,default=prior.DEFAULT_OOF)
    a.add_argument("--choice",type=Path,default=prior.DEFAULT_CHOICE)
    a.add_argument("--v23-results",type=Path,default=PRIOR_RESULTS)
    a.add_argument("--v23-cache",type=Path,default=prior.DEFAULT_CACHE)
    a.add_argument("--bundle",type=Path)
    a.add_argument("--dest",type=Path)
    a.add_argument("--cache",type=Path,default=CACHE)
    a.add_argument("--draws",type=int)
    args=a.parse_args()
    if args.draws is not None and args.draws<0:
        a.error("--draws must be nonnegative")
    os.umask(0o077)
    run(args.mode,args.root,args.source,args.oof,args.choice,args.v23_results,args.v23_cache,args.bundle,
        args.dest or Path("artifacts/v24")/args.mode,args.cache,
        args.draws if args.draws is not None else (MIN_DRAWS if args.mode=="full" else 0))


if __name__=="__main__":
    main()
