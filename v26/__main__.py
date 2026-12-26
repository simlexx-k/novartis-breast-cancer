"""Read-only matched component audit; no new survival fits or submission."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from v20 import search
from v20.inference import weighted_ranks
from v21.__main__ import fixed_v20
from v23 import __main__ as v23
from v23 import runtime as pfn
from v23 import panel as stable
from v24 import __main__ as v24
from v24.replay import capture_path,SHARED
from v24 import runtime as trial
from v25 import __main__ as v25
from v25 import model as cox
from v25 import panel as clinical
from . import metrics as m

ID=clinical.ID
PROTOCOL="v26_cached_pair_error_audit_v1"
V25_RESULTS=Path("artifacts/v25/screen")


def read_grid(path,columns,blocks):
    f=pd.read_csv(path,dtype={ID:str},converters={c:float for c in columns})
    keys=["split","seed","fold"]
    if (not set([ID,*keys,*columns]).issubset(f) or
            f.duplicated(["split","seed",ID]).any()):
        raise ValueError(f"Invalid OOF grid: {path}")
    by={k:b.set_index(ID) for k,b in f.groupby(keys,sort=False)}
    if set(by)!={b.key for b in blocks}:
        raise ValueError(f"Unexpected folds: {path}")
    out={}
    for b in blocks:
        s=by[b.key];v=b.frame.index
        if not s.index.is_unique or set(s.index)!=set(v):
            raise ValueError(f"Patient mismatch: {path} {b.key}")
        x=s.loc[v,list(columns)]
        search.check_scores(x)
        out[b.key]=x
    return out


def exact(a,b,where):
    if (not a.index.equals(b.index) or not np.array_equal(a.to_numpy(float),b.to_numpy(float))):
        raise ValueError("Cached reconstruction mismatch: "+where)


def load_inputs(engine,root,source,oof,choice,v23results,v23cache,v24results,v24cache,v25results):
    # V25 validator verifies the completed fixed screen, even though it
    # failed promotion, including SHA256 of its OOF and result artifacts.
    core=v25.provenance(engine,root,source,oof,choice,v23results,v24results)
    v25.validate_result(v25results,core,"screen",require_pass=False)
    previous=v24.load_prior(root,oof,choice,v23results,engine)
    p,flags,x=clinical.load(engine,stable,root,"train")
    labels,blocks=search.load_blocks(oof,root/"train.csv")
    if not p.index.equals(labels.index) or not p[labels.columns].equals(labels):
        raise ValueError("Label/ID mismatch")
    search.verify_reference(blocks,search.reference_weights(source))
    w=fixed_v20(choice,oof,root/"train.csv")
    v24oof=read_grid(v24results/"oof.csv",v24.COLUMNS,blocks)
    v25oof=read_grid(v25results/"oof.csv",v25.COLUMNS,blocks)
    v23cols=("registry_reference","registry_v20","compact","compact_bag","stable_bag","ensemble","proxy_compact","proxy_primary")
    v23oof=read_grid(v23results/"oof.csv",v23cols,blocks)
    grouped=m.clinical_groups(p,flags,x)
    records=[];capture_hashes={};pfn_hashes={}
    for b in blocks:
        v=b.frame.index;a=p.index[~p.index.isin(v)]
        label="/".join(map(str,b.key))
        cap_path=capture_path(v24cache,core["v24_signature"],a,v,"screen")
        f=trial.read_capture(cap_path,v)
        capture_hashes[label]=search.digest(cap_path)
        for term in SHARED:
            if not np.array_equal(trial.rank(b.frame['only_'+term].to_numpy()),f[term].to_numpy()):
                raise ValueError('V24 cached shared term differs from V19: '+label+' '+term)
        key=v23.key_of(dict(signature=previous["signature"],fit=a.tolist(),query=v.tolist()))
        pfpath=v23cache/f"{key}.npz"
        if not pfpath.is_file():
            raise FileNotFoundError(f"Missing original V23 fitted cache for {label}")
        pf=v24.load_pfn_cache(p,{},a,v,v23cache,previous["signature"])
        pfn_hashes[label]=search.digest(pfpath)
        d24=v24oof[b.key];d25=v25oof[b.key];d23=v23oof[b.key]
        new,day=trial.replacement(f,pf.ensemble)
        # Check ALL V24 columns against the actual captured trial terms
        # and V23 context predictions, not just a declaration of provenance.
        expected24=pd.DataFrame(dict(trial_reference=f.reference,day100_original=f[trial.DAY],
            day100_replaced=day,original_pfn=f.spfn_t1,enhanced_pfn=pf.ensemble,
            v23_final_proxy=pfn.blend(f.reference,pf.ensemble),v24_direct=new),index=v)
        exact(expected24.loc[:,list(v24.COLUMNS)],d24,"V24 "+label)
        exact(d25.trial_reference,f.reference,"V25 reference "+label)
        exact(d25.pooled_blend,cox.blend(f.reference,d25.pooled),"V25 pooled blend "+label)
        exact(d25.v25_primary,cox.blend(f.reference,d25.robust),"V25 robust blend "+label)
        vr=weighted_ranks(b.frame,w)
        ref=b.frame.reference
        expected23=pd.DataFrame(dict(registry_reference=ref,registry_v20=vr,
            compact=pf.compact,compact_bag=pf.compact_bag,stable_bag=pf.stable_bag,
            ensemble=pf.ensemble,proxy_compact=pfn.blend(ref,pf.compact),
            proxy_primary=pfn.blend(ref,pf.ensemble)),index=v)
        exact(expected23.loc[:,list(v23cols)],d23,"V23 "+label)
        # V24 screening has registry-routed cached Probit/hazard terms:
        # label these explicitly instead of presenting them as trial refits.
        th=f[list(trial.WEIGHTS)].rename(columns={"V1_Exact_C3":"V1_Exact_C3_screen_registry",
                                                "C3_DiscreteHaz":"C3_DiscreteHaz_screen_registry"})
        th=th.assign(day100_clinical_base=f.d1_base,day100_replaced=day,original_pfn=f.spfn_t1,
            pfn_compact=pf.compact,pfn_compact_bag=pf.compact_bag,pfn_stable_bag=pf.stable_bag,
            pfn_ensemble=pf.ensemble,cox_pooled=d25.pooled,cox_robust=d25.robust)
        tc=pd.DataFrame(dict(v23_trial_proxy=d24.v23_final_proxy,v24_direct=d24.v24_direct,
                              v25_primary=d25.v25_primary,v25_pooled_blend=d25.pooled_blend),index=v)
        rh=b.frame[[c for c in search.COLUMNS if c not in ("reference","registry")]].rename(columns=lambda c:c.removeprefix("only_"))
        rh=rh.assign(registry_alt=b.frame.registry,pfn_compact=pf.compact,
            pfn_compact_bag=pf.compact_bag,pfn_stable_bag=pf.stable_bag,pfn_ensemble=pf.ensemble,
            cox_pooled=d25.pooled,cox_robust=d25.robust)
        # These candidates were previously fixed. Do not apply a new overlay
        # to a complete ensemble, or confuse trial and registry routing.
        rc=pd.DataFrame(dict(v20_registry=vr,v19_blend30=b.frame.blend_30,
                              v23_registry_proxy=d23.proxy_primary,v23_compact_proxy=d23.proxy_compact),index=v)
        records.append((b,{"trial_screen":(f.reference,th,tc),"registry":(ref,rh,rc)}))
    manifest=dict(protocol=PROTOCOL,v25_core=core,v25_manifest_sha256=search.digest(v25results/"manifest.json"),
        v23_oof_sha256=search.digest(v23results/"oof.csv"),v24_capture_hashes=capture_hashes,
        v23_cache_hashes=pfn_hashes,overlay_weight=m.OVERLAY,min_pairs=m.MIN_PAIRS,
        code={p.name:search.digest(p) for p in sorted(Path(__file__).parent.glob("*.py")) if not p.name.startswith("test_")})
    return p,grouped,records,manifest


def audit(p,groups,records,dest):
    rows=[];oracles=[];overlaps=[];correlations=[];reference_comparisons=[]
    for b,routes in records:
        start=perf_counter()
        v=b.frame.index;ys=p.loc[v];g=groups.loc[v]
        split,seed,fold=b.key;meta=dict(split=split,seed=seed,fold=fold)
        if set(routes)!={"trial_screen","registry"}:
            raise ValueError("Missing diagnostic route")
        ref1=routes["trial_screen"][0];ref2=routes["registry"][0]
        if not ref1.index.equals(v) or not ref2.index.equals(v):
            raise ValueError("Reference IDs misaligned")
        r1=m.credits(b.i,b.j,ref1);r2=m.credits(b.i,b.j,ref2)
        reference_comparisons.append(dict(**meta,trial_c=r1.mean(),registry_c=r2.mean(),
            rank_correlation=float(ref1.corr(ref2,method="spearman")),
            registry_rescues_trial=float(np.maximum(r2-r1,0).mean()),
            trial_rescues_registry=float(np.maximum(r1-r2,0).mean())))
        for route,(base,heads,existing) in routes.items():
            if not all(z.index.equals(v) for z in (base,heads,existing)):
                raise ValueError("Head/fold patient order differs")
            m.ranks(pd.concat([base.rename("reference"),heads,existing],axis=1))
            overlay=pd.DataFrame({c:m.overlay(base,heads[c]) for c in heads},index=v)
            score=pd.concat([heads,overlay,existing],axis=1)
            method=["head"]*len(heads.columns)+["overlay20"]*len(overlay.columns)+["previous"]*len(existing.columns)
            names=list(score)
            baseline=m.credits(b.i,b.j,base)
            other=m.credits(b.i,b.j,score)
            head_credit=other[:,:heads.shape[1]]
            for stratum,keep in m.masks(ys,g,b.i,b.j,base).items():
                count=int(keep.sum())
                if count<m.MIN_PAIRS:
                    continue
                metrics=m.pair_metrics(baseline[keep],other[keep])
                detail=pd.DataFrame(metrics)
                detail=detail.assign(route=route,**meta,stratum=stratum,method=method,candidate=names,
                    pairs=count,share=count/len(b.i))
                rows.append(detail)
                oracles.append(dict(route=route,**meta,stratum=stratum,pairs=count,
                    **m.oracle(baseline[keep],head_credit[keep])))
            overlaps.extend(dict(route=route,**meta,**r) for r in m.overlap(baseline,head_credit,list(heads)))
            r=pd.concat([base.rename("reference"),heads],axis=1).corr(method="spearman")
            correlations.extend(dict(route=route,**meta,head_a=c,head_b=k,spearman=float(r.loc[c,k]))
                 for i,c in enumerate(r) for k in r.columns[i:])
        print("audit",split,seed,fold,f"{perf_counter()-start:.2f}s",flush=True)
    if len(records)!=30:
        raise ValueError("V26 requires all 30 matched folds")
    details=pd.concat(rows,ignore_index=True)
    details.to_csv(dest/"fold_pair_metrics.csv",index=False)
    summary,seeds=m.summarize(details)
    # Whole-fold aggregate and conditional details: no comparison across routes
    # or ranking of cohorts by their treatment code.
    overall=summary.loc[summary.stratum.eq("all")].sort_values(["route","split","method","gain"],ascending=[True,True,True,False])
    overall.to_csv(dest/"overall.csv",index=False)
    review=overall.pivot(index=["route","method","candidate"],columns="split",
                         values=["score","gain","rescue","damage","wins"])
    review.columns=[f"{metric}_{split}" for metric,split in review.columns]
    review=review.reset_index()
    review["worst_gain"]=review[["gain_original","gain_repeat"]].min(axis=1)
    review.sort_values(["route","method","worst_gain"],ascending=[True,True,False]).to_csv(dest/"review.csv",index=False)

    summary.loc[summary.stratum.ne("all")].to_csv(dest/"strata.csv",index=False)
    seeds.to_csv(dest/"seed_stability.csv",index=False)
    cand=m.opportunities(summary,seeds)
    cand.to_csv(dest/"opportunities.csv",index=False)
    oc=pd.DataFrame(oracles)
    osum=oc.groupby(["route","split","stratum"],sort=False).agg(folds=("pairs","size"),
        pairs=("pairs","sum"),reference=("baseline","mean"),oracle_credit=("oracle_credit","mean"),
        oracle_gain=("oracle_gain","mean"),recoverable_error=("recoverable_error","sum"),
        baseline_deficit=("baseline_deficit","sum")).reset_index()
    osum["recoverable_fraction"]=osum.recoverable_error/osum.baseline_deficit.replace(0,np.nan)
    osum.to_csv(dest/"pair_oracle.csv",index=False)
    ov=pd.DataFrame(overlaps).groupby(["route","split","head_a","head_b"],sort=False)[["intersection","union"]].sum().reset_index()
    ov["rescue_jaccard"]=ov.intersection/ov.union.replace(0,np.nan)
    ov.to_csv(dest/"error_overlap.csv",index=False)
    cr=pd.DataFrame(correlations).groupby(["route","split","head_a","head_b"],sort=False).spearman.mean().reset_index()
    cr.to_csv(dest/"correlations.csv",index=False)
    pd.DataFrame(reference_comparisons).to_csv(dest/"reference_comparison.csv",index=False)
    cohort=[]
    for c in groups:
        n=groups[c].value_counts(dropna=False)
        cohort.append(dict(group=c,total=len(groups),zero=int(n.get(0.,0)),one=int(n.get(1.,0)),
            unknown=int(groups[c].isna().sum())))
    pd.DataFrame(cohort).to_csv(dest/"cohort.csv",index=False)
    # Compact review artifact: only aggregate data and a diagnostic shortlist.
    signals=cand.loc[cand.signal.eq(True)]
    actionable=signals.loc[signals.kind.isin(["global","within_clinical_group"])]
    choice=dict(protocol=PROTOCOL,folds=len(records),patients=len(p),promote=False,
        new_model_fitted=False,overlay_weight=m.OVERLAY,
        thresholds=dict(overall_gain=m.MIN_OVERALL_GAIN,local_gain=m.MIN_LOCAL_GAIN,
                        min_pairs_per_fold=m.MIN_PAIRS,min_folds_per_seed=m.MIN_FOLDS_PER_SEED,
                        min_pairs_per_seed=500,min_share=m.MIN_SHARE,positive_seed_means=6),
        signals={route:dict(global_or_within_group=int(actionable.route.eq(route).sum()),
                pair_diagnostic_only=int((signals.route.eq(route)&signals.kind.eq("pair_diagnostic_only")).sum()))
                for route in ("trial_screen","registry")},
        recommendation="Review signals; require a new nested outer-fold refit for any residual model" if len(actionable)
            else "No consistent global/within-group fixed-overlay signal; retain V18B and investigate pair diagnostics",
        note="Exploratory reused registry outcomes; no independent trial test. Oracle uses outcome labels and is not a patient risk score.")
    (dest/"decision.json").write_text(json.dumps(choice,indent=2))
    print("\nWhole-fold prior candidates and component controls:",flush=True)
    print(overall.loc[overall.method.eq("previous"),["route","split","candidate","baseline","score","gain","wins","folds"]].round(6).to_string(index=False),flush=True)
    print("\nExploratory opportunities:",flush=True)
    print(signals[["route","stratum","candidate","original","repeat","seeds_positive","kind"]].head(25).round(6).to_string(index=False),flush=True)
    print(json.dumps(choice,indent=2),flush=True)
    return choice


def main():
    import features as engine
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--root",type=Path,default=Path("data/raw"))
    a.add_argument("--source",type=Path,default=v23.DEFAULT_SOURCE)
    a.add_argument("--oof",type=Path,default=v23.DEFAULT_OOF)
    a.add_argument("--choice",type=Path,default=v23.DEFAULT_CHOICE)
    a.add_argument("--v23-results",type=Path,default=v24.PRIOR_RESULTS)
    a.add_argument("--v23-cache",type=Path,default=v23.DEFAULT_CACHE)
    a.add_argument("--v24-results",type=Path,default=v25.V24_RESULTS)
    a.add_argument("--v24-cache",type=Path,default=v24.CACHE)
    a.add_argument("--v25-results",type=Path,default=V25_RESULTS)
    a.add_argument("--dest",type=Path,default=Path("artifacts/v26/audit"))
    args=a.parse_args()
    os.umask(0o077)
    args.dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    for name in ("decision.json","manifest.json"):
        (args.dest/name).unlink(missing_ok=True)
    with threadpool_limits(limits=1):
        p,g,records,manifest=load_inputs(engine,args.root,args.source,args.oof,args.choice,args.v23_results,args.v23_cache,
            args.v24_results,args.v24_cache,args.v25_results)
        print("Verified 30 matching V19/V23/V24/V25 folds, original source and prior manifests. No fitting.",flush=True)
        audit(p,g,records,args.dest)
    manifest["result_hashes"]={path.name:search.digest(path) for path in sorted(args.dest.glob("*.csv"))}
    manifest["decision_sha256"]=search.digest(args.dest/"decision.json")
    (args.dest/"manifest.json").write_text(json.dumps(manifest,indent=2))


if __name__=="__main__":
    main()
