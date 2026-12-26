"""Fixed Probit trial correction: V26 parity, exact V24 worker, strict build gate."""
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
from v23 import runtime as pfn
from v24 import __main__ as v24
from v24.instrument import checked_source,REFERENCE_SHA
from v24.replay import proxy_replay,capture_path,SHARED
from v24.runtime import read_capture,verify
from v25 import __main__ as v25
from v26 import __main__ as v26
from v26 import metrics as audit_metrics
from .runtime import HEAD,WEIGHT,ID,blend

PROTOCOL="v27_fixed_trial_probit_overlay_v1"
V26_RESULTS=Path("artifacts/v26/audit")
MIN_GAIN=.002
QUICK_GAIN=.001
MIN_DRAWS=2000
MIN_WINS=12
SCREEN_HEAD="V1_Exact_C3_screen_registry"
COLUMNS=("trial_reference","probit","v27_primary")


def code_hashes():
    return {p.name:search.digest(p) for p in sorted(Path(__file__).parent.glob("*.py")) if not p.name.startswith("test_")}


def audit_inputs(engine,root,source,oof,choice,v23results,v23cache,v24results,v24cache,v25results,v26results):
    # Reconstruct all V26 inputs and verify their original manifests/cache
    # digests. No new models are fitted or checkpoints loaded here.
    p,groups,records,provenance=v26.load_inputs(engine,root,source,oof,choice,v23results,
        v23cache,v24results,v24cache,v25results)
    saved=json.loads((v26results/"manifest.json").read_text())
    d=json.loads((v26results/"decision.json").read_text())
    if (any(saved.get(k)!=v for k,v in provenance.items())
            or saved["decision_sha256"]!=search.digest(v26results/"decision.json")
            or d["protocol"]!=v26.PROTOCOL or d["folds"]!=30 or d["patients"]!=len(p)
            or d["new_model_fitted"] or d["promote"] or d["overlay_weight"]!=WEIGHT):
        raise ValueError("V26 audit provenance mismatch")
    needed={"review.csv","opportunities.csv","overall.csv","fold_pair_metrics.csv"}
    if not needed.issubset(saved["result_hashes"]):
        raise ValueError("Incomplete V26 audit outputs")
    for name,h in saved["result_hashes"].items():
        if Path(name).name!=name or search.digest(v26results/name)!=h:
            raise ValueError("Changed V26 audit output: "+name)
    o=pd.read_csv(v26results/"opportunities.csv")
    row=o.loc[o.route.eq("trial_screen")&o.stratum.eq("all")&o.candidate.eq(SCREEN_HEAD)]
    if (len(row)!=1 or row.iloc[0].signal!=True or row.iloc[0].supported!=True
            or row.iloc[0].seeds_positive!=6 or min(row.iloc[0]["original"],row.iloc[0]["repeat"])<MIN_GAIN):
        raise ValueError("V26 fixed Probit signal was not established")
    review=pd.read_csv(v26results/"review.csv")
    review=review.loc[review.route.eq("trial_screen")&review.method.eq("overlay20")&review.candidate.eq(SCREEN_HEAD)]
    if len(review)!=1:
        raise ValueError("Missing unique V26 Probit review row")
    core=dict(protocol=PROTOCOL,reference_sha=REFERENCE_SHA,weight=WEIGHT,head=HEAD,
        v26_manifest_sha256=search.digest(v26results/"manifest.json"),
        v26_decision_sha256=search.digest(v26results/"decision.json"),
        v24_signature=provenance["v25_core"]["v24_signature"],
        train_files=prior.train_hashes(engine,root),v19_oof_sha256=search.digest(oof),
        code=code_hashes(),versions=v24.versions())
    return p,records,core,review.iloc[0]


def risk_scores(base,head):
    values=pd.DataFrame(dict(trial_reference=base,probit=head,v27_primary=blend(base,head)),index=base.index)
    return values.loc[:,list(COLUMNS)]


def screen_candidate(record):
    b,routes=record
    base,heads,_=routes["trial_screen"]
    screen=risk_scores(base,heads[SCREEN_HEAD])
    # Protect the V26 arithmetic including the stable rounding convention.
    expected=audit_metrics.overlay(base,heads[SCREEN_HEAD])
    if not np.array_equal(screen.v27_primary.to_numpy(),expected.to_numpy()):
        raise ValueError("V27 and V26 overlay differ")
    return screen,heads["C3_DiscreteHaz_screen_registry"]


def gate(summary,folds,paired,mode,draws):
    gain=summary.v27_primary-summary.trial_reference
    wins=folds.assign(gain=folds.v27_primary-folds.trial_reference).groupby("split").gain.agg(lambda s:int((s>0).sum())).to_dict()
    seed_gains=(folds.assign(gain=folds.v27_primary-folds.trial_reference)
                .groupby(["split","seed"]).gain.mean())
    expected={"original","repeat"}
    lowers={}
    if paired is not None:
        for s in expected:
            r=paired.loc[paired.split.eq(s)&paired.baseline.eq("trial_reference")]
            if len(r)==1 and int(r.iloc[0].draws)>=MIN_DRAWS:
                lowers[s]=float(r.iloc[0].lower)
    checks=dict(full_grid=len(folds)==30 and len(seed_gains)==6 and set(gain.index)==expected,
                material_gain=set(gain.index)==expected and bool(gain.ge(MIN_GAIN).all()),
                seed_consistency=len(seed_gains)==6 and bool(seed_gains.gt(0).all()),
                fold_consistency=set(wins)==expected and min(wins.values())>=MIN_WINS,
                conditional_intervals=draws>=MIN_DRAWS and set(lowers)==expected and min(lowers.values())>0)
    ready=bool(all(checks.values()))
    quick=bool(mode=="quick" and len(folds)==10 and set(gain.index)==expected and
               gain.ge(QUICK_GAIN).all() and set(wins)==expected and min(wins.values())>=3)
    return dict(protocol=PROTOCOL,mode=mode,folds=len(folds),weight=WEIGHT,head=HEAD,
        screen_ready=bool(mode=="screen" and ready),quick_ready=quick,promote=bool(mode=="full" and ready),
        checks={**{k:bool(v) for k,v in checks.items()},"exact_reference":mode=="full"},
        gain=gain.to_dict(),wins=wins,conditional_lower=lowers,
        seed_gain={f"{s}/{k}":float(v) for (s,k),v in seed_gains.items()},
        note="Candidate selected on V26's reused registry outcomes; exact means original trial-routing recipe on registry proxy, not independent trial validation.")


def parity(scores,screen,exact_hazard,screen_hazard,b):
    ec=audit_metrics.credits(b.i,b.j,scores.to_numpy())
    sc=audit_metrics.credits(b.i,b.j,screen.to_numpy())
    return dict(probit_equal=bool(scores.probit.equals(screen.probit)),
        reference_equal=bool(scores.trial_reference.equals(screen.trial_reference)),
        hazard_equal=bool(np.array_equal(exact_hazard.to_numpy(),screen_hazard.to_numpy())),
        probit_spearman=float(scores.probit.corr(screen.probit,method="spearman")),
        reference_spearman=float(scores.trial_reference.corr(screen.trial_reference,method="spearman")),
        probit_mean_abs_difference=float((scores.probit-screen.probit).abs().mean()),
        reference_mean_abs_difference=float((scores.trial_reference-screen.trial_reference).abs().mean()),
        screen_gain=float((sc[:,-1]-sc[:,0]).mean()),exact_gain=float((ec[:,-1]-ec[:,0]).mean()))


def evaluate(p,records,mode,draws,dest,replayer=None,review=None):
    if mode=="smoke":
        records=[next(r for r in records if r[0].key[0]==s) for s in ("original","repeat")]
    elif mode=="quick":
        records=[r for r in records if r[0].key[1] in (42,713)]
    rows=[];windows=[];comparisons=[];predictions=[];boot={};hashes={}
    for record in records:
        start=perf_counter();b,_=record
        s,n,k=b.key;v=b.frame.index;a=p.index[~p.index.isin(v)]
        meta=dict(split=s,seed=n,fold=k)
        screen,screen_hazard=screen_candidate(record)
        hit=True
        if mode=="screen":
            score=screen
        else:
            print("exact",s,n,k,"starting",flush=True)
            f,hit,h=replayer(b,a,v)
            verify(f)
            if not f.index.equals(v):
                raise ValueError("Exact capture IDs misaligned")
            score=risk_scores(f.reference,f[HEAD])
            comparisons.append(dict(**meta,**parity(score,screen,f["C3_DiscreteHaz"],screen_hazard,b)))
            hashes["/".join(map(str,b.key))]=h
        c=audit_metrics.credits(b.i,b.j,score)
        pos=p.index.get_indexer(v)
        boot.setdefault(s,[]).append((pos[b.i],pos[b.j],c))
        rows.append(dict(**meta,pairs=len(b.i),cache_hit=hit,**dict(zip(COLUMNS,c.mean(0)))))
        predictions.append(score.assign(**meta))
        # Margin is determined from the actual reference of that mode, not
        # the outcome. Diagnostic only; no pair-specific prediction policy.
        r=score.trial_reference.rank(pct=True).to_numpy()
        near=np.abs(r[b.i]-r[b.j])<=.05
        for label,keep in (("near",near),("other",~near)):
            if keep.any():
                windows.append(dict(**meta,window=label,pairs=int(keep.sum()),
                                    **dict(zip(COLUMNS,c[keep].mean(0)))))
        print(mode,s,n,k,"cache" if hit else "fit","ref",round(c[:,0].mean(),6),
              "probit",round(c[:,1].mean(),6),"V27",round(c[:,2].mean(),6),f"{perf_counter()-start:.1f}s",flush=True)
    folds=pd.DataFrame(rows)
    folds.to_csv(dest/"folds.csv",index=False)
    pd.concat(predictions).to_csv(dest/"oof.csv",index_label=ID)
    summary=folds.groupby("split")[list(COLUMNS)].mean()
    summary.to_csv(dest/"summary.csv")
    win=pd.DataFrame(windows)
    win.to_csv(dest/"margin_folds.csv",index=False)
    marg=win.groupby(["split","window"])[list(COLUMNS)].mean()
    marg["gain"]=marg.v27_primary-marg.trial_reference
    marg.to_csv(dest/"margin_summary.csv")
    if comparisons:
        pd.DataFrame(comparisons).to_csv(dest/"exact_vs_screen.csv",index=False)
    else:
        (dest/"exact_vs_screen.csv").unlink(missing_ok=True)
    if mode=="screen" and review is not None:
        for s in ("original","repeat"):
            if (not np.isclose(summary.loc[s,"v27_primary"],float(review[f"score_{s}"]),rtol=0,atol=1e-12)
                    or not np.isclose(summary.loc[s,"v27_primary"]-summary.loc[s,"trial_reference"],
                                      float(review[f"gain_{s}"]),rtol=0,atol=1e-12)
                    or int((folds.loc[folds.split.eq(s),"v27_primary"]>
                            folds.loc[folds.split.eq(s),"trial_reference"]).sum())!=int(review[f"wins_{s}"])):
                raise ValueError("V27 screen does not reproduce the V26 review")
        print("V26 selected Probit review parity: PASS",flush=True)
    paired=bootstrap(p,boot,list(COLUMNS),draws) if draws else None
    if paired is not None:
        paired.to_csv(dest/"paired.csv",index=False)
    else:
        (dest/"paired.csv").unlink(missing_ok=True)
    print(summary.round(6).to_string(),flush=True)
    result=gate(summary,folds,paired,mode,draws)
    print(json.dumps(result,indent=2),flush=True)
    return result,hashes


def validate_result(dest,core,mode,require_pass=True):
    manifest=json.loads((dest/"manifest.json").read_text())
    decision=json.loads((dest/"choice.json").read_text())
    expected_n={"screen":30,"smoke":2,"quick":10,"full":30}[mode]
    required={"choice.json","summary.csv","folds.csv","oof.csv","margin_folds.csv","margin_summary.csv"}
    if mode!="screen": required.add("exact_vs_screen.csv")
    if mode in ("screen","full"): required.add("paired.csv")
    hashes=manifest["result_hashes"]
    if (any(manifest.get(k)!=v for k,v in core.items()) or manifest["signature"]!=prior.key_of(core)
            or manifest["mode"]!=mode or decision["mode"]!=mode or decision["protocol"]!=PROTOCOL
            or decision["folds"]!=expected_n or decision["weight"]!=WEIGHT or decision["head"]!=HEAD
            or not required.issubset(hashes) or any(Path(k).name!=k or search.digest(dest/k)!=v for k,v in hashes.items())
            or len(manifest["exact_capture_hashes"])!=(expected_n if mode!="screen" else 0)):
        raise ValueError("Stale/incomplete V27 evaluation")
    f=pd.read_csv(dest/"folds.csv",converters={c:float for c in COLUMNS})
    expected_keys={(s,n,k) for s,seeds in search.SEEDS.items() for n in seeds for k in range(1,6)}
    if mode=="quick": expected_keys={key for key in expected_keys if key[1] in (42,713)}
    if mode=="smoke": expected_keys={key for key in expected_keys if key[1] in (42,713) and key[2]==1}
    if len(f)!=expected_n or set(zip(f.split,f.seed,f.fold))!=expected_keys:
        raise ValueError("V27 result fold grid differs")
    summary=f.groupby("split")[list(COLUMNS)].mean()
    saved=pd.read_csv(dest/"summary.csv",index_col="split",converters={c:float for c in COLUMNS})
    if not summary.index.equals(saved.index) or not np.allclose(summary.to_numpy(),saved.to_numpy(),rtol=0,atol=1e-12):
        raise ValueError("V27 summary does not match folds")
    paired=pd.read_csv(dest/"paired.csv") if "paired.csv" in hashes else None
    fresh=gate(summary,f,paired,mode,manifest["draws"])
    for key in ("checks","screen_ready","quick_ready","promote"):
        if fresh[key]!=decision[key]:
            raise ValueError("V27 gate does not match evaluated results")
    if mode in ("screen","full") and manifest["draws"]<MIN_DRAWS:
        raise ValueError("V27 needs at least 2000 draws")
    if require_pass:
        if mode in ("screen","full"):
            key="screen_ready" if mode=="screen" else "promote"
            checks=decision["checks"]
            if (not decision[key] or set(checks)!={"full_grid","material_gain","seed_consistency","fold_consistency","conditional_intervals","exact_reference"}
                    or not all(v for k,v in checks.items() if k!="exact_reference")
                    or checks["exact_reference"]!=(mode=="full")):
                raise ValueError("V27 did not pass fixed gate")
        elif mode=="quick" and not decision["quick_ready"]:
            raise ValueError("Exact quick V27 did not pass the fixed preliminary stop rule")
    return manifest


def verify_exact_hashes(manifest,records,p,cache,mode):
    expected={}
    for b,_ in records:
        if mode=="quick" and b.key[1] not in (42,713): continue
        a=p.index[~p.index.isin(b.frame.index)]
        path=capture_path(cache,manifest["v24_signature"],a,b.frame.index,"exact")
        read_capture(path,b.frame.index)
        expected["/".join(map(str,b.key))]=search.digest(path)
    if manifest["exact_capture_hashes"]!=expected:
        raise ValueError("Exact V24 capture digests changed")


def run(args):
    import features as engine
    dest=args.dest or Path("artifacts/v27")/args.mode
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    # Never accidentally replace the required evaluation while using it as a
    # prerequisite for a different mode.
    if args.mode!="screen" and dest.resolve()==args.screen_result.resolve():
        raise ValueError("Reference screen result and output must differ")
    if args.mode=="full" and dest.resolve()==args.quick_result.resolve():
        raise ValueError("Quick result and full output must differ")
    for name in ("choice.json","manifest.json"):
        (dest/name).unlink(missing_ok=True)
    p,records,core,review=audit_inputs(engine,args.root,args.source,args.oof,args.choice,args.v23_results,
        args.v23_cache,args.v24_results,args.v24_cache,args.v25_results,args.v26_results)
    print("Verified V26 selected Probit signal and all V24 screen captures.",flush=True)
    replayer=None
    if args.mode in ("quick","full"):
        validate_result(args.screen_result,core,"screen")
    if args.mode=="full":
        quick=validate_result(args.quick_result,core,"quick")
        verify_exact_hashes(quick,records,p,args.v24_cache,"quick")
    if args.mode!="screen":
        source=checked_source(args.source.read_text())
        # The original worker uses the verified PFN bundle even though V27
        # itself does not fit a new PFN. Existing exact cache is reused.
        bundle=pfn.locate_bundle(args.bundle);pfn.verify_bundle(bundle)
        def replayer(b,a,v):
            f,hit=proxy_replay(engine,args.root,source,bundle,a,v,args.v24_cache,core["v24_signature"],"exact")
            path=capture_path(args.v24_cache,core["v24_signature"],a,v,"exact")
            return f,hit,search.digest(path)
    with threadpool_limits(limits=1):
        result,hashes=evaluate(p,records,args.mode,args.draws,dest,replayer,review)
    (dest/"choice.json").write_text(json.dumps(result,indent=2))
    files=["choice.json","summary.csv","folds.csv","oof.csv","margin_folds.csv","margin_summary.csv","paired.csv","exact_vs_screen.csv"]
    manifest=dict(**core,signature=prior.key_of(core),mode=args.mode,draws=args.draws,
        exact_capture_hashes=hashes,result_hashes={k:search.digest(dest/k) for k in files if (dest/k).is_file()})
    (dest/"manifest.json").write_text(json.dumps(manifest,indent=2))


def arguments(a):
    a.add_argument("--root",type=Path,default=Path("data/raw"))
    a.add_argument("--source",type=Path,default=prior.DEFAULT_SOURCE)
    a.add_argument("--oof",type=Path,default=prior.DEFAULT_OOF)
    a.add_argument("--choice",type=Path,default=prior.DEFAULT_CHOICE)
    a.add_argument("--v23-results",type=Path,default=v24.PRIOR_RESULTS)
    a.add_argument("--v23-cache",type=Path,default=prior.DEFAULT_CACHE)
    a.add_argument("--v24-results",type=Path,default=v25.V24_RESULTS)
    a.add_argument("--v24-cache",type=Path,default=v24.CACHE)
    a.add_argument("--v25-results",type=Path,default=v26.V25_RESULTS)
    a.add_argument("--v26-results",type=Path,default=V26_RESULTS)
    a.add_argument("--screen-result",type=Path,default=Path("artifacts/v27/screen"))
    a.add_argument("--quick-result",type=Path,default=Path("artifacts/v27/quick"))


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("mode",choices=("screen","smoke","quick","full"))
    arguments(a)
    a.add_argument("--bundle",type=Path)
    a.add_argument("--dest",type=Path)
    a.add_argument("--draws",type=int)
    args=a.parse_args()
    args.draws=args.draws if args.draws is not None else (MIN_DRAWS if args.mode in ("screen","full") else 0)
    if args.draws<0: a.error("--draws must be nonnegative")
    os.umask(0o077)
    run(args)


if __name__=="__main__": main()
