"""Fixed multi-view survival ranking screen, conditional on exact V27 captures."""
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
from v26 import metrics
from v27 import __main__ as v27
from v28 import __main__ as v28
from . import model,panel

PROTOCOL="v35_multiview_invariance_v1"
DEFAULT_ROOT=Path("artifacts/v35")
MIN_DRAWS=2000
MIN_GAIN=.001
MIN_WINS=12
COLUMNS=("trial_reference","v27_primary",*model.SCORES,"multi_corrected","v35_primary")
BOOT=("v27_primary","multi_corrected","v35_primary")
DRIFTS=tuple(c+"_drift" for c in model.SCORES)
PERTURBATIONS=panel.VIEWS[1:]
SUPPORT=("active_views","combined_changed")
DOMAIN_COLS=("domain","fit_n","target_n","pairs",*model.SCORES,
             "gain_over_multi","gain_over_control",*SUPPORT)
STRESS_COLS=("view",*model.SCORES,*DRIFTS)
FILES=("summary.csv","folds.csv","oof.csv","paired.csv","head_paired.csv",
       "domain_holdouts.csv","stress_folds.csv","stress_summary.csv",
       "view_audit.csv","fit_diagnostics.json","choice.json")


def support(info):
    return dict(active_views=int(sum(v>0 for v in info["source_changed"].values())),
                combined_changed=info["query_changed"][panel.HELD_VIEW])


def stress_scores(pred,i,j):
    """Identical patients and comparison pairs in every view; head-only stress."""
    full=pred["full"]
    for name in PERTURBATIONS:
        x=pred[name]
        if not x.index.equals(full.index):
            raise ValueError("Stress query misalignment")
        c=metrics.credits(i,j,x).mean(0)
        drift=(x-full).abs().mean().to_numpy()
        yield dict(view=name,**dict(zip(model.SCORES,c)),**dict(zip(DRIFTS,drift)))


def gate(folds,paired,domains,stress,repeatable,mode,draws):
    wanted=v28.EXPECTED if mode=="screen" else {("original",42,1),("repeat",713,1)}
    keys=set(zip(folds.split,folds.seed,folds.fold))
    if (len(folds)!=len(wanted) or keys!=wanted
            or not folds[list(COLUMNS)].apply(lambda c:c.between(0,1)).all().all()):
        raise ValueError("Invalid V35 fold grid")
    stress_keys=set(zip(stress.split,stress.seed,stress.fold,stress.view))
    if (len(stress)!=len(wanted)*len(PERTURBATIONS)
            or stress_keys!={(*k,v) for k in wanted for v in PERTURBATIONS}
            or not stress[[*model.SCORES,*DRIFTS]].apply(lambda c:c.between(0,1)).all().all()):
        raise ValueError("Invalid V35 stress grid")
    d=folds.assign(gain=folds.v35_primary-folds.v27_primary,
                   extra=folds.v35_primary-folds.multi_corrected,
                   head_gain=folds.kernel_invariant-folds.kernel_control,
                   head_extra=folds.kernel_invariant-folds.kernel_multi)
    means=d.groupby("split")[["gain","extra","head_gain","head_extra"]].mean()
    seeds=d.groupby(["split","seed"]).gain.mean()
    wins=d.groupby("split").gain.agg(lambda s:int(s.gt(0).sum()))
    lower={}
    if mode=="screen":
        for s in search.SEEDS:
            for baseline,col in (("v27_primary","gain"),("multi_corrected","extra")):
                z=paired.loc[paired.split.eq(s)&paired.baseline.eq(baseline)]
                if len(z)!=1:
                    raise ValueError("Missing V35 paired comparison")
                r=z.iloc[0]
                if (not np.isfinite([r.gain,r.lower,r.upper,r.draws]).all()
                        or not np.isclose(r.gain,means.loc[s,col],rtol=0,atol=1e-12)
                        or r.folds!=15 or not 0<r.draws<=draws or int(r.draws)!=r.draws
                        or r.lower>r.upper or r.wins!=int(d.loc[d.split.eq(s),col].gt(0).sum())):
                    raise ValueError("Inconsistent V35 paired statistics")
                if r.draws>=MIN_DRAWS:
                    lower[f"{s}:{baseline}"]=float(r.lower)
        if (len(domains)!=6 or set(domains.domain)!={f"{c}={v}" for c in panel.DOMAINS for v in (0,1)}
                or not domains[list(model.SCORES)].apply(lambda c:c.between(0,1)).all().all()
                or not np.allclose(domains.gain_over_multi,domains.kernel_invariant-domains.kernel_multi,rtol=0,atol=1e-12)
                or not np.allclose(domains.gain_over_control,domains.kernel_invariant-domains.kernel_control,rtol=0,atol=1e-12)):
            raise ValueError("Invalid V35 domain statistics")
    elif not domains.empty or not paired.empty:
        raise ValueError("Smoke must not contain screen statistics")
    dg=domains.gain_over_multi
    def supported(t):
        return bool(t.active_views.between(2,len(panel.TRAIN_VIEWS)-1).all()
                    and t.combined_changed.gt(0).all() and t.combined_changed.le(1).all())
    def stress_gains(t):
        z=t.groupby("split").mean(numeric_only=True)
        return pd.DataFrame(dict(over_control=z.kernel_invariant-z.kernel_control,
            over_multi=z.kernel_invariant-z.kernel_multi,
            drift_reduction=z.kernel_multi_drift-z.kernel_invariant_drift))
    combined=stress_gains(stress[stress.view.eq(panel.HELD_VIEW)])
    average=stress_gains(stress)
    checks=dict(full_grid=mode=="screen",repeatability=bool(repeatable),
        view_support=supported(folds) and (mode!="screen" or supported(domains)),
        material_gain=bool(means.gain.ge(MIN_GAIN).all()),
        seed_consistency=mode=="screen" and bool(seeds.gt(0).all()),
        fold_consistency=mode=="screen" and bool(wins.ge(MIN_WINS).all()),
        consistency_increment=bool(means[["extra","head_gain","head_extra"]].gt(0).all().all()),
        conditional_intervals=mode=="screen" and draws>=MIN_DRAWS and len(lower)==4 and min(lower.values())>0,
        stress_transport=bool(combined.gt(0).all().all() and average.gt(0).all().all()),
        domain_transport=mode=="screen" and bool(dg.mean()>0 and dg.min()>=-.01 and dg.gt(0).sum()>=4
                                                 and domains.gain_over_control.mean()>0))
    return dict(protocol=PROTOCOL,mode=mode,folds=len(folds),residual_weight=model.RESIDUAL_WEIGHT,
        consistency=model.CONSISTENCY,screen_ready=bool(all(checks.values())),promote=False,checks=checks,
        gain_over_v27=means.gain.to_dict(),gain_over_multi_correction=means.extra.to_dict(),
        kernel_gain_over_control=means.head_gain.to_dict(),kernel_gain_over_multi=means.head_extra.to_dict(),
        combined_stress=combined.to_dict(),average_stress=average.to_dict(),
        wins={k:int(v) for k,v in wins.items()},conditional_lower=lower,
        seed_gain={f"{s}/{n}":float(v) for (s,n),v in seeds.items()},
        mean_domain_gain=float(dg.mean()) if len(dg) else None,
        worst_domain_gain=float(dg.min()) if len(dg) else None,domain_wins=int(dg.gt(0).sum()),
        note="Fixed two-kernel residual screen on reused registry outcomes. Combined stress is withheld from training. Stress/domain checks compare heads; not exact full Probit substitution, real trial validation, or evidence of clinical safety.")


def evaluate(module,p,exact,flags,views,dest,mode,draws):
    if not p.index.equals(flags.index) or any(not p.index.equals(x.index) for x in views.values()):
        raise ValueError("Invalid V35 registry alignment")
    if mode=="smoke":
        exact=[r for r in exact if r[0].key in (("original",42,1),("repeat",713,1))]
    domain=[];diagnostics=[]
    if mode=="screen":
        for name,a,v in prior.holdouts(flags):
            start=perf_counter()
            pred,info=model.fit(module,views,p.loc[a],v)
            i,j=search.pairs(p.loc[v]);c=metrics.credits(i,j,pred["full"]).mean(0)
            domain.append(dict(domain=name,fit_n=len(a),target_n=len(v),pairs=len(i),
                **dict(zip(model.SCORES,c)),gain_over_multi=c[2]-c[1],gain_over_control=c[2]-c[0],
                **support(info)))
            diagnostics.append(dict(domain=name,**info))
            print("domain",name,"control",round(c[0],6),"multi",round(c[1],6),
                  "invariant",round(c[2],6),f"{perf_counter()-start:.1f}s",flush=True)
    domains=pd.DataFrame(domain,columns=DOMAIN_COLS)
    rows=[];sr=[];predictions=[];boot={};head_boot={};repeatable=False
    for k,(b,f) in enumerate(exact):
        start=perf_counter()
        v=b.frame.index;a=p.index[~p.index.isin(v)]
        if not f.index.equals(v) or not v.is_unique or len(a)+len(v)!=len(p):
            raise ValueError("Exact incumbent/query fold differs")
        print("starting",*b.key,flush=True)
        pred,info=model.fit(module,views,p.loc[a],v)
        if k==0:
            again,detail=model.fit(module,views,p.loc[a],v)
            repeatable=bool(all(np.array_equal(pred[n].to_numpy(),again[n].to_numpy())
                                for n in panel.VIEWS) and info==detail)
            if not repeatable:
                raise ValueError("Fresh V35 repeatability mismatch")
        incumbent=v27.risk_scores(f.reference,f[v27.HEAD]).v27_primary
        sc=pd.DataFrame(dict(trial_reference=f.reference,v27_primary=incumbent),index=v).join(pred["full"])
        sc["multi_corrected"]=model.correction(incumbent,sc.kernel_control,sc.kernel_multi)
        sc["v35_primary"]=model.correction(incumbent,sc.kernel_control,sc.kernel_invariant)
        sc=sc[list(COLUMNS)]
        c=metrics.credits(b.i,b.j,sc);pos=p.index.get_indexer(v)
        if (pos<0).any():
            raise ValueError("Unknown held-out patient")
        meta=dict(zip(search.KEYS,b.key))
        rows.append(dict(**meta,pairs=len(c),**support(info),**dict(zip(COLUMNS,c.mean(0)))))
        sr.extend(dict(**meta,pairs=len(c),**z) for z in stress_scores(pred,b.i,b.j))
        predictions.append(sc.assign(**meta))
        for store,cols in ((boot,BOOT),(head_boot,model.SCORES)):
            store.setdefault(b.key[0],[]).append((pos[b.i],pos[b.j],c[:,[COLUMNS.index(n) for n in cols]]))
        diagnostics.append(dict(**meta,**info))
        print(mode,*b.key,"V27",round(c[:,1].mean(),6),"control",round(c[:,2].mean(),6),
              "multi",round(c[:,3].mean(),6),"invariant",round(c[:,4].mean(),6),
              "V35",round(c[:,-1].mean(),6),"gain",round((c[:,-1]-c[:,1]).mean(),6),
              "active_views",support(info)["active_views"],f"{perf_counter()-start:.1f}s",flush=True)
    folds=pd.DataFrame(rows)
    stress=pd.DataFrame(sr)
    columns=["split","model","baseline","gain","lower","upper","wins","folds","draws"]
    paired=bootstrap(p,boot,list(BOOT),draws) if mode=="screen" else pd.DataFrame(columns=columns)
    hp=bootstrap(p,head_boot,list(model.SCORES),draws) if mode=="screen" else pd.DataFrame(columns=columns)
    decision=gate(folds,paired,domains,stress,repeatable,mode,draws)
    summary=folds.groupby("split")[list(COLUMNS)].mean()
    stress_summary=stress.groupby(["split","view"])[[*model.SCORES,*DRIFTS]].mean()
    folds.to_csv(dest/"folds.csv",index=False)
    pd.concat(predictions).to_csv(dest/"oof.csv",index_label="USUBJID")
    paired.to_csv(dest/"paired.csv",index=False)
    hp.to_csv(dest/"head_paired.csv",index=False)
    summary.to_csv(dest/"summary.csv")
    domains.to_csv(dest/"domain_holdouts.csv",index=False)
    stress.to_csv(dest/"stress_folds.csv",index=False)
    stress_summary.to_csv(dest/"stress_summary.csv")
    (dest/"fit_diagnostics.json").write_text(json.dumps(diagnostics,indent=2))
    print(summary.round(6).to_string(),flush=True)
    print(stress_summary.round(6).to_string(),flush=True)
    return decision


def run(args):
    import features as engine
    import peak_reference
    v28.check_dest(args)
    dest=args.results.resolve()
    if DEFAULT_ROOT.resolve() not in dest.parents:
        raise ValueError("Results must be under artifacts/v35")
    p,exact,core28=v28.load_inputs(args)
    print("Verified 30 exact V27 captures. Multi-view two-kernel screen; no V13/PFN refits.",flush=True)
    peak_reference.SOURCE=args.source
    module=peak_reference.load_probit()
    module.torch.set_num_threads(1)
    views,flags,audit=panel.load(module,engine,args.root,p)
    here=Path(__file__).resolve().parent;repo=here.parent
    deps=("features.py","peak_reference.py","probit.py","probit_tuning.py","v33/model.py",
          "v31/model.py","v20/report.py","v20/search.py","v26/metrics.py",
          "v34/teacher.py","v23/__main__.py","v23/panel.py")
    core=dict(protocol=PROTOCOL,reference=core28,train_files=prior.train_hashes(engine,args.root),
        code={q.name:search.digest(q) for q in sorted(here.glob("*.py")) if not q.name.startswith("test_")},
        dependencies={k:search.digest(repo/k) for k in deps},
        config=dict(mode=args.mode,draws=args.draws,ridge=model.RIDGE,kernel_weights=model.KERNEL_WEIGHTS,
            residual_weight=model.RESIDUAL_WEIGHT,min_gain=MIN_GAIN,min_wins=MIN_WINS,
            train_views=panel.TRAIN_VIEWS,held_view=panel.HELD_VIEW,early_day=panel.EARLY_DAY,
            train_weights=model.TRAIN_WEIGHTS.tolist(),consistency=model.CONSISTENCY))
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    for name in ("choice.json","manifest.json"):
        (dest/name).unlink(missing_ok=True)
    audit.to_csv(dest/"view_audit.csv",index=False)
    with threadpool_limits(limits=1):
        result=evaluate(module,p,exact,flags,views,dest,args.mode,args.draws)
    (dest/"choice.json").write_text(json.dumps(result,indent=2))
    manifest=dict(**core,signature=prior.key_of(core),result_hashes={k:search.digest(dest/k) for k in FILES})
    tmp=dest/"manifest.tmp";tmp.write_text(json.dumps(manifest,indent=2));tmp.replace(dest/"manifest.json")
    print(json.dumps(result,indent=2),flush=True)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("mode",choices=("smoke","screen"))
    v27.arguments(a)
    a.add_argument("--v27-results",type=Path,default=Path("artifacts/v27/full"))
    a.add_argument("--results",type=Path)
    a.add_argument("--draws",type=int,default=MIN_DRAWS)
    args=a.parse_args()
    args.results=args.results or DEFAULT_ROOT/args.mode
    if args.mode=="screen" and args.draws<MIN_DRAWS:
        a.error("Screen requires at least 2000 paired draws")
    os.umask(0o077)
    run(args)


if __name__=="__main__":
    main()
