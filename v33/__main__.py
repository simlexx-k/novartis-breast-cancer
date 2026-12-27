"""V33 matched polynomial Probit augmentation; smoke and fixed 30-fold screen."""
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
from v32 import panel,model as eb
from . import model

PROTOCOL="v33_eb_probit_kernel_residual_v1"
DEFAULT_ROOT=Path("artifacts/v33")
MIN_DRAWS=2000
MIN_GAIN=.001
MIN_WINS=12
COLUMNS=("trial_reference","v27_primary",*model.SCORES,
         "ordinary_corrected","ordinary_thinned_corrected","latent_thinned_corrected","v33_primary")
BOOT=("v27_primary","ordinary_corrected","v33_primary")
HEAD_BOOT=("kernel_control","kernel_ordinary","kernel_latent")
DOMAIN_COLS=("domain","fit_n","target_n","pairs",*model.SCORES,"gain","gain_over_control","markers")
FILES=("summary.csv","folds.csv","oof.csv","paired.csv","head_paired.csv",
       "domain_holdouts.csv","fit_diagnostics.json","choice.json")


def gate(folds,paired,domains,repeatable,mode,draws):
    wanted=(v28.EXPECTED if mode=="screen" else
            {("original",42,1),("repeat",713,1)})
    keys=set(zip(folds.split,folds.seed,folds.fold))
    if (len(folds)!=len(wanted) or keys!=wanted
            or not folds[list(COLUMNS)].apply(lambda c:c.between(0,1)).all().all()):
        raise ValueError("Invalid V33 fold grid")
    d=folds.assign(gain=folds.v33_primary-folds.v27_primary,
        additional=folds.v33_primary-folds.ordinary_corrected,
        kernel_extra=folds.kernel_latent-folds.kernel_ordinary,
        kernel_gain=folds.kernel_latent-folds.kernel_control,
        stress=folds.latent_thinned-folds.ordinary_thinned)
    means=d.groupby("split")[["gain","additional","kernel_extra","kernel_gain","stress"]].mean()
    seeds=d.groupby(["split","seed"]).gain.mean()
    wins=d.groupby("split").gain.agg(lambda x:int(x.gt(0).sum()))
    lower={}
    if mode=="screen":
        for s in search.SEEDS:
            for baseline,col in (("v27_primary","gain"),("ordinary_corrected","additional")):
                z=paired.loc[paired.split.eq(s)&paired.baseline.eq(baseline)]
                if len(z)!=1:
                    raise ValueError("Missing unique V33 paired comparison")
                r=z.iloc[0]
                if (not np.isfinite([r.gain,r.lower,r.upper,r.draws]).all()
                        or not np.isclose(r.gain,means.loc[s,col],rtol=0,atol=1e-12)
                        or r.folds!=15 or not 0<r.draws<=draws or int(r.draws)!=r.draws
                        or r.lower>r.upper
                        or r.wins!=int(d.loc[d.split.eq(s),col].gt(0).sum())):
                    raise ValueError("Inconsistent paired V33 comparison")
                if r.draws>=MIN_DRAWS:
                    lower[f"{s}:{baseline}"]=float(r.lower)
        expected={f"{c}={z}" for c in panel.DOMAINS for z in (0,1)}
        if (len(domains)!=6 or set(domains.domain)!=expected
                or not domains[list(model.SCORES)].apply(lambda c:c.between(0,1)).all().all()
                or not np.allclose(domains.gain,domains.kernel_latent-domains.kernel_ordinary,rtol=0,atol=1e-12)
                or not np.allclose(domains.gain_over_control,domains.kernel_latent-domains.kernel_control,
                                   rtol=0,atol=1e-12)):
            raise ValueError("Invalid V33 domain grid")
    elif not domains.empty or not paired.empty:
        raise ValueError("Smoke must not contain full screen statistics")
    dg=domains.gain
    checks=dict(full_grid=mode=="screen",repeatability=bool(repeatable),
        trajectory_support=bool(folds.markers.ge(eb.MIN_MARKERS).all()
                                and (mode!="screen" or domains.markers.ge(eb.MIN_MARKERS).all())),
        material_gain=bool(means.gain.ge(MIN_GAIN).all()),
        seed_consistency=mode=="screen" and bool(seeds.gt(0).all()),
        fold_consistency=mode=="screen" and bool(wins.ge(MIN_WINS).all()),
        trajectory_increment=bool(means[["additional","kernel_extra","kernel_gain"]].gt(0).all().all()),
        conditional_intervals=mode=="screen" and draws>=MIN_DRAWS and len(lower)==4 and min(lower.values())>0,
        sparse_robustness=bool(means.stress.gt(0).all()),
        domain_transport=mode=="screen" and bool(dg.mean()>0 and dg.min()>=-.01 and dg.gt(0).sum()>=4
                                                 and domains.gain_over_control.mean()>0))
    return dict(protocol=PROTOCOL,mode=mode,folds=len(folds),residual_weight=model.RESIDUAL_WEIGHT,
        screen_ready=bool(all(checks.values())),promote=False,checks=checks,
        gain_over_v27=means.gain.to_dict(),gain_over_ordinary_correction=means.additional.to_dict(),
        kernel_gain_over_control=means.kernel_gain.to_dict(),kernel_gain_over_ordinary=means.kernel_extra.to_dict(),
        thinned_latent_gain_over_ordinary=means.stress.to_dict(),
        wins={k:int(v) for k,v in wins.items()},conditional_lower=lower,
        seed_gain={f"{s}/{n}":float(v) for (s,n),v in seeds.items()},
        mean_domain_gain=float(dg.mean()) if len(dg) else None,
        worst_domain_gain=float(dg.min()) if len(dg) else None,
        domain_wins=int(dg.gt(0).sum()),
        note="Single-full-fit two-kernel residual screen on reused registry outcomes. Not exact six-family substitution or independent trial validation; conditional intervals omit prior research selection and model-fit uncertainty.")


def evaluate(module,p,exact,flags,x,views,dest,mode,draws,kernel_fit=None):
    if not p.index.equals(flags.index) or not p.index.equals(x.index):
        raise ValueError("Misaligned label/features/domain IDs")
    if mode=="smoke":
        exact=[r for r in exact if r[0].key in (("original",42,1),("repeat",713,1))]
    domain=[];diagnostics=[]
    if mode=="screen":
        for name,a,v in prior.holdouts(flags):
            start=perf_counter()
            pred,info=model.fit(module,x,views,p.loc[a],v,kernel_fit)
            i,j=search.pairs(p.loc[v]);c=metrics.credits(i,j,pred).mean(0)
            domain.append(dict(domain=name,fit_n=len(a),target_n=len(v),pairs=len(i),
                **dict(zip(model.SCORES,c)),gain=c[2]-c[1],gain_over_control=c[2]-c[0],markers=info["markers"]))
            diagnostics.append(dict(domain=name,**info))
            print("domain",name,"control",round(c[0],6),"ordinary",round(c[1],6),"latent",round(c[2],6),
                  "markers",info["markers"],f"{perf_counter()-start:.1f}s",flush=True)
    domains=pd.DataFrame(domain,columns=DOMAIN_COLS)
    rows=[];predictions=[];boot={};head_boot={};repeatable=False
    for k,(b,f) in enumerate(exact):
        start=perf_counter()
        v=b.frame.index;a=p.index[~p.index.isin(v)]
        if not f.index.equals(v) or not v.is_unique or len(a)+len(v)!=len(p):
            raise ValueError("Exact incumbent/query fold differs")
        print("starting",*b.key,flush=True)
        pred,info=model.fit(module,x,views,p.loc[a],v,kernel_fit)
        if k==0:
            again,info2=model.fit(module,x,views,p.loc[a],v,kernel_fit)
            repeatable=bool(np.array_equal(pred.to_numpy(),again.to_numpy()) and info==info2)
            if not repeatable:
                raise ValueError("Fresh V33 repeatability mismatch")
        incumbent=v27.risk_scores(f.reference,f[v27.HEAD]).v27_primary
        sc=pd.DataFrame(dict(trial_reference=f.reference,v27_primary=incumbent),index=v).join(pred)
        for out,source in (("ordinary_corrected","kernel_ordinary"),("ordinary_thinned_corrected","ordinary_thinned"),
                           ("latent_thinned_corrected","latent_thinned"),("v33_primary","kernel_latent")):
            sc[out]=model.correction(incumbent,sc.kernel_control,sc[source])
        sc=sc[list(COLUMNS)]
        c=metrics.credits(b.i,b.j,sc);pos=p.index.get_indexer(v)
        if (pos<0).any():
            raise ValueError("Unknown held-out patient")
        meta=dict(zip(search.KEYS,b.key))
        rows.append(dict(**meta,pairs=len(c),markers=info["markers"],**dict(zip(COLUMNS,c.mean(0)))))
        predictions.append(sc.assign(**meta))
        for store,cols in ((boot,BOOT),(head_boot,HEAD_BOOT)):
            store.setdefault(b.key[0],[]).append((pos[b.i],pos[b.j],c[:,[COLUMNS.index(n) for n in cols]]))
        diagnostics.append(dict(**meta,**info))
        print(mode,*b.key,"V27",round(c[:,1].mean(),6),"control",round(c[:,2].mean(),6),
              "latent",round(c[:,4].mean(),6),"V33",round(c[:,-1].mean(),6),
              "gain",round((c[:,-1]-c[:,1]).mean(),6),"markers",info["markers"],
              f"{perf_counter()-start:.1f}s",flush=True)
    folds=pd.DataFrame(rows)
    columns=["split","model","baseline","gain","lower","upper","wins","folds","draws"]
    paired=bootstrap(p,boot,list(BOOT),draws) if mode=="screen" else pd.DataFrame(columns=columns)
    hp=bootstrap(p,head_boot,list(HEAD_BOOT),draws) if mode=="screen" else pd.DataFrame(columns=columns)
    decision=gate(folds,paired,domains,repeatable,mode,draws)
    summary=folds.groupby("split")[list(COLUMNS)].mean()
    folds.to_csv(dest/"folds.csv",index=False)
    pd.concat(predictions).to_csv(dest/"oof.csv",index_label=panel.ID)
    paired.to_csv(dest/"paired.csv",index=False)
    hp.to_csv(dest/"head_paired.csv",index=False)
    summary.to_csv(dest/"summary.csv")
    domains.to_csv(dest/"domain_holdouts.csv",index=False)
    (dest/"fit_diagnostics.json").write_text(json.dumps(diagnostics,indent=2))
    print(summary.round(6).to_string(),flush=True)
    return decision


def run(args):
    import features as engine
    import peak_reference
    v28.check_dest(args)
    dest=args.results.resolve()
    if DEFAULT_ROOT.resolve() not in dest.parents:
        raise ValueError("Results must be under artifacts/v33")
    p,exact,core28=v28.load_inputs(args)
    raw,flags,_,views=panel.load(engine,args.root)
    if not raw.index.equals(p.index) or not raw[p.columns].equals(p):
        raise ValueError("V33 registry differs from V27")
    print("Verified 30 exact V27 captures; no V13 or PFN refits.",flush=True)
    # Existing loader checks the pinned complete SHA before extracting the
    # reviewed feature builder, preprocessor and model functions.
    peak_reference.SOURCE=args.source
    module=peak_reference.load_probit()
    module.torch.set_num_threads(1)
    x=model.load_features(module,engine,args.root,p)
    here=Path(__file__).resolve().parent;repo=here.parent
    deps=("features.py","peak_reference.py","probit.py","probit_tuning.py",
          "v32/model.py","v32/panel.py","v31/model.py","v20/report.py","v26/metrics.py",
          "v25/model.py","v23/__main__.py")
    core=dict(protocol=PROTOCOL,reference=core28,train_files=prior.train_hashes(engine,args.root),
        code={q.name:search.digest(q) for q in sorted(here.glob("*.py")) if not q.name.startswith("test_")},
        dependencies={k:search.digest(repo/k) for k in deps},
        config=dict(mode=args.mode,draws=args.draws,ridge=model.RIDGE,kernel_weights=model.KERNEL_WEIGHTS,
            residual_weight=model.RESIDUAL_WEIGHT,min_gain=MIN_GAIN,min_wins=MIN_WINS,
            min_markers=eb.MIN_MARKERS,stress="latest_selected_observation_only"))
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    for name in ("choice.json","manifest.json"):
        (dest/name).unlink(missing_ok=True)
    with threadpool_limits(limits=1):
        result=evaluate(module,p,exact,flags,x,views,dest,args.mode,args.draws)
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
