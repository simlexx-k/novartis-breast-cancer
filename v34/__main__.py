"""V34 fixed comparison of ordinary, IPCW and cross-fitted soft pair ranking."""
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
from v31.panel import DOMAINS
from v33.model import load_features
from . import model,teacher

PROTOCOL="v34_crossfit_censor_pair_completion_v1"
DEFAULT_ROOT=Path("artifacts/v34")
MIN_DRAWS=2000
MIN_GAIN=.001
MIN_WINS=12
MIN_SOFT_PAIRS=20
COLUMNS=("trial_reference","v27_primary",*model.SCORES,"ipcw_corrected","v34_primary")
BOOT=("v27_primary","ipcw_corrected","v34_primary")
HEAD_BOOT=model.SCORES
DOMAIN_COLS=("domain","fit_n","target_n","pairs",*model.SCORES,"gain_over_ipcw",
             "gain_over_control","confident_soft_pairs","soft_mass")
FILES=("summary.csv","folds.csv","oof.csv","paired.csv","head_paired.csv",
       "domain_holdouts.csv","fit_diagnostics.json","choice.json")


def flags_from_registry(engine,root,p):
    """Previous fixed domain definitions, no domain flags used as model inputs."""
    raw=engine.read_table(Path(root)/"train.csv").set_index("USUBJID")
    if not raw.index.equals(p.index) or not raw[p.columns].equals(p):
        raise ValueError("V34 registry differs from V27")
    counts={}
    for k,(day,_) in engine.VISITS.items():
        t=engine.read_table(Path(root)/"train"/f"{k}.csv")
        if not t.USUBJID.isin(p.index).all() or {"PROGRESS","PROGRESSDAY","STUDYTYPE"}.intersection(t):
            raise ValueError("Invalid registry side table")
        counts[k]=t.groupby("USUBJID")[day].nunique().reindex(p.index,fill_value=0)
    flags=pd.DataFrame(dict(monitored=counts["VS"].ge(3)&counts["ECG"].ge(2)&counts["ECOG"].ge(2),
                           surveys=counts["QS1"].gt(0)|counts["QS2"].gt(0),
                           therapy2=raw.THERAPY2.eq(1)),index=p.index)
    if tuple(flags)!=DOMAINS:
        raise ValueError("Invalid domain flags")
    return flags


def gate(folds,paired,domains,repeatable,mode,draws):
    wanted=v28.EXPECTED if mode=="screen" else {("original",42,1),("repeat",713,1)}
    keys=set(zip(folds.split,folds.seed,folds.fold))
    if (len(folds)!=len(wanted) or keys!=wanted
            or not folds[list(COLUMNS)].apply(lambda c:c.between(0,1)).all().all()):
        raise ValueError("Invalid V34 fold grid")
    d=folds.assign(gain=folds.v34_primary-folds.v27_primary,
                   extra=folds.v34_primary-folds.ipcw_corrected,
                   head_gain=folds.kernel_soft-folds.kernel_control,
                   head_extra=folds.kernel_soft-folds.kernel_ipcw)
    means=d.groupby("split")[["gain","extra","head_gain","head_extra"]].mean()
    seeds=d.groupby(["split","seed"]).gain.mean()
    wins=d.groupby("split").gain.agg(lambda s:int(s.gt(0).sum()))
    lower={}
    if mode=="screen":
        for s in search.SEEDS:
            for baseline,col in (("v27_primary","gain"),("ipcw_corrected","extra")):
                z=paired.loc[paired.split.eq(s)&paired.baseline.eq(baseline)]
                if len(z)!=1:
                    raise ValueError("Missing paired V34 comparison")
                r=z.iloc[0]
                if (not np.isfinite([r.gain,r.lower,r.upper,r.draws]).all()
                        or not np.isclose(r.gain,means.loc[s,col],rtol=0,atol=1e-12)
                        or r.folds!=15 or not 0<r.draws<=draws or int(r.draws)!=r.draws
                        or r.lower>r.upper or r.wins!=int(d.loc[d.split.eq(s),col].gt(0).sum())):
                    raise ValueError("Inconsistent V34 paired statistics")
                if r.draws>=MIN_DRAWS:
                    lower[f"{s}:{baseline}"]=float(r.lower)
        if (len(domains)!=6 or set(domains.domain)!={f"{c}={v}" for c in DOMAINS for v in (0,1)}
                or not domains[list(model.SCORES)].apply(lambda c:c.between(0,1)).all().all()
                or not np.allclose(domains.gain_over_ipcw,domains.kernel_soft-domains.kernel_ipcw,rtol=0,atol=1e-12)
                or not np.allclose(domains.gain_over_control,domains.kernel_soft-domains.kernel_control,rtol=0,atol=1e-12)):
            raise ValueError("Invalid V34 domain statistics")
    elif not domains.empty or not paired.empty:
        raise ValueError("Smoke must not contain screen statistics")
    dg=domains.gain_over_ipcw
    def support(t):
        return bool(t.confident_soft_pairs.ge(MIN_SOFT_PAIRS).all()
                    and t.soft_mass.gt(0).all() and t.soft_mass.le(model.MAX_SOFT_MASS).all())
    checks=dict(full_grid=mode=="screen",repeatability=bool(repeatable),
        soft_pair_support=support(folds) and (mode!="screen" or support(domains)),
        material_gain=bool(means.gain.ge(MIN_GAIN).all()),
        seed_consistency=mode=="screen" and bool(seeds.gt(0).all()),
        fold_consistency=mode=="screen" and bool(wins.ge(MIN_WINS).all()),
        soft_pair_increment=bool(means[["extra","head_gain","head_extra"]].gt(0).all().all()),
        conditional_intervals=mode=="screen" and draws>=MIN_DRAWS and len(lower)==4 and min(lower.values())>0,
        domain_transport=mode=="screen" and bool(dg.mean()>0 and dg.min()>=-.01 and dg.gt(0).sum()>=4
                                                 and domains.gain_over_control.mean()>0))
    return dict(protocol=PROTOCOL,mode=mode,folds=len(folds),residual_weight=model.RESIDUAL_WEIGHT,
        screen_ready=bool(all(checks.values())),promote=False,checks=checks,
        gain_over_v27=means.gain.to_dict(),gain_over_ipcw_correction=means.extra.to_dict(),
        kernel_gain_over_control=means.head_gain.to_dict(),kernel_gain_over_ipcw=means.head_extra.to_dict(),
        wins={k:int(v) for k,v in wins.items()},conditional_lower=lower,
        seed_gain={f"{s}/{n}":float(v) for (s,n),v in seeds.items()},
        mean_domain_gain=float(dg.mean()) if len(dg) else None,
        worst_domain_gain=float(dg.min()) if len(dg) else None,domain_wins=int(dg.gt(0).sum()),
        note="Fixed two-kernel residual screen on reused registry outcomes. Both members of every pseudo pair excluded from the same inner teacher fit; outcomes never used for validation prediction. Not exact full Probit substitution or independent trial validation.")


def evaluate(module,p,exact,flags,x,dest,mode,draws):
    if not p.index.equals(flags.index) or not p.index.equals(x.index):
        raise ValueError("Invalid V34 registry alignment")
    if mode=="smoke":
        exact=[r for r in exact if r[0].key in (("original",42,1),("repeat",713,1))]
    domain=[];diagnostics=[]
    if mode=="screen":
        for name,a,v in prior.holdouts(flags):
            start=perf_counter()
            pred,info=model.fit(module,x,p.loc[a],v)
            i,j=search.pairs(p.loc[v]);c=metrics.credits(i,j,pred).mean(0)
            domain.append(dict(domain=name,fit_n=len(a),target_n=len(v),pairs=len(i),
                **dict(zip(model.SCORES,c)),gain_over_ipcw=c[2]-c[1],gain_over_control=c[2]-c[0],
                confident_soft_pairs=info["confident_soft_pairs"],soft_mass=info["soft_mass"]))
            diagnostics.append(dict(domain=name,**info))
            print("domain",name,"control",round(c[0],6),"IPCW",round(c[1],6),"soft",round(c[2],6),
                  "soft_pairs",info["confident_soft_pairs"],"mass",round(info["soft_mass"],4),
                  f"{perf_counter()-start:.1f}s",flush=True)
    domains=pd.DataFrame(domain,columns=DOMAIN_COLS)
    rows=[];predictions=[];boot={};head_boot={};repeatable=False
    for k,(b,f) in enumerate(exact):
        start=perf_counter()
        v=b.frame.index;a=p.index[~p.index.isin(v)]
        if not f.index.equals(v) or not v.is_unique or len(a)+len(v)!=len(p):
            raise ValueError("Exact incumbent/query fold differs")
        print("starting",*b.key,flush=True)
        pred,info=model.fit(module,x,p.loc[a],v)
        if k==0:
            again,detail=model.fit(module,x,p.loc[a],v)
            repeatable=bool(np.array_equal(pred.to_numpy(),again.to_numpy()) and info==detail)
            if not repeatable:
                raise ValueError("Fresh V34 repeatability mismatch")
        incumbent=v27.risk_scores(f.reference,f[v27.HEAD]).v27_primary
        sc=pd.DataFrame(dict(trial_reference=f.reference,v27_primary=incumbent),index=v).join(pred)
        sc["ipcw_corrected"]=model.correction(incumbent,sc.kernel_control,sc.kernel_ipcw)
        sc["v34_primary"]=model.correction(incumbent,sc.kernel_control,sc.kernel_soft)
        sc=sc[list(COLUMNS)]
        c=metrics.credits(b.i,b.j,sc);pos=p.index.get_indexer(v)
        if (pos<0).any():
            raise ValueError("Unknown held-out patient")
        meta=dict(zip(search.KEYS,b.key))
        rows.append(dict(**meta,pairs=len(c),confident_soft_pairs=info["confident_soft_pairs"],
                         soft_mass=info["soft_mass"],**dict(zip(COLUMNS,c.mean(0)))))
        predictions.append(sc.assign(**meta))
        for store,cols in ((boot,BOOT),(head_boot,HEAD_BOOT)):
            store.setdefault(b.key[0],[]).append((pos[b.i],pos[b.j],c[:,[COLUMNS.index(n) for n in cols]]))
        diagnostics.append(dict(**meta,**info))
        print(mode,*b.key,"V27",round(c[:,1].mean(),6),"control",round(c[:,2].mean(),6),
              "IPCW",round(c[:,3].mean(),6),"soft",round(c[:,4].mean(),6),
              "V34",round(c[:,-1].mean(),6),"gain",round((c[:,-1]-c[:,1]).mean(),6),
              "soft_pairs",info["confident_soft_pairs"],"mass",round(info["soft_mass"],4),
              f"{perf_counter()-start:.1f}s",flush=True)
    folds=pd.DataFrame(rows)
    columns=["split","model","baseline","gain","lower","upper","wins","folds","draws"]
    paired=bootstrap(p,boot,list(BOOT),draws) if mode=="screen" else pd.DataFrame(columns=columns)
    hp=bootstrap(p,head_boot,list(HEAD_BOOT),draws) if mode=="screen" else pd.DataFrame(columns=columns)
    decision=gate(folds,paired,domains,repeatable,mode,draws)
    summary=folds.groupby("split")[list(COLUMNS)].mean()
    folds.to_csv(dest/"folds.csv",index=False)
    pd.concat(predictions).to_csv(dest/"oof.csv",index_label="USUBJID")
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
        raise ValueError("Results must be under artifacts/v34")
    p,exact,core28=v28.load_inputs(args)
    flags=flags_from_registry(engine,args.root,p)
    print("Verified 30 exact V27 captures. Strict inner cross-fits; no V13/PFN refits.",flush=True)
    peak_reference.SOURCE=args.source
    module=peak_reference.load_probit()
    module.torch.set_num_threads(1)
    x=load_features(module,engine,args.root,p)
    here=Path(__file__).resolve().parent;repo=here.parent
    deps=("features.py","peak_reference.py","probit.py","probit_tuning.py","v33/model.py",
          "v31/panel.py","v31/model.py","v20/report.py","v20/search.py","v26/metrics.py",
          "v25/model.py","v23/__main__.py")
    core=dict(protocol=PROTOCOL,reference=core28,train_files=prior.train_hashes(engine,args.root),
        code={q.name:search.digest(q) for q in sorted(here.glob("*.py")) if not q.name.startswith("test_")},
        dependencies={k:search.digest(repo/k) for k in deps},
        config=dict(mode=args.mode,draws=args.draws,ridge=model.RIDGE,kernel_weights=model.KERNEL_WEIGHTS,
            residual_weight=model.RESIDUAL_WEIGHT,min_gain=MIN_GAIN,min_wins=MIN_WINS,min_soft_pairs=MIN_SOFT_PAIRS,
            ipcw_cap=model.IPCW_CAP,min_confidence=model.MIN_CONFIDENCE,max_soft_mass=model.MAX_SOFT_MASS,
            teacher_ridge=teacher.RIDGE,teacher_folds=teacher.INNER_FOLDS,teacher_seed=teacher.INNER_SEED,
            teacher_max_horizon=teacher.MAX_HORIZON,teacher_min_at_risk=teacher.MIN_AT_RISK,
            teacher_risk_fraction=teacher.RISK_FRACTION))
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    for name in ("choice.json","manifest.json"):
        (dest/name).unlink(missing_ok=True)
    with threadpool_limits(limits=1):
        result=evaluate(module,p,exact,flags,x,dest,args.mode,args.draws)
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
