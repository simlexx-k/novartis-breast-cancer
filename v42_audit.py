"""V42 targeted site-interaction kernel on verified V39 registry proxy splits."""
import argparse
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from v20.report import bootstrap
from v39 import model as oldmodel
import v40_audit as audit
import v42_model as model

base,verified=audit.base,audit.verified
ROOT=Path("artifacts/v42")
PROTOCOL="v42_site_interaction_kernel_v1"
NAMES=("v27_primary","v39_primary",*model.HEADS,"additive_overlay","v42_primary")
PRIMARY="v42_primary"
MIN_DRAWS=2000
MIN_GAIN=.001
MAX_DOMAIN_LOSS=.01


def evaluate(module,p,flags,views,sites,jobs,domains,grid,dgrid,mode,draws,fit=model.fit):
    rows,ds,ps,diag,oof,doof,poof=[],[],[],[],[],[],[]
    boot,heads_boot={},{}
    patterns=list(model.site_holdouts(sites)) if mode=="full" else []
    for scope,work,cached in (("outer",jobs,grid),("domain",domains,dgrid),("pattern",patterns,{})):
        for key,a,v in work:
            start=perf_counter()
            meta=dict(zip(base.KEYS,key)) if scope=="outer" else {scope:key}
            print(scope,*meta.values(),"starting",flush=True)
            if len(a.intersection(v)) or set(a).union(v)!=set(p.index):
                raise ValueError("Invalid held-out split")
            x,info=fit(module,views,sites,p.loc[a],v)
            if not x.index.equals(v) or list(x)!=list(model.HEADS) or not x.apply(lambda z:z.between(0,1)).all().all():
                raise ValueError("Invalid V42 risks")
            if scope!="pattern":
                prior=cached[key].loc[v]
                if not np.allclose(x.kernel_control,prior.kernel_control,rtol=0,atol=1e-12):
                    raise ValueError("Recomputed polynomial control differs from verified V39")
                x=prior.loc[:,list(NAMES[:2])].join(x,validate="one_to_one")
                x["additive_overlay"]=model.correction(x.v27_primary,x.kernel_control,x.site_additive)
                x[PRIMARY]=model.correction(x.v27_primary,x.kernel_control,x.site_interaction)
            names=list(x)
            i,j=base.search.pairs(p.loc[v])
            credits=np.column_stack([audit.metrics.credits(i,j,x[c]) for c in names])
            means=dict(zip(names,credits.mean(0)))
            row=dict(**meta,fit_n=len(a),target_n=len(v),pairs=len(i),**means)
            (rows if scope=="outer" else ds if scope=="domain" else ps).append(row)
            (oof if scope=="outer" else doof if scope=="domain" else poof).append(x.assign(**meta))
            diag.append(dict(scope=scope,**meta,**info))
            if scope=="outer":
                pos=p.index.get_indexer(v)
                boot.setdefault(key[0],[]).append((pos[i],pos[j],credits))
                heads_boot.setdefault(key[0],[]).append((pos[i],pos[j],credits[:,[names.index(c) for c in model.HEADS]]))
            print(scope,*meta.values(),"done",
                " ".join(f"{k}={v:.6f}" for k,v in means.items()),f"{perf_counter()-start:.1f}s",flush=True)
    f=pd.DataFrame(rows)
    d=pd.DataFrame(ds,columns=["domain","fit_n","target_n","pairs",*NAMES])
    pat=pd.DataFrame(ps,columns=["pattern","fit_n","target_n","pairs",*model.HEADS])
    summary=f.groupby("split")[list(NAMES)].mean()
    stable=f.groupby(["split","seed"])[list(NAMES)].mean()
    pair_cols=["split","model","baseline","gain","lower","upper","wins","folds","draws"]
    if mode=="full":
        print("All fits complete; paired patient bootstrap starting.",flush=True)
        paired=bootstrap(p,boot,list(NAMES),draws)
        head_paired=bootstrap(p,heads_boot,list(model.HEADS),draws)
    else:
        paired,head_paired=pd.DataFrame(columns=pair_cols),pd.DataFrame(columns=pair_cols)
    gain=(summary[PRIMARY]-summary.v27_primary)
    int_gain=summary.site_interaction-summary.kernel_control
    named_gain=summary.site_interaction-summary.site_additive
    dg=d[PRIMARY]-d.v27_primary
    pg=pat.site_interaction-pat.kernel_control
    pa=pat.site_interaction-pat.site_additive
    lower={f"{r.split}:{r.baseline}":float(r.lower) for r in paired.itertuples()}
    hlower={f"{r.split}:{r.baseline}":float(r.lower) for r in head_paired.itertuples()}
    full=(mode=="full" and len(f)==20 and len(d)==6 and draws>=MIN_DRAWS
        and set(zip(f.split,f.seed,f.fold))==base.expected("full") and set(d.domain)==base.DKEYS)
    checks=dict(full_grid=full,pattern_support=len(pat)==model.N_PATTERNS,
        kernel_gain=bool((int_gain>=MIN_GAIN).all() and (named_gain>=MIN_GAIN).all()),
        incumbent_gain=bool((gain>=MIN_GAIN).all()),
        seed_consistency=bool((stable[PRIMARY]-stable.v27_primary>0).all()),
        conditional_intervals=bool(full and all(lower.get(f"{s}:{b}",-1)>0 for s in summary.index
            for b in ("v27_primary","additive_overlay")) and all(hlower.get(f"{s}:{b}",-1)>0
            for s in summary.index for b in ("kernel_control","site_additive"))),
        domain_transport=bool(len(d)==6 and dg.mean()>=0 and dg.min()>=-MAX_DOMAIN_LOSS),
        pattern_transport=bool(len(pat)==model.N_PATTERNS and pg.mean()>0 and pa.mean()>0
            and pg.min()>=-MAX_DOMAIN_LOSS and pa.min()>=-MAX_DOMAIN_LOSS))
    checks={k:bool(v) for k,v in checks.items()}
    choice=dict(protocol=PROTOCOL,mode=mode,folds=len(f),domain_holdouts=len(d),
        site_pattern_holdouts=len(pat),checks=checks,research_signal=all(checks.values()),
        promote=False,submission_ready=False,incumbent="V27",weight=model.RESIDUAL_WEIGHT,
        gain_over_v27=gain.to_dict(),head_gain_over_kernel=int_gain.to_dict(),
        head_gain_over_additive=named_gain.to_dict(),conditional_lower=lower,head_conditional_lower=hlower,
        domain_mean_gain=float(dg.mean()) if len(dg) else None,domain_worst_gain=float(dg.min()) if len(dg) else None,
        pattern_mean_gain=float(pg.mean()) if len(pg) else None,pattern_worst_gain=float(pg.min()) if len(pg) else None,
        note="Fixed exploratory kernel geometry and rank-difference correction. Reused labeled registry "
        "patients, not independent trial validation. Pattern holdouts compare new heads only because no exact "
        "V27/V39 capture exists for those splits. Survey domains use documented adapted V27 comparators. "
        "No competition test covariates or outcomes used for model selection; no automatic submission.")
    report={"summary.csv":summary.reset_index(),"folds.csv":f,"stability.csv":stable.reset_index(),
        "paired.csv":paired,"head_paired.csv":head_paired,"domain_holdouts.csv":d,
        "pattern_holdouts.csv":pat,"fit_diagnostics.csv":pd.DataFrame(diag),
        "oof.csv":pd.concat(oof).reset_index(),
        "domain_oof.csv":pd.concat(doof).reset_index() if doof else pd.DataFrame(columns=[audit.ID,*NAMES,"domain"]),
        "pattern_oof.csv":pd.concat(poof).reset_index() if poof else pd.DataFrame(columns=[audit.ID,*model.HEADS,"pattern"])}
    print(summary.round(6).to_string(),flush=True)
    print(json.dumps(choice,indent=2),flush=True)
    return report,choice


def run(args):
    dest=args.dest.resolve()
    if ROOT.resolve() not in dest.parents:
        raise ValueError("V42 destination must be under artifacts/v42")
    for name,path in vars(args).items():
        if name=="dest" or not isinstance(path,Path):continue
        q=path.resolve()
        if q==dest or q in dest.parents or dest in q.parents:
            raise ValueError("V42 destination overlaps "+name)
    _,manifest,module,_=verified.verify_inputs(args)
    print("Verified all V39 reference captures and cached results.",flush=True)
    p=audit.engine.read_table(args.root/"train.csv").set_index(audit.ID)
    oldmodel.validate_labels(p)
    views,flags,_=oldmodel.panel.load(module,audit.engine,args.root,p)
    sites=model.sites_only(p)
    if base.prior.train_hashes(audit.engine,args.root)!=manifest["base_core"]["train_files"]:
        raise ValueError("Training data changed during verification")
    alljobs=list(base.jobs(p,"full"))
    jobs=list(base.jobs(p,args.mode))
    domains=list(base.prior.holdouts(flags)) if args.mode=="full" else []
    grid=audit.read_grid(args.results/"oof.csv",p,alljobs)
    dgrid=audit.read_grid(args.results/"domain_oof.csv",p,domains,True) if domains else {}
    with threadpool_limits(limits=1):
        report,choice=evaluate(module,p,flags,views,sites,jobs,domains,grid,dgrid,args.mode,args.draws)
    dest.mkdir(parents=True,exist_ok=True,mode=0o700)
    inputs=dict(protocol=PROTOCOL,mode=args.mode,draws=args.draws,
        v39_signature=manifest["signature"],v39_manifest_sha256=base.search.digest(args.results/"manifest.json"),
        train_hashes=manifest["base_core"]["train_files"],config=model.CONFIG,
        code={q.name:base.search.digest(q) for q in (Path(__file__),Path(model.__file__),Path(audit.__file__))})
    with tempfile.TemporaryDirectory(dir=dest,prefix=".v42_") as tmp:
        t=Path(tmp)
        for name,table in report.items():table.to_csv(t/name,index=False)
        base.atomic_json(t/"choice.json",choice)
        names=[*report,"choice.json"]
        base.atomic_json(t/"manifest.json",dict(**inputs,signature=base.prior.key_of(inputs),
            result_hashes={n:base.search.digest(t/n) for n in names}))
        (dest/"manifest.json").unlink(missing_ok=True)
        for name in (*names,"manifest.json"):(t/name).replace(dest/name)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("smoke","quick","full"))
    base.v28.arguments(p);p.set_defaults(results=verified.RESULTS)
    p.add_argument("--cache",type=Path,default=base.ROOT/"cache")
    p.add_argument("--dest",type=Path)
    p.add_argument("--draws",type=int,default=MIN_DRAWS)
    args=p.parse_args()
    if args.draws<MIN_DRAWS:p.error("At least 2000 draws required")
    if args.dest is None:args.dest=ROOT/args.mode
    os.umask(0o077)
    run(args)

if __name__=="__main__":main()
