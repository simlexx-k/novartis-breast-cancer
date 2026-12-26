"""V31-B: fixed, approval-gated external-cohort Cox-prior transfer screen."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from v20 import search
from v20.report import bootstrap
from v23 import __main__ as prior
from v26 import metrics
from v27 import __main__ as v27
from v28 import __main__ as v28
from . import approval, model

PROTOCOL="v31b_fixed_external_cox_prior_v1"
DEST=Path("artifacts/v31b/screen")
COLUMNS=("trial_reference","v27_primary","registry_head","adapted_head","registry_blend","v31b_primary")
BOOT=("v27_primary","registry_blend","v31b_primary")
MIN_DRAWS=2000
MIN_GAIN=.002
MIN_WINS=12
FILES=("summary.csv","folds.csv","oof.csv","paired.csv","domain_holdouts.csv","choice.json")


def flags_for(engine,root,p):
    counts={}
    for k,(day,_) in engine.VISITS.items():
        t=engine.read_table(root/"train"/f"{k}.csv")
        if not t[engine.ID].isin(p.index).all() or {"PROGRESS","PROGRESSDAY"}.intersection(t):
            raise ValueError("Invalid domain side table")
        counts[k]=t.groupby(engine.ID)[day].nunique().reindex(p.index,fill_value=0)
    return pd.DataFrame(dict(monitored=counts["VS"].ge(3)&counts["ECG"].ge(2)&counts["ECOG"].ge(2),
        surveys=counts["QS1"].gt(0)|counts["QS2"].gt(0),therapy2=p.THERAPY2.eq(1)),index=p.index)


def gate(folds,paired,domain,repeatable,draws):
    keys=set(zip(folds.split,folds.seed,folds.fold))
    if len(folds)!=30 or keys!=v28.EXPECTED or not folds[list(COLUMNS)].apply(lambda c:c.between(0,1)).all().all():
        raise ValueError("Invalid full fold grid")
    d=folds.assign(gain=folds.v31b_primary-folds.v27_primary,
                   increment=folds.v31b_primary-folds.registry_blend)
    gain=d.groupby("split").gain.mean()
    increment=d.groupby("split").increment.mean()
    seeds=d.groupby(["split","seed"]).gain.mean()
    wins=d.groupby("split").gain.agg(lambda x:int(x.gt(0).sum()))
    lowers={}
    for s in search.SEEDS:
        for control,delta,name in (("v27_primary",gain,"gain"),("registry_blend",increment,"increment")):
            row=paired.loc[paired.split.eq(s)&paired.baseline.eq(control)]
            if len(row)!=1:
                raise ValueError("Missing paired comparison")
            r=row.iloc[0]
            if (not np.isfinite([r.gain,r.lower,r.upper,r.draws]).all()
                or not np.isclose(r.gain,delta[s],atol=1e-12,rtol=0)
                or r.folds!=15 or not 0<r.draws<=draws or int(r.draws)!=r.draws
                or r.lower>r.upper or r.wins!=int(d.loc[d.split.eq(s),name].gt(0).sum())):
                raise ValueError("Inconsistent paired comparison")
            if r.draws>=MIN_DRAWS:
                lowers[f"{s}:{control}"]=float(r.lower)
    expected={f"{k}={j}" for k in ("monitored","surveys","therapy2") for j in (0,1)}
    if (len(domain)!=6 or set(domain.domain)!=expected
            or not domain[["registry_head","adapted_head"]].apply(lambda c:c.between(0,1)).all().all()
            or not np.allclose(domain.gain,domain.adapted_head-domain.registry_head,atol=1e-12,rtol=0)):
        raise ValueError("Invalid domain comparisons")
    dg=domain.gain
    checks=dict(full_grid=True,repeatability=bool(repeatable),
        material_gain=bool(gain.ge(MIN_GAIN).all()),
        transfer_increment=bool(increment.gt(0).all()),
        seed_consistency=bool(seeds.gt(0).all()),fold_consistency=bool(wins.ge(MIN_WINS).all()),
        conditional_intervals=draws>=MIN_DRAWS and len(lowers)==4 and min(lowers.values())>0,
        domain_transport=bool(dg.mean()>0 and dg.min()>=-.01 and dg.gt(0).sum()>=4))
    return dict(protocol=PROTOCOL,mode="screen",folds=30,weight=model.WEIGHT,
        screen_ready=bool(all(checks.values())),promote=False,checks=checks,
        gain_over_v27=gain.to_dict(),gain_over_registry_blend=increment.to_dict(),
        wins=wins.to_dict(),conditional_lower=lowers,
        seed_gain={f"{s}/{n}":float(v) for (s,n),v in seeds.items()},
        mean_domain_gain=float(dg.mean()),worst_domain_gain=float(dg.min()),
        domain_wins=int(dg.gt(0).sum()),
        note="Registry outcomes with exact trial routing, not labeled trial validation. Conditional intervals do not account for prior research selection. Whole-domain tests compare heads, not the full ensemble. External PFS and registry progression may differ.")


def evaluate(p,exact,flags,view,center,dest,draws):
    if not p.index.equals(view.index) or not p.index.equals(flags.index):
        raise ValueError("Raw feature, domain and label misalignment")
    domain=[]
    for name,a,v in prior.holdouts(flags):
        pred=model.fit(view,p.loc[a],v,center)
        i,j=search.pairs(p.loc[v])
        c=metrics.credits(i,j,pred).mean(0)
        domain.append(dict(domain=name,fit_n=len(a),target_n=len(v),pairs=len(i),
                           registry_head=c[0],adapted_head=c[1],gain=c[1]-c[0]))
        print("domain",name,"registry",round(c[0],6),"adapted",round(c[1],6),flush=True)
    domain=pd.DataFrame(domain)
    detail=[];predictions=[];boot={};repeatable=False
    for k,(b,f) in enumerate(exact):
        v=b.frame.index;a=p.index[~p.index.isin(v)]
        if not f.index.equals(v) or not v.is_unique or len(a)+len(v)!=len(p):
            raise ValueError("Held-out fold IDs differ")
        pred=model.fit(view,p.loc[a],v,center)
        if k==0:
            repeatable=np.array_equal(pred.to_numpy(),model.fit(view,p.loc[a],v,center).to_numpy())
            if not repeatable:
                raise ValueError("Fresh fit rank mismatch")
        inc=v27.risk_scores(f.reference,f[v27.HEAD]).v27_primary
        sc=pd.DataFrame(dict(trial_reference=f.reference,v27_primary=inc,
            registry_head=pred.registry_head,adapted_head=pred.adapted_head,
            registry_blend=model.blend(inc,pred.registry_head),
            v31b_primary=model.blend(inc,pred.adapted_head)),index=v)[list(COLUMNS)]
        c=metrics.credits(b.i,b.j,sc);pos=p.index.get_indexer(v)
        if (pos<0).any():
            raise ValueError("Unknown held-out patient")
        meta=dict(zip(search.KEYS,b.key))
        predictions.append(sc.assign(**meta))
        detail.append(dict(**meta,pairs=len(c),**dict(zip(COLUMNS,c.mean(0)))))
        boot.setdefault(b.key[0],[]).append((pos[b.i],pos[b.j],c[:,[COLUMNS.index(n) for n in BOOT]]))
        print("screen",*b.key,"V27",round(c[:,1].mean(),6),"V31B",round(c[:,-1].mean(),6),
              "gain",round((c[:,-1]-c[:,1]).mean(),6),flush=True)
    folds=pd.DataFrame(detail)
    paired=bootstrap(p,boot,list(BOOT),draws)
    decision=gate(folds,paired,domain,repeatable,draws)
    summary=folds.groupby("split")[list(COLUMNS)].mean()
    domain.to_csv(dest/"domain_holdouts.csv",index=False)
    folds.to_csv(dest/"folds.csv",index=False)
    paired.to_csv(dest/"paired.csv",index=False)
    pd.concat(predictions).to_csv(dest/"oof.csv",index_label="USUBJID")
    summary.to_csv(dest/"summary.csv")
    print(summary.round(6).to_string(),flush=True)
    return decision


def run(args):
    # Approval checks PRECEDE external access, expensive cache checks and writes.
    spec=approval.checked_manifest(args.approval)
    v28.check_dest(args)
    dest=args.results.resolve()
    base=Path("artifacts/v31b").resolve()
    if base not in dest.parents:
        raise ValueError("Results must be a subdirectory of artifacts/v31b")
    for q in (args.approval.resolve(),args.external.resolve()):
        if q==dest or q in dest.parents or dest in q.parents:
            raise ValueError("Results overlap source or approval")
    import features as engine
    p,exact,core28=v28.load_inputs(args)
    raw=engine.read_table(args.root/"train.csv").set_index(engine.ID)
    if not raw.index.equals(p.index) or not raw[p.columns].equals(p):
        raise ValueError("Raw labels differ from V27")
    flags=flags_for(engine,args.root,raw)
    view=model.features(raw,spec["features"])
    with threadpool_limits(limits=1):
        center,source_info=model.external_prior(args.external,spec)
        print("Approved manifest supplied; verified source hash and V27 captures. No V13/PFN refits.",flush=True)
        dest.mkdir(mode=0o700,parents=True,exist_ok=True)
        for f in ("choice.json","manifest.json"):
            (dest/f).unlink(missing_ok=True)
        decision=evaluate(p,exact,flags,view,center,dest,args.draws)
    decision["features"]=spec["features"]
    (dest/"choice.json").write_text(json.dumps(decision,indent=2))
    core=dict(protocol=PROTOCOL,reference=core28,approval_sha256=search.digest(args.approval),
        source_sha256=spec["sha256"],source=source_info,features=spec["features"],
        train_hashes=prior.train_hashes(engine,args.root),weight=model.WEIGHT,ridge=model.RIDGE,
        draws=args.draws,code={q.name:search.digest(q) for q in sorted(Path(__file__).parent.glob("*.py"))
                              if not q.name.startswith("test_")},
        riskset_sha=search.digest(Path(__file__).parent.parent/"v25/model.py"))
    manifest=dict(**core,signature=prior.key_of(core),result_hashes={k:search.digest(dest/k) for k in FILES})
    tmp=dest/"manifest.tmp";tmp.write_text(json.dumps(manifest,indent=2));tmp.replace(dest/"manifest.json")
    print(json.dumps(decision,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("audit","template","screen"))
    parser.add_argument("--approval",type=Path,default=Path("artifacts/v31b/approval.json"))
    parser.add_argument("--external",type=Path)
    v27.arguments(parser)
    parser.add_argument("--v27-results",type=Path,default=Path("artifacts/v27/full"))
    parser.add_argument("--results",type=Path,default=DEST)
    parser.add_argument("--draws",type=int,default=MIN_DRAWS)
    args=parser.parse_args()
    os.umask(0o077)
    if args.mode=="template":
        print(json.dumps(approval.template(),indent=2));return
    if args.mode=="audit":
        spec=approval.read_manifest(args.approval) if args.approval.is_file() else approval.template()
        errors=approval.problems(spec)
        print(json.dumps(dict(protocol=PROTOCOL,source=approval.SOURCE_URL,
              status="BLOCKED" if errors else "MANIFEST_COMPLETE_REVIEW_REQUIRED",
              missing=errors,external_read=False,training_performed=False,
              note="A completed manifest records human evidence, not automatic rights verification."),indent=2));return
    if args.external is None or args.draws<MIN_DRAWS:
        parser.error("screen requires --external and at least 2000 paired draws")
    run(args)


if __name__=="__main__":
    main()
