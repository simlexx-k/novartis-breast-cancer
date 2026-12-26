"""V31-A: cheap matched sequence-vs-unordered screen. No V13 refits or submission."""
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
from v28 import __main__ as v28
from v27 import __main__ as v27
from . import panel, model

PROTOCOL = "v31a_preindex_treatment_sequence_v1"
COLUMNS = ("trial_reference","v27_primary","unordered","sequence","unordered_blend","v31_primary")
EXPECTED = v28.EXPECTED
MIN_GAIN, MIN_WINS, MIN_DRAWS = .002, 12, 2000
DEFAULT_DEST = Path("artifacts/v31/screen")
FILES = ("summary.csv","folds.csv","oof.csv","paired.csv","choice.json",
         "domain_holdouts.csv","feature_support.csv","fit_diagnostics.json","correlations.csv")


def gate(folds, paired, domains, repeatable, draws, sequence_support):
    keys=set(zip(folds.split,folds.seed,folds.fold))
    if (len(folds)!=30 or keys!=EXPECTED
            or not folds[list(COLUMNS)].apply(lambda c:c.between(0,1)).all().all()):
        raise ValueError("Invalid matched V31 fold grid")
    d=folds.assign(gain=folds.v31_primary-folds.v27_primary,
                   sequence_gain=folds.v31_primary-folds.unordered_blend)
    gain=d.groupby("split").gain.mean()
    extra=d.groupby("split").sequence_gain.mean()
    seeds=d.groupby(["split","seed"]).gain.mean()
    wins=d.groupby("split").gain.agg(lambda s:int((s>0).sum()))
    lowers={}
    for s in search.SEEDS:
        for control,delta in (("v27_primary",gain),("unordered_blend",extra)):
            z=paired.loc[paired.split.eq(s)&paired.baseline.eq(control)]
            if len(z)!=1:
                raise ValueError("Missing paired V31 comparison")
            r=z.iloc[0]
            if (not np.isfinite([r.gain,r.lower,r.upper,r.draws]).all()
                    or not np.isclose(r.gain,delta[s],rtol=0,atol=1e-12)
                    or r.folds!=15 or r.draws>draws or int(r.draws)!=r.draws or r.lower>r.upper
                    or r.wins!=int((d.loc[d.split.eq(s),"gain" if control=="v27_primary" else "sequence_gain"]>0).sum())):
                raise ValueError("Inconsistent paired V31 comparison")
            if r.draws>=MIN_DRAWS:
                lowers[f"{s}:{control}"]=float(r.lower)
    if (len(domains)!=6 or set(domains.domain)!={f"{c}={z}" for c in panel.DOMAINS for z in (0,1)}
            or not domains[["unordered","sequence"]].apply(lambda c:c.between(0,1)).all().all()
            or not np.allclose(domains.gain,domains.sequence-domains.unordered,atol=1e-12,rtol=0)):
        raise ValueError("Invalid whole-domain comparisons")
    dg=domains.gain
    checks=dict(full_grid=True,repeatability=bool(repeatable),
        sequence_support=bool(sequence_support),
        material_gain=bool(gain.ge(MIN_GAIN).all()),
        seed_consistency=bool(seeds.gt(0).all()),fold_consistency=bool(wins.ge(MIN_WINS).all()),
        sequence_increment=bool(extra.gt(0).all()),
        conditional_intervals=draws>=MIN_DRAWS and len(lowers)==4 and min(lowers.values())>0,
        domain_transport=bool(dg.mean()>0 and dg.min()>=-.01 and (dg>0).sum()>=4))
    return dict(protocol=PROTOCOL,mode="screen",folds=len(folds),weight=model.WEIGHT,
        screen_ready=bool(all(checks.values())),promote=False,checks=checks,
        gain_over_v27=gain.to_dict(),gain_over_unordered_blend=extra.to_dict(),
        wins={k:int(v) for k,v in wins.items()},conditional_lower=lowers,
        seed_gain={f"{s}/{n}":float(v) for (s,n),v in seeds.items()},
        mean_domain_gain=float(dg.mean()),worst_domain_gain=float(dg.min()),domain_wins=int((dg>0).sum()),
        note="Exploratory reuse of labeled registry outcomes; exact V27 trial routing, not independent trial validation. Domain test compares heads, not full ensembles. No deployment or external data used.")


def domains(p,flags,views):
    rows=[]
    for name,a,v in prior.holdouts(flags):
        start=perf_counter()
        pred,info=model.fit(views,p.loc[a],v)
        i,j=search.pairs(p.loc[v])
        c=metrics.credits(i,j,pred).mean(0)
        rows.append(dict(domain=name,fit_n=len(a),target_n=len(v),pairs=len(i),
                         unordered=c[0],sequence=c[1],gain=c[1]-c[0],
                         sequence_features=info["sequence"]["n_sequence"],
                         sequence_pair_features=info["sequence"]["n_pair_features"]))
        print("domain",name,"unordered",round(c[0],6),"sequence",round(c[1],6),
              f"{perf_counter()-start:.1f}s",flush=True)
    return pd.DataFrame(rows)


def evaluate(p,exact,flags,views,dest,draws):
    if (not p.index.equals(flags.index) or set(views)!={"unordered","sequence"}
            or any(not p.index.equals(f.index) for f in views.values())):
        raise ValueError("Feature/label alignment differs")
    detail=[];predictions=[];boot={};diagnostics=[];corr=[]
    repeatable=False
    domain=domains(p,flags,views)
    domain.to_csv(dest/"domain_holdouts.csv",index=False)
    x=views["sequence"]
    pd.DataFrame({"feature":x.columns,"available":x.notna().mean().to_numpy(),
        "nonzero":x.fillna(0).ne(0).mean().to_numpy(),"unique":x.nunique().to_numpy()}
        ).to_csv(dest/"feature_support.csv",index=False)
    for k,(b,f) in enumerate(exact):
        start=perf_counter()
        v=b.frame.index;a=p.index[~p.index.isin(v)]
        if not f.index.equals(v) or not v.is_unique or not len(a) or len(a)+len(v)!=len(p):
            raise ValueError("Exact incumbent/query fold differs")
        pred,info=model.fit(views,p.loc[a],v)
        if k==0:
            again,_=model.fit(views,p.loc[a],v)
            repeatable=bool(np.array_equal(pred.to_numpy(),again.to_numpy()))
            if not repeatable:
                raise ValueError("Fresh refit rank mismatch")
        incumbent=v27.risk_scores(f.reference,f[v27.HEAD]).v27_primary
        sc=pd.DataFrame(dict(trial_reference=f.reference,v27_primary=incumbent,
            unordered=pred.unordered,sequence=pred.sequence,
            unordered_blend=model.blend(incumbent,pred.unordered),
            v31_primary=model.blend(incumbent,pred.sequence)),index=v).loc[:,list(COLUMNS)]
        c=metrics.credits(b.i,b.j,sc);pos=p.index.get_indexer(v)
        if (pos<0).any():
            raise ValueError("Unknown held-out ID")
        meta=dict(zip(search.KEYS,b.key))
        detail.append(dict(**meta,pairs=len(c),**dict(zip(COLUMNS,c.mean(0)))))
        predictions.append(sc.assign(**meta))
        boot.setdefault(b.key[0],[]).append((pos[b.i],pos[b.j],c))
        corr.append(sc.corr(method="spearman").to_numpy())
        diagnostics.append(dict(**meta,**info))
        print("screen",*b.key,"fit","V27",round(c[:,1].mean(),6),"sequence",round(c[:,3].mean(),6),
              "V31",round(c[:,-1].mean(),6),"gain",round((c[:,-1]-c[:,1]).mean(),6),
              f"{perf_counter()-start:.1f}s",flush=True)
    folds=pd.DataFrame(detail)
    paired=bootstrap(p,boot,list(COLUMNS),draws)
    support=all(d["sequence"]["n_pair_features"]>0 for d in diagnostics) and bool(domain.sequence_pair_features.gt(0).all())
    result=gate(folds,paired,domain,repeatable,draws,support)
    summary=folds.groupby("split")[list(COLUMNS)].mean()
    folds.to_csv(dest/"folds.csv",index=False)
    pd.concat(predictions).to_csv(dest/"oof.csv",index_label=panel.ID)
    paired.to_csv(dest/"paired.csv",index=False)
    summary.to_csv(dest/"summary.csv")
    pd.DataFrame(np.nanmean(corr,axis=0),index=COLUMNS,columns=COLUMNS).to_csv(dest/"correlations.csv")
    (dest/"fit_diagnostics.json").write_text(json.dumps(diagnostics,indent=2))
    print(summary.round(6).to_string(),flush=True)
    return result


def run(args):
    import features as engine
    v28.check_dest(args)
    dest=args.results.resolve()
    # This screen must not overwrite V28, V29, V30 or the current logs even
    # if someone manually provides an incorrect --results.
    protected=(Path("artifacts")/x for x in ("v28","v29","v30"))
    for path in protected:
        q=path.resolve()
        if dest==q or q in dest.parents or dest in q.parents:
            raise ValueError("V31 destination overlaps protected experiment")
    # Verify prior captures before fitting or creating result files.
    p,exact,core28=v28.load_inputs(args)
    patients,flags,views=panel.load(engine,args.root)
    if not patients.index.equals(p.index) or not patients[p.columns].equals(p):
        raise ValueError("V31 raw labels or order differ from V27")
    code={q.name:search.digest(q) for q in sorted(Path(__file__).parent.glob("*.py"))
          if not q.name.startswith("test_")}
    core=dict(protocol=PROTOCOL,reference=core28,code=code,
        riskset_sha=search.digest(Path(__file__).parent.parent/"v25/model.py"),
        train_files=prior.train_hashes(engine,args.root),weight=model.WEIGHT,
        ridge=model.RIDGE,min_support=model.MIN_SUPPORT,draws=args.draws)
    print("Verified all 30 V27 exact captures. Fixed pre-index sequence screen; no V13/PFN refits.",
          flush=True)
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    for name in ("choice.json","manifest.json"):
        (dest/name).unlink(missing_ok=True)
    with threadpool_limits(limits=1):
        decision=evaluate(p,exact,flags,views,dest,args.draws)
    (dest/"choice.json").write_text(json.dumps(decision,indent=2))
    manifest=dict(**core,signature=prior.key_of(core),result_hashes={k:search.digest(dest/k) for k in FILES})
    path=dest/"manifest.tmp"
    path.write_text(json.dumps(manifest,indent=2));path.replace(dest/"manifest.json")
    print(json.dumps(decision,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("screen",))
    v27.arguments(parser)
    parser.add_argument("--v27-results",type=Path,default=Path("artifacts/v27/full"))
    parser.add_argument("--results",type=Path,default=DEFAULT_DEST)
    parser.add_argument("--draws",type=int,default=MIN_DRAWS)
    args=parser.parse_args()
    if args.draws<MIN_DRAWS:
        parser.error("Screen requires at least 2000 paired patient draws")
    os.umask(0o077)
    run(args)


if __name__=="__main__":
    main()
