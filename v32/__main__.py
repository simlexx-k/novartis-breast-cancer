"""V32: registry-only matched physiological trajectory screen, no V13 refits."""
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

PROTOCOL="v32_empirical_bayes_landmark_trajectory_v1"
COLUMNS=("trial_reference","v27_primary","ordinary","latent","ordinary_blend","v32_primary")
BOOT=("v27_primary","ordinary_blend","v32_primary")
MIN_DRAWS=2000
MIN_GAIN=.002
MIN_WINS=12
DEFAULT_ROOT=Path("artifacts/v32")
FILES=("summary.csv","folds.csv","oof.csv","paired.csv","domain_holdouts.csv",
       "feature_support.csv","fit_diagnostics.json","choice.json")


def gate(folds,paired,domains,repeatable,draws,support):
    keys=set(zip(folds.split,folds.seed,folds.fold))
    if (len(folds)!=30 or keys!=v28.EXPECTED
            or not folds[list(COLUMNS)].apply(lambda c:c.between(0,1)).all().all()):
        raise ValueError("Invalid 30-fold matched V32 grid")
    d=folds.assign(gain=folds.v32_primary-folds.v27_primary,
                   increment=folds.v32_primary-folds.ordinary_blend)
    gain=d.groupby("split").gain.mean()
    extra=d.groupby("split").increment.mean()
    seeds=d.groupby(["split","seed"]).gain.mean()
    wins=d.groupby("split").gain.agg(lambda x:int(x.gt(0).sum()))
    lower={}
    for s in search.SEEDS:
        for baseline,delta,col in (("v27_primary",gain,"gain"),("ordinary_blend",extra,"increment")):
            z=paired.loc[paired.split.eq(s)&paired.baseline.eq(baseline)]
            if len(z)!=1:
                raise ValueError("Missing unique V32 paired comparison")
            r=z.iloc[0]
            if (not np.isfinite([r.gain,r.lower,r.upper,r.draws]).all()
                    or not np.isclose(r.gain,delta[s],rtol=0,atol=1e-12)
                    or r.folds!=15 or not 0<r.draws<=draws or int(r.draws)!=r.draws
                    or r.lower>r.upper or r.wins!=int(d.loc[d.split.eq(s),col].gt(0).sum())):
                raise ValueError("Inconsistent paired V32 comparison")
            if r.draws>=MIN_DRAWS:
                lower[f"{s}:{baseline}"]=float(r.lower)
    expected={f"{c}={z}" for c in panel.DOMAINS for z in (0,1)}
    if (len(domains)!=6 or set(domains.domain)!=expected
            or not domains[["ordinary","latent"]].apply(lambda c:c.between(0,1)).all().all()
            or not np.allclose(domains.gain,domains.latent-domains.ordinary,rtol=0,atol=1e-12)):
        raise ValueError("Invalid V32 whole-domain comparisons")
    dg=domains.gain
    checks=dict(full_grid=True,repeatability=bool(repeatable),trajectory_support=bool(support),
        material_gain=bool(gain.ge(MIN_GAIN).all()),seed_consistency=bool(seeds.gt(0).all()),
        fold_consistency=bool(wins.ge(MIN_WINS).all()),trajectory_increment=bool(extra.gt(0).all()),
        conditional_intervals=draws>=MIN_DRAWS and len(lower)==4 and min(lower.values())>0,
        domain_transport=bool(dg.mean()>0 and dg.min()>=-.01 and dg.gt(0).sum()>=4))
    return dict(protocol=PROTOCOL,mode="screen",folds=30,weight=model.WEIGHT,
        screen_ready=bool(all(checks.values())),promote=False,checks=checks,
        gain_over_v27=gain.to_dict(),gain_over_ordinary_blend=extra.to_dict(),
        wins={k:int(v) for k,v in wins.items()},conditional_lower=lower,
        seed_gain={f"{s}/{n}":float(v) for (s,n),v in seeds.items()},
        mean_domain_gain=float(dg.mean()),worst_domain_gain=float(dg.min()),
        domain_wins=int(dg.gt(0).sum()),
        note="Reused registry outcomes with verified exact V27 trial routing; not independent labeled trial validation. Domain test compares new heads only; no external data. Conditional intervals omit repeated research selection and model-fit uncertainty.")


def evaluate(p,exact,flags,base,views,dest,draws):
    if not p.index.equals(flags.index) or not p.index.equals(base.index):
        raise ValueError("Raw labels/features/domain flags misaligned")
    domain=[];diagnostics=[]
    for name,a,v in prior.holdouts(flags):
        start=perf_counter()
        pred,info=model.fit(base,views,p.loc[a],v)
        i,j=search.pairs(p.loc[v]);c=metrics.credits(i,j,pred).mean(0)
        domain.append(dict(domain=name,fit_n=len(a),target_n=len(v),pairs=len(i),
            ordinary=c[0],latent=c[1],gain=c[1]-c[0],markers=len(info["markers"]),
            marker_names="|".join(info["markers"])))
        diagnostics.append(dict(domain=name,**info))
        print("domain",name,"ordinary",round(c[0],6),"latent",round(c[1],6),
              "markers",len(info["markers"]),f"{perf_counter()-start:.1f}s",flush=True)
    domains=pd.DataFrame(domain)
    detail=[];predictions=[];boot={};repeatable=False
    for k,(b,f) in enumerate(exact):
        start=perf_counter()
        v=b.frame.index;a=p.index[~p.index.isin(v)]
        if not f.index.equals(v) or not v.is_unique or len(a)+len(v)!=len(p):
            raise ValueError("Exact incumbent/query fold differs")
        pred,info=model.fit(base,views,p.loc[a],v)
        if k==0:
            again,other=model.fit(base,views,p.loc[a],v)
            repeatable=bool(np.array_equal(pred.to_numpy(),again.to_numpy()))
            if not repeatable:
                raise ValueError("Fresh refit rank mismatch")
        incumbent=v27.risk_scores(f.reference,f[v27.HEAD]).v27_primary
        sc=pd.DataFrame(dict(trial_reference=f.reference,v27_primary=incumbent,
            ordinary=pred.ordinary,latent=pred.latent,
            ordinary_blend=model.blend(incumbent,pred.ordinary),
            v32_primary=model.blend(incumbent,pred.latent)),index=v)[list(COLUMNS)]
        c=metrics.credits(b.i,b.j,sc);pos=p.index.get_indexer(v)
        if (pos<0).any():
            raise ValueError("Unknown held-out patient")
        meta=dict(zip(search.KEYS,b.key))
        detail.append(dict(**meta,pairs=len(c),markers=len(info["markers"]),
                           **dict(zip(COLUMNS,c.mean(0)))))
        predictions.append(sc.assign(**meta))
        boot.setdefault(b.key[0],[]).append((pos[b.i],pos[b.j],c[:,[COLUMNS.index(n) for n in BOOT]]))
        diagnostics.append(dict(**meta,**info))
        print("screen",*b.key,"V27",round(c[:,1].mean(),6),"latent",round(c[:,3].mean(),6),
              "V32",round(c[:,-1].mean(),6),"gain",round((c[:,-1]-c[:,1]).mean(),6),
              "markers",len(info["markers"]),f"{perf_counter()-start:.1f}s",flush=True)
    folds=pd.DataFrame(detail)
    paired=bootstrap(p,boot,list(BOOT),draws)
    support=bool(folds.markers.ge(model.MIN_MARKERS).all() and domains.markers.ge(model.MIN_MARKERS).all())
    decision=gate(folds,paired,domains,repeatable,draws,support)
    summary=folds.groupby("split")[list(COLUMNS)].mean()
    folds.to_csv(dest/"folds.csv",index=False)
    pd.concat(predictions).to_csv(dest/"oof.csv",index_label=panel.ID)
    paired.to_csv(dest/"paired.csv",index=False)
    summary.to_csv(dest/"summary.csv")
    domains.to_csv(dest/"domain_holdouts.csv",index=False)
    panel.report(views,flags).to_csv(dest/"feature_support.csv",index=False)
    (dest/"fit_diagnostics.json").write_text(json.dumps(diagnostics,indent=2))
    print(summary.round(6).to_string(),flush=True)
    return decision


def safe_destination(args):
    v28.check_dest(args)
    dest=args.results.resolve()
    if DEFAULT_ROOT.resolve() not in dest.parents:
        raise ValueError("Results must be a subdirectory of artifacts/v32")
    return dest


def audit(args):
    import features as engine
    dest=safe_destination(args)
    p,flags,base,views=panel.load(engine,args.root)
    r=panel.report(views,flags)
    r["eligible_for_cohort_fit"]=[model.support(views[row.marker].take(
        p.index if row.domain=="all" else flags.index[flags[row.domain.split("=")[0]].eq(
            bool(int(row.domain.split("=")[1])))]))[0] for row in r.itertuples(index=False)]
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    r.to_csv(dest/"support.csv",index=False)
    print(r.loc[r.domain.eq("all")].to_string(index=False),flush=True)
    print("Audit only: no outcomes used as features, no model fit, no holdout score computed.",flush=True)
    print("All-domain support report:",dest/"support.csv",flush=True)


def run(args):
    import features as engine
    dest=safe_destination(args)
    p,exact,core28=v28.load_inputs(args)
    raw,flags,base,views=panel.load(engine,args.root)
    if not raw.index.equals(p.index) or not raw[p.columns].equals(p):
        raise ValueError("V32 labeled registry differs from V27")
    here=Path(__file__).parent
    repo=here.parent
    core=dict(protocol=PROTOCOL,reference=core28,train_files=prior.train_hashes(engine,args.root),
        code={q.name:search.digest(q) for q in sorted(here.glob("*.py")) if not q.name.startswith("test_")},
        dependencies={k:search.digest(repo/k) for k in ("features.py","v25/model.py","v31/model.py",
            "v31/panel.py","v23/panel.py","v20/report.py")},
        config=dict(weight=model.WEIGHT,ridge=model.RIDGE,anchors=panel.ANCHORS,markers=panel.FIELDS,
                    min_markers=model.MIN_MARKERS,min_gain=MIN_GAIN,min_wins=MIN_WINS,draws=args.draws))
    print("Verified all 30 exact V27 captures. Fit-only empirical-Bayes trajectories; no V13/PFN refits.",flush=True)
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    for name in ("choice.json","manifest.json"):
        (dest/name).unlink(missing_ok=True)
    with threadpool_limits(limits=1):
        result=evaluate(p,exact,flags,base,views,dest,args.draws)
    (dest/"choice.json").write_text(json.dumps(result,indent=2))
    manifest=dict(**core,signature=prior.key_of(core),result_hashes={k:search.digest(dest/k) for k in FILES})
    tmp=dest/"manifest.tmp";tmp.write_text(json.dumps(manifest,indent=2));tmp.replace(dest/"manifest.json")
    print(json.dumps(result,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("audit","screen"))
    v27.arguments(parser)
    parser.add_argument("--v27-results",type=Path,default=Path("artifacts/v27/full"))
    parser.add_argument("--results",type=Path)
    parser.add_argument("--draws",type=int,default=MIN_DRAWS)
    args=parser.parse_args()
    args.results=args.results or DEFAULT_ROOT/args.mode
    if args.mode=="screen" and args.draws<MIN_DRAWS:
        parser.error("Screen requires at least 2000 paired draws")
    os.umask(0o077)
    (audit if args.mode=="audit" else run)(args)


if __name__=="__main__":
    main()
