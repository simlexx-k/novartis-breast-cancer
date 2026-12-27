"""Audit the V37 diagnostic kernel overlay without any new models or submissions."""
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
from v26 import __main__ as v26,metrics
from v27 import __main__ as v27
from v28 import __main__ as v28
from v29 import __main__ as v29
from v37 import __main__ as v37
from .runtime import ID,WEIGHT,blend

PROTOCOL="v38_cached_polynomial_reinforcement_v1"
DEFAULT_ROOT=Path("artifacts/v38")
MIN_GAIN,MIN_WINS,MIN_DRAWS=v28.MIN_GAIN,v28.MIN_WINS,v28.MIN_DRAWS
COLUMNS=("trial_reference","v27_primary","v28_primary","v29_primary",
         "kernel_control","v37_primary","v38_primary")
BOOT=COLUMNS
FILES=("choice.json","summary.csv","folds.csv","oof.csv","paired.csv","pair_error_summary.csv",
       "pair_errors.csv","stability.csv")
V37_DEPS=("features.py","peak_reference.py","probit.py","probit_tuning.py","v33/model.py",
          "v31/model.py","v20/report.py","v20/search.py","v26/metrics.py","v34/teacher.py",
          "v23/__main__.py","v23/panel.py","v35/panel.py","v36/model.py")


def read_json(path):
    return json.loads(path.read_text())


def check_manifest(dest,core,files,*,draws_in_core=False):
    m=read_json(dest/"manifest.json")
    extra={"signature","result_hashes"} if draws_in_core else {"signature","result_hashes","draws"}
    actual={k:v for k,v in m.items() if k not in extra}
    if (prior.key_of(actual)!=prior.key_of(core) or m["signature"]!=prior.key_of(core)
            or set(m["result_hashes"])!=set(files)
            or any(search.digest(dest/k)!=h for k,h in m["result_hashes"].items())):
        raise ValueError("Changed or incomplete cached evaluation: "+str(dest))
    draws=m["config"]["draws"] if draws_in_core else m["draws"]
    if type(draws) is not int or draws<MIN_DRAWS:
        raise ValueError("Insufficient prior paired draws")
    return m


def v37_core(repo,reference,train_files,draws,version):
    if type(draws) is not int or draws<MIN_DRAWS or not isinstance(version,str) or not version:
        raise ValueError("Missing V37 runtime configuration")
    return dict(protocol=v37.PROTOCOL,reference=reference,train_files=train_files,
        code={q.name:search.digest(q) for q in sorted((repo/"v37").glob("*.py"))
              if not q.name.startswith("test_")},
        dependencies={k:search.digest(repo/k) for k in V37_DEPS},
        config=dict(mode="screen",draws=draws,ridge=v37.model.RIDGE,kernel_weights=v37.model.KERNEL_WEIGHTS,
            overlay_weight=v37.model.OVERLAY_WEIGHT,min_gain=v37.MIN_GAIN,min_wins=v37.MIN_WINS,
            min_draws=v37.MIN_DRAWS,fit_view="full",stress_views=list(v37.PERTURBATIONS),
            early_day=v37.panel.EARLY_DAY,tree_params=v37.model.TREE_PARAMS,
            catboost_version=version,max_stress_loss=v37.MAX_STRESS_LOSS,
            max_drift_increase=v37.MAX_DRIFT_INCREASE))


def check_cached_scores(dest,exact,columns,reconstruct):
    """Read all patient IDs, verify fold pair counts, scores and saved means."""
    saved=pd.read_csv(dest/"folds.csv",converters={c:float for c in columns})
    v29.check_fold_grid(saved,columns)
    v29.aligned_summary(dest,saved,columns)
    by=saved.set_index(search.KEYS)
    grid=v26.read_grid(dest/"oof.csv",columns,[b for b,_ in exact])
    for b,f in exact:
        stored=grid[b.key]
        expected=reconstruct(b,f,stored)
        v26.exact(expected,stored,str(dest)+" "+str(b.key))
        c=metrics.credits(b.i,b.j,expected)
        if by.loc[b.key,"pairs"]!=len(c) or not np.allclose(
                by.loc[b.key,list(columns)].to_numpy(float),c.mean(0),rtol=0,atol=1e-12):
            raise ValueError("Cached fold C-index differs: "+str(b.key))
    return saved,grid


def verify_v29(dest,core,exact):
    m=check_manifest(dest,core,v29.FILES)
    folds,grid=check_cached_scores(dest,exact,v29.COLUMNS,
                                   lambda b,f,s:v29.scores(f))
    fresh=v29.gate(folds,pd.read_csv(dest/"paired.csv"),m["draws"])
    choice=read_json(dest/"choice.json")
    if (choice.get("protocol")!=v29.PROTOCOL or choice.get("mode")!="full"
            or choice.get("folds")!=30 or choice.get("weights")!=v29.WEIGHTS
            or fresh["checks"]!=choice.get("checks") or fresh["promote"]!=choice.get("promote")):
        raise ValueError("V29 decision mismatch")
    return m,grid


def reconstruct_v37(b,f,stored):
    expected=stored.copy()
    base=v27.risk_scores(f.reference,f[v27.HEAD])
    expected["trial_reference"]=base.trial_reference
    expected["v27_primary"]=base.v27_primary
    for output,head in (("kernel_overlay","kernel_control"),("plain_overlay","tree_plain"),
                        ("v37_primary","tree_pair")):
        expected[output]=blend(expected.v27_primary,expected[head])
        # Parity with independent V37 arithmetic; freeze 10%, no selection.
        v26.exact(expected[[output]],v37.model.overlay(expected.v27_primary,
                   expected[head]).to_frame(output),"V37 arithmetic")
    return expected[list(v37.COLUMNS)]


def verify_v37(dest,core28,train_files,exact,repo):
    raw=read_json(dest/"manifest.json")
    cfg=raw["config"]
    core=v37_core(repo,core28,train_files,cfg["draws"],cfg["catboost_version"])
    m=check_manifest(dest,core,v37.FILES,draws_in_core=True)
    folds,grid=check_cached_scores(dest,exact,v37.COLUMNS,reconstruct_v37)
    decision=read_json(dest/"choice.json")
    if (decision.get("protocol")!=v37.PROTOCOL or decision.get("mode")!="screen"
            or decision.get("folds")!=30 or decision.get("tree_params")!=v37.model.TREE_PARAMS
            or decision.get("overlay_weight")!=WEIGHT or decision.get("checks",{}).get("repeatability") is not True
            or decision.get("promote") is not False):
        raise ValueError("V37 is not the expected completed screen")
    fresh=v37.gate(folds,pd.read_csv(dest/"paired.csv"),pd.read_csv(dest/"domain_holdouts.csv"),
                   pd.read_csv(dest/"stress_folds.csv"),True,"screen",cfg["draws"])
    if fresh["checks"]!=decision["checks"] or fresh["screen_ready"]!=decision.get("screen_ready"):
        raise ValueError("V37 gate reconstruction differs")
    return m,grid


def audit_scores(b,f,grid37,grid29):
    base=v27.risk_scores(f.reference,f[v27.HEAD])
    prev=v29.scores(f)
    v26.exact(prev,grid29[b.key],"V29 comparator")
    stored=grid37[b.key]
    if not stored.index.equals(base.index):
        raise ValueError("Mismatched V37 patient indices")
    v26.exact(base[["trial_reference","v27_primary"]],stored[["trial_reference","v27_primary"]],"V37 incumbent")
    x=pd.DataFrame(dict(trial_reference=base.trial_reference,v27_primary=base.v27_primary,
        v28_primary=prev.v28_primary,v29_primary=prev.v29_primary,kernel_control=stored.kernel_control,
        v37_primary=stored.v37_primary),index=base.index)
    x["v38_primary"]=blend(x.v27_primary,x.kernel_control)
    v26.exact(x[["v38_primary"]],stored[["kernel_overlay"]],"V38 exact diagnostic replay")
    return x[list(COLUMNS)]


def gate(folds,paired,draws):
    v29.check_fold_grid(folds,COLUMNS)
    delta=folds.assign(gain=folds.v38_primary-folds.v27_primary)
    means=delta.groupby("split").gain.mean()
    seeds=delta.groupby(["split","seed"]).gain.mean()
    wins=delta.groupby("split").gain.agg(lambda x:int(x.gt(0).sum()))
    lower={}
    if len(paired)!=len(search.SEEDS)*(len(BOOT)-1):
        raise ValueError("Incomplete V38 paired table")
    for s in search.SEEDS:
        z=folds[folds.split.eq(s)]
        for baseline in BOOT[:-1]:
            g=z.v38_primary-z[baseline]
            r=paired[paired.split.eq(s)&paired.baseline.eq(baseline)]
            if len(r)!=1:
                raise ValueError("Missing V38 paired comparison")
            r=r.iloc[0]
            if (not np.isfinite([r.gain,r.lower,r.upper,r.draws]).all()
                    or not np.isclose(r.gain,g.mean(),rtol=0,atol=1e-12)
                    or r.wins!=int(g.gt(0).sum()) or r.folds!=15 or r.lower>r.upper
                    or not 0<r.draws<=draws or r.draws!=int(r.draws)):
                raise ValueError("Invalid V38 paired comparison")
            if baseline=="v27_primary" and r.draws>=MIN_DRAWS:
                lower[s]=float(r.lower)
    checks=dict(full_grid=True,material_gain=bool(means.ge(MIN_GAIN).all()),
        seed_consistency=bool(seeds.gt(0).all()),fold_consistency=bool(wins.ge(MIN_WINS).all()),
        conditional_intervals=draws>=MIN_DRAWS and set(lower)==set(search.SEEDS)
            and min(lower.values(),default=-1)>0)
    gains={k:(folds.v38_primary-folds[k]).groupby(folds.split).mean().to_dict()
           for k in BOOT[:-1]}
    return dict(protocol=PROTOCOL,mode="full",folds=len(folds),weight=WEIGHT,
        audit_ready=bool(all(checks.values())),promote=False,checks=checks,
        gain_over_v27=means.to_dict(),comparative_gains=gains,
        wins={s:int(n) for s,n in wins.items()},conditional_lower=lower,
        seed_gain={f"{s}/{n}":float(v) for (s,n),v in seeds.items()},
        note="Post-hoc selection of the V37 diagnostic polynomial overlay. Fixed cached predictions on reused registry outcomes, not independent trial validation; paired intervals are conditional and do not account for adaptive experiment selection. No automatic promotion or submission.")


def evaluate(p,exact,grid37,grid29,draws,dest):
    rows=[];predictions=[];errors=[];boot={}
    for b,f in exact:
        start=perf_counter()
        x=audit_scores(b,f,grid37,grid29)
        c=metrics.credits(b.i,b.j,x)
        pos=p.index.get_indexer(x.index)
        if (pos<0).any():
            raise ValueError("Unknown held-out V38 patients")
        key=dict(zip(search.KEYS,b.key))
        rows.append(dict(**key,pairs=len(c),**dict(zip(COLUMNS,c.mean(0)))))
        predictions.append(x.assign(**key))
        boot.setdefault(b.key[0],[]).append((pos[b.i],pos[b.j],c[:,[COLUMNS.index(k) for k in BOOT]]))
        base=c[:,COLUMNS.index("v27_primary")]
        candidate=c[:,-1]
        r=x.v27_primary.rank(pct=True).to_numpy(float)
        near=np.abs(r[b.i]-r[b.j])<=.05
        t=p.loc[x.index,"PROGRESSDAY"].to_numpy(float)[b.i]
        windows=(("all",np.ones(len(c),bool)),("near",near),("other",~near),
                 ("early",t<=365),("mid",(t>365)&(t<=730)),("late",t>730))
        for name,mask in windows:
            if mask.any():
                d=candidate[mask]-base[mask]
                errors.append(dict(**key,window=name,pairs=int(mask.sum()),
                    v27=float(base[mask].mean()),v38=float(candidate[mask].mean()),gain=float(d.mean()),
                    rescue=float(np.maximum(d,0).mean()),damage=float(np.maximum(-d,0).mean())))
        print("full",*b.key,"cache","V27",round(base.mean(),6),"V28",round(c[:,2].mean(),6),
              "V29",round(c[:,3].mean(),6),"V38",round(candidate.mean(),6),
              "gain",round((candidate-base).mean(),6),f"{perf_counter()-start:.1f}s",flush=True)
    folds=pd.DataFrame(rows);detail=pd.DataFrame(errors)
    print("All 30 folds reconstructed; calculating paired patient bootstrap intervals.",flush=True)
    paired=bootstrap(p,boot,list(BOOT),draws)
    result=gate(folds,paired,draws)
    summary=folds.groupby("split")[list(COLUMNS)].mean()
    folds.to_csv(dest/"folds.csv",index=False)
    pd.concat(predictions).to_csv(dest/"oof.csv",index_label=ID)
    paired.to_csv(dest/"paired.csv",index=False)
    summary.to_csv(dest/"summary.csv")
    detail.to_csv(dest/"pair_errors.csv",index=False)
    detail.groupby(["split","window"]).agg(folds=("gain","size"),pairs=("pairs","sum"),
        v27=("v27","mean"),v38=("v38","mean"),gain=("gain","mean"),
        rescue=("rescue","mean"),damage=("damage","mean")).to_csv(dest/"pair_error_summary.csv")
    folds.groupby(["split","seed"])[list(COLUMNS)].mean().to_csv(dest/"stability.csv")
    print(summary.round(6).to_string(),flush=True)
    return result


def check_dest(args):
    v29.check_dest(args)
    dest=args.results.resolve()
    if DEFAULT_ROOT.resolve() not in dest.parents:
        raise ValueError("Results must be under artifacts/v38")
    for k in ("v29_results","v37_results"):
        q=getattr(args,k).resolve()
        if q==dest or q in dest.parents or dest in q.parents:
            raise ValueError("V38 results overlap "+k)


def run(args):
    import features as engine
    check_dest(args)
    p,exact,core29=v29.load_inputs(args)
    # load_inputs has already reconstructed V28 with the expected current
    # upstream core. Recover that verified core for V37's nested signature.
    ref=read_json(args.v28_results/"manifest.json")
    core28={k:v for k,v in ref.items() if k not in {"draws","result_hashes","signature"}}
    if prior.key_of(core28)!=ref["signature"]:
        raise ValueError("Invalid verified V28 core")
    m29,g29=verify_v29(args.v29_results,core29,exact)
    repo=Path(__file__).resolve().parent.parent
    train=prior.train_hashes(engine,args.root)
    m37,g37=verify_v37(args.v37_results,core28,train,exact,repo)
    print("Verified V27, V28, V29 and V37 cache provenance and fold reconstruction. No model fits.",flush=True)
    dest=args.results
    core=dict(protocol=PROTOCOL,weight=WEIGHT,selected_from="V37 diagnostic kernel_overlay",
        reference=core29,train_files=train,draws=args.draws,min_gain=MIN_GAIN,min_wins=MIN_WINS,
        v29_signature=m29["signature"],v37_signature=m37["signature"],
        input_hashes={k:search.digest(q) for k,q in {
            "v28_manifest":args.v28_results/"manifest.json","v29_manifest":args.v29_results/"manifest.json",
            "v37_manifest":args.v37_results/"manifest.json","v37_oof":args.v37_results/"oof.csv"}.items()},
        code={q.name:search.digest(q) for q in sorted(Path(__file__).parent.glob("*.py"))
              if not q.name.startswith("test_")})
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    for k in ("choice.json","manifest.json"):
        (dest/k).unlink(missing_ok=True)
    with threadpool_limits(limits=1):
        decision=evaluate(p,exact,g37,g29,args.draws,dest)
    (dest/"choice.json").write_text(json.dumps(decision,indent=2))
    manifest=dict(**core,signature=prior.key_of(core),result_hashes={k:search.digest(dest/k) for k in FILES})
    tmp=dest/"manifest.tmp";tmp.write_text(json.dumps(manifest,indent=2));tmp.replace(dest/"manifest.json")
    print(json.dumps(decision,indent=2),flush=True)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("mode",choices=("full",))
    v29.arguments(a)
    a.add_argument("--v29-results",type=Path,default=Path("artifacts/v29/full"))
    a.add_argument("--v37-results",type=Path,default=Path("artifacts/v37/screen"))
    a.add_argument("--draws",type=int,default=MIN_DRAWS)
    # v29.arguments supplied a V29 results default; override it here.
    a.set_defaults(results=DEFAULT_ROOT/"full")
    args=a.parse_args()
    if args.draws<MIN_DRAWS:
        a.error("V38 full requires at least 2000 paired draws")
    os.umask(0o077)
    run(args)


if __name__=="__main__":
    main()
