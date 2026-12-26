"""Matched fixed-budget hazard ablation using exact V27 captures, with V28 control."""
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
from v26 import __main__ as v26
from v26 import metrics
from v28 import __main__ as v28
from .runtime import ID, HAZARD, DK, WEIGHTS, blend

PROTOCOL = "v29_fixed_hazard_only_v1"
DEFAULT_DEST = Path("artifacts/v29/full")
MIN_GAIN, MIN_WINS, MIN_DRAWS = v28.MIN_GAIN, v28.MIN_WINS, v28.MIN_DRAWS
EXPECTED = v28.EXPECTED
COLUMNS = (*v28.COLUMNS, "dk_control", "v29_primary")
BOOT_COLUMNS = ("trial_reference", "v27_primary", "v28_primary", "dk_control", "v29_primary")
FILES = ("choice.json", "folds.csv", "summary.csv", "paired.csv", "oof.csv",
         "pair_errors.csv", "pair_error_summary.csv", "head_overlap.csv", "head_overlap_summary.csv")
COMPARATORS = ("v28_primary", "dk_control", "v29_primary")


def code_hashes():
    return {p.name: search.digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))
            if not p.name.startswith("test_")}


def arguments(a):
    from v27.__main__ import arguments as v27_arguments
    v27_arguments(a)
    a.add_argument("--v27-results", type=Path, default=Path("artifacts/v27/full"))
    a.add_argument("--v28-results", type=Path, default=Path("artifacts/v28/full"))
    a.add_argument("--results", type=Path, default=DEFAULT_DEST)


def check_dest(args):
    v28.check_dest(args)
    dest = args.results.resolve()
    q = args.v28_results.resolve()
    if dest == q or q in dest.parents or dest in q.parents:
        raise ValueError("V29 results overlap V28 results")


def check_fold_grid(folds, columns):
    if (len(folds) != 30 or set(zip(folds.split, folds.seed, folds.fold)) != EXPECTED
            or not np.isfinite(folds[list(columns)].to_numpy(float)).all()
            or not folds[list(columns)].apply(lambda c: c.between(0, 1)).all().all()):
        raise ValueError("Incomplete or invalid 30-fold grid")


def aligned_summary(dest, folds, columns):
    summary = folds.groupby("split")[list(columns)].mean()
    saved = pd.read_csv(dest / "summary.csv", index_col="split")
    if (not saved.index.equals(summary.index) or list(saved) != list(summary)
            or not np.allclose(saved.to_numpy(), summary.to_numpy(), rtol=0, atol=1e-12)):
        raise ValueError("Saved summary differs from folds")
    return summary


def check_manifest(dest, core, files):
    manifest = json.loads((dest / "manifest.json").read_text())
    hashes = manifest["result_hashes"]
    if (any(manifest.get(k) != v for k,v in core.items())
            or manifest["signature"] != prior.key_of(core)
            or set(hashes) != set(files)
            or any(search.digest(dest/k) != h for k,h in hashes.items())
            or type(manifest["draws"]) is not int or manifest["draws"] < MIN_DRAWS):
        raise ValueError("Changed or incomplete evaluation: " + str(dest))
    return manifest


def verify_v28(dest, core, exact):
    """Verify the rejected control without invoking its promotion-only builder."""
    manifest = check_manifest(dest, core, v28.FILES)
    decision = json.loads((dest/"choice.json").read_text())
    saved = pd.read_csv(dest/"folds.csv", converters={c:float for c in v28.COLUMNS})
    check_fold_grid(saved, v28.COLUMNS)
    aligned_summary(dest, saved, v28.COLUMNS)
    by = saved.set_index(search.KEYS)
    grid = v26.read_grid(dest/"oof.csv", v28.COLUMNS, [b for b,_ in exact])
    for b, f in exact:
        sc = v28.scores(f)
        v26.exact(sc, grid[b.key], "V28 control " + str(b.key))
        c = metrics.credits(b.i,b.j,sc)
        if (int(by.loc[b.key,"pairs"]) != len(c)
                or not np.allclose(c.mean(0), by.loc[b.key,list(v28.COLUMNS)].to_numpy(float),
                                   rtol=0, atol=1e-12)):
            raise ValueError("V28 control fold score differs")
    paired = pd.read_csv(dest/"paired.csv")
    fresh = v28.gate(saved, paired, manifest["draws"])
    if (decision.get("protocol") != v28.PROTOCOL or decision.get("mode") != "full"
            or decision.get("weights") != v28.WEIGHTS or decision.get("folds") != 30
            or decision.get("checks") != fresh["checks"]
            or decision.get("promote") != fresh["promote"] or fresh["promote"]):
        raise ValueError("Expected verified, non-promoted V28 control")
    return manifest


def load_inputs(args):
    p, exact, core28 = v28.load_inputs(args)
    old = verify_v28(args.v28_results, core28, exact)
    core = dict(protocol=PROTOCOL, weights=WEIGHTS, dk_control_weight=.10,
        min_gain=MIN_GAIN, min_wins=MIN_WINS, min_draws=MIN_DRAWS,
        require_positive_v28_gain=True, v27_signature=core28["v27_signature"],
        v28_signature=old["signature"],
        v28_manifest_sha256=search.digest(args.v28_results/"manifest.json"),
        v28_oof_sha256=search.digest(args.v28_results/"oof.csv"),
        exact_capture_hashes=core28["exact_capture_hashes"], code=code_hashes())
    return p, exact, core


def scores(f):
    sc = v28.scores(f)
    sc["dk_control"] = blend(sc.v27_primary, f[DK])
    sc["v29_primary"] = blend(sc.v27_primary, f[HAZARD])
    return sc.loc[:,list(COLUMNS)]


def gate(folds, paired, draws):
    check_fold_grid(folds, COLUMNS)
    delta = folds.assign(gain=folds.v29_primary-folds.v27_primary,
                         gain_v28=folds.v29_primary-folds.v28_primary)
    gain = delta.groupby("split").gain.mean()
    gain_v28 = delta.groupby("split").gain_v28.mean()
    seeds = delta.groupby(["split","seed"]).gain.mean()
    wins = delta.groupby("split").gain.agg(lambda s:int((s>0).sum()))
    lowers = {}
    if paired is not None:
        for s in search.SEEDS:
            r = paired.loc[paired.split.eq(s)&paired.baseline.eq("v27_primary")]
            if len(r)!=1:
                raise ValueError("Missing unique V27 paired comparison")
            r=r.iloc[0]
            if (not np.isfinite([r.gain,r.lower,r.upper,r.draws]).all()
                    or not np.isclose(r.gain,gain[s],rtol=0,atol=1e-12)
                    or int(r.wins)!=wins[s] or int(r.folds)!=15 or r.lower>r.upper
                    or r.draws>draws or r.draws!=int(r.draws)):
                raise ValueError("Invalid V29 paired comparison")
            if r.draws>=MIN_DRAWS:
                lowers[s]=float(r.lower)
    checks=dict(full_grid=True,material_gain=bool(gain.ge(MIN_GAIN).all()),
        seed_consistency=bool(seeds.gt(0).all()),fold_consistency=bool(wins.ge(MIN_WINS).all()),
        conditional_intervals=draws>=MIN_DRAWS and set(lowers)==set(search.SEEDS)
            and min(lowers.values(),default=-1)>0,
        improvement_over_v28=bool(gain_v28.gt(0).all()))
    return dict(protocol=PROTOCOL,mode="full",folds=len(folds),weights=WEIGHTS,
        promote=bool(all(checks.values())),checks=checks,gain=gain.to_dict(),
        gain_over_v28=gain_v28.to_dict(),
        wins={s:int(w) for s,w in wins.items()},conditional_lower=lowers,
        seed_gain={f"{s}/{n}":float(x) for (s,n),x in seeds.items()},
        note="Fixed hazard-only candidate on reused registry outcomes with exact trial routing. DK-only is diagnostic, not an alternate deployment candidate.")


def fold_results(p, exact, *, progress=True):
    rows,predictions,pair_rows,overlap,boot=[],[],[],[],{}
    for b,f in exact:
        start=perf_counter()
        if not f.index.equals(b.frame.index):
            raise ValueError("V29 exact fold IDs misaligned")
        sc=scores(f)
        c=metrics.credits(b.i,b.j,sc)
        pos=p.index.get_indexer(sc.index)
        if (pos<0).any(): raise ValueError("Unknown held-out patient")
        s,n,k=b.key;meta=dict(split=s,seed=n,fold=k)
        rows.append(dict(**meta,pairs=len(b.i),**dict(zip(COLUMNS,c.mean(0)))))
        predictions.append(sc.assign(**meta))
        boot.setdefault(s,[]).append((pos[b.i],pos[b.j],
            c[:,[COLUMNS.index(x) for x in BOOT_COLUMNS]]))
        base=c[:,COLUMNS.index("v27_primary")]
        r=sc.v27_primary.rank(pct=True).to_numpy(float)
        near=np.abs(r[b.i]-r[b.j])<=.05
        t=p.loc[sc.index,"PROGRESSDAY"].to_numpy(float)[b.i]
        masks=(("all",np.ones(len(b.i),bool)),("near",near),("other",~near),
               ("early",t<=365),("mid",(t>365)&(t<=730)),("late",t>730))
        for win,mask in masks:
            if not mask.any(): continue
            for candidate in COMPARATORS:
                credit=c[:,COLUMNS.index(candidate)]
                d=credit[mask]-base[mask]
                pair_rows.append(dict(**meta,window=win,candidate=candidate,pairs=int(mask.sum()),
                    share=float(mask.mean()),v27=float(base[mask].mean()),score=float(credit[mask].mean()),
                    gain=float(d.mean()),rescue=float(np.maximum(d,0).mean()),
                    damage=float(np.maximum(-d,0).mean())))
        # Exact credit changes from two equal-budget controls, not an oracle
        # and never used to condition a score on a labeled pair.
        h=c[:,COLUMNS.index("v29_primary")]-base
        d=c[:,COLUMNS.index("dk_control")]-base
        overlap.append(dict(**meta,pairs=len(base),
            hazard_rescue=float((h>0).mean()),dk_rescue=float((d>0).mean()),
            both_rescue=float(((h>0)&(d>0)).mean()),
            hazard_only_rescue=float(((h>0)&(d<=0)).mean()),
            dk_only_rescue=float(((d>0)&(h<=0)).mean()),
            hazard_rescue_dk_damage=float(((h>0)&(d<0)).mean()),
            dk_rescue_hazard_damage=float(((d>0)&(h<0)).mean()),
            hazard_dk_spearman=float(sc.hazard.corr(sc.dk,method="spearman"))))
        if progress:
            print("full",s,n,k,"cache","V27",round(base.mean(),6),
                "V28",round(c[:,COLUMNS.index("v28_primary")].mean(),6),
                "V29",round(c[:,-1].mean(),6),"gain",round((c[:,-1]-base).mean(),6),
                f"{perf_counter()-start:.1f}s",flush=True)
    return pd.DataFrame(rows),pd.concat(predictions),pd.DataFrame(pair_rows),pd.DataFrame(overlap),boot


def evaluate(p, exact, draws, dest):
    folds,oof,errors,overlap,boot=fold_results(p,exact)
    summary=folds.groupby("split")[list(COLUMNS)].mean()
    paired=bootstrap(p,boot,list(BOOT_COLUMNS),draws) if draws else None
    decision=gate(folds,paired,draws)
    folds.to_csv(dest/"folds.csv",index=False)
    oof.to_csv(dest/"oof.csv",index_label=ID)
    summary.to_csv(dest/"summary.csv")
    errors.to_csv(dest/"pair_errors.csv",index=False)
    errors.groupby(["split","window","candidate"]).agg(folds=("gain","size"),
        pairs=("pairs","sum"),mean_share=("share","mean"),v27=("v27","mean"),
        score=("score","mean"),gain=("gain","mean"),rescue=("rescue","mean"),
        damage=("damage","mean")).to_csv(dest/"pair_error_summary.csv")
    overlap.to_csv(dest/"head_overlap.csv",index=False)
    overlap.drop(columns=["seed","fold"]).groupby("split").mean().to_csv(dest/"head_overlap_summary.csv")
    if paired is not None: paired.to_csv(dest/"paired.csv",index=False)
    else: (dest/"paired.csv").unlink(missing_ok=True)
    print(summary.round(6).to_string(),flush=True)
    print(json.dumps(decision,indent=2),flush=True)
    return decision


def validate_result(dest,core,p,exact):
    manifest=check_manifest(dest,core,FILES)
    decision=json.loads((dest/"choice.json").read_text())
    saved=pd.read_csv(dest/"folds.csv",converters={c:float for c in COLUMNS})
    check_fold_grid(saved,COLUMNS)
    aligned_summary(dest,saved,COLUMNS)
    grid=v26.read_grid(dest/"oof.csv",COLUMNS,[b for b,_ in exact])
    folds,oof,_,_,boot=fold_results(p,exact,progress=False)
    reconstructed=folds.set_index(search.KEYS)
    by=saved.set_index(search.KEYS).loc[reconstructed.index]
    if (not np.array_equal(by.pairs,reconstructed.pairs)
            or not np.allclose(by[list(COLUMNS)],reconstructed[list(COLUMNS)],rtol=0,atol=1e-12)):
        raise ValueError("V29 fold score reconstruction differs")
    for key,frame in oof.groupby(search.KEYS,sort=False):
        v26.exact(frame[list(COLUMNS)],grid[key],"V29 "+str(key))
    paired=pd.read_csv(dest/"paired.csv")
    fresh=gate(saved,paired,manifest["draws"])
    if (decision.get("protocol")!=PROTOCOL or decision.get("mode")!="full"
            or decision.get("weights")!=WEIGHTS or decision.get("folds")!=30
            or fresh["checks"]!=decision.get("checks") or not decision.get("promote")
            or not fresh["promote"]):
        raise ValueError("V29 did not pass fixed promotion gate")
    with threadpool_limits(limits=1):
        rebuilt=bootstrap(p,boot,list(BOOT_COLUMNS),manifest["draws"])
    keys=["split","baseline"]
    a,b=paired.set_index(keys).sort_index(),rebuilt.set_index(keys).sort_index()
    nums=["gain","lower","upper","wins","folds","draws"]
    if (not a.index.is_unique or not b.index.is_unique or not a.index.equals(b.index)
            or not np.allclose(a[nums],b[nums],rtol=0,atol=1e-12)):
        raise ValueError("V29 paired bootstrap reconstruction differs")
    return manifest


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("mode",choices=("full",))
    arguments(a)
    a.add_argument("--draws",type=int,default=MIN_DRAWS)
    args=a.parse_args()
    if args.draws<MIN_DRAWS: a.error("V29 full requires at least 2000 paired draws")
    os.umask(0o077)
    check_dest(args)
    p,exact,core=load_inputs(args)
    print("Verified V27 exact captures and non-promoted V28 control; no new fits.",flush=True)
    dest=args.results;dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    for name in ("choice.json","manifest.json"): (dest/name).unlink(missing_ok=True)
    with threadpool_limits(limits=1):
        result=evaluate(p,exact,args.draws,dest)
    (dest/"choice.json").write_text(json.dumps(result,indent=2))
    manifest=dict(**core,signature=prior.key_of(core),draws=args.draws,
        result_hashes={k:search.digest(dest/k) for k in FILES})
    (dest/"manifest.json").write_text(json.dumps(manifest,indent=2))


if __name__=="__main__": main()
