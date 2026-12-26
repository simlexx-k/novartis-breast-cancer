"""Matched V19 registry experiments. No hidden trial outcome is available."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from features import ID, read_table
from peak_reference import parse_reference, SOURCE_SHA
from trio_experiment import folds
from v15_report import credits, bootstrap
from v16_experiment import fingerprint
from v17 import history_for
from v17_compare import load_blocks
from v19_inference import GRID, blend
from v19_capture import combine
from v19_replay import replay, ROOT
from v19_time import estimate, panel

DEST = Path("artifacts/v19")


# Successful replays from 504d99a used identical scoring. Recompute that
# cache key with current data, versions and all unaffected source files.
PRIOR_CODE = {
    "v16_experiment.py": "725b10cd7c79278a589669b25b31ad0521361c39860d34ee49c4874c419a8dae",
    "v19.py": "a0f7442f3db53b0570462a517333ea2b0220da13df619bd9e79166291b57668d",
    "v19_capture.py": "6fd2b5d872cae2e976c70ca9ad53b171d08683d3d38edf1f02720ecf6262f2f5",
    "test_v19.py": "81e64709dc5877f3f9a7615614aa99d81e23ffa460edf38c2bbb203169e0e681",
}


def replay_cache(root, parent, signature):
    current = parent / fingerprint(root, signature)

    reviewed = [PRIOR_CODE]

    manifest = DEST / "provenance/pre_compact_fix.json"

    if manifest.is_file():
        state = json.loads(manifest.read_text())

        if state["signature"] == signature:
            reconstructed = fingerprint(
                root,
                signature,
                prior_code=state["code"],
            )

            if reconstructed == state["fingerprint"]:
                reviewed.append(state["code"])
            else:
                print(
                    "Skipping incompatible historical cache",
                    flush=True,
                )

    for code in reviewed:
        legacy = parent / fingerprint(
            root,
            signature,
            prior_code=code,
        )

        if not legacy.is_dir() or legacy == current:
            continue

        current.mkdir(
            mode=0o700,
            parents=True,
            exist_ok=True,
        )

        for src in sorted(legacy.glob("*.csv")):
            target = current / src.name

            if target.exists() or len(src.stem) != 64:
                continue

            tmp = target.with_suffix(".import")
            shutil.copyfile(src, tmp)
            tmp.replace(target)

            print(
                "Imported previous fold",
                src.stem[:12],
                flush=True,
            )

    return current


def evaluate_terms(terms, weights, old):
    if not terms.index.equals(old.index) or not combine(terms,weights).equals(terms.reference):
        raise ValueError("Reference mismatch")
    result = pd.DataFrame({"reference":terms.reference,"registry":(.5*old.sequence+.5*old.interaction).rank(pct=True)})
    for k in weights:
        result["omit_"+k] = combine(terms,weights,k)
        result["only_"+k] = terms[k]
    for w in GRID:
        result[f"blend_{w}"] = blend(result.reference,result.registry,w)
    return result


def choose(original):
    # One fixed choice before inspecting reshuffled metrics. Prefer less on ties.
    return max(GRID,key=lambda w:original[f"blend_{w}"])


def report(p, blocks, dest, time_only, draws=2000):
    dest.mkdir(parents=True,exist_ok=True)
    rows, saved, groups = [],[],{}
    for (s,n,k),f in blocks:
        meta = dict(split=s,seed=n,fold=k)
        y = p.loc[f.index]
        i,_,c = credits(y,f,list(f))
        masks = {"all":np.ones(len(i),bool),"early":y.PROGRESSDAY.to_numpy()[i]<=365}
        masks["late"] = ~masks["early"]
        for label,mask in masks.items():
            if mask.any():
                rows.append(dict(**meta,window=label,pairs=int(mask.sum()),**dict(zip(f,c[mask].mean(0)))))
        saved.append(f.assign(**meta))
        groups.setdefault(s,[]).append(f)
    pd.concat(saved).to_csv(dest/"oof.csv",index_label=ID)
    detail = pd.DataFrame(rows)
    detail.to_csv(dest/"folds.csv",index=False)
    summary = detail.loc[detail.window.eq("all")].groupby("split")[list(f)].mean()
    summary.to_csv(dest/"summary.csv")
    print(summary.T.to_string())
    windows = detail.groupby(["split","window"])[list(f)].mean()
    if time_only:
        windows["dynamic_gain"] = windows.dynamic - windows.static
        cols = ["static","dynamic","probit","registry"]
    else:
        effects = {k[5:]:windows.reference-windows[k] for k in f if k.startswith("omit_")}
        pd.DataFrame(effects).to_csv(dest/"ablation.csv")
        w = choose(summary.loc["original"])
        cols = ["reference","registry",f"blend_{w}"]+[k for k in f if k.startswith("omit_")]
        print("Original split selected registry percent:",w)
        (dest/"choice.json").write_text(json.dumps(dict(percent=w,source=SOURCE_SHA,folds=len(saved))))
        windows["blend_gain"] = windows[f"blend_{w}"] - windows.reference
    windows.to_csv(dest/"windows.csv")
    print(windows.iloc[:,-1].to_string())
    if draws:
        ci = pd.concat([bootstrap(p,frames,draws,cols).assign(split=s) for s,frames in groups.items()])
        ci.to_csv(dest/"paired.csv",index=False)
        print(ci.loc[ci.baseline.eq(cols[0])].to_string(index=False))


def run(mode):
    p = read_table(ROOT/"train.csv").set_index(ID)
    if not p.index.is_unique or not p.STUDYTYPE.eq(2).all() or not p.PROGRESS.isin([0,1]).all() or not p.PROGRESSDAY.gt(99).all():
        raise ValueError("Expected day-99 registry patients")
    jobs = list(folds(p))
    previous = dict(load_blocks(Path("artifacts/v16/full/oof.csv"),p,jobs))
    if mode=="time":
        x = panel(p,history_for(ROOT,"train",p),read_table(ROOT/"train/ECOG.csv"))
    else:
        weights = parse_reference()[1]["W_T2"]
        from xgboost import __version__ as xgb_version
        cache = replay_cache(ROOT,DEST/"cache",SOURCE_SHA+xgb_version)
        if mode=="smoke":
            jobs = jobs[:1]
        elif mode=="quick":
            jobs = jobs[:5]
    blocks = []
    for s,n,k,a,b in jobs:
        old = previous[s,n,k]
        print(mode,s,n,k,flush=True)
        if mode=="time":
            f = pd.DataFrame(index=old.index)
            for dynamic,label in [(False,"static"),(True,"dynamic")]:
                f[label] = estimate(p.iloc[a],x.iloc[a],x.iloc[b],dynamic)
            f["probit"] = old.probit
            f["registry"] = .5*(old.sequence+old.interaction)
        else:
            terms = replay(p.index[a],p.index[b],cache,weights)
            f = evaluate_terms(terms,weights,old)
        blocks.append(((s,n,k),f))
    report(p,blocks,DEST/mode,mode=="time",0 if mode=="smoke" else 2000)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["time","smoke","quick","full"])
    run(parser.parse_args().mode)
