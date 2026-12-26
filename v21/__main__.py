"""V21 cache audit, true robustness refits and predeclared ensemble gate."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from v20.inference import COMPACT, weighted_ranks
from v20.search import digest, load_blocks, REFERENCE_SHA
from v20.report import bootstrap
from .panel import load_views, SCENARIOS, DOMAINS, source_files, ID
from .ranker import fit_models, blend, pairs, PRIMARY_WEIGHT, PAIR_CAP

DEFAULT_OOF = Path("artifacts/v19/full/oof.csv")
DEFAULT_CHOICE = Path("artifacts/v20/full/choice.json")
PROTOCOL = "v21_fixed_robust_registry_v1"


def fixed_v20(choice_file, oof, train):
    choice = json.loads(Path(choice_file).read_text())
    if (choice["protocol"]!="exploratory_cached_oof_v20" or choice["reference_sha"]!=REFERENCE_SHA
            or choice["oof_sha256"]!=digest(oof) or choice["train_sha256"]!=digest(train)):
        raise ValueError("V20 choice inputs changed")
    return choice["weights"]


def credits(i,j,frame):
    x = frame.to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError("Invalid prediction")
    a,b = x[i],x[j]
    return (a>b).astype(float)+.5*(a==b)


def controls(b, weights):
    return pd.DataFrame(dict(reference=b.frame.reference, registry=b.frame.registry,
                             compact=b.frame[COMPACT], probit=b.frame["only_V1_Exact_C3"],
                             blend_30=b.frame.blend_30, v20=weighted_ranks(b.frame,weights)),
                        index=b.frame.index)


def audit_cache(p, blocks, groups, weights, dest, v16_oof=None):
    # Same patient pairs; score frozen ranks, do not refit or rerank subgroups.
    rows = []
    old = None
    if v16_oof and Path(v16_oof).is_file():
        f = pd.read_csv(v16_oof,dtype={ID:str},converters={"sequence":float,"interaction":float})
        old = {k:x.set_index(ID) for k,x in f.groupby(["split","seed","fold"])}
        if set(old)!={b.key for b in blocks}:
            raise ValueError("V16/V19 fold grid differs")
    for b in blocks:
        frame = controls(b,weights)
        if old is not None:
            earlier = old[b.key]
            if not earlier.index.is_unique or set(earlier.index)!=set(b.frame.index):
                raise ValueError(f"V16/V19 patient sets differ: {b.key}")
            earlier = earlier.loc[b.frame.index]
            reg = (.5*earlier.sequence+.5*earlier.interaction).rank(pct=True)
            if not np.allclose(reg,b.frame.registry,atol=1e-12,rtol=0):
                raise ValueError(f"V18A registry recipe mismatch: {b.key}")
        i,j = b.i,b.j
        c = credits(i,j,frame)
        masks = {"all":np.ones(len(i),bool),"early_event":b.early,"late_event":~b.early}
        for name in groups:
            flag = groups.loc[frame.index,name].to_numpy(float)
            for value in (0,1):
                masks[f"{name}={value}"] = (flag[i]==value)&(flag[j]==value)
            masks[f"{name}:mixed"] = np.isfinite(flag[i])&np.isfinite(flag[j])&(flag[i]!=flag[j])
        for name, mask in masks.items():
            if mask.sum()<50:
                continue
            rows.append(dict(split=b.key[0],seed=b.key[1],fold=b.key[2],group=name,
                             pairs=int(mask.sum()),**dict(zip(frame,c[mask].mean(0)))))
    detail = pd.DataFrame(rows)
    detail.to_csv(dest/"audit_folds.csv",index=False)
    cols = list(frame.columns)
    summary = detail.groupby(["split","group"]).agg(folds=("fold","size"),mean_pairs=("pairs","mean"),
                                                      **{c:(c,"mean") for c in cols})
    summary["v20_gain"] = summary.v20-summary.reference
    summary.to_csv(dest/"audit_summary.csv")
    print("V16 registry parity:", "PASS" if old is not None else "not checked",flush=True)
    print(summary.round(5).to_string(),flush=True)
    return old is not None


def holdouts(proxy):
    for name in DOMAINS:
        for val in (False,True):
            mask = proxy[name].eq(val)
            if not mask.any() or mask.all():
                raise ValueError(f"Empty source or target for {name}={int(val)}")
            yield f"{name}={int(val)}",proxy.index[~mask],proxy.index[mask]


def fit_split(p, proxy, views, a, b, seed, cap=PAIR_CAP):
    return fit_models(p.loc[a],{k:f.loc[a] for k,f in views.items()},
                      {k:f.loc[b] for k,f in views.items()},proxy.loc[a],seed,cap)


def drift(normal, perturbed):
    """Absolute rank movement on the same patients; smaller means more stable."""
    if not normal.index.equals(perturbed.index):
        raise ValueError("Mismatched perturbation patients")
    diff = (normal.rank(pct=True)-perturbed.rank(pct=True)).abs().mean()
    return {name+"_rank_drift":float(value) for name,value in diff.items()}


def source_hashes(root):
    return {str(f.relative_to(root)):digest(f) for f in source_files(root,"train")}


def evaluate(p,proxy,views,blocks,weights,dest,mode,draws):
    if mode=="smoke":
        blocks = [next(b for b in blocks if b.key[0]==s) for s in ("original","repeat")]
    elif mode=="quick":
        blocks = [b for b in blocks if b.key[1] in (42,713)]
    detail, oof, bootstrap_blocks, diagnostics = [],[],{},[]
    for b in blocks:
        s,n,k = b.key
        ids = b.frame.index
        fit = p.index[~p.index.isin(ids)]
        pred, info = fit_split(p,proxy,views,fit,ids,n*100+k)
        meta = dict(split=s,seed=n,fold=k)
        diagnostics.append(dict(**meta,**info))
        for scenario in SCENARIOS:
            base = pred[scenario]
            c = credits(b.i,b.j,base)
            detail.append(dict(**meta,scenario=scenario,patients=len(ids),pairs=len(b.i),
                               pooled=c[:,0].mean(),robust=c[:,1].mean(),
                               **drift(pred["normal"],base)))
        # Only normal view has matched, unperturbed reference and V20 predictions.
        frame = controls(b,weights)[["reference","v20","registry","compact"]].copy()
        frame["pooled"] = pred["normal"].pooled.rank(pct=True)
        frame["robust"] = pred["normal"].robust.rank(pct=True)
        frame["primary"] = blend(frame.reference,pred["normal"].robust)
        c = credits(b.i,b.j,frame)
        pos = p.index.get_indexer(ids)
        bootstrap_blocks.setdefault(s,[]).append((pos[b.i],pos[b.j],c))
        oof.append(frame.assign(**meta))
        print(s,n,k,"reference",round(c[:,0].mean(),5),"robust",round(c[:,-2].mean(),5),
              "primary",round(c[:,-1].mean(),5),flush=True)
    full_oof = pd.concat(oof)
    full_oof.to_csv(dest/"oof.csv",index_label=ID)
    scores = pd.DataFrame(detail)
    scores["gain"] = scores.robust-scores.pooled
    scores.to_csv(dest/"stress_folds.csv",index=False)
    metrics = ["pooled","robust","gain","pooled_rank_drift","robust_rank_drift"]
    scores.groupby(["split","scenario"])[metrics].mean().to_csv(dest/"stress_summary.csv")
    (dest/"fit_diagnostics.json").write_text(json.dumps(diagnostics,indent=2))
    summary = pd.DataFrame({s:np.mean([c.mean(0) for _,_,c in entries],axis=0)
                            for s,entries in bootstrap_blocks.items()},index=frame.columns).T
    summary.index.name="split"
    summary.to_csv(dest/"summary.csv")
    if draws:
        bootstrap(p,bootstrap_blocks,list(frame.columns),draws).to_csv(dest/"paired.csv",index=False)

    # True domain exclusion: these fits have NEVER seen held-out proxy patients.
    rows = []
    if mode!="smoke":
        for num,(name,a,b) in enumerate(holdouts(proxy),1):
            pred,info = fit_split(p,proxy,views,a,b,21000+num)
            y = p.loc[b]
            i,j = pairs(y)
            for scenario in SCENARIOS:
                c = credits(i,j,pred[scenario])
                rows.append(dict(domain=name,scenario=scenario,fit_n=len(a),target_n=len(b),
                                 target_events=int(y.PROGRESS.sum()),pairs=len(i),
                                 pooled=c[:,0].mean(),robust=c[:,1].mean(),
                                 gain=c[:,1].mean()-c[:,0].mean(),
                                 **drift(pred["normal"],pred[scenario])))
            print("complete domain",name,len(a),len(b),flush=True)
        domains = pd.DataFrame(rows)
        domains.to_csv(dest/"domain_holdouts.csv",index=False)
        domain_means = domains.groupby("scenario")[metrics].mean()
        domain_means.to_csv(dest/"domain_summary.csv")
    else:
        domain_means = None
    primary_gain = summary.primary-summary.reference
    # Fixed gate, not tuned on public scores or the repeat split.
    worst_domain_gain = float(domain_means.gain.min()) if domain_means is not None else None
    promote = (mode=="full" and len(blocks)==30 and bool((primary_gain>0).all())
               and worst_domain_gain is not None and worst_domain_gain>=0)
    print(summary.round(6).to_string(),flush=True)
    if domain_means is not None:
        print("True proxy holdout means:\n",domain_means.round(6).to_string(),flush=True)
    return dict(promote=promote, primary_weight=PRIMARY_WEIGHT, primary_gain=primary_gain.to_dict(),
                worst_domain_scenario_gain=worst_domain_gain,folds=len(blocks))


def run(mode,root,oof,choice_file,dest,draws,v16_oof=None):
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    choice_path = dest/"choice.json"
    choice_path.unlink(missing_ok=True)
    p,proxy,audit,views = load_views(root,"train")
    labels,blocks = load_blocks(oof,root/"train.csv")
    if not p.index.equals(labels.index) or not p[labels.columns].equals(labels):
        raise ValueError("Cached labels differ from current training table")
    weights = fixed_v20(choice_file,oof,root/"train.csv")
    parity = audit_cache(p,blocks,audit,weights,dest,v16_oof)
    manifest = dict(protocol=PROTOCOL,mode=mode,folds=len(blocks),patients=len(p),
                    reference_sha=REFERENCE_SHA,v19_oof_sha256=digest(oof),
                    v20_choice_sha256=digest(choice_file),train_files=source_hashes(root),
                    code={f.name:digest(f) for f in sorted(Path(__file__).parent.glob("*.py"))},
                    v16_registry_parity=parity,draws=draws,primary_weight=PRIMARY_WEIGHT,
                    note="Proxy domains overlap; same cohort; not external validation or an estimate of trial score.")
    if mode!="audit":
        result = evaluate(p,proxy,views,blocks,weights,dest,mode,draws)
        tmp = choice_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(**result,protocol=PROTOCOL),indent=2))
        tmp.replace(choice_path)
        print("Promotion gate:",result,flush=True)
    (dest/"manifest.json").write_text(json.dumps(manifest,indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("audit","smoke","quick","full"))
    parser.add_argument("--root",type=Path,default=Path("data/raw"))
    parser.add_argument("--oof",type=Path,default=DEFAULT_OOF)
    parser.add_argument("--choice",type=Path,default=DEFAULT_CHOICE)
    parser.add_argument("--v16-oof",type=Path,default=Path("artifacts/v16/full/oof.csv"))
    parser.add_argument("--dest",type=Path)
    parser.add_argument("--draws",type=int)
    args = parser.parse_args()
    if args.draws is not None and args.draws<0:
        parser.error("--draws must be nonnegative")
    os.umask(0o077)
    run(args.mode,args.root,args.oof,args.choice,args.dest or Path("artifacts/v21")/args.mode,
        args.draws if args.draws is not None else (2000 if args.mode=="full" else 0),args.v16_oof)


if __name__=="__main__":
    main()
