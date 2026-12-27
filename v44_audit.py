"""V44: diagnostic of proxy aggregation and rank normalization, no new fits.

The repository documents an equal within-STUDYTYPE C-index average. The
official page was not independently readable. Nothing here changes actual
study routing or assumes cross-study ordering affects the official metric.
"""
import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import v40_audit as audit

base,verified=audit.base,audit.verified
ROOT=Path("artifacts/v44")
PROTOCOL="v44_proxy_aggregation_audit_v1"
HEADS=("v27_primary","v38_control","v39_primary","kernel_control")
AXES=tuple(audit.panel.DOMAINS)
RANDOM="random_control"
MIN_GROUP=15
MIN_PAIRS=100
MIXES=(.25,.5,.75)
RANDOM_SEED=4401
METRIC_STATUS="repository_documented_equal_within_study_average_official_not_independently_read"
CONFIG=dict(axes=AXES,random_control=RANDOM,random_seed=RANDOM_SEED,
    min_group=MIN_GROUP,min_pairs=MIN_PAIRS,mixtures=MIXES,metric_status=METRIC_STATUS,
    heads=HEADS,normalization="within_proxy_group_percentile_rank_average_ties")


def random_partition(index):
    """Fixed deterministic balanced control, independent of outcomes and scores."""
    if not index.is_unique or index.hasnans:raise ValueError("Invalid patient index")
    # Sorting identifiers makes assignment invariant to row reordering.
    ordered=index.sort_values()
    rng=np.random.default_rng(RANDOM_SEED)
    pos=rng.permutation(len(ordered))
    z=np.zeros(len(ordered),bool);z[pos[:len(pos)//2]]=True
    return pd.Series(z,index=ordered).loc[index]


def check_inputs(p,flags,x):
    audit.model.validate_labels(p)
    if (not p.index.equals(flags.index) or not x.index.equals(p.index)
        or tuple(flags)!=AXES or not flags.isin([0,1,True,False]).all().all()
        or not set(HEADS).issubset(x) or not x[list(HEADS)].apply(lambda z:z.between(0,1)).all().all()):
        raise ValueError("Invalid audit cohort or scores")


def normalize(x,group):
    """Strict order preserving within each group, including tied scores."""
    if len(x)!=len(group) or not x.index.equals(group.index):
        raise ValueError("Misaligned normalization")
    return x.groupby(group,sort=False).rank(method="average",pct=True)


def pair_partition(i,j,g):
    a,b=g[i],g[j]
    return dict(all=np.ones(len(i),bool),within0=~a&~b,within1=a&b,
                cross01=~a&b,cross10=a&~b,within=a==b,cross=a!=b)


def ess(w):
    return float(w.sum()**2/(w@w))


def score_job(p,flags,x,meta):
    check_inputs(p,flags,x)
    i,j=base.search.pairs(p)
    raw=np.column_stack([audit.metrics.credits(i,j,x[h]) for h in HEADS])
    groups=flags.astype(bool).copy()
    groups[RANDOM]=random_partition(p.index)
    rows,aggs,mixes,support=[],[],[],[]
    for axis in groups:
        group=groups[axis];g=group.to_numpy(bool);n1=int(g.sum());n0=len(g)-n1
        m=pair_partition(i,j,g)
        counts={k:int(z.sum()) for k,z in m.items()}
        if sum(counts[k] for k in ("within0","within1","cross01","cross10"))!=len(i):
            raise AssertionError("Invalid pair partition")
        ok=min(n0,n1)>=MIN_GROUP and min(counts[k] for k in ("within0","within1","cross"))>=MIN_PAIRS
        row=dict(**meta,axis=axis,n0=n0,n1=n1,pairs=len(i),cross_pairs=counts["cross"],
                 cross_fraction=counts["cross"]/len(i),within0_pairs=counts["within0"],
                 within1_pairs=counts["within1"],supported=bool(ok))
        support.append(row)
        norm=normalize(x[list(HEADS)],group)
        new=np.column_stack([audit.metrics.credits(i,j,norm[h]) for h in HEADS])
        # Monotonicity is an invariant, not a criterion for leaderboard selection.
        if not np.array_equal(raw[m["within"]],new[m["within"]]):
            raise AssertionError("Within-group pair order/tie changed")
        for k,mask in m.items():
            npairs=counts[k]
            for col,name in enumerate(HEADS):
                a=float(raw[mask,col].mean()) if npairs else np.nan
                b=float(new[mask,col].mean()) if npairs else np.nan
                rows.append(dict(**meta,axis=axis,model=name,stratum=k,pairs=npairs,
                    share=npairs/len(i),supported=npairs>=MIN_PAIRS,pooled=a,normalized=b,
                    gain=b-a,changed_fraction=float((raw[mask,col]!=new[mask,col]).mean()) if npairs else np.nan))
        if not ok:
            # E.g. the axis held constant in its own domain holdout.
            continue
        pool=raw.mean(0);local=new.mean(0)
        c0,c1=(raw[m[k]].mean(0) for k in ("within0","within1"))
        macro=.5*(c0+c1)
        cross=raw[m["cross"]].mean(0);cross_local=new[m["cross"]].mean(0)
        cross_change=cross_local-cross
        if not np.allclose(local-pool,cross_change*row["cross_fraction"],atol=1e-12,rtol=0):
            raise AssertionError("All normalization effect must arise on cross pairs")
        for col,name in enumerate(HEADS):
            aggs.append(dict(**meta,axis=axis,model=name,pooled=pool[col],
                normalized_pooled=local[col],macro=macro[col],normalized_macro=macro[col],
                within_weighted=raw[m["within"],col].mean(),cross=cross[col],
                normalized_cross=cross_local[col],normalization_gain=local[col]-pool[col],
                macro_minus_pooled=macro[col]-pool[col],
                pooled_gain_over_v27=pool[col]-pool[0],
                normalized_gain_over_v27=local[col]-local[0],
                macro_gain_over_v27=macro[col]-macro[0]))
        # Reweight fixed observed pair credits to hypothetical mixtures. These
        # are not resampled cohorts or reranked test predictions.
        prev=n1/len(g)
        for target in MIXES:
            weight=np.where(g,target/prev,(1-target)/(1-prev))
            w=weight[i]*weight[j]
            a=np.average(raw,axis=0,weights=w)
            b=np.average(new,axis=0,weights=w)
            for col,name in enumerate(HEADS):
                mixes.append(dict(**meta,axis=axis,target_group1=target,observed_group1=prev,
                    weighted_cross_share=float(w[m["cross"]].sum()/w.sum()),
                    pair_ess_fraction=ess(w)/len(w),model=name,pooled=a[col],
                    normalized=b[col],macro=macro[col],pooled_gain_over_v27=a[col]-a[0],
                    normalized_gain_over_v27=b[col]-b[0],macro_gain_over_v27=macro[col]-macro[0]))
    return rows,aggs,mixes,support


def summarize(pairs,aggs,mixes,support,jobs,domains):
    # Unsupported strata remain in fold detail but do not enter means.
    keys=["scope","split","axis","model","stratum"]
    z=pairs[pairs.supported]
    # Explicit reductions avoid pandas versions where list-like aggregation
    # looks up GroupBy.axis and collides with the grouping column "axis".
    zp=z.groupby(keys)
    ps=zp[["share","pooled","normalized","gain","changed_fraction"]].mean().join(
        zp.size().rename("supported_folds")).join(zp.pairs.sum().rename("pairs")).reset_index()
    keys=["scope","split","axis","model"]
    vals=["pooled","normalized_pooled","macro","normalized_macro","within_weighted","cross","normalized_cross",
        "normalization_gain","macro_minus_pooled","pooled_gain_over_v27","normalized_gain_over_v27","macro_gain_over_v27"]
    agg=aggs.groupby(keys)[vals].mean().join(aggs.groupby(keys).size().rename("supported_folds")).reset_index()
    keys=["scope","split","axis","target_group1","model"]
    vals=["observed_group1","weighted_cross_share","pair_ess_fraction","pooled","normalized","macro",
          "pooled_gain_over_v27","normalized_gain_over_v27","macro_gain_over_v27"]
    ms=mixes.groupby(keys)[vals].mean().join(mixes.groupby(keys).size().rename("supported_folds")).reset_index()
    # Range across prespecified mixture scenarios, based on matched folds.
    cm=ms[(ms.scope=="outer")&ms.axis.isin(AXES)&ms.model.ne("v27_primary")]
    # Rename the grouping key internally and use separate reductions as
    # pandas 3.x can resolve "axis" to a selected column in .agg([...]).
    cols=["pooled_gain_over_v27","normalized_gain_over_v27"]
    cg=cm.rename(columns={"axis":"proxy_axis"}).groupby(["split","proxy_axis","model"])[cols]
    ranges=cg.min().add_suffix("_min").join(cg.max().add_suffix("_max"))
    ranges=ranges.reset_index().rename(columns={"proxy_axis":"axis"})
    ranges=ranges[["split","axis","model","pooled_gain_over_v27_min","pooled_gain_over_v27_max",
                   "normalized_gain_over_v27_min","normalized_gain_over_v27_max"]]
    ranges["pooled_sign_change"]=ranges.pooled_gain_over_v27_min*ranges.pooled_gain_over_v27_max<0
    ranges["normalized_sign_change"]=ranges.normalized_gain_over_v27_min*ranges.normalized_gain_over_v27_max<0
    # Descriptive changes in signs of candidate-minus-V27 gain, not a search
    # for new validation weights or evidence of trial performance.
    real=agg[(agg.scope=="outer")&agg.axis.isin(AXES)&agg.model.ne("v27_primary")]
    reversals=real[(real.pooled_gain_over_v27*real.macro_gain_over_v27)<0]
    norm_reversals=real[(real.pooled_gain_over_v27*real.normalized_gain_over_v27)<0]
    ss=support[(support.scope=="outer")&support.axis.isin(AXES)]
    d=dict(protocol=PROTOCOL,diagnostic_only=True,promote=False,submission_ready=False,
        incumbent="V27",competition_metric_status=METRIC_STATUS,outer_folds=len(jobs),domain_holdouts=len(domains),
        within_group_order_invariant=True,
        outer_real_axis_supported=int(ss.supported.sum()),outer_real_axis_cases=len(ss),
        mean_outer_cross_pair_fraction=ss.groupby(["split","axis"]).cross_fraction.mean().reset_index().to_dict("records"),
        macro_gain_sign_reversals_vs_v27=reversals[["split","axis","model","supported_folds","pooled_gain_over_v27","macro_gain_over_v27"]].to_dict("records"),
        normalization_gain_sign_reversals_vs_v27=norm_reversals[["split","axis","model","supported_folds","pooled_gain_over_v27","normalized_gain_over_v27"]].to_dict("records"),
        mixture_pooled_gain_sign_changes=int(ranges.pooled_sign_change.sum()),
        mixture_normalized_gain_sign_changes=int(ranges.normalized_sign_change.sum()),
        note="If the documented within-study average is correct, monotone normalization across actual "
        "studies cannot change official concordance. Proxy flags are NOT STUDYTYPE; artificial within-domain "
        "ranking may alter within-registry cross-domain order. Reweighted observed pairs simulate mixture "
        "sensitivity, not trial labels or reranked new cohorts. Reused registry outcomes and two adapted "
        "V39 survey-domain comparators; no target data, model selection, new fits, or submission.")
    return ps,agg,ms,ranges,d


def evaluate(p,flags,jobs,domains,grid,dgrid):
    if (len(jobs)!=20 or {k for k,_,_ in jobs}!=base.expected("full")
            or len(domains)!=6 or {k for k,_,_ in domains}!=base.DKEYS):
        raise ValueError("Incomplete verified V44 audit grid")
    rows,aggs,mixes,support=[],[],[],[]
    for scope,work,cached in (("outer",jobs,grid),("domain",domains,dgrid)):
        for k,a,v in work:
            if len(a.intersection(v)) or set(a).union(v)!=set(p.index):raise ValueError("Invalid held-out cohort")
            meta=dict(scope=scope,split=k,seed=0,fold=0) if scope=="domain" else dict(scope=scope,**dict(zip(base.KEYS,k)))
            r,b,c,s=score_job(p.loc[v],flags.loc[v],cached[k].loc[v],meta)
            rows.extend(r);aggs.extend(b);mixes.extend(c);support.extend(s)
            print("audit",scope,*((k,) if scope=="domain" else k),"done",flush=True)
    pairs,agg,mix,sup=map(pd.DataFrame,(rows,aggs,mixes,support))
    ps,summary,ms,ranges,d=summarize(pairs,agg,mix,sup,jobs,domains)
    report=dict(pair_folds=pairs,pair_summary=ps,aggregation_folds=agg,aggregation_summary=summary,
                composition_folds=mix,composition_summary=ms,composition_ranges=ranges,support=sup)
    print(summary[(summary.scope.eq("outer"))&summary.model.isin(["v27_primary","v39_primary"])].round(6).to_string(index=False),flush=True)
    print(json.dumps(d,indent=2),flush=True)
    return {k+".csv":x for k,x in report.items()},d


def run(args):
    dest=args.dest.resolve()
    if ROOT.resolve() not in dest.parents:raise ValueError("V44 output must be under artifacts/v44")
    for name,path in vars(args).items():
        if name=="dest" or not isinstance(path,Path):continue
        q=path.resolve()
        if q==dest or q in dest.parents or dest in q.parents:raise ValueError("V44 output overlaps "+name)
    _,manifest,module,_=verified.verify_inputs(args)
    print("Verified V39 recovered captures and reports; no survival refits.",flush=True)
    p=audit.engine.read_table(args.root/"train.csv").set_index(audit.ID)
    audit.model.validate_labels(p)
    _,flags,_=audit.model.panel.load(module,audit.engine,args.root,p)
    if base.prior.train_hashes(audit.engine,args.root)!=manifest["base_core"]["train_files"]:
        raise ValueError("Training data changed during verification")
    jobs=list(base.jobs(p,"full"));domains=list(base.prior.holdouts(flags))
    grid=audit.read_grid(args.results/"oof.csv",p,jobs)
    dgrid=audit.read_grid(args.results/"domain_oof.csv",p,domains,True)
    with threadpool_limits(limits=1):reports,d=evaluate(p,flags,jobs,domains,grid,dgrid)
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    inputs=dict(protocol=PROTOCOL,config=CONFIG,v39_signature=manifest["signature"],
                v39_manifest_sha256=base.search.digest(args.results/"manifest.json"),
                train_hashes=manifest["base_core"]["train_files"],
                code={q.name:base.search.digest(q) for q in (Path(__file__),Path(audit.__file__))})
    with tempfile.TemporaryDirectory(dir=dest,prefix=".v44_") as tmp:
        t=Path(tmp)
        for name,table in reports.items():table.to_csv(t/name,index=False)
        base.atomic_json(t/"choice.json",d)
        names=[*reports,"choice.json"]
        base.atomic_json(t/"manifest.json",dict(**inputs,signature=base.prior.key_of(inputs),
            result_hashes={n:base.search.digest(t/n) for n in names}))
        (dest/"manifest.json").unlink(missing_ok=True)
        for name in (*names,"manifest.json"):(t/name).replace(dest/name)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    base.v28.arguments(p);p.set_defaults(results=verified.RESULTS)
    p.add_argument("--cache",type=Path,default=base.ROOT/"cache")
    p.add_argument("--dest",type=Path,default=ROOT/"audit")
    args=p.parse_args();os.umask(0o077);run(args)


if __name__=="__main__":main()
