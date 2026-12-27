"""V43: source-only reverse-KM censoring audit, no new survival-model fits."""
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
ROOT=Path("artifacts/v43")
PROTOCOL="v43_source_ipcw_diagnostic_v1"
LANDMARK=99
HORIZONS=(180,365,730,1095,1460)
PRIMARY_HORIZON=730
MIN_RISK=20
MIN_G=.20
MIN_PAIRS=100
MIN_EVENTS=20
MIN_COVERAGE=.95
MIN_EVENT_ESS_RATIO=.50
CAP=10.
SHIFT=.10
LEVERAGE=.90
NAMES=("v27_primary","v38_control","v39_primary","kernel_control")
CONFIG=dict(landmark=LANDMARK,horizons=HORIZONS,primary_horizon=PRIMARY_HORIZON,
    min_source_risk=MIN_RISK,min_source_g=MIN_G,min_pairs=MIN_PAIRS,min_earlier_events=MIN_EVENTS,
    min_pair_coverage=MIN_COVERAGE,min_event_ess_ratio=MIN_EVENT_ESS_RATIO,
    cap=CAP,domain_shift_threshold=SHIFT,median_pair_ess_leverage=LEVERAGE,
    ties="reverse_KM_remove_events_before_censoring; IPCW_strict_time_pairs_G_after")


def labels(p):
    t,e=audit.model.validate_labels(p)
    if not len(t):
        raise ValueError("Empty registry cohort")
    return t-LANDMARK,e


class ReverseKM:
    """Censoring KM: progression events removed before censoring at tied times."""
    def __init__(self,p):
        t,e=labels(p)
        self.time,inv=np.unique(t,return_inverse=True)
        count=np.bincount(inv,minlength=len(self.time))
        event=np.bincount(inv,weights=e,minlength=len(self.time))
        cens=count-event
        self.risk=np.cumsum(count[::-1])[::-1]
        risk_censor=self.risk-event
        frac=np.divide(cens,risk_censor,out=np.zeros(len(cens)),where=risk_censor>0)
        self.g=np.cumprod(1-frac)
        if not np.isfinite(self.g).all() or not ((self.g>=0)&(self.g<=1)).all():
            raise ValueError("Invalid reverse KM")

    def predict(self,t):
        t=np.asarray(t,float)
        if not np.isfinite(t).all() or (t<0).any():raise ValueError("Invalid evaluation time")
        # G(t) after jump; source risk at t before any removals.
        idx=np.searchsorted(self.time,t,side="right")
        risk_idx=np.searchsorted(self.time,t,side="left")
        g=np.r_[1.,self.g][idx]
        risk=np.r_[self.risk,0][risk_idx]
        return g,risk

    def median(self):
        idx=np.flatnonzero(self.g<=.5)
        return float(self.time[idx[0]]) if len(idx) else None


def ess(w):
    w=np.asarray(w,float)
    return float(w.sum()**2/(w@w)) if len(w) and (w@w)>0 else 0.


def followup_rows(p,flags):
    if not flags.index.equals(p.index) or not flags.isin([0,1,True,False]).all().all():
        raise ValueError("Invalid cohort flags")
    cohorts={"registry_all":p}
    for k in flags:
        for c in (0,1):
            cohorts[f"{k}={c}"]=p.loc[flags[k].eq(bool(c))]
    rows=[]
    for cohort,y in cohorts.items():
        t,e=labels(y)
        km=ReverseKM(y)
        for h in HORIZONS:
            g,risk=km.predict([h])
            rows.append(dict(cohort=cohort,horizon=h,n=len(y),events=int(e.sum()),
                censored=int((e==0).sum()),censored_fraction=float((e==0).mean()),
                observed_time_median=float(np.median(t)),reverse_km_median=km.median(),
                at_risk=int(risk[0]),g=float(g[0]),
                events_through_horizon=int(((t<=h)&(e==1)).sum()),
                censored_through_horizon=int(((t<=h)&(e==0)).sum())))
    f=pd.DataFrame(rows)
    shift=[]
    for k in flags:
        a=f[f.cohort.eq(k+"=0")].set_index("horizon")
        b=f[f.cohort.eq(k+"=1")].set_index("horizon")
        for h in HORIZONS:
            x,z=a.loc[h],b.loc[h]
            shift.append(dict(axis=k,horizon=h,n0=int(x.n),n1=int(z.n),
                g0=x.g,g1=z.g,g_delta=z.g-x.g,abs_g_delta=abs(z.g-x.g),
                risk0=int(x.at_risk),risk1=int(z.at_risk),
                supported=bool(min(x.at_risk,z.at_risk)>=MIN_RISK and min(x.g,z.g)>=MIN_G-1e-12),
                censor_fraction_delta=z.censored_fraction-x.censored_fraction))
    return f,pd.DataFrame(shift)


def job_rows(source,query,x,meta):
    """Query labels determine evaluation pairs only, never reverse-KM parameters."""
    if (len(source.index.intersection(query.index)) or not x.index.equals(query.index)
            or not set(NAMES).issubset(x)
            or not x[list(NAMES)].apply(lambda z:z.between(0,1)).all().all()):
        raise ValueError("Invalid disjoint fit/query or risk scores")
    km=ReverseKM(source)
    t,e=labels(query)
    # Exact Harrell pairs (including event/censor ties, for reference parity).
    i,j=base.search.pairs(query)
    c=np.column_stack([audit.metrics.credits(i,j,x[k]) for k in NAMES])
    rows=[]
    def scores(cc,w=None):
        if not len(cc):return {k:np.nan for k in NAMES}
        m=cc.mean(0) if w is None else np.average(cc,axis=0,weights=w)
        return dict(zip(NAMES,m))
    common=dict(**meta,fit_n=len(source),target_n=len(query))
    rows.append(dict(**common,horizon=0,metric="harrell_all",pairs=len(i),**scores(c)))
    # IPCW uses strictly ordered observed times only, to separate tie policy.
    strict=t[i]<t[j]
    g,risk=km.predict(t[i])
    diags=[]
    for h in HORIZONS:
        eligible=strict&(t[i]<=h)
        m=eligible&(risk>=MIN_RISK)&(g>=MIN_G-1e-12)
        n=int(m.sum());total=int(eligible.sum())
        w=1/np.maximum(g[m],MIN_G)**2
        wc=np.minimum(w,CAP)
        mass=np.bincount(i[m],weights=w,minlength=len(query))
        base_mass=np.bincount(i[m],minlength=len(query))
        ne=int((base_mass>0).sum())
        event_base=ess(base_mass)
        ratio=ess(mass)/event_base if event_base else 0.
        gc,rc=km.predict([h])
        coverage=n/total if total else 0.
        stable=bool(total>0 and n>=MIN_PAIRS and ne>=MIN_EVENTS
            and coverage>=MIN_COVERAGE and ratio>=MIN_EVENT_ESS_RATIO)
        diags.append(dict(**common,horizon=h,eligible_pairs=total,supported_pairs=n,
            coverage=coverage,earlier_events=ne,source_g_at_horizon=float(gc[0]),
            source_risk_at_horizon=int(rc[0]),source_g_min_supported=float(g[m].min()) if n else np.nan,
            weight_mean=float(w.mean()) if n else np.nan,
            weight_max=float(w.max()) if n else np.nan,
            cap_fraction=float((w>CAP).mean()) if n else np.nan,
            pair_ess=ess(w),pair_ess_fraction=ess(w)/n if n else 0.,
            capped_pair_ess_fraction=ess(wc)/n if n else 0.,
            event_ess=ess(mass),event_ess_unweighted=event_base,event_ess_ratio=ratio,
            max_event_mass=float(mass.max()/mass.sum()) if n else np.nan,stable=stable))
        for metric,mask,weights in (("strict_truncated",eligible,None),
             ("strict_supported",m,None),("ipcw_supported",m,w),("ipcw_cap10",m,wc)):
            rows.append(dict(**common,horizon=h,metric=metric,pairs=int(mask.sum()),
                **scores(c[mask],weights)))
    return rows,diags


def decision(shift,w):
    primary=w[w.horizon.eq(PRIMARY_HORIZON)]
    outer=primary[primary.scope.eq("outer")]
    dom=primary[primary.scope.eq("domain")]
    support=shift[shift.supported & shift.horizon.eq(PRIMARY_HORIZON)]
    maxshift=float(support.abs_g_delta.max()) if len(support) else None
    median_ess=float(outer.pair_ess_fraction.median()) if len(outer) else None
    checks=dict(full_grid=len(outer)==20 and len(dom)==6 and
        set(zip(outer.split,outer.seed,outer.fold))==base.expected("full")
        and set(dom.split)==base.DKEYS,
        primary_fold_support=len(outer)==20 and bool(outer.stable.all()),
        primary_domain_support=len(dom)==6 and bool(dom.stable.all()),
        domain_censor_shift=maxshift is not None and maxshift>=SHIFT,
        weighting_leverage=median_ess is not None and median_ess<=LEVERAGE)
    checks={k:bool(v) for k,v in checks.items()}
    return dict(protocol=PROTOCOL,diagnostic_only=True,promote=False,submission_ready=False,
        incumbent="V27",outer_folds=len(outer),domain_holdouts=len(dom),
        primary_horizon=PRIMARY_HORIZON,checks=checks,
        objective_experiment_ready=all(checks.values()),max_supported_domain_g_difference=maxshift,
        median_outer_pair_ess_fraction=median_ess,
        min_primary_coverage=float(primary.coverage.min()) if len(primary) else None,
        min_primary_event_ess_ratio=float(primary.event_ess_ratio.min()) if len(primary) else None,
        note="Censoring/follow-up descriptions, not a test of informative censoring or independent trial validation. "
        "Source-only marginal reverse-KM weights; supported pairs only, not an unrestricted Uno C-index. "
        "Fixed cap comparison is diagnostic, no outcome-driven metric or model selection. "
        "Two recovered domain references retain documented structural-missingness adapters. No new model fitted.")


def evaluate(p,flags,jobs,domains,grid,dgrid):
    follow,shift=followup_rows(p,flags)
    rows,diags=[],[]
    for scope,work,pred in (("outer",jobs,grid),("domain",domains,dgrid)):
        for k,a,v in work:
            meta=dict(scope=scope,split=k,seed=0,fold=0) if scope=="domain" else dict(scope=scope,**dict(zip(base.KEYS,k)))
            if len(a.intersection(v)) or set(a).union(v)!=set(p.index):
                raise ValueError("Invalid held-out cohort")
            r,d=job_rows(p.loc[a],p.loc[v],pred[k].loc[v],meta)
            rows.extend(r);diags.extend(d)
            print("audit",scope,*((k,) if scope=="domain" else k),"done",flush=True)
    f,w=pd.DataFrame(rows),pd.DataFrame(diags)
    f["v39_minus_v27"]=f.v39_primary-f.v27_primary
    f["kernel_minus_v27"]=f.kernel_control-f.v27_primary
    metrics=[*NAMES,"v39_minus_v27","kernel_minus_v27"]
    group=["scope","split","horizon","metric"]
    summary=f.groupby(group)[metrics].mean().join(f.groupby(group).v27_primary.count().rename("supported_folds")).reset_index()
    wsum=w.groupby(["scope","split","horizon"])[["coverage","pair_ess_fraction","capped_pair_ess_fraction",
         "event_ess_ratio","weight_max","cap_fraction","stable"]].mean().reset_index()
    # Same set of eligible pairs: isolate weighting from truncation/positivity.
    matched=f[f.metric.isin(["strict_supported","ipcw_supported","ipcw_cap10"])]
    k=["scope","split","seed","fold","horizon"]
    wide=matched.pivot(index=k,columns="metric",values=["v39_minus_v27","kernel_minus_v27"])
    diffs=pd.DataFrame(index=wide.index)
    for c in ("v39_minus_v27","kernel_minus_v27"):
        for m in ("ipcw_supported","ipcw_cap10"):
            diffs[c+"_"+m+"_change"]=wide[(c,m)]-wide[(c,"strict_supported")]
    diff=diffs.reset_index().groupby(["scope","split","horizon"]).mean(numeric_only=True).reset_index()
    diff=diff.drop(columns=["fold","seed"])
    ds=summary[summary.scope.eq("domain")].copy()
    d=decision(shift,w)
    reports={"followup.csv":follow,"domain_censor_shift.csv":shift,
        "weight_folds.csv":w,"weight_summary.csv":wsum,"metric_folds.csv":f,
        "metric_summary.csv":summary,"domain_metrics.csv":ds,"weighting_effect.csv":diff}
    print(shift[shift.horizon.eq(PRIMARY_HORIZON)].round(6).to_string(index=False),flush=True)
    print(summary[(summary.scope.eq("outer"))&(summary.horizon.eq(PRIMARY_HORIZON))].round(6).to_string(index=False),flush=True)
    print(json.dumps(d,indent=2),flush=True)
    return reports,d


def run(args):
    dest=args.dest.resolve()
    if ROOT.resolve() not in dest.parents:
        raise ValueError("V43 destination must be under artifacts/v43")
    for name,path in vars(args).items():
        if name=="dest" or not isinstance(path,Path):continue
        q=path.resolve()
        if q==dest or q in dest.parents or dest in q.parents:raise ValueError("V43 overlaps "+name)
    _,manifest,module,_=verified.verify_inputs(args)
    print("Verified all V39 captures; no survival-model refits.",flush=True)
    p=audit.engine.read_table(args.root/"train.csv").set_index(audit.ID)
    audit.model.validate_labels(p)
    _,flags,_=audit.model.panel.load(module,audit.engine,args.root,p)
    if base.prior.train_hashes(audit.engine,args.root)!=manifest["base_core"]["train_files"]:
        raise ValueError("Training data changed during verification")
    jobs=list(base.jobs(p,"full"));domains=list(base.prior.holdouts(flags))
    grid=audit.read_grid(args.results/"oof.csv",p,jobs)
    dgrid=audit.read_grid(args.results/"domain_oof.csv",p,domains,True)
    with threadpool_limits(limits=1):reports,d=evaluate(p,flags,jobs,domains,grid,dgrid)
    dest.mkdir(parents=True,exist_ok=True,mode=0o700)
    core=dict(protocol=PROTOCOL,config=CONFIG,v39_signature=manifest["signature"],
        v39_manifest_sha256=base.search.digest(args.results/"manifest.json"),
        train_hashes=manifest["base_core"]["train_files"],
        code={Path(__file__).name:base.search.digest(Path(__file__)),
              Path(audit.__file__).name:base.search.digest(Path(audit.__file__))})
    with tempfile.TemporaryDirectory(dir=dest,prefix=".v43_") as tmp:
        t=Path(tmp)
        for name,table in reports.items():table.to_csv(t/name,index=False)
        base.atomic_json(t/"choice.json",d)
        names=[*reports,"choice.json"]
        base.atomic_json(t/"manifest.json",dict(**core,signature=base.prior.key_of(core),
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
