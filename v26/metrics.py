"""Fold-local pair-credit, rescue/harm, and predeclared error strata."""
import numpy as np
import pandas as pd

OVERLAY=.20
MIN_PAIRS=100
MIN_FOLDS_PER_SEED=4
MIN_SHARE=.05
MIN_LOCAL_GAIN=.01
MIN_OVERALL_GAIN=.002
# Fixed observed-progression day windows, relative to the original time origin.
TIME_CUTS=(365,730)
MARGIN_CUTS=(.05,.15,.35)


def ranks(x):
    if not x.index.is_unique or x.index.hasnans or x.columns.has_duplicates or not np.isfinite(x.to_numpy(float)).all():
        raise ValueError("Invalid fold scores")
    if not x.apply(lambda s:s.between(0,1)).all().all():
        raise ValueError("Risk scores outside [0,1]")
    return x.rank(pct=True,method="average")


def credits(i,j,x):
    a=np.asarray(x,float)
    if not np.isfinite(a).all():
        raise ValueError("Invalid risk score")
    return (a[i]>a[j]).astype(float)+.5*(a[i]==a[j])


def overlay(base,head):
    if not base.index.equals(head.index):
        raise ValueError("Unmatched overlay IDs")
    z=ranks(pd.DataFrame({"base":base,"head":head}))
    return ((1-OVERLAY)*z["base"]+OVERLAY*z["head"]).round(12)


def clinical_groups(p,flags,x):
    if not p.index.equals(flags.index) or not p.index.equals(x.index):
        raise ValueError("Clinical group IDs misaligned")
    out={c:flags[c].astype(float) for c in ("monitored","surveys","therapy2")}
    if "STAGEINIT" in p:
        a=p.STAGEINIT
        out["initial_stage_iv"]=a.eq(8).astype(float).where(a.isin([0,1,2,3,4,5,6,7,8]))
    if "ECOG_last" in x:
        a=x.ECOG_last
        out["ecog_impaired"]=a.ge(1).astype(float).where(a.between(0,4))
    if "site_count" in x:
        a=x.site_count
        out["multi_met_sites"]=a.ge(2).astype(float).where(a.between(0,6))
    return pd.DataFrame(out,index=p.index)


def masks(p,groups,i,j,base):
    """All comparisons use the previously fitted fold ranking, never subgroup ranks."""
    if not p.index.equals(base.index) or not p.index.equals(groups.index):
        raise ValueError("Strata not aligned")
    t=p.PROGRESSDAY.to_numpy(float)[i]
    r=base.rank(pct=True).to_numpy(float)
    margin=np.abs(r[i]-r[j])
    result={"all":np.ones(len(i),bool)}
    tb=np.searchsorted(TIME_CUTS,t,side="left")
    for k,name in enumerate(("early_le365","mid_366_730","late_gt730")):
        result["time:"+name]=tb==k
    mb=np.searchsorted(MARGIN_CUTS,margin,side="left")
    for k,name in enumerate(("near_le05","low_05_15","mid_15_35","high_gt35")):
        result["margin:"+name]=mb==k
    for c in groups:
        a=groups[c].to_numpy(float)
        if not np.isin(a[np.isfinite(a)],[0,1]).all():
            raise ValueError("Expected binary or unknown group")
        q,z=a[i],a[j]
        known=np.isfinite(q)&np.isfinite(z)
        result[f"group:{c}:both0"]=known&(q==0)&(z==0)
        result[f"group:{c}:both1"]=known&(q==1)&(z==1)
        result[f"group:{c}:cross"]=known&(q!=z)
        result[f"group:{c}:unknown"]=~known
    return result


def pair_metrics(base,other):
    """Fractional credit handles exact ties; rescue - damage equals C-index gain."""
    base=np.asarray(base,float);other=np.asarray(other,float)
    if base.ndim!=1 or other.ndim!=2 or len(base)!=len(other) or not len(base):
        raise ValueError("Invalid pair-credit shapes")
    delta=other-base[:,None]
    rescue=np.maximum(delta,0).mean(0)
    damage=np.maximum(-delta,0).mean(0)
    wrong=(base==0)
    right=(base==1)
    exact_rescues=((other==1)&wrong[:,None]).sum(0)
    exact_damages=((other==0)&right[:,None]).sum(0)
    return dict(baseline=np.full(other.shape[1],base.mean()),score=other.mean(0),
                gain=delta.mean(0),rescue=rescue,damage=damage,
                available_deficit=np.full(other.shape[1],1-base.mean()),
                baseline_correct=np.full(other.shape[1],base.mean()),
                exact_rescues=exact_rescues,exact_damages=exact_damages,
                baseline_wrong=np.full(other.shape[1],wrong.sum()),
                baseline_right=np.full(other.shape[1],right.sum()))


def oracle(base,heads):
    """Label-aware non-transitive pair oracle; diagnostic upper bound, NOT a model."""
    top=np.maximum(base,heads.max(1))
    return dict(baseline=float(base.mean()),oracle_credit=float(top.mean()),
                oracle_gain=float((top-base).mean()),recoverable_error=float((top-base).sum()),
                baseline_deficit=float((1-base).sum()))


def overlap(base,heads,names):
    """Jaccard of exact wrong->correct pair rescue sets, not whole-cohort ranks."""
    rescued=((base[:,None]==0)&(heads==1)).astype(np.int64)
    inter=rescued.T@rescued
    count=rescued.sum(0)
    union=count[:,None]+count[None,:]-inter
    rows=[]
    for u,a in enumerate(names):
        for v,b in enumerate(names):
            if v>=u:
                rows.append(dict(head_a=a,head_b=b,intersection=int(inter[u,v]),union=int(union[u,v])))
    return rows


def summarize(fold):
    """Equal-fold means; pair counts are descriptive over repeated patients."""
    keys=["route","split","stratum","method","candidate"]
    def agg(g,keys):
        out=g.groupby(keys,sort=False,dropna=False).agg(
            folds=("gain","size"),pairs=("pairs","sum"),mean_share=("share","mean"),
            baseline=("baseline","mean"),score=("score","mean"),gain=("gain","mean"),
            rescue=("rescue","mean"),damage=("damage","mean"),
            wins=("gain",lambda s:int((s>0).sum())),
            exact_rescues=("exact_rescues","sum"),exact_damages=("exact_damages","sum"),
            baseline_wrong=("baseline_wrong","sum"),baseline_right=("baseline_right","sum")).reset_index()
        out["wrong_to_right_rate"]=out.exact_rescues/out.baseline_wrong.replace(0,np.nan)
        out["right_to_wrong_rate"]=out.exact_damages/out.baseline_right.replace(0,np.nan)
        return out
    return agg(fold,keys),agg(fold,[*keys[:2],"seed",*keys[2:]])


def opportunities(summary,seeds):
    """Exploratory signal screen; no selected model or inferred significance."""
    rows=[]
    a=summary.loc[summary.method.eq("overlay20")]
    for (route,stratum,c),g in a.groupby(["route","stratum","candidate"],sort=False):
        if set(g.split)!={"original","repeat"} or len(g)!=2:
            continue
        z=seeds.loc[seeds.route.eq(route)&seeds.stratum.eq(stratum)&
                    seeds.candidate.eq(c)&seeds.method.eq("overlay20")]
        support=(len(z)==6 and z[["split","seed"]].drop_duplicates().shape[0]==6 and
                 z.folds.ge(MIN_FOLDS_PER_SEED).all() and z.pairs.ge(500).all() and
                 g.mean_share.ge(MIN_SHARE).all())
        threshold=MIN_OVERALL_GAIN if stratum=="all" else MIN_LOCAL_GAIN
        gains=g.set_index("split").gain
        consistent=len(z)==6 and z.gain.gt(0).all()
        # Report narrow-margin and cross-domain patterns, but don't treat
        # pair-only strata as a patient-level routing rule.
        patient_group=stratum.startswith("group:") and stratum.endswith((":both0",":both1"))
        if stratum=="all":
            kind="global"
        elif patient_group:
            kind="within_clinical_group"
        else:
            kind="pair_diagnostic_only"
        signal=bool(support and consistent and gains.ge(threshold).all())
        rows.append(dict(route=route,stratum=stratum,candidate=c,kind=kind,
                         original=float(gains["original"]),repeat=float(gains["repeat"]),
                         worst_group_gain=float(gains.min()),mean_share=float(g.mean_share.mean()),
                         seeds_positive=int(z.gain.gt(0).sum()),supported=bool(support),
                         threshold=threshold,signal=signal))
    if not rows:
        return pd.DataFrame(columns=["route","stratum","candidate","kind","original","repeat",
            "worst_group_gain","mean_share","seeds_positive","supported","threshold","signal"])
    return pd.DataFrame(rows).sort_values(["signal","worst_group_gain","mean_share"],ascending=False)
