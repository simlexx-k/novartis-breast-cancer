"""Pinned public compact PFN and a standardized shared clinical view."""
from pathlib import Path
from types import ModuleType
import ast
import hashlib

import numpy as np
import pandas as pd

ID="USUBJID"
TARGETS=("PROGRESSDAY","PROGRESS")
REFERENCE_SHA="55f7080552a5456a5caa34f98965b12a639111120afe7265b9de464b0c41e5e1"
WIDE_SHA="fbfd22a3b6ee82f4ab110aee21678e3abcc0fd5cde8ae47a6b42b221f0a542d0"
DOMAINS=("monitored","surveys","therapy2")
CODES=("AGEGROUP","MENOSTAT","STAGEINIT","STAGEBSL","HISTGRAD","META","LOC",
       "RECSTATUS1","RECSTATUS2","RECSTATUS3")
SITES=tuple(f"METALOC{i}" for i in range(1,7))


def wide_source(source):
    if hashlib.sha256(source.encode()).hexdigest()!=REFERENCE_SHA:
        raise ValueError("Expected pinned V13 version 1 source")
    tree=ast.parse(source)
    modules=[]
    for n in tree.body:
        if (isinstance(n,ast.For) and isinstance(n.iter,ast.Call)
                and isinstance(n.iter.func,ast.Attribute) and n.iter.func.attr=="items"):
            try:
                value=ast.literal_eval(n.iter.func.value)
            except (ValueError,TypeError,SyntaxError):
                continue
            if isinstance(value,dict) and "public_wide.py" in value:
                modules.append(value)
    if len(modules)!=1:
        raise ValueError("Unexpected V13 module layout")
    body=modules[0]["public_wide.py"]
    if hashlib.sha256(body.encode()).hexdigest()!=WIDE_SHA:
        raise ValueError("Unexpected compact feature source")
    return body


def wide_module(body):
    # Same loader pattern as peak_reference.load_wide.
    if hashlib.sha256(body.encode()).hexdigest()!=WIDE_SHA:
        raise ValueError("Unreviewed public wide module")
    module=ModuleType("v23_public_wide")
    exec(compile(body,"public_wide.py","exec"),module.__dict__)
    return module


def source_files(engine,root,split):
    root=Path(root)
    return [root/f"{split}.csv",*(root/split/f"{k}.csv" for k in (*engine.VISITS,*engine.HISTORY))]


def scheduled(table,day):
    """At most one observed day per window; retain same-day replicate readings."""
    r=table.dropna(subset=[day]).copy()
    if r.empty:
        return r
    # Explicit windows bounded by the day-99 landmark.
    r["_window"]=np.searchsorted([14,56],r[day],side="left")
    r["_distance"]=abs(r[day]-np.array([0,28,84])[r["_window"]])
    nearest=(r.sort_values(["_distance",day],kind="stable").drop_duplicates([ID,"_window"])[[ID,day]])
    return table.merge(nearest,on=[ID,day],how="inner",validate="many_to_one")


def stable_panel(engine,p,tabs):
    x=p.reindex(columns=CODES).copy()
    x=x.mask(x.isin([97,98,99]))
    sites=p.reindex(columns=SITES)
    sites=sites.where(sites.isin([0,1]))
    x=x.join(sites)
    x["site_count"]=sites.sum(axis=1,min_count=len(SITES))
    x["diagnosis_log_days"]=np.log1p((-p.STAGEINITDAY).clip(lower=0))
    # Scheduled ECOG and vitals. No survey, ECG, therapy code, visit
    # frequency or exact visit timing enters this representation.
    visit_cols={"VS":["bmi","weight_pct","pulse_pressure","HRTRATE_mean","HRTRATE_change",
                      "SYSBP_mean","DIABP_mean","WEIGHT_last"],
                "ECOG":["ECOG_first","ECOG_last","ECOG_worst","ECOG_change"]}
    for name,cols in visit_cols.items():
        day,_=engine.VISITS[name]
        f=engine.visit_features(name,scheduled(tabs[name],day)).reindex(index=p.index,columns=cols)
        x=x.join(f)
    for name,cols in {"PriorMED":["PriorMED_count","PTMEDREAS_1","PTMEDBRESP_4",
                                *[f"PTMEDNAM_{i}" for i in range(1,7)]],
                      "PriorRAD":["PriorRAD_count","RADIOLOC_3"],
                      "PriorSUR":["PriorSUR_count","SURGERYRESIDIS_1"]}.items():
        f=engine.prior_features(name,tabs[name]).reindex(p.index)
        x=x.join(f.reindex(columns=cols).fillna(0))
        x[name+"_recency"]=np.log1p((-f[name+"_start_max"]).clip(lower=0))
    return x.astype(float).replace([np.inf,-np.inf],np.nan)


def load(engine,wide,root,split):
    root=Path(root)
    base=engine.read_table(root/f"{split}.csv")
    p=base.set_index(ID)
    if (p.empty or p.index.hasnans or not p.index.is_unique or not p.STUDYTYPE.isin([1,2]).all()):
        raise ValueError("Invalid patient cohort")
    if split=="train":
        if (not p.STUDYTYPE.eq(2).all() or not p.PROGRESS.isin([0,1]).all()
                or not np.isfinite(p.PROGRESSDAY).all() or not p.PROGRESSDAY.gt(99).all()):
            raise ValueError("Expected labeled registry day-99 cohort")
    elif set(TARGETS).intersection(p):
        raise ValueError("Unexpected test outcomes")
    tabs={k:engine.read_table(root/split/f"{k}.csv") for k in (*engine.VISITS,*engine.HISTORY)}
    for k,f in tabs.items():
        if set(TARGETS).intersection(f) or not f[ID].isin(p.index).all():
            raise ValueError(f"Invalid side table: {k}")
    # As in peak_pfn.compact_panel, run the pinned public feature recipe.
    raw=wide.compact_features(base.drop(columns=list(TARGETS),errors="ignore"),tabs)
    if not isinstance(raw,pd.DataFrame) or len(raw)!=len(p) or not raw.columns.is_unique:
        raise ValueError("Unexpected compact representation")
    if not (raw.index.equals(p.index) or raw.index.equals(base.index)):
        raise ValueError("Compact feature patient order changed")
    forbidden={ID,*TARGETS,"STUDYTYPE"}
    if forbidden.intersection(raw.columns):
        raise ValueError("Unexpected ID, outcome or study compact field")
    compact=raw.set_axis(p.index).astype(float).replace([np.inf,-np.inf],np.nan)
    counts={k:tabs[k].groupby(ID)[day].nunique().reindex(p.index,fill_value=0)
            for k,(day,_) in engine.VISITS.items()}
    flags=pd.DataFrame(dict(monitored=counts["VS"].ge(3)&counts["ECG"].ge(2)&counts["ECOG"].ge(2),
         surveys=counts["QS1"].gt(0)|counts["QS2"].gt(0),therapy2=p.THERAPY2.eq(1)),index=p.index)
    return p,flags,{"compact":compact,"stable":stable_panel(engine,p,tabs)}
