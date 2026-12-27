"""Patient-local measurement perturbations of the actual clinical-v3 input."""
from pathlib import Path
import pandas as pd

from v23.panel import scheduled,DOMAINS

ID="USUBJID"
DAY=99
TRAIN_VIEWS=("full","scheduled","no_ecg","no_surveys","early")
HELD_VIEW="combined"
VIEWS=(*TRAIN_VIEWS,HELD_VIEW)
EARLY_DAY=28


def tables_views(engine,tabs,ids):
    """Keep raw patient-level fields and all prior history tables unchanged."""
    keys=set(engine.VISITS)|set(engine.HISTORY)
    if set(tabs)!=keys or not ids.is_unique or ids.hasnans:
        raise ValueError("Invalid raw measurement views")
    for k,f in tabs.items():
        if (not f[ID].isin(ids).all()
                or {"PROGRESS","PROGRESSDAY","STUDYTYPE"}.intersection(f.columns)):
            raise ValueError("Invalid side table "+k)
        for c in f:
            if c.endswith("DAY") and pd.to_numeric(f[c],errors="raise").gt(DAY).any():
                raise ValueError("Post-landmark measurement in "+k)
    sparse=dict(tabs)
    early=dict(tabs)
    for key,(day,_) in engine.VISITS.items():
        sparse[key]=scheduled(tabs[key],day)
        # Preserve negative/start observations; remove only observations after
        # day 28. The landmark/outcomes remain unchanged.
        early[key]=tabs[key].loc[tabs[key][day].le(EARLY_DAY)].copy()
    empty=lambda k:tabs[k].iloc[:0].copy()
    ecg=dict(tabs,ECG=empty("ECG"))
    survey=dict(tabs,QS1=empty("QS1"),QS2=empty("QS2"))
    combined=dict(sparse,ECG=empty("ECG"),QS1=empty("QS1"),QS2=empty("QS2"))
    return dict(full=tabs,scheduled=sparse,no_ecg=ecg,no_surveys=survey,
                early=early,combined=combined)


def build_views(module,engine,base,tabs):
    """Only the pinned patient-local builder; no cohort preprocessing here."""
    if (not base[ID].is_unique or base[ID].isna().any()
            or {"PROGRESS","PROGRESSDAY"}.intersection(base.columns)):
        raise ValueError("Remove outcomes before building measurement views")
    ids=pd.Index(base[ID],name=ID)
    views={};rows=[]
    for name,tables in tables_views(engine,tabs,ids).items():
        # Separate copies prevent one view from mutating another's input.
        x=module.build_features_v3(base.copy(deep=True),
                                   {k:f.copy(deep=True) for k,f in tables.items()})
        if (not isinstance(x,pd.DataFrame) or not x.index.equals(ids)
                or not x.columns.is_unique or {ID,"PROGRESS","PROGRESSDAY","STUDYTYPE"}.intersection(x.columns)):
            raise ValueError("Invalid clinical-v3 feature view "+name)
        if name!="full":
            # Derived families may be omitted when a complete table is empty;
            # retain the reviewed full schema and represent absent fields as NaN.
            if not set(x.columns).issubset(views["full"].columns):
                raise ValueError("Perturbed view introduced new clinical features")
            x=x.reindex(columns=views["full"].columns)
        x=x.astype(float)
        views[name]=x
        for k in engine.VISITS:
            rows.append(dict(view=name,table=k,rows=len(tables[k]),
                             patients=tables[k][ID].nunique(),
                             original_rows=len(tabs[k])))
    return views,pd.DataFrame(rows)


def load(module,engine,root,p):
    root=Path(root)
    raw=engine.read_table(root/"train.csv")
    match=raw.set_index(ID)
    if not match.index.equals(p.index) or not match[p.columns].equals(p):
        raise ValueError("V35 registry differs from V27")
    tabs={k:engine.read_table(root/"train"/f"{k}.csv") for k in (*engine.VISITS,*engine.HISTORY)}
    views,audit=build_views(module,engine,raw.drop(columns=["PROGRESS","PROGRESSDAY"]),tabs)
    counts={k:tabs[k].groupby(ID)[day].nunique().reindex(p.index,fill_value=0)
            for k,(day,_) in engine.VISITS.items()}
    flags=pd.DataFrame(dict(monitored=counts["VS"].ge(3)&counts["ECG"].ge(2)&counts["ECOG"].ge(2),
        surveys=counts["QS1"].gt(0)|counts["QS2"].gt(0),therapy2=match.THERAPY2.eq(1)),index=p.index)
    if tuple(flags)!=DOMAINS:
        raise ValueError("Unexpected domain flags")
    return views,flags,audit
