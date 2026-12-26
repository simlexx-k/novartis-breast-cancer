"""Reuse the reviewed broad clinical feature engine; restrict model columns."""
from pathlib import Path
import numpy as np
import pandas as pd

ID = "USUBJID"
DOMAINS = ("monitored", "surveys", "therapy2")
CATEGORICAL = ("AGEGROUP","MENOSTAT","STAGEINIT","STAGEBSL","HISTGRAD","META","LOC",
               "RECSTATUS1","RECSTATUS2","RECSTATUS3","THERAPY1","THERAPY2","THERAPY3","THERAPY4")
COUNTS = ("SAESOC","SAEHLG","CTCSOC","CTCHLG","MHSOC","MHHLG","CMATC")


def files(engine,root,split):
    root = Path(root)
    return [root/f"{split}.csv", *(root/split/f"{k}.csv" for k in (*engine.VISITS,*engine.HISTORY))]


def load(engine,root,split):
    # Reject outcomes in feature side tables before invoking the legacy engine.
    for path in files(engine,root,split)[1:]:
        if {"PROGRESS","PROGRESSDAY","STUDYTYPE"}.intersection(pd.read_csv(path,nrows=0)):
            raise ValueError(f"Unexpected label or study in {path}")
    p,x = engine.load_split(root,split)
    if (p.empty or p.index.hasnans or not p.index.is_unique
            or not p.STUDYTYPE.isin([1,2]).all() or not p.index.equals(x.index)):
        raise ValueError("Invalid patient data")
    if split=="train" and not p.STUDYTYPE.eq(2).all():
        raise ValueError("Expected registry training patients")
    if split=="test" and {"PROGRESS","PROGRESSDAY"}.intersection(p):
        raise ValueError("Unexpected test outcomes")
    for c in CATEGORICAL:
        if c in x:
            x[c] = x[c].where(~x[c].isin([97,98,99]))
    # Model columns explicitly approved from the existing engine, rather than
    # automatically accepting any newly added raw competition column.
    wide = set(engine.SHARED)|set(CATEGORICAL)|set(engine.BASE)|{"STAGEINITDAY"}
    for name,(_,fields) in engine.VISITS.items():
        wide.update(f"{c}_{s}" for c in fields for s in ("first","last","mean","change"))
        wide.update((name+"_visits",name+"_last_day"))
    wide.update(("bmi","weight_pct","pulse_pressure","ECOG_worst"))
    for name,(_,end,codes) in engine.HISTORY.items():
        wide.update((name+"_start_min",name+"_start_max",name+"_count"))
        if end:
            wide.update((name+"_end",name+"_max_duration"))
        wide.update(f"{c}_{v}" for c,levels in codes.items() for v in levels)
    wide.update(c for c in x if c.startswith(tuple(k+"_" for k in COUNTS)))
    x = x.reindex(columns=sorted(wide)).replace([np.inf,-np.inf],np.nan).astype(float)
    # Explicit biologically motivated interactions, with missingness propagated.
    for name, a,b in (("sites_x_grade","met_sites","HISTGRAD"),("sites_x_ecog","met_sites","ECOG_last"),
                      ("prior_x_sites","PriorMED_count","met_sites"),("therapy_x_prior","THERAPY2","PriorMED_count"),
                      ("recur_x_prior","diagnosis_log_days","PriorMED_count")):
        x[name] = x[a]*x[b]
    compact = list(dict.fromkeys([*engine.SHARED,*CATEGORICAL,"pulse_pressure",
        "sites_x_grade","sites_x_ecog","prior_x_sites","therapy_x_prior","recur_x_prior"]))
    flags = pd.DataFrame(dict(monitored=x.VS_visits.ge(3)&x.ECG_visits.ge(2)&x.ECOG_visits.ge(2),
        surveys=x.QS1_visits.gt(0)|x.QS2_visits.gt(0),therapy2=p.THERAPY2.eq(1)),index=p.index)
    return p,flags,{"compact":x.reindex(columns=compact),"wide":x}
