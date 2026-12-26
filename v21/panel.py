"""Day-99 clinical anchors and four measurement scenarios, no target features."""
from pathlib import Path

import numpy as np
import pandas as pd

ID = "USUBJID"
SCENARIOS = ("normal", "scheduled", "no_ecg", "late_dropout")
DOMAINS = ("monitored", "surveys", "therapy2")
OBS = {"VS": ("VSTESTDAY", ("HRTRATE", "SYSBP", "DIABP", "WEIGHT", "HEIGHT")),
       "ECOG": ("ECOGDAY", ("ECOG",)),
       "ECG": ("ECGDAY", ("QTCFTIME", "RRINTERV", "QTINTERV", "EGHEARTRAT"))}
CATEGORIES = ("AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "HISTGRAD",
              "META", "LOC", "RECSTATUS1", "RECSTATUS2", "RECSTATUS3",
              "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4")
SITES = tuple(f"METALOC{i}" for i in range(1, 7))
SIDE_DAYS = {"VS":"VSTESTDAY", "ECOG":"ECOGDAY", "ECG":"ECGDAY",
             "QS1":"QSDAY", "QS2":"QSDAY", "PriorMED":"PTMEDSTARTDAY"}
MED = ("PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDNAM", "PTMEDSET", "PTMEDREAS", "PTMEDBRESP")


def read(path):
    f = pd.read_csv(path, dtype={ID:str})
    if ID not in f or f[ID].isna().any():
        raise ValueError(f"Invalid patient IDs: {path}")
    for c in f.columns:
        if c != ID:
            f[c] = pd.to_numeric(f[c], errors="raise")
            if c.endswith("DAY") and c != "PROGRESSDAY" and f[c].gt(99).any():
                raise ValueError(f"Post-landmark features: {path}: {c}")
    return f


def source_files(root, split):
    root = Path(root)
    return [root/f"{split}.csv", *(root/split/f"{name}.csv" for name in SIDE_DAYS)]


def summary(rows, day, fields, ids, prefix):
    # One measurement per patient/day, before computing summaries.
    t = rows.dropna(subset=[day]).groupby([ID, day], sort=True)[list(fields)].median()
    g = t.groupby(level=0)
    first, last = g.first(), g.last()
    delta = (last-first).where(g.count()>=2)
    out = pd.concat([first.add_suffix("_first"), last.add_suffix("_last"),
                     g.median().add_suffix("_median"), delta.add_suffix("_change")], axis=1)
    return out.reindex(ids).add_prefix(prefix)


def schedule(rows, day):
    r = rows.dropna(subset=[day]).copy()
    if r.empty:
        return r
    r["_window"] = np.searchsorted([14,56], r[day], side="left")
    r["_distance"] = abs(r[day] - np.array([0,28,84])[r["_window"]])
    best = (r.sort_values(["_distance",day], kind="stable")
              .drop_duplicates([ID,"_window"])[[ID,day]])
    return rows.merge(best, on=[ID,day], how="inner", validate="many_to_one")


def medical(rows, ids):
    x = pd.DataFrame(index=ids)
    g = rows.groupby(ID)
    x["med_records"] = g.size().reindex(ids,fill_value=0)
    x["med_classes"] = g.PTMEDNAM.nunique().reindex(ids,fill_value=0)
    for col, value, name in [("PTMEDREAS",1,"reason1"),("PTMEDBRESP",4,"response4"),
                              ("PTMEDSET",1,"setting1"),("PTMEDSET",3,"setting3")]:
        x["med_"+name] = rows[col].eq(value).groupby(rows[ID]).sum().reindex(ids,fill_value=0)
    start, end = g.PTMEDSTARTDAY.max(), g.PTMEDENDDAY.max()
    x["med_start_log"] = np.log1p((-start).clip(lower=0))
    x["med_end_log"] = np.log1p((-end).clip(lower=0))
    d = (rows.PTMEDENDDAY-rows.PTMEDSTARTDAY).where(rows.PTMEDENDDAY.ge(rows.PTMEDSTARTDAY))
    x["med_max_duration_log"] = np.log1p(d.groupby(rows[ID]).max())
    x["med_total_duration_log"] = np.log1p(d.groupby(rows[ID]).sum(min_count=1))
    return x


def load_views(root, split="train"):
    root = Path(root)
    p = read(root/f"{split}.csv").set_index(ID)
    if p.empty or not p.index.is_unique or not p.STUDYTYPE.isin([1,2]).all():
        raise ValueError("Invalid patient table")
    if split=="train" and (not p.STUDYTYPE.eq(2).all() or not p.PROGRESS.isin([0,1]).all()
                           or not p.PROGRESSDAY.gt(99).all() or not np.isfinite(p.PROGRESSDAY).all()):
        raise ValueError("Expected labeled day-99 registry patients")
    if split=="test" and {"PROGRESS","PROGRESSDAY"}.intersection(p):
        raise ValueError("Unexpected test outcomes")
    tables = {name:read(root/split/f"{name}.csv") for name in SIDE_DAYS}
    for name,f in tables.items():
        if not f[ID].isin(p.index).all() or {"PROGRESS","PROGRESSDAY"}.intersection(f):
            raise ValueError(f"Invalid side table {name}")
    # Category levels are learned inside the fit; do not interpret raw code order.
    base = p.loc[:, list(CATEGORIES)].add_prefix("cat_").copy()
    # Treat the common unknown codes as missing, with no learned missingness flags.
    base = base.mask(base.isin([97,98,99]))
    sites = p[list(SITES)].where(p[list(SITES)].isin([0,1]))
    base = base.join(sites)
    base["site_count"] = sites.sum(axis=1,min_count=len(SITES))
    base["diagnosis_log_days"] = np.log1p((-p.STAGEINITDAY).clip(lower=0))
    base = base.join(medical(tables["PriorMED"].loc[:,[ID,*MED]],p.index))
    counts = {k:tables[k].groupby(ID)[day].nunique().reindex(p.index,fill_value=0)
              for k,day in SIDE_DAYS.items()}
    proxy = pd.DataFrame(dict(monitored=(counts["VS"]>=3)&(counts["ECG"]>=2)&(counts["ECOG"]>=2),
                              surveys=(counts["QS1"]>0)|(counts["QS2"]>0),
                              therapy2=p.THERAPY2.eq(1)),index=p.index)
    # Audit subgroups use observed day-99 information; unknown codes remain unknown.
    audit = proxy.astype(float)
    audit["therapy2"] = audit.therapy2.where(p.THERAPY2.isin([0,1]))
    audit["three_plus_sites"] = base.site_count.ge(3).astype(float).where(base.site_count.notna())
    audit["grade3"] = p.HISTGRAD.eq(3).astype(float).where(p.HISTGRAD.isin([1,2,3]))
    audit["prior_med"] = base.med_records.gt(0).astype(float)
    views = {}
    for scenario in SCENARIOS:
        f = base.copy()
        for name,(day,fields) in OBS.items():
            rows = tables[name]
            if scenario=="scheduled":
                rows = schedule(rows,day)
            elif scenario=="no_ecg" and name=="ECG":
                rows = rows.iloc[:0]
            elif scenario=="late_dropout":
                rows = rows.loc[rows[day].le(28)]
            f = f.join(summary(rows,day,fields,p.index,name+"_"))
        views[scenario] = f.replace([np.inf,-np.inf],np.nan).astype(float)
    if any(not x.index.equals(p.index) or list(x)!=list(views["normal"]) for x in views.values()):
        raise ValueError("Inconsistent feature view")
    return p, proxy, audit, views
