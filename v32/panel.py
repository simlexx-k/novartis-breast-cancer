"""Patient-local day-0–99 measurement views. No learned population quantities."""
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import pandas as pd

from v23.panel import CODES, SITES, DOMAINS

ID="USUBJID"
DAY=99
ANCHORS=(0,28,84)
# Fixed common fields; ECG intervals known to be study-specific are excluded.
MARKERS={"VS":("WEIGHT","HRTRATE","SYSBP","DIABP"),
         "ECOG":("ECOG",),"ECG":("QTCFTIME","RRINTERV")}
DAYS={"VS":"VSTESTDAY","ECOG":"ECOGDAY","ECG":"ECGDAY"}
FIELDS=tuple(c for cols in MARKERS.values() for c in cols)
MIN_SPAN=14


@dataclass(frozen=True)
class Series:
    days: pd.DataFrame
    values: pd.DataFrame

    def take(self,ids):
        return Series(self.days.loc[ids], self.values.loc[ids])

    def arrays(self):
        if (not self.days.index.equals(self.values.index) or not self.days.index.is_unique
                or not self.days.columns.equals(self.values.columns)
                or list(self.days.columns)!=[0,1,2]):
            raise ValueError("Unexpected trajectory alignment")
        t=self.days.to_numpy(float);y=self.values.to_numpy(float)
        good=np.isfinite(y)
        if (not np.array_equal(np.isfinite(t),good)
                or (t[good]<0).any() or (t[good]>DAY).any()
                or not np.isnan(y[~good]).all() or not np.isnan(t[~good]).all()):
            raise ValueError("Invalid landmark trajectory values/days")
        windows=np.searchsorted([14,56],t[good],side="left")
        if not np.array_equal(windows,np.broadcast_to(np.arange(3),t.shape)[good]):
            raise ValueError("Unexpected measurement window")
        return t,y


def trajectories(ids,tabs):
    if not ids.is_unique or ids.hasnans:
        raise ValueError("Invalid patient index")
    out={}
    for table,fields in MARKERS.items():
        day=DAYS[table]
        raw=tabs[table]
        if (not {ID,day,*fields}.issubset(raw.columns) or not raw[ID].isin(ids).all()
                or {"PROGRESS","PROGRESSDAY","STUDYTYPE"}.intersection(raw.columns)):
            raise ValueError("Invalid physiological table "+table)
        dt=pd.to_numeric(raw[day],errors="raise")
        if dt.gt(DAY).any():
            raise ValueError("Measurement after day 99 in "+table)
        for c in fields:
            val=pd.to_numeric(raw[c],errors="raise")
            ok=val.isin(range(5)) if c=="ECOG" else val.gt(0)&np.isfinite(val)
            # Nonpositive encoded continuous values are not physiological
            # observations; ECOG is an ordered 0–4 working numeric score.
            s=raw.loc[dt.between(0,DAY)&ok,[ID,day,c]].copy()
            s[day]=pd.to_numeric(s[day]);s[c]=pd.to_numeric(s[c])
            # Collapse exact duplicates then take same-day median. Choose
            # at most one available measurement per marker/window.
            s=s.drop_duplicates().groupby([ID,day],as_index=False)[c].median()
            s["window"]=np.searchsorted([14,56],s[day].to_numpy(),side="left")
            s["dist"]=abs(s[day]-np.asarray(ANCHORS)[s.window])
            s=s.sort_values(["dist",day],kind="stable").drop_duplicates([ID,"window"])
            t=s.pivot(index=ID,columns="window",values=day).reindex(index=ids,columns=range(3))
            y=s.pivot(index=ID,columns="window",values=c).reindex(index=ids,columns=range(3))
            t.columns=y.columns=pd.Index(range(3))
            out[c]=Series(t.astype(float),y.astype(float))
            out[c].arrays()
    return out


def span_count(series):
    t,y=series.arrays()
    n=np.isfinite(y).sum(1)
    lo=np.min(np.where(np.isfinite(t),t,np.inf),axis=1)
    hi=np.max(np.where(np.isfinite(t),t,-np.inf),axis=1)
    span=np.where(n>0,hi-lo,0)
    return n,span


def report(views,flags):
    rows=[]
    groups=[("all",flags.index)]
    groups.extend((f"{c}={v}",flags.index[flags[c].eq(bool(v))]) for c in DOMAINS for v in (0,1))
    for label,ids in groups:
        for marker,s in views.items():
            n,span=span_count(s.take(ids))
            rows.append(dict(domain=label,marker=marker,patients=len(n),observed=int((n>0).sum()),
                two_days=int((n>=2).sum()),three_days=int((n>=3).sum()),
                span_ge14=int(((n>=2)&(span>=MIN_SPAN)).sum()),
                median_span=float(np.median(span[n>=2])) if (n>=2).any() else 0.))
    return pd.DataFrame(rows)


def load(engine,root):
    root=Path(root)
    p=engine.read_table(root/"train.csv").set_index(ID)
    if (p.empty or not p.index.is_unique or p.index.hasnans
            or not p.STUDYTYPE.eq(2).all() or not p.PROGRESS.isin([0,1]).all()
            or not np.isfinite(p.PROGRESSDAY).all() or not p.PROGRESSDAY.gt(DAY).all()):
        raise ValueError("Invalid day-99 registry labels")
    tabs={k:engine.read_table(root/"train"/f"{k}.csv") for k in engine.VISITS}
    for k,t in tabs.items():
        if not t[ID].isin(p.index).all() or {"PROGRESS","PROGRESSDAY","STUDYTYPE"}.intersection(t):
            raise ValueError("Invalid registry side table "+k)
    # Matched baseline for both heads. No therapy allocation, monitoring
    # counts, study label, outcomes, or inferred meanings of masked codes.
    x=p.reindex(columns=CODES).mask(lambda z:z.isin([97,98,99]))
    sites=p.reindex(columns=SITES).where(lambda z:z.isin([0,1]))
    x=x.join(sites)
    x["site_count"]=sites.sum(axis=1,min_count=len(SITES))
    x["diagnosis_log_days"]=np.log1p(-p.STAGEINITDAY.where(p.STAGEINITDAY.le(0)))
    x=x.astype(float).replace([np.inf,-np.inf],np.nan)
    counts={k:tabs[k].groupby(ID)[day].nunique().reindex(p.index,fill_value=0)
            for k,(day,_) in engine.VISITS.items()}
    flags=pd.DataFrame(dict(monitored=counts["VS"].ge(3)&counts["ECG"].ge(2)&counts["ECOG"].ge(2),
        surveys=counts["QS1"].gt(0)|counts["QS2"].gt(0),therapy2=p.THERAPY2.eq(1)),index=p.index)
    return p,flags,x,trajectories(p.index,tabs)
