"""Raw patient feature views, with source-only selection and categorical encoding."""
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from v48 import data


def enrich(root):
    """Read only source data; derive patient-local trajectory features."""
    root=Path(root)
    cohort=data.load_source(root)
    ids=cohort.patients.index
    pieces=[]
    for name,(day,fields) in data.VISITS.items():
        f=data.side(root/'train'/f'{name}.csv',ids,(day,*fields))
        f=f.loc[f[day].notna(),[data.ID,day,*fields]].groupby([data.ID,day],sort=True)[list(fields)].mean().reset_index()
        out={}
        for col in fields:
            v=f.loc[f[col].notna(),[data.ID,day,col]].copy()
            v['tt']=v[day]**2;v['tv']=v[day]*v[col]
            agg=v.groupby(data.ID,sort=False).agg(n=(col,'size'),first=(col,'first'),lo=(col,'min'),hi=(col,'max'),
                    st=(day,'sum'),sv=(col,'sum'),stt=('tt','sum'),stv=('tv','sum'))
            variance=agg.stt-agg.st**2/agg.n
            slope=30*(agg.stv-agg.st*agg.sv/agg.n)/variance.where(variance>1e-9)
            out[f'{name}:{col}:first']=agg['first'].reindex(ids)
            out[f'{name}:{col}:spread']=(agg.hi-agg.lo).where(agg.n>=2).reindex(ids)
            out[f'{name}:{col}:slope30']=slope.where(agg.n>=2).reindex(ids)
        pieces.append(pd.DataFrame(out,index=ids))
    cohort.numeric['trajectory']=pd.concat(pieces,axis=1)
    h=cohort.numeric['history'].copy()
    for col in list(h):
        name,field=col.split(':')
        if field=='duration_sum':
            h[col]=h[col]/h[name+':records'].replace(0,np.nan)
            h=h.rename(columns={col:name+':duration_per_row'})
    cohort.numeric['history']=h.loc[:,[c for c in h if not c.endswith(':records')]]
    cohort.audit.update(v52_trajectory_columns=list(cohort.numeric['trajectory']),
                        v52_history_excludes_explicit_counts=True)
    return cohort


def numeric_supported(s):
    x=s.replace([np.inf,-np.inf],np.nan).dropna()
    return len(x)>=10 and x.nunique()>1 and len(x)-int(x.value_counts().iloc[0])>=3


class Encoder:
    """Native missingness for numerics; one-hot anonymised categories and profiles."""
    def fit(self,c,ids):
        if not ids.is_unique or not ids.isin(c.patients.index).all():
            raise ValueError('Invalid source IDs')
        self.numeric={k:[col for col in f if numeric_supported(f.loc[ids,col])] for k,f in c.numeric.items()}
        self.nominal={}
        for k,f in c.nominal.items():
            cols={}
            for col in f:
                counts=f.loc[ids,col].replace([np.inf,-np.inf],np.nan).value_counts()
                levels=sorted(counts[counts>=5].index)
                if len(levels)>=2:cols[col]=levels
            self.nominal[k]=cols
        self.profiles={}
        for field,records in c.history_codes.items():
            freq=Counter(code for i in ids for code in records.get(i,{}))
            levels=sorted(code for code,n in freq.items() if n>=5)
            other=any(n<5 for n in freq.values())
            if len(levels)+int(other)>=2:self.profiles[field]=(levels,other)
        return self

    def transform(self,c,ids):
        groups={}
        for k,names in self.numeric.items():
            frame=c.numeric[k].loc[ids,names].replace([np.inf,-np.inf],np.nan)
            out={col:frame[col].to_numpy(float) for col in frame}
            for col,levels in self.nominal.get(k,{}).items():
                v=c.nominal[k].loc[ids,col]
                known=v.isin(levels).to_numpy()
                for level in levels[1:] if len(levels)==2 else levels:
                    out[f'{col}={level}']=np.where(known,v.eq(level).to_numpy(float),np.nan)
            if k=='history':
                for field,(levels,other) in self.profiles.items():
                    rec=c.history_codes[field]
                    lookup={v:i for i,v in enumerate(levels)}
                    mat=np.zeros((len(ids),len(levels)+int(other)),float)
                    for j,i in enumerate(ids):
                        values=rec.get(i,{})
                        if not values or (not other and any(v not in lookup for v in values)):
                            mat[j]=np.nan;continue
                        for v,n in values.items():mat[j,lookup.get(v,len(levels))]+=n
                        total=mat[j].sum()
                        if total>0:mat[j]/=total
                        else:mat[j]=np.nan
                    for i,v in enumerate([*levels,*(['OTHER'] if other else [])]):out[f'{field}={v}:fraction']=mat[:,i]
            groups[k]=pd.DataFrame(out,index=ids)
        clinical=groups['clinical']
        broad=clinical.join(groups['broad'],validate='one_to_one')
        full=broad.join(groups['history'],validate='one_to_one').join(groups['trajectory'],validate='one_to_one')
        views={'clinical':clinical,'broad':broad,'full':full}
        if any(f.columns.has_duplicates or np.isinf(f.to_numpy(float)).any() or not f.shape[1] for f in views.values()):
            raise ValueError('Invalid feature views')
        return views
