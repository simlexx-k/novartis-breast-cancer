"""Raw clinical, event and treatment-history features; no legacy model imports."""
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd

ID='USUBJID'
TARGETS=('PROGRESSDAY','PROGRESS')
LANDMARK=99
AXES=('monitored','surveys','therapy2')
CLINICAL=('AGEGROUP','MENOSTAT','STAGEINIT','STAGEBSL','HISTGRAD','LOC','META',
          'RECSTATUS1','RECSTATUS2','RECSTATUS3',*(f'METALOC{i}' for i in range(1,7)))
BROAD_CODES=('AEACNRIB',*(f'THERAPY{i}' for i in range(1,5)))
BROAD_COUNTS=('SAECOUNT','CTCCOUNT','MHCOUNT','CMCOUNT')
FAMILIES=('SAESOC','SAEHLG','CTCSOC','CTCHLG','MHSOC','MHHLG','CMATC')
VISITS={
    'VS':('VSTESTDAY',('HRTRATE','DIABP','SYSBP','WEIGHT','HEIGHT')),
    'ECOG':('ECOGDAY',('ECOG',)),
    'ECG':('ECGDAY',('QTCFTIME','QTINTERV','RRINTERV','EGHEARTRAT')),
    'QS1':('QSDAY',('SCORE1','SCORE2','SCORE3')),
    'QS2':('QSDAY',('SCORE4','SCORE5')),
}
HISTORY={
    'PriorMED':('PTMEDSTARTDAY','PTMEDENDDAY',('PTMEDNAM','PTMEDSET','PTMEDBRESP','PTMEDREAS')),
    'PriorRAD':('RADIOSTARTDAY','RADIOENDDAY',('RADIOSET','RADIOLOC')),
    'PriorSUR':('SURGERYDAY',None,('SURGERYRESIDIS',)),
}


@dataclass
class Cohort:
    patients: pd.DataFrame
    numeric: dict
    nominal: dict
    history_codes: dict
    flags: pd.DataFrame
    audit: dict


def read(path):
    f=pd.read_csv(path,dtype={ID:str})
    if ID not in f or f[ID].isna().any():
        raise ValueError('Invalid patient IDs: '+str(path))
    return f


def side(path,ids,fields):
    f=read(path)
    if not set(fields).issubset(f) or not f[ID].isin(ids).all() or set(TARGETS+('STUDYTYPE',)).intersection(f):
        raise ValueError('Unexpected side-table schema: '+str(path))
    for col in fields:
        f[col]=pd.to_numeric(f[col],errors='raise')
        if col.endswith('DAY') and (f[col].gt(LANDMARK).any() or np.isinf(f[col]).any()):
            raise ValueError('Post-landmark/nonfinite day in '+str(path)+': '+col)
    return f.replace([np.inf,-np.inf],np.nan)


def visit_summary(f,day,fields,ids,name):
    # Collapse same-day duplicates; latest/median/first-to-last change are
    # patient-local and don't need any cross-patient imputation.
    f=f.loc[f[day].notna(),[ID,day,*fields]].groupby([ID,day],sort=True)[list(fields)].mean()
    g=f.groupby(level=0,sort=False)
    first,last=g.first(),g.last()
    delta=(last-first).where(g.count()>=2)
    blocks=[last.add_suffix(':last'),g.median().add_suffix(':median'),delta.add_suffix(':delta')]
    return pd.concat(blocks,axis=1).add_prefix(name+':').reindex(ids)


def history_summary(f,start,end,codes,ids,name):
    g=f.groupby(ID,sort=False)
    # A truly absent history row is zero count, while an existing row with
    # absent dates is missing. Codes are never interpreted clinically.
    out=pd.DataFrame(index=ids)
    out[name+':records']=g.size().reindex(ids,fill_value=0)
    out[name+':first_start']=g[start].min().reindex(ids)
    out[name+':last_start']=g[start].max().reindex(ids)
    if end:
        out[name+':last_end']=g[end].max().reindex(ids)
        duration=(f[end]-f[start]).where(f[end].ge(f[start]))
        stats=duration.groupby(f[ID])
        out[name+':duration_sum']=stats.sum(min_count=1).reindex(ids)
        out[name+':duration_max']=stats.max().reindex(ids)
    code_counts={}
    for col in codes:
        valid=f.loc[f[col].notna(),[ID,col]]
        counts=valid.groupby([ID,col],sort=False).size()
        # Sparse per-patient maps; category vocabulary selected only in
        # Encoder.fit. Never infer the vocabulary from validation patients.
        records={}
        for (ident,code),count in counts.items():
            records.setdefault(ident,{})[float(code)]=int(count)
        code_counts[name+':'+col]=records
    return out,code_counts


def load_source(root):
    root=Path(root);p=read(root/'train.csv').set_index(ID)
    required={*CLINICAL,'STAGEINITDAY','STUDYTYPE','THERAPY2',*TARGETS}
    if p.empty or not p.index.is_unique or not required.issubset(p):
        raise ValueError('Unexpected raw train schema')
    broad_nom=[c for c in BROAD_CODES if c in p]
    broad_num=[c for c in BROAD_COUNTS if c in p]
    broad_num+=sorted(c for c in p if any(c.startswith(k+'_') for k in FAMILIES))
    for col in dict.fromkeys([*required,*broad_nom,*broad_num]):
        p[col]=pd.to_numeric(p[col],errors='raise')
    if (not p.STUDYTYPE.eq(2).all() or not p.PROGRESS.isin([0,1]).all()
            or not np.isfinite(p.PROGRESSDAY).all() or not p.PROGRESSDAY.gt(LANDMARK).all()
            or p.STAGEINITDAY.gt(LANDMARK).any() or np.isinf(p.STAGEINITDAY).any()):
        raise ValueError('Unexpected outcomes, cohort or post-landmark staging')
    counts={}; visit_blocks=[]
    for name,(day,fields) in VISITS.items():
        f=side(root/'train'/f'{name}.csv',p.index,(day,*fields))
        counts[name]=f.groupby(ID)[day].nunique().reindex(p.index,fill_value=0)
        visit_blocks.append(visit_summary(f,day,fields,p.index,name))
    history_blocks=[];history_codes={}
    for name,(start,end,codes) in HISTORY.items():
        f=side(root/'train'/f'{name}.csv',p.index,(start,*([end] if end else []),*codes))
        frame,records=history_summary(f,start,end,codes,p.index,name)
        history_blocks.append(frame);history_codes.update(records)
    numeric={'clinical':pd.concat([p[['STAGEINITDAY']],*visit_blocks],axis=1),
             'broad':p[broad_num].copy(),'history':pd.concat(history_blocks,axis=1)}
    nominal={'clinical':p[list(CLINICAL)].copy(),'broad':p[broad_nom].copy()}
    flags=pd.DataFrame(dict(monitored=counts['VS'].ge(3)&counts['ECG'].ge(2)&counts['ECOG'].ge(2),
                            surveys=counts['QS1'].gt(0)|counts['QS2'].gt(0),
                            therapy2=p.THERAPY2.eq(1)),index=p.index)
    included=set(CLINICAL)|{'STAGEINITDAY'}|set(broad_nom)|set(broad_num)
    audit=dict(n=len(p),included_patient_columns=sorted(included),
               excluded_patient_columns=sorted(set(p)-included),history_tables=list(HISTORY),
               visit_tables=list(VISITS),broad_family_columns={k:sum(c.startswith(k+'_') for c in broad_num) for k in FAMILIES})
    return Cohort(p,numeric,nominal,history_codes,flags,audit)


class Encoder:
    """Train-only feature selection, category vocabulary and neutral imputation."""
    def fit(self,cohort,ids):
        if not ids.is_unique or not ids.isin(cohort.patients.index).all():
            raise ValueError('Invalid representation source')
        self.numeric={};self.nominal={};self.history={}
        for name,frame in cohort.numeric.items():
            f=frame.loc[ids].replace([np.inf,-np.inf],np.nan)
            keep=[]
            for col in f:
                s=f[col].dropna()
                if len(s)>=10 and s.nunique()>1 and len(s)-int(s.value_counts().iloc[0])>=3:
                    keep.append(col)
            self.numeric[name]=(keep,f[keep].median())
        for name,frame in cohort.nominal.items():
            self.nominal[name]={}
            for col in frame:
                freq=frame.loc[ids,col].replace([np.inf,-np.inf],np.nan).value_counts()
                levels=sorted(freq[freq>=5].index.to_list())
                if len(levels)>1:
                    self.nominal[name][col]=(levels,{v:float(freq[v]/freq.sum()) for v in levels})
        for name,records in cohort.history_codes.items():
            # Select only categories with at least five distinct training patients.
            freq={}
            for i in ids:
                for code in records.get(i,{}):
                    freq[code]=freq.get(code,0)+1
            self.history[name]=[c for c,n in sorted(freq.items()) if n>=5]
        self.fit_ids=ids.copy()
        return self

    def transform(self,cohort,ids):
        if not ids.is_unique or not ids.isin(cohort.patients.index).all():
            raise ValueError('Invalid transform patients')
        groups={}
        for group in ('clinical','broad','history'):
            names,median=self.numeric[group]
            f=cohort.numeric[group].loc[ids,names].replace([np.inf,-np.inf],np.nan).fillna(median)
            d={col:f[col].to_numpy(float) for col in f}
            for col,(levels,means) in self.nominal.get(group,{}).items():
                values=cohort.nominal[group].loc[ids,col]
                known=values.isin(levels).to_numpy()
                # Binary categories use one indicator; for unknown/missing use
                # training prevalence rather than a new query-derived category.
                for level in (levels[1:] if len(levels)==2 else levels):
                    d[f'{col}={level}']=np.where(known,values.eq(level).to_numpy(float),means[level])
            if group=='history':
                for name,levels in self.history.items():
                    records=cohort.history_codes[name]
                    for level in levels:
                        d[f'{name}={level}:count']=np.array([records.get(i,{}).get(level,0) for i in ids],float)
            groups[group]=pd.DataFrame(d,index=ids)
        clinical=groups['clinical']
        broad=clinical.join(groups['broad'],validate='one_to_one')
        full=broad.join(groups['history'],validate='one_to_one')
        result=dict(clinical=clinical,broad=broad,full=full)
        if any(f.columns.has_duplicates or not np.isfinite(f.to_numpy(float)).all() for f in result.values()):
            raise ValueError('Nonfinite or duplicate encoded features')
        return result
