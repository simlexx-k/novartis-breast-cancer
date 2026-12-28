"""Raw source-only trajectory representation; no legacy feature/model imports."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ID = 'USUBJID'
TARGETS = ('PROGRESSDAY', 'PROGRESS')
LANDMARK = 99
WINDOW_START = -30
# Treat anonymized codes as nominal, not clinical interpretations. Exclude
# treatment and study identifiers, encounter-count proxies and adverse-event codes.
STATIC = ('AGEGROUP','MENOSTAT','STAGEINIT','STAGEBSL','HISTGRAD','LOC','META',
          'RECSTATUS1','RECSTATUS2','RECSTATUS3',*(f'METALOC{i}' for i in range(1,7)))
TABLES = {
    'VS': ('VSTESTDAY', ('HRTRATE','DIABP','SYSBP','WEIGHT','HEIGHT')),
    'ECOG': ('ECOGDAY', ('ECOG',)),
    'ECG': ('ECGDAY', ('QTCFTIME','QTINTERV','RRINTERV','EGHEARTRAT')),
    'QS1': ('QSDAY', ('SCORE1','SCORE2','SCORE3')),
    'QS2': ('QSDAY', ('SCORE4','SCORE5')),
}
AXES = ('monitored','surveys','therapy2')
EMPTY = (np.empty(0),np.empty(0))


@dataclass
class Cohort:
    patients: pd.DataFrame
    channels: dict
    flags: pd.DataFrame


def read(path):
    f = pd.read_csv(path,dtype={ID:str})
    if ID not in f or f[ID].isna().any():
        raise ValueError(f'Invalid IDs: {path}')
    return f


def load_source(root):
    """Read only labeled registry training tables, never competition test data."""
    root = Path(root)
    p = read(root/'train.csv').set_index(ID)
    required = {*STATIC,'STAGEINITDAY','STUDYTYPE','THERAPY2',*TARGETS}
    if not required.issubset(p) or not p.index.is_unique or p.empty:
        raise ValueError('Unexpected raw train schema')
    for col in required:
        p[col] = pd.to_numeric(p[col],errors='raise')
    if (not p.STUDYTYPE.eq(2).all() or not p.PROGRESS.isin([0,1]).all()
            or not np.isfinite(p.PROGRESSDAY).all() or not p.PROGRESSDAY.gt(LANDMARK).all()
            or p.STAGEINITDAY.gt(LANDMARK).any()):
        raise ValueError('Expected labeled day-99 registry cohort')
    channels, counts = {}, {}
    for table, (day, fields) in TABLES.items():
        f = read(root/'train'/f'{table}.csv')
        if (not {day,*fields}.issubset(f) or set(TARGETS+('STUDYTYPE',)).intersection(f)
                or not f[ID].isin(p.index).all()):
            raise ValueError(f'Invalid raw side-table schema: {table}')
        for col in (day,*fields):
            f[col] = pd.to_numeric(f[col],errors='raise')
        if f[day].gt(LANDMARK).any() or np.isinf(f[day]).any():
            raise ValueError(f'Post-landmark or nonfinite day in {table}')
        # Domain definition matches the historical comparator; model does not
        # receive these flags or visit counts. Same-day duplicates collapse.
        counts[table] = f.groupby(ID)[day].nunique().reindex(p.index,fill_value=0)
        f = f.loc[f[day].between(WINDOW_START,LANDMARK),[ID,day,*fields]]
        f = f.replace([np.inf,-np.inf],np.nan).groupby([ID,day],sort=True)[list(fields)].mean().reset_index()
        for field in fields:
            patients = {}
            for ident,g in f.loc[f[field].notna(),[ID,day,field]].groupby(ID,sort=False):
                patients[ident] = (g[day].to_numpy(float),g[field].to_numpy(float))
            channels[f'{table}:{field}'] = patients
    flags = pd.DataFrame(dict(monitored=counts['VS'].ge(3)&counts['ECG'].ge(2)&counts['ECOG'].ge(2),
                              surveys=counts['QS1'].gt(0)|counts['QS2'].gt(0),
                              therapy2=p.THERAPY2.eq(1)),index=p.index)
    return Cohort(p,channels,flags)


def basis(days):
    u = (np.asarray(days,float)-LANDMARK)/(LANDMARK-WINDOW_START)
    return np.column_stack((np.ones(len(u)),u,u*u))


def standardized(values,center,scale):
    return np.clip((np.asarray(values,float)-center)/scale,-5,5)


@dataclass
class Channel:
    center: float
    scale: float
    population: np.ndarray
    source_n: int
    source_repeat: int

    @classmethod
    def fit(cls, records, ids):
        present = [records[i] for i in ids if i in records]
        if not present:
            return None
        med = np.array([np.median(v) for _,v in present])
        if len(med)<15:
            return None
        center = float(np.median(med))
        scale = float((np.quantile(med,.75)-np.quantile(med,.25))/1.349)
        if not np.isfinite(scale) or scale<1e-8:
            scale = float(np.std(med))
        if not np.isfinite(scale) or scale<1e-8:
            # Some channels have constant patient medians but within-patient variation.
            scale = float(np.sqrt(np.mean([np.mean((v-center)**2) for _,v in present])))
        if not np.isfinite(scale) or scale<1e-8:
            return None
        lhs = np.diag([.05,.15,.30])
        rhs = np.zeros(3)
        for days,values in present:
            b = basis(days); z = standardized(values,center,scale)
            lhs += (b.T@b)/len(values)
            rhs += (b.T@z)/len(values)
        population = np.linalg.solve(lhs,rhs)
        return cls(center,scale,population,len(present),sum(len(d)>=2 for d,_ in present))

    def predict(self, days, values):
        if not len(days):
            return 0., np.zeros(3)
        b = basis(days)
        residual = standardized(values,self.center,self.scale)-b@self.population
        # Last residual is the matched point-measurement control. Local linear
        # / quadratic deviations are estimated only with temporal support.
        k = min(len(days),3)
        a = b[:,:k]
        pen = np.diag(np.array([.5,1.5,3.])[:k])
        c = np.zeros(3)
        c[:k] = np.linalg.solve(a.T@a+pen,a.T@residual)
        return float(residual[-1]),c


class Representation:
    """Fit all population statistics on source IDs; map unseen/missing to neutral.

    Clinical codes are indicators centered at their training prevalence.
    Functional coefficients are deviations from a source-only population curve.
    """
    def fit(self, cohort, ids):
        if not ids.is_unique or not ids.isin(cohort.patients.index).all():
            raise ValueError('Invalid feature fitting IDs')
        p = cohort.patients.loc[ids]
        self.categories = {}
        for col in STATIC:
            values = p[col].replace([np.inf,-np.inf],np.nan)
            freq = values.value_counts()
            levels = tuple(sorted(freq[freq>=5].index.tolist()))
            if len(levels)>1:
                self.categories[col] = (levels, np.array([freq[level]/freq.sum() for level in levels]))
        day = self.diagnosis(p)
        self.diagnosis_center = float(day.median()) if day.notna().any() else 0.
        self.channels = {name: fitted for name, records in cohort.channels.items()
                         if (fitted:=Channel.fit(records,ids)) is not None}
        self.fit_ids = ids.copy()
        return self

    @staticmethod
    def diagnosis(p):
        return np.log1p((LANDMARK-p.STAGEINITDAY).clip(lower=0)).replace([np.inf,-np.inf],np.nan)

    def transform(self, cohort, ids):
        if not ids.is_unique or not ids.isin(cohort.patients.index).all():
            raise ValueError('Invalid transform IDs')
        p = cohort.patients.loc[ids]
        columns = {'diagnosis_age':self.diagnosis(p).fillna(self.diagnosis_center).to_numpy()-self.diagnosis_center}
        for col,(levels,prevalence) in self.categories.items():
            known = p[col].isin(levels).to_numpy()
            for level,mean in zip(levels,prevalence):
                columns[f'{col}={level}'] = np.where(known,p[col].eq(level).to_numpy(float)-mean,0.)
        static = pd.DataFrame(columns,index=ids)
        point, func = {}, {}
        for name, model in self.channels.items():
            scores = [model.predict(*cohort.channels[name].get(i,EMPTY)) for i in ids]
            point[name+':point'] = [r[0] for r in scores]
            coefs = np.asarray([r[1] for r in scores]).reshape(len(ids),3)
            for k,kind in enumerate(('level','slope','curvature')):
                func[name+':'+kind] = coefs[:,k]
        return {'static':static,'point':static.join(pd.DataFrame(point,index=ids)),
                'functional':static.join(pd.DataFrame(func,index=ids))}

    def support(self, cohort, query):
        rows=[]
        for name, records in cohort.channels.items():
            a=[records[i] for i in self.fit_ids if i in records]
            b=[records[i] for i in query if i in records]
            rows.append(dict(channel=name,used=name in self.channels,
                        fit_n=len(a),fit_repeat=sum(len(d)>=2 for d,_ in a),
                        target_n=len(b),target_repeat=sum(len(d)>=2 for d,_ in b),
                        fit_total=len(self.fit_ids),target_total=len(query)))
        return rows
