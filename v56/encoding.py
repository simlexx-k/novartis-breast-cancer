"""Source-only empirical-prior shrinkage; anonymous code fields, not a clinical ontology."""
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.model_selection import KFold
from v48 import data
from v52 import features
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

HORIZONS=(180.,365.,730.)
PARENT_MASS=40.
CODE_MASS=20.
CROSS_FOLDS=3


def code_fields(cohort):
    """Patient-local token maps; never build a vocabulary or use outcomes here."""
    ids=cohort.patients.index
    fields={}
    for group,frame in cohort.nominal.items():
        for name in frame:
            fields[f'{group}:{name}']={i:{float(v):1.} for i,v in frame[name].items() if np.isfinite(v)}
    for field,records in cohort.history_codes.items():
        fields['history:'+field]={i:dict(v) for i,v in records.items() if v}
    # Broad anonymous code families are presence profiles, not counts.
    broad=cohort.numeric['broad']
    for family in data.FAMILIES:
        cols=[c for c in broad if c.startswith(family+'_')]
        if not cols:continue
        raw=broad[cols].to_numpy(float)
        rows,jj=np.nonzero(np.isfinite(raw)&(raw>0))
        rec={}
        for k,j in zip(rows,jj):
            rec.setdefault(ids[k],{})[cols[j]]=1.
        fields['family:'+family]=rec
    return fields


def normalized(rec):
    if not rec:return {}
    if any(not np.isfinite(v) or v<=0 for v in rec.values()):
        raise ValueError('Invalid code token count')
    n=sum(rec.values())
    return {k:float(v/n) for k,v in rec.items()}


def ipcw_targets(t,e):
    """Fixed-horizon IPCW status; estimate censoring survival from source only."""
    t=np.asarray(t,float);e=np.asarray(e,int)
    if len(t)<2 or t.shape!=e.shape or not np.isfinite(t).all() or (t<=0).any() or not np.isin(e,[0,1]).all():
        raise ValueError('Invalid survival labels')
    order=np.argsort(t,kind='stable');ts=t[order];es=e[order]
    unique,first=np.unique(ts,return_index=True)
    censor=np.add.reduceat(1-es,first)
    g=np.r_[1.,np.cumprod(1-censor/(len(t)-first))]
    before=g[np.searchsorted(unique,t,side='left')]
    w=np.zeros((len(t),len(HORIZONS)));y=np.zeros_like(w);supported=[]
    for k,h in enumerate(HORIZONS):
        case=(e==1)&(t<=h);control=t>h;known=case|control
        gh=g[np.searchsorted(unique,h,side='right')]
        if case.sum()<5 or control.sum()<5 or gh<=.01:continue
        weight=np.where(case,1/np.maximum(before,.1),1/max(gh,.1))[known]
        # Unit average weight makes prior mass interpretable in weight units.
        weight*=len(weight)/weight.sum()
        w[known,k]=weight;y[case,k]=1.
        supported.append(float(h))
    return w,y,supported


def centered_logit(p,prior):
    return logit(np.clip(p,.01,.99))-logit(np.clip(prior,.01,.99))


def nuisance_residuals(cohort, ids, seed):
    """Nested label-free crossfit; every nuisance prediction excludes its target."""
    t,e=labels(cohort,ids)
    pred=np.full((len(ids),len(HORIZONS)),.5)
    for a,b in KFold(CROSS_FOLDS,shuffle=True,random_state=seed).split(ids):
        w,y,_=ipcw_targets(t[a],e[a])
        enc=features.Encoder().fit(cohort,ids[a])
        x=np.asarray(enc.transform(cohort,ids[a])['full'],float)
        q=np.asarray(enc.transform(cohort,ids[b])['full'],float)
        x=np.where(np.isfinite(x),x,np.nan)
        q=np.where(np.isfinite(q),q,np.nan)
        imp=SimpleImputer(strategy='median',keep_empty_features=True)
        x=imp.fit_transform(x);q=imp.transform(q)
        scaler=StandardScaler().fit(x)
        x=np.clip(scaler.transform(x),-5,5);q=np.clip(scaler.transform(q),-5,5)
        for h in range(len(HORIZONS)):
            known=w[:,h]>0
            if not known.any():continue
            clf=LogisticRegression(C=.01,max_iter=1000,solver='lbfgs')
            clf.fit(x[known],y[known,h],sample_weight=w[known,h])
            pred[b,h]=clf.predict_proba(q)[:,1]
    if not np.isfinite(pred).all():raise ValueError('Nonfinite nuisance predictions')
    return pred


class Encoder:
    """Field->code smoothing with fixed pseudo-mass and empirical prior centers."""
    def fit(self,fields,ids,t,e,pred):
        if not ids.is_unique or len(ids)!=len(t):raise ValueError('Invalid encoding source')
        w,y,support=ipcw_targets(t,e)
        y=y-pred
        total=w.sum(0);events=(w*y).sum(0)
        global_rate=np.divide(events,total,out=np.zeros_like(total),where=total>0)
        self.source_ids=ids.copy();self.support=support;self.global_rate=global_rate
        self.fields={};self.report=[]
        valid=total>0
        for name,records in fields.items():
            levels={};rows=[];codes=[];frac=[];present=np.zeros(len(ids),bool)
            for k,ident in enumerate(ids):
                profile=normalized(records.get(ident))
                if profile:present[k]=True
                for token,value in profile.items():
                    if token not in levels:levels[token]=len(levels)
                    rows.append(k);codes.append(levels[token]);frac.append(value)
            rows=np.array(rows,int);codes=np.array(codes,int);frac=np.array(frac,float)
            count=np.bincount(codes,minlength=len(levels))
            denom=np.zeros((len(levels),len(HORIZONS)));num=np.zeros_like(denom)
            for h in range(len(HORIZONS)):
                denom[:,h]=np.bincount(codes,weights=frac*w[rows,h],minlength=len(levels))
                num[:,h]=np.bincount(codes,weights=frac*w[rows,h]*y[rows,h],minlength=len(levels))
            # A code-bearing patient contributes at most unit token mass per field.
            parent=((w[present]*y[present]).sum(0)+PARENT_MASS*global_rate)/(w[present].sum(0)+PARENT_MASS)
            flat=(num+CODE_MASS*global_rate)/(denom+CODE_MASS)
            hierarchy=(num+CODE_MASS*parent)/(denom+CODE_MASS)
            frequency=np.log1p(count)/np.log1p(len(ids))
            flat=4*(flat-global_rate);hierarchy=4*(hierarchy-global_rate)
            fallback=4*(parent-global_rate)
            flat[:,~valid]=0.;hierarchy[:,~valid]=0.;fallback[~valid]=0.
            self.fields[name]=(levels,frequency,flat,hierarchy,fallback)
            self.report.append(dict(field=name,source_n=len(ids),present_n=int(present.sum()),levels=len(levels),
                                    rare_levels=int((count<5).sum()),supported_horizons=len(support),
                                    weighted_mass_error=float(np.max(np.abs(denom.sum(0)-w[present].sum(0))))))
        return self

    def transform(self,fields,ids):
        if not ids.is_unique:raise ValueError('Nonunique transform IDs')
        if len(ids.intersection(self.source_ids)):raise ValueError('In-sample supervised encoding prohibited')
        frequency={};flat={};hierarchy={}
        for name,(levels,freq,fl,hi,fallback) in self.fields.items():
            fv=np.zeros(len(ids));z=np.zeros((len(ids),len(HORIZONS)));h=np.zeros_like(z)
            records=fields[name]
            for k,ident in enumerate(ids):
                for token,value in normalized(records.get(ident)).items():
                    j=levels.get(token)
                    if j is None:h[k]+=value*fallback
                    else:
                        fv[k]+=value*freq[j]
                        z[k]+=value*fl[j]
                        h[k]+=value*hi[j]
            frequency[name]=fv
            for k,day in enumerate(HORIZONS):
                flat[f'{name}@{int(day)}']=z[:,k]
                hierarchy[f'{name}@{int(day)}']=h[:,k]
        return {k:pd.DataFrame(v,index=ids) for k,v in
                [('frequency',frequency),('flat',flat),('hierarchical',hierarchy)]}


def labels(cohort,ids):
    p=cohort.patients.loc[ids]
    return p.PROGRESSDAY.to_numpy(float)-data.LANDMARK,p.PROGRESS.to_numpy(int)


def crossfit(cohort,fields,source,query,seed):
    """Training rows never enter their supervised encoding fit. KFold is label-free."""
    if (not source.is_unique or not query.is_unique or len(source.intersection(query))
            or not len(query) or len(source)<CROSS_FOLDS):
        raise ValueError('Invalid cross-fit partition')
    pieces={};report=[];held=[]
    for fold,(a,b) in enumerate(KFold(CROSS_FOLDS,shuffle=True,random_state=seed).split(source),1):
        fit,valid=source[a],source[b]
        if len(fit.intersection(valid)) or set(fit).union(valid)!=set(source):raise ValueError('Invalid internal cross-fit split')
        encoder=Encoder().fit(fields,fit,*labels(cohort,fit),nuisance_residuals(cohort,fit,seed+fold))
        transformed=encoder.transform(fields,valid)
        for name,frame in transformed.items():pieces.setdefault(name,[]).append(frame)
        held.extend(valid.tolist())
        report.append(dict(phase='crossfit',encoding_fold=fold,fit_n=len(fit),target_n=len(valid),horizons=len(encoder.support),
                           fields=len(encoder.fields),rare_levels=sum(r['rare_levels'] for r in encoder.report),
                           mass_error=max(r['weighted_mass_error'] for r in encoder.report)))
    if len(held)!=len(source) or set(held)!=set(source):raise ValueError('Crossfit coverage failure')
    training={name:pd.concat(frames).loc[source] for name,frames in pieces.items()}
    encoder=Encoder().fit(fields,source,*labels(cohort,source),nuisance_residuals(cohort,source,seed+1000))
    test=encoder.transform(fields,query)
    report.append(dict(phase='outer_transform',encoding_fold=0,fit_n=len(source),target_n=len(query),horizons=len(encoder.support),
                       fields=len(encoder.fields),rare_levels=sum(r['rare_levels'] for r in encoder.report),
                       mass_error=max(r['weighted_mass_error'] for r in encoder.report)))
    if any(r['horizons']<1 or r['mass_error']>1e-7 for r in report):
        raise ValueError('Insufficient horizon support or token mass discrepancy')
    for name in training:
        if not training[name].index.equals(source) or not test[name].index.equals(query) or not training[name].columns.equals(test[name].columns):
            raise ValueError('Crossfit feature alignment failure')
        if not np.isfinite(training[name].to_numpy()).all() or not np.isfinite(test[name].to_numpy()).all():
            raise ValueError('Nonfinite crossfit features')
    return training,test,report
