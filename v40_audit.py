"""V40: no-new-survival-fit transferability and disagreement audit of V39.

All outcome analyses use existing held-out registry predictions. Test features
are used solely for aggregate descriptive support checks, never model fitting,
weight selection, routing or survival scoring. No submissions are generated.
"""
import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import features as engine
import v39_submission as verified
from v23 import panel
from v26 import metrics
from v39 import __main__ as base, model

ROOT=Path('artifacts/v40')
DEST=ROOT/'audit'
ID=engine.ID
PROTOCOL='v40_registry_support_disagreement_audit_v1'
K=10
SUPPORT_QUANTILE=.90
MIN_PAIRS=100
MIN_PREVIEW_N=30  # reporting label only, not a statistical power claim
CLINICAL_CAT=(*panel.CODES,*panel.SITES,'ECOG_first','ECOG_last')
CLINICAL_NUM=('diagnosis_log_days','bmi','weight_pct','pulse_pressure','HRTRATE_mean','SYSBP_mean','DIABP_mean','WEIGHT_last')
RECORDING_CAT=tuple(f'THERAPY{i}' for i in range(1,5))
RECORDING_NUM=tuple(f'log_{k}_days' for k in engine.VISITS)+tuple(f'log_{k}_records' for k in engine.HISTORY)
PANELS={'clinical':(CLINICAL_CAT,CLINICAL_NUM),'recording':(RECORDING_CAT,RECORDING_NUM)}
CANDIDATES=('v38_control','v39_primary','kernel_control')
REPORTS=('pair_folds.csv','pair_summary.csv','support_by_job.csv','disagreement.csv',
         'domain_summary.csv','domain_feature_shift.csv','target_support.csv','target_feature_shift.csv','preview_disagreement.csv','choice.json')


def load_covariates(root,split):
    """Same patient-local scheduled clinical view used previously; separate care panel."""
    p=engine.read_table(root/f'{split}.csv').set_index(ID)
    if p.empty or not p.index.is_unique or p.index.hasnans or not p.STUDYTYPE.isin([1,2]).all():
        raise ValueError('Invalid '+split+' cohort')
    if split=='train':model.validate_labels(p)
    elif set(engine.TARGETS).intersection(p):raise ValueError('Unexpected test outcome columns')
    raw=p.drop(columns=[*engine.TARGETS],errors='ignore')
    tables={k:engine.read_table(root/split/f'{k}.csv') for k in (*engine.VISITS,*engine.HISTORY)}
    for k,t in tables.items():
        if not t[ID].isin(p.index).all() or {'STUDYTYPE',*engine.TARGETS}.intersection(t):
            raise ValueError('Unexpected side-table IDs or fields: '+k)
    stable=panel.stable_panel(engine,raw,tables)
    clinical=stable.loc[:,[*CLINICAL_CAT,*CLINICAL_NUM]].copy()
    # ECG and surveys, exact measurement count, therapy codes and history
    # counts are intentionally excluded from the clinical support panel.
    # Treat clinical categories as opaque codes, not ordinal coordinates.
    rec=raw.loc[:,list(RECORDING_CAT)].astype(float).mask(lambda a:a.isin([97,98,99]))
    counts={k:tables[k].groupby(ID)[day].nunique().reindex(p.index,fill_value=0)
            for k,(day,_) in engine.VISITS.items()}
    for k,n in counts.items():rec[f'log_{k}_days']=np.log1p(n)
    for k in engine.HISTORY:
        n=tables[k].groupby(ID).size().reindex(p.index,fill_value=0)
        rec[f'log_{k}_records']=np.log1p(n)
    flags=pd.DataFrame(dict(monitored=counts['VS'].ge(3)&counts['ECG'].ge(2)&counts['ECOG'].ge(2),
        surveys=counts['QS1'].gt(0)|counts['QS2'].gt(0),therapy2=raw.THERAPY2.eq(1)),index=p.index)
    if tuple(flags)!=panel.DOMAINS:raise ValueError('Unexpected domain schema')
    views={'clinical':clinical,'recording':rec}
    for name,(cat,num) in PANELS.items():
        x=views[name]
        if (not x.index.equals(p.index) or list(x)!=[*cat,*num] or not x.columns.is_unique
            or {'STUDYTYPE',ID,*engine.TARGETS}.intersection(x.columns)):
            raise ValueError('Unexpected V40 support panels')
        views[name]=x.astype(float).replace([np.inf,-np.inf],np.nan)
    return p,flags,views


def checked_pair(a,b,cat,num):
    if (not a.index.is_unique or a.index.hasnans or not b.index.is_unique or b.index.hasnans
        or len(a.index.intersection(b.index)) or list(a)!=[*cat,*num] or list(b)!=list(a)
        or not len(a) or not len(b) or not len(a.columns)):
        raise ValueError('Invalid covariate support cohorts')
    xa,xb=a.to_numpy(float),b.to_numpy(float)
    if np.isinf(xa).any() or np.isinf(xb).any():raise ValueError('Infinite covariates')
    return xa,xb


def scale(x):
    x=np.asarray(x,float);v=x[np.isfinite(x)]
    if not len(v):return 0.
    lo,hi=np.quantile(v,[.05,.95]);width=float(hi-lo)
    return width if width>0 else float(np.ptp(v))


def mixed_distance(source,query,cat,num):
    """Source-only scaled mixed distance. Missing mismatch=1, both absent=0.

    Categorical values are compared only for equality. Continuous differences
    are scaled by TRAIN q95-q05 (fallback range), clipped at one. Constant
    source fields use equality. All fields have equal weight within a panel.
    Return source-source and query-source distances; query never sets scales.
    """
    a,b=checked_pair(source,query,cat,num)
    aa=np.zeros((len(a),len(a)),float);ba=np.zeros((len(b),len(a)),float)
    for j in range(a.shape[1]):
        col=a[:,j];s=scale(col) if j>=len(cat) else 0.
        def contribution(q):
            l=q[:,None];r=col[None,:]
            both=np.isnan(l)&np.isnan(r);one=np.isnan(l)^np.isnan(r)
            if s>0:
                x=np.minimum(np.abs(l-r)/s,1.)
            else:x=(l!=r).astype(float)
            return np.where(both,0.,np.where(one,1.,x))
        aa+=contribution(col);ba+=contribution(b[:,j])
    aa/=a.shape[1];ba/=a.shape[1]
    if not np.isfinite(aa).all() or not np.isfinite(ba).all():raise ValueError('Invalid mixed distance')
    return aa,ba


def support(source,query,cat,num):
    if len(source)<=K:raise ValueError('Need >10 source patients')
    aa,ba=mixed_distance(source,query,cat,num)
    np.fill_diagonal(aa,np.inf)  # no self-neighbor, including duplicates by value
    nearest=lambda z:np.partition(z,K-1,axis=1)[:,:K].mean(1)
    loo=nearest(aa);d=nearest(ba);cut=float(np.quantile(loo,SUPPORT_QUANTILE))
    details=dict(source_n=len(source),query_n=len(query),source_mean=float(loo.mean()),
        threshold=cut,query_mean=float(d.mean()),query_median=float(np.median(d)),
        query_p90=float(np.quantile(d,.9)),outside_n=int((d>cut).sum()),outside_fraction=float((d>cut).mean()))
    return pd.Series(d,index=query.index,name='distance'),pd.Series(d>cut,index=query.index,name='outside'),details


def shift_rows(source,query,cat,num):
    """Descriptive marginal shift; no target-dependent feature selection."""
    checked_pair(source,query,cat,num)
    rows=[]
    for c in (*cat,*num):
        s,t=source[c],query[c];a=s.dropna().to_numpy(float);b=t.dropna().to_numpy(float)
        out=dict(feature=c,kind='categorical' if c in cat else 'continuous',
            source_n=len(s),query_n=len(t),source_observed=len(a),query_observed=len(b),
            source_missing=float(s.isna().mean()),query_missing=float(t.isna().mean()),
            missing_delta=float(t.isna().mean()-s.isna().mean()),total_variation=np.nan,
            source_median=np.nan,query_median=np.nan,median_shift_scaled=np.nan,
            query_observed_outside_source=np.nan)
        if c in cat:
            # Missing is an explicit state in TV, distinct from all numeric codes.
            u=s.astype('object').where(s.notna(),'missing').value_counts(normalize=True)
            v=t.astype('object').where(t.notna(),'missing').value_counts(normalize=True)
            union=u.index.union(v.index,sort=False)
            out['total_variation']=float(.5*(u.reindex(union,fill_value=0)-v.reindex(union,fill_value=0)).abs().sum())
            if len(b):out['query_observed_outside_source']=float((~np.isin(b,a)).mean())
        else:
            if len(a):out['source_median']=float(np.median(a))
            if len(b):
                out['query_median']=float(np.median(b))
                out['query_observed_outside_source']=float(((b<a.min())|(b>a.max())).mean()) if len(a) else 1.
            sc=scale(a)
            if sc>0 and len(b):out['median_shift_scaled']=float((np.median(b)-np.median(a))/sc)
        rows.append(out)
    return rows


def read_grid(path,p,jobs,domain=False):
    fields=['domain'] if domain else list(base.KEYS)
    data=pd.read_csv(path,dtype={ID:str},converters={c:float for c in model.COLUMNS})
    if list(data)!=[ID,*model.COLUMNS,*fields] or data.duplicated([*fields,ID]).any():
        raise ValueError('Unexpected verified OOF grid')
    key=fields[0] if domain else fields
    groups={k:g for k,g in data.groupby(key,sort=False)}
    if set(groups)!={k for k,_,_ in jobs}:raise ValueError('Incomplete verified OOF grid')
    out={}
    for k,a,v in jobs:
        g=groups[k].set_index(ID)
        if set(g.index)!=set(v) or len(a.intersection(v)) or set(a).union(v)!=set(p.index):
            raise ValueError('Held-out IDs differ from validated job')
        x=g.loc[v,list(model.COLUMNS)]
        if not x.apply(lambda s:s.between(0,1)).all().all():raise ValueError('Invalid OOF risks')
        expected=model.scores(x.trial_reference,x.v27_primary,x.kernel_control)
        for c in model.WEIGHTS:
            if not np.array_equal(x[c].to_numpy(),expected[c].to_numpy()):raise ValueError('Stored blend changed: '+c)
        out[k]=x
    return out


def clinical_groups(flags,clinical):
    """Prespecified code strata (no assumption about anonymized code meanings)."""
    if not flags.index.equals(clinical.index):raise ValueError('Clinical group alignment')
    out=flags.astype(float).copy()
    c=clinical.STAGEINIT
    out['stageinit_code8']=c.eq(8).astype(float).where(c.notna())
    for name in ('RECSTATUS1','RECSTATUS2','RECSTATUS3'):
        c=clinical[name]
        out[name.lower()+'_code1']=c.eq(1).astype(float).where(c.notna())
    sites=clinical.loc[:,list(panel.SITES)]
    count=sites.sum(axis=1,min_count=len(panel.SITES))
    out['metaloc_binary_count_ge2']=count.ge(2).astype(float).where(count.notna())
    c=clinical.ECOG_last
    out['ecog_last_code_ge1']=c.ge(1).astype(float).where(c.between(0,4))
    return out


def pair_rows(p,flags,x,outs,meta):
    if not p.index.equals(x.index) or not flags.index.equals(x.index):raise ValueError('Pair audit alignment')
    i,j=base.search.pairs(p)
    b=metrics.credits(i,j,x.v27_primary);h=metrics.credits(i,j,x.kernel_control)
    same=b==h
    masks=metrics.masks(p,flags.astype(float),i,j,x.v27_primary)
    masks.update({'component:agree':same,'component:disagree':~same})
    for name,q in outs.items():
        if not q.index.equals(x.index):raise ValueError('Support alignment')
        z=q.to_numpy(bool);left,right=z[i],z[j]
        masks.update({f'support:{name}:both_in':~left&~right,
                      f'support:{name}:mixed':left^right,f'support:{name}:both_out':left&right})
    result=[]
    for c in CANDIDATES:
        y=metrics.credits(i,j,x[c]);delta=y-b
        for name,m in masks.items():
            n=int(m.sum())
            if not n:continue
            d=delta[m]
            result.append(dict(**meta,stratum=name,candidate=c,pairs=n,share=n/len(i),supported=n>=MIN_PAIRS,
                baseline=float(b[m].mean()),score=float(y[m].mean()),gain=float(d.mean()),
                rescue=float(np.maximum(d,0).mean()),damage=float(np.maximum(-d,0).mean()),
                changed_fraction=float((d!=0).mean()),component_disagreement=float((~same[m]).mean())))
    r=x[['v27_primary','kernel_control','v39_primary']].rank(pct=True,method='average')
    def correlation(q):
        return float(r.v27_primary.corr(q)) if r.v27_primary.nunique()>1 and q.nunique()>1 else np.nan
    d=dict(**meta,patients=len(x),pairs=len(i),kernel_spearman=correlation(r.kernel_control),
        v39_spearman=correlation(r.v39_primary),
        kernel_mean_abs_rank_shift=float((r.kernel_control-r.v27_primary).abs().mean()),
        v39_mean_abs_rank_shift=float((r.v39_primary-r.v27_primary).abs().mean()),
        component_pair_disagreement=float((~same).mean()),
        v39_comparable_pair_change=float((metrics.credits(i,j,x.v39_primary)!=b).mean()))
    return result,d


def summarize(rows):
    keys=['scope','split','stratum','candidate']
    cols=['share','baseline','score','gain','rescue','damage','changed_fraction','component_disagreement']
    result=[]
    for key,g in rows.groupby(keys,sort=False):
        z=g[g.supported]
        rec=dict(zip(keys,key),folds_present=len(g),supported_folds=len(z),pairs=int(g.pairs.sum()),
            supported_pairs=int(z.pairs.sum()),positive_folds=int((z.gain>0).sum()))
        rec.update({c:float(z[c].mean()) if len(z) else np.nan for c in cols})
        result.append(rec)
    return pd.DataFrame(result)


def audit_jobs(p,flags,views,jobs,grid,domain=False):
    rows=[];support_rows=[];disagreement=[]
    for key,a,v in jobs:
        if domain:meta=dict(scope='domain',split=key,seed=0,fold=0)
        else:meta=dict(scope='outer',**dict(zip(base.KEYS,key)))
        outs={}
        for name,(cat,num) in PANELS.items():
            _,outs[name],info=support(views[name].loc[a],views[name].loc[v],cat,num)
            support_rows.append(dict(**meta,panel=name,**info))
        groups=clinical_groups(flags.loc[v],views['clinical'].loc[v])
        pairs,d=pair_rows(p.loc[v],groups,grid[key],outs,meta)
        rows.extend(pairs);disagreement.append(d)
        print('audit',meta['scope'],meta['split'],meta['seed'],meta['fold'],'done',flush=True)
    return rows,support_rows,disagreement


def target_audit(train,test,source,query):
    if len(train.index.intersection(test.index)):raise ValueError('Train/test IDs overlap')
    rows=[];shift=[]
    for study in (1,2):
        ids=test.index[test.STUDYTYPE.eq(study)]
        label='trial_preview' if study==1 else 'registry_preview'
        status='small_preview_descriptive_only' if len(ids)<MIN_PREVIEW_N else 'unlabeled_descriptive_only'
        if not len(ids):
            for name in PANELS:rows.append(dict(cohort=label,status='absent',panel=name,source_n=len(train),query_n=0))
            continue
        for name,(cat,num) in PANELS.items():
            a,b=source[name],query[name].loc[ids]
            _,_,info=support(a,b,cat,num)
            rows.append(dict(cohort=label,status=status,panel=name,**info))
            shift.extend(dict(cohort=label,status=status,panel=name,**r) for r in shift_rows(a,b,cat,num))
    return pd.DataFrame(rows),pd.DataFrame(shift)


def compare_preview(test,v27,v39):
    """Optional identical-cohort public preview comparison; no outcome access."""
    def read(path):
        z=pd.read_csv(path,dtype={ID:str},converters={'prediction':float})
        if (list(z)!=[ID,'prediction'] or not z[ID].is_unique or z[ID].isna().any()
            or set(z[ID])!=set(test.index) or not z.prediction.between(0,1).all()):
            raise ValueError('Preview CSV differs from local visible cohort')
        return z.set_index(ID).prediction.loc[test.index]
    a,b=read(v27),read(v39);rows=[]
    for study in (1,2):
        ids=test.index[test.STUDYTYPE.eq(study)]
        if not len(ids):continue
        u,w=a.loc[ids],b.loc[ids];r,s=u.rank(pct=True),w.rank(pct=True)
        i,j=np.triu_indices(len(ids),1)
        disagree=np.sign(u.to_numpy()[i]-u.to_numpy()[j])!=np.sign(w.to_numpy()[i]-w.to_numpy()[j])
        rows.append(dict(studytype=study,n=len(ids),pairs=len(i),changed_pairs=int(disagree.sum()),
            mean_abs_rank_shift=float((r-s).abs().mean()),exact_prediction_parity=bool(u.equals(w)),
            status='visible_preview_no_labels'))
    return pd.DataFrame(rows)


def run(args):
    dest=args.dest.resolve()
    if not ROOT.resolve() in dest.parents:raise ValueError('V40 output must be under artifacts/v40')
    for name,path in vars(args).items():
        if name=='dest' or not isinstance(path,Path):continue
        q=path.resolve()
        if q==dest or q in dest.parents or dest in q.parents:raise ValueError('Output overlaps '+name)
    if (args.v27_preview is None)!=(args.v39_preview is None):raise ValueError('Supply both preview CSVs or neither')
    decision,manifest,_,_=verified.verify_inputs(args)
    print('V39 recovered manifest and bootstrap independently verified; no survival refits.',flush=True)
    p,flags,views=load_covariates(args.root,'train');te,_,teviews=load_covariates(args.root,'test')
    # Match the reviewed registry labels and patient order by unchanged file
    # hashes; verification above already rebuilt all 26 cache scores.
    if base.prior.train_hashes(engine,args.root)!=manifest['base_core']['train_files']:
        raise ValueError('Training data changed during V40 verification')
    jobs=list(base.jobs(p,'full'));domains=list(base.prior.holdouts(flags))
    grid=read_grid(args.results/'oof.csv',p,jobs)
    dgrid=read_grid(args.results/'domain_oof.csv',p,domains,True)
    with threadpool_limits(limits=1):
        f,s,d=audit_jobs(p,flags,views,jobs,grid)
        f2,s2,d2=audit_jobs(p,flags,views,domains,dgrid,True)
        target,shift=target_audit(p,te,views,teviews)
        domain_shift=pd.DataFrame([dict(domain=key,panel=name,**row)
            for key,a,v in domains for name,(cat,num) in PANELS.items()
            for row in shift_rows(views[name].loc[a],views[name].loc[v],cat,num)])
    pairs=pd.DataFrame(f+f2);supports=pd.DataFrame(s+s2);disagreements=pd.DataFrame(d+d2)
    summary=summarize(pairs)
    domain_summary=summary[(summary.scope=='domain')&(summary.stratum=='all')].copy()
    preview=(compare_preview(te,args.v27_preview,args.v39_preview) if args.v27_preview is not None else
        pd.DataFrame(columns=['studytype','n','pairs','changed_pairs','mean_abs_rank_shift','exact_prediction_parity','status']))
    choice=dict(protocol=PROTOCOL,diagnostic_only=True,promote=False,submission_ready=False,incumbent='V27',
        verified_v39_signature=manifest['signature'],outer_folds=len(jobs),domain_holdouts=len(domains),
        local_trial_preview_n=int(te.STUDYTYPE.eq(1).sum()),local_registry_preview_n=int(te.STUDYTYPE.eq(2).sum()),
        k=K,source_support_quantile=SUPPORT_QUANTILE,min_pairs=MIN_PAIRS,minimum_preview_n=MIN_PREVIEW_N,
        preview_comparison_supplied=args.v27_preview is not None,
        note='Repeated registry outcomes; pair strata are descriptive and correlated, not validation or routing rules. '
        'Two V39 domain comparators retain their documented recovery adapters. Test covariates are unlabeled local preview; '
        'no inference about hidden-test support, no target outcomes, no target-driven weight or model selection. V27 remains incumbent.')
    reports={'pair_folds.csv':pairs,'pair_summary.csv':summary,'support_by_job.csv':supports,
        'disagreement.csv':disagreements,'domain_summary.csv':domain_summary,'domain_feature_shift.csv':domain_shift,'target_support.csv':target,
        'target_feature_shift.csv':shift,'preview_disagreement.csv':preview}
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    # Write a new report bundle; manifest is the final success marker.
    with tempfile.TemporaryDirectory(dir=dest,prefix='.v40_') as tmp:
        t=Path(tmp)
        for name,x in reports.items():x.to_csv(t/name,index=False)
        base.atomic_json(t/'choice.json',choice)
        input_files={str(q.relative_to(args.root)):base.search.digest(q) for q in panel.source_files(engine,args.root,'test')}
        inputs=dict(protocol=PROTOCOL,v39_manifest_sha256=base.search.digest(args.results/'manifest.json'),
            v39_signature=manifest['signature'],train_hashes=manifest['base_core']['train_files'],test_hashes=input_files,
            code={str(q.name):base.search.digest(q) for q in (Path(__file__),Path(verified.__file__))},config=dict(panels=PANELS,k=K,quantile=SUPPORT_QUANTILE,min_pairs=MIN_PAIRS),
            optional_preview_sha256=None if args.v27_preview is None else {'v27':base.search.digest(args.v27_preview),'v39':base.search.digest(args.v39_preview)})
        base.atomic_json(t/'manifest.json',dict(**inputs,signature=base.prior.key_of(inputs),result_hashes={n:base.search.digest(t/n) for n in REPORTS}))
        (dest/'manifest.json').unlink(missing_ok=True)
        for name in (*REPORTS,'manifest.json'):(t/name).replace(dest/name)
    important=summary[(summary.scope=='outer')&(summary.candidate=='v39_primary')&
        (summary.stratum.str.startswith('support:')|summary.stratum.str.startswith('component:')|summary.stratum.eq('all'))]
    print(important[['split','stratum','supported_folds','pairs','gain','rescue','damage']].round(6).to_string(index=False),flush=True)
    print(target.round(4).to_string(index=False),flush=True)
    print(json.dumps(choice,indent=2),flush=True)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    base.v28.arguments(a);a.set_defaults(results=verified.RESULTS)
    a.add_argument('--cache',type=Path,default=base.ROOT/'cache')
    a.add_argument('--dest',type=Path,default=DEST)
    a.add_argument('--v27-preview',type=Path);a.add_argument('--v39-preview',type=Path)
    args=a.parse_args();os.umask(0o077);run(args)

if __name__=='__main__':main()
