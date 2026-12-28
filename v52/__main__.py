"""Standalone V52: censoring-adjusted multi-horizon boosting."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from v48 import data
from v49 import metric
from . import model,features

PROTOCOL='v52_independent_shared_horizon_boost_v1'
MATCHED={'registry_a':(8101,9203),'registry_b':(10301,11411)}
FRESH={'fresh_a':(12511,), 'fresh_b':(13613,)}
SEEDS={**MATCHED,**FRESH}
KEYS=['split','seed','fold']
NAMES=list(model.NAMES)
PRIMARY=model.PRIMARY
MIN_DRAWS=2000
MIN_GAIN=.002
DOMAIN_TOL=.005


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expected(mode):
    if mode=='smoke':
        return {(s,ns[0],1) for s,ns in MATCHED.items()}
    if mode=='screen':
        return {(s,ns[0],k) for s,ns in MATCHED.items() for k in range(1,6)}
    if mode=='full':
        return {(s,n,k) for s,ns in SEEDS.items() for n in ns for k in range(1,6)}
    raise ValueError('Unknown mode')


def partition(p,a,b):
    if (not a.is_unique or not b.is_unique or len(a.intersection(b))
            or set(a).union(b)!=set(p.index) or not len(b)
            or p.loc[a,'PROGRESS'].value_counts().reindex([0,1],fill_value=0).min()<5):
        raise ValueError('Invalid or insufficient source/query partition')


def jobs(p,mode):
    wanted=expected(mode)
    for s,ns in SEEDS.items():
        for seed in ns:
            for k,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(p,p.PROGRESS),1):
                if (s,seed,k) in wanted:
                    a,b=p.index[a],p.index[b];partition(p,a,b)
                    yield (s,seed,k),a,b,seed*100+k


def domains(cohort):
    p=cohort.patients
    for k,axis in enumerate(data.AXES):
        for value in (0,1):
            mask=cohort.flags[axis].eq(value)
            a,b=p.index[~mask],p.index[mask];partition(p,a,b)
            yield f'{axis}={value}',a,b,48017+2*k+value


def pairs(y):
    t=y.PROGRESSDAY.to_numpy(float);e=y.PROGRESS.to_numpy(int)
    i,j=np.nonzero((e[:,None]==1)&((t[:,None]<t)|((t[:,None]==t)&(e[None,:]==0))))
    if not len(i):
        raise ValueError('No comparable survival pairs')
    return i,j


def credit(risk,i,j):
    a,b=risk[i],risk[j]
    return (a>b).astype(float)+.5*(a==b)


def observe(cohort,a,b,seed,control_cohort):
    partition(cohort.patients,a,b)
    preds,info,feature_rows,search,support,curves=model.fit_outer(cohort,a,b,seed,control_cohort)
    x=pd.DataFrame({name:preds[name] for name in NAMES},index=b)
    for name,curve in curves.items():
        for k,h in enumerate(model.HORIZONS):
            x[f'{name}_risk_{int(h)}']=curve[:,k]
    if len(x)!=len(b) or not np.isfinite(x.to_numpy()).all() or not x.apply(lambda v:v.between(0,1)).all().all():
        raise ValueError('Invalid held-out risk')
    i,j=pairs(cohort.patients.loc[b]);c=credit(x[NAMES].to_numpy(float),i,j)
    pos=cohort.patients.index.get_indexer(b)
    event_time=cohort.patients.loc[b,'PROGRESSDAY'].to_numpy()-data.LANDMARK
    return x,c,pos[i],pos[j],event_time[i],info,feature_rows,search,support


def bootstrap(n,blocks,draws):
    counts=np.random.default_rng(202649).multinomial(n,np.full(n,1./n),size=draws).astype(float)
    out=[]
    for split,group in blocks.items():
        totals=np.zeros((draws,len(NAMES))); observed=[]
        for i,j,c in group:
            observed.append(c.mean(0))
            for start in range(0,draws,48):
                mult=counts[start:start+48]; w=mult[:,i]*mult[:,j]
                denom=w.sum(1,keepdims=True)
                totals[start:start+len(w)]+=(w@c)/np.where(denom>0,denom,np.nan)
        totals/=len(group);observed=np.asarray(observed)
        for k,name in enumerate(NAMES[:-1]):
            delta=totals[:,-1]-totals[:,k];delta=delta[np.isfinite(delta)]
            if not len(delta):
                raise ValueError('No valid paired bootstrap draws')
            lo,hi=np.quantile(delta,[.025,.975])
            obs=observed[:,-1]-observed[:,k]
            out.append(dict(split=split,model=PRIMARY,baseline=name,gain=float(obs.mean()),
                            lower=float(lo),upper=float(hi),wins=int((obs>0).sum()),
                            folds=len(group),draws=len(delta)))
    return pd.DataFrame(out,columns=['split','model','baseline','gain','lower','upper','wins','folds','draws'])


def compare_benchmark(path,root,folds,holdouts,version):
    """Read only verified benchmark summaries, after all new fitting is done."""
    path=Path(path);m=json.loads((path/'manifest.json').read_text())
    wanted_seeds={s:list(ns) for s,ns in MATCHED.items()}
    if version=='v46':
        core=m['core']
        sig=hashlib.sha256(json.dumps(core,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if m['signature']!=sig or core['protocol']!='v46_fresh_registry_shrinkage_v1' or core['seeds']!=wanted_seeds:
            raise ValueError('Unexpected V46 benchmark manifest')
        fingerprint=core['train_files'];cols={'v27_registry':'v27_registry','v45_primary':'v46_registry'}
        files=['train.csv',*(f'train/{n}.csv' for n in (*data.VISITS,*data.HISTORY))]
    elif version=='v48':
        if m['protocol']!='v48_independent_honest_survival_forest_v1' or m['seeds']!=wanted_seeds:
            raise ValueError('Unexpected V48 benchmark manifest')
        fingerprint=m['source_files'];cols={'history_forest':'v48_history_forest'}
        files=['train.csv',*(f'train/{n}.csv' for n in (*data.VISITS,*data.HISTORY))]
    elif version=='v50':
        if m['protocol']!='v50_independent_concordance_metric_v1' or m['seeds']!=wanted_seeds:
            raise ValueError('Unexpected V50 benchmark manifest')
        fingerprint=m['source_files'];cols={'rank_global':'v50_rank_global'}
        files=['train.csv',*(f'train/{n}.csv' for n in (*data.VISITS,*data.HISTORY))]
    else:
        raise ValueError('Unknown benchmark version')
    if m['mode']!='full' or any(fingerprint.get(rel)!=sha(root/rel) for rel in files):
        raise ValueError('Benchmark not full or source differs')
    result=[]
    for report,current,keys,scope in [('folds.csv',folds,KEYS,'fold'),('domain_holdouts.csv',holdouts,['domain'],'domain')]:
        if scope=='fold':current=current.loc[current.split.isin(MATCHED)]
        if current.empty:
            continue
        file=path/report
        if m['output_sha256'].get(report)!=sha(file):
            raise ValueError('Benchmark report modified: '+report)
        old=pd.read_csv(file)
        wanted={(s,n,k) for s,ns in MATCHED.items() for n in ns for k in range(1,6)} if scope=='fold' else {(f'{d}={v}',) for d in data.AXES for v in (0,1)}
        if set(old[keys].itertuples(index=False,name=None))!=wanted or len(old)!=len(wanted):
            raise ValueError('Incomplete benchmark grid: '+report)
        sizes=['fit_n','target_n','pairs']
        if not np.isfinite(old[list(cols)].to_numpy(float)).all() or not old[list(cols)].apply(lambda v:v.between(0,1)).all().all():
            raise ValueError('Invalid benchmark scores')
        joined=current[[*keys,*sizes,PRIMARY,'v50_global']].merge(old[[*keys,*sizes,*cols]].rename(columns=cols),
                    on=keys,how='left',validate='one_to_one',suffixes=('','_old'))
        if (len(joined)!=len(current) or joined[list(cols.values())].isna().any().any()
                or any(not joined[c].eq(joined[c+'_old']).all() for c in sizes)):
            raise ValueError('Benchmark partition sizes/pairs changed')
        if version=='v50' and not np.allclose(joined.v50_global,joined.v50_rank_global,rtol=0,atol=1e-12):
            raise ValueError('V50 control does not reproduce matched scores')
        for col in cols.values():
            joined[f'gain_over_{col}']=joined[PRIMARY]-joined[col]
        joined['scope']=scope
        result.append(joined.drop(columns=[c+'_old' for c in sizes]))
    return pd.concat(result,ignore_index=True)


def gate(mode,folds,summary,stable,paired,domain,fitinfo,featureinfo,search,matched):
    full=(mode=='full' and len(folds)==30 and set(folds[KEYS].itertuples(index=False,name=None))==expected('full')
          and len(domain)==6 and set(domain.domain)=={f'{a}={v}' for a in data.AXES for v in (0,1)})
    delta=summary.set_index('split')
    gain=delta[PRIMARY]-delta.v50_global
    own={name:(delta[PRIMARY]-delta[name]).to_dict() for name in NAMES[:-1]}
    lower={(r.split,r.baseline):float(r.lower) for r in paired.itertuples() if r.draws>=MIN_DRAWS}
    seeded=stable[PRIMARY]-stable.v50_global
    wins=folds.assign(win=folds[PRIMARY]>folds.v50_global).groupby('split').win.sum()
    domain_gain=domain[PRIMARY]-domain.v50_global if len(domain) else pd.Series(dtype=float)
    primary_info=fitinfo.loc[fitinfo.model.eq(PRIMARY)]
    control_info=fitinfo.loc[fitinfo.model.eq('v50_global')]
    nested=search.loc[search.model.isin(model.NEW)]
    n_jobs=len(folds)+len(domain)
    primary_features=featureinfo.loc[featureinfo.model.eq(PRIMARY)]
    identity=[k for k in ('scope','split','seed','fold','domain') if k in primary_features]
    support_grid=primary_features.assign(slope=primary_features.feature.str.contains(':slope30'),
                    profile=primary_features.feature.str.endswith(':fraction'),
                    recording=primary_features.feature.str.endswith(':records')).groupby(identity,dropna=False)[['slope','profile','recording']].any()
    checks=dict(full_grid=bool(full),
        matched_v50=bool('v50' in matched and full and len(matched['v50'])==26),
        representation_support=bool(len(primary_info)==n_jobs and
              len(support_grid)==n_jobs and support_grid.slope.all() and support_grid.profile.all() and not support_grid.recording.any()),
        nested_search=bool(len(nested)==n_jobs*len(model.NEW)*model.INNER_FOLDS*len(model.STAGES)
                         and int(nested.selected.sum())==n_jobs*len(model.NEW)*model.INNER_FOLDS),
        horizon_support=bool(primary_info.horizons.ge(4).all() and primary_info.last_supported_horizon.eq(model.HORIZON).all()),
        monotone_curves=bool(primary_info.monotone.eq(True).all()),
        control_fit=bool(control_info.learned.eq(True).all()),
        raw_history_increment=bool(len(delta)==4 and (delta[PRIMARY]-delta.broad_shared).gt(0).all()),
        shared_increment=bool(len(delta)==4 and (delta[PRIMARY]-delta.history_separate).gt(0).all()),
        material_gain=bool(len(delta)==4 and gain.ge(MIN_GAIN).all()),
        seed_consistency=bool(len(seeded)==6 and seeded.gt(0).all()),
        fold_consistency=bool(full and len(wins)==4 and all(wins.get(s,0)>=n for s,n in
                             [('registry_a',8),('registry_b',8),('fresh_a',4),('fresh_b',4)])),
        conditional_intervals=bool(all(lower.get((s,'v50_global'),-1)>0 for s in SEEDS)),
        domain_transport=bool(full and domain_gain.mean()>=.001 and domain_gain.min()>=-DOMAIN_TOL
                             and domain_gain.gt(0).sum()>=4))
    inc={};benchmark_pass=False
    if 'v46' in matched:
        b=matched['v46'];outer=b.loc[b.scope.eq('fold')]
        inc.update(outer.groupby('split')[['gain_over_v27_registry','gain_over_v46_registry']].mean().to_dict())
        d=b.loc[b.scope.eq('domain'),'gain_over_v27_registry']
        benchmark_pass=bool(full and len(outer)==20 and len(d)==6 and
                            outer.groupby('split').gain_over_v27_registry.mean().ge(.001).all()
                            and outer.groupby('split').gain_over_v46_registry.mean().ge(0).all()
                            and d.min()>=-DOMAIN_TOL and d.mean()>=0)
    for version,col in [('v48','gain_over_v48_history_forest'),('v50','gain_over_v50_rank_global')]:
        if version in matched:
            b=matched[version];inc.update(b.loc[b.scope.eq('fold')].groupby('split')[[col]].mean().to_dict())
    signal=bool(all(checks.values()))
    return dict(protocol=PROTOCOL,mode=mode,primary=PRIMARY,folds=len(folds),
                matched_folds=int(folds.split.isin(MATCHED).sum()),additional_folds=int(folds.split.isin(FRESH).sum()),
                domain_holdouts=len(domain),checks=checks,research_signal=signal,benchmark_pass=benchmark_pass,
                next_stage=bool(signal and benchmark_pass),promote=False,submission_ready=False,gain_over_controls=own,
                increments=dict(broad=(delta.broad_shared-delta.clinical_shared).to_dict(),
                                history_and_trajectory=(delta[PRIMARY]-delta.broad_shared).to_dict(),
                                shared_horizon=(delta[PRIMARY]-delta.history_separate).to_dict()),
                wins={s:int(v) for s,v in wins.items()},conditional_lower={f'{s}:{c}':v for (s,c),v in lower.items()},
                domain_mean_gain=float(domain_gain.mean()) if len(domain_gain) else None,
                domain_worst_gain=float(domain_gain.min()) if len(domain_gain) else None,
                gain_over_benchmarks=inc,
                stage_counts={name:{str(int(k)):int(n) for k,n in part.stage.value_counts().items()}
                              for name,part in fitinfo.loc[fitinfo.model.isin(model.NEW)].groupby('model')},
                note='Independent raw-feature horizon boosting. IPCW estimated source-only; three nested folds select stage count. Shared model monotonic in residual horizon; independent heads isotonic-projected; risk integrates piecewise-linear CDF over 1095 residual days. Recording count block excluded but recording proxies may remain. History and trajectory added together; not isolated causal effects. Reused 30 V51 splits, not independent labeled trial validation. Conditional bootstrap excludes refitting/selection uncertainty. V50 control uses original V48 raw data; prior summaries read after fitting. No V13/legacy predictions in new fitting, no test data or automatic submission.')


def run(args):
    root=args.root.resolve();dest=args.dest.resolve()
    for source in [root,*(x.resolve() for x in (args.benchmark,args.v48,args.v50) if x)]:
        if source==dest or dest.is_relative_to(source) or source.is_relative_to(dest):
            raise ValueError('Output overlaps input')
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError('Output folder is not empty; choose a new --dest')
    input_files=[root/'train.csv',*(root/'train'/f'{n}.csv' for n in (*data.VISITS,*data.HISTORY))]
    fingerprints={str(path.relative_to(root)):sha(path) for path in input_files}
    control_cohort=data.load_source(root)
    cohort=features.enrich(root);p=cohort.patients
    if not p.index.equals(control_cohort.patients.index):raise ValueError('Control cohort mismatch')
    requested=list(jobs(p,args.mode));holdouts=list(domains(cohort)) if args.mode=='full' else []
    print(f'V52 standalone multi-horizon boosting; source={len(p)}, raw broad numeric={len(cohort.numeric["broad"].columns)}, folds={len(requested)}, domains={len(holdouts)}',flush=True)
    records=[];drows=[];oof=[];fitinfo=[];featureinfo=[];searchinfo=[];supportinfo=[];windows=[];blocks={}
    def evaluate(a,b,seed,identity):
        started=perf_counter()
        x,c,i,j,event_time,info,frows,search,support=observe(cohort,a,b,seed,control_cohort)
        row=dict(**identity,fit_n=len(a),target_n=len(b),pairs=len(c),**dict(zip(NAMES,c.mean(0))))
        scope='domain' if 'domain' in identity else 'fold'
        fitinfo.extend([dict(scope=scope,**identity,**r) for r in info])
        featureinfo.extend([dict(scope=scope,**identity,**r) for r in frows])
        searchinfo.extend([dict(scope=scope,**identity,**r) for r in search])
        supportinfo.extend([dict(scope=scope,**identity,**r) for r in support])
        for label,mask in [('early',event_time<=365),('late',event_time>365)]:
            scores=dict(zip(NAMES,c[mask].mean(0))) if mask.any() else {m:np.nan for m in NAMES}
            windows.append(dict(scope=scope,**identity,window=label,pairs=int(mask.sum()),**scores))
        print(scope,' '.join(str(v) for v in identity.values()),'done',
              ' '.join(f'{n}={row[n]:.5f}' for n in NAMES),f'{perf_counter()-started:.1f}s',flush=True)
        return row,x,c,i,j
    for key,a,b,seed in requested:
        print('outer',*key,'starting',flush=True)
        identity=dict(zip(KEYS,key));row,x,c,i,j=evaluate(a,b,seed,identity)
        records.append(row);oof.append(x.reset_index().assign(**identity))
        blocks.setdefault(key[0],[]).append((i,j,c))
    for name,a,b,seed in holdouts:
        print('domain',name,'starting',flush=True)
        row,*_=evaluate(a,b,seed,dict(domain=name));drows.append(row)
    folds=pd.DataFrame(records);domain=pd.DataFrame(drows,columns=['domain','fit_n','target_n','pairs',*NAMES])
    summary=folds.groupby('split')[NAMES].mean().reset_index()
    stable=folds.groupby(['split','seed'])[NAMES].mean().reset_index()
    fitinfo=pd.DataFrame(fitinfo)
    print('All nested horizon fits completed; paired patient bootstrap starting.',flush=True)
    paired=bootstrap(len(p),blocks,args.draws) if args.draws else pd.DataFrame(columns=['split','model','baseline','gain','lower','upper','wins','folds','draws'])
    matched={}
    for version,path in [('v46',args.benchmark),('v48',args.v48),('v50',args.v50)]:
        if path:
            matched[version]=compare_benchmark(path,root,folds,domain,version)
    decision=gate(args.mode,folds,summary,stable,paired,domain,fitinfo,pd.DataFrame(featureinfo),pd.DataFrame(searchinfo),matched)
    if any(sha(root/k)!=v for k,v in fingerprints.items()):
        raise ValueError('Raw input changed during run')
    dest.mkdir(parents=True,exist_ok=True,mode=0o700)
    report={'summary.csv':summary,'folds.csv':folds,'stability.csv':stable,'paired.csv':paired,
            'domain_holdouts.csv':domain,'fit_diagnostics.csv':fitinfo,'window_folds.csv':pd.DataFrame(windows),
            'feature_columns.csv':pd.DataFrame(featureinfo),'inner_search.csv':pd.DataFrame(searchinfo),'horizon_support.csv':pd.DataFrame(supportinfo),
            'oof.csv':pd.concat(oof,ignore_index=True)}
    for name,result in matched.items():
        report[f'benchmark_{name}.csv']=result
    for name,f in report.items():
        f.to_csv(dest/name,index=False)
    (dest/'feature_audit.json').write_text(json.dumps(cohort.audit,indent=2))
    manifest=dict(protocol=PROTOCOL,mode=args.mode,draws=args.draws,source_files=fingerprints,
                  code={q.name:sha(q) for q in sorted(Path(__file__).parent.glob('*.py')) if not q.name.startswith('test_')},
                  benchmark_manifests={k:sha(v/'manifest.json') for k,v in [('v46',args.benchmark),('v48',args.v48),('v50',args.v50)] if v},
                  seeds=SEEDS,matched_seeds=MATCHED,fresh_seeds=FRESH,raw_loader_sha256=sha(data.__file__),
                  v49_metric_sha256=sha(metric.__file__),v49_model_sha256=sha(model.v51.v49.__file__),v50_model_sha256=sha(model.v51.v50.__file__),
                  v51_control_sha256=sha(model.v51.__file__),horizons=model.HORIZONS.tolist(),
                  output_sha256={name:sha(dest/name) for name in [*report,'feature_audit.json']})
    for name,obj in [('manifest.json',manifest),('choice.json',decision)]:
        temp=dest/(name+'.tmp');temp.write_text(json.dumps(obj,indent=2,allow_nan=False));temp.replace(dest/name)
    print(summary.to_string(index=False),'\n',json.dumps(decision,indent=2),flush=True)
    return decision


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('mode',choices=['smoke','screen','full'])
    a.add_argument('--root',type=Path,default=Path('data/raw'))
    a.add_argument('--dest',type=Path)
    a.add_argument('--draws',type=int)
    a.add_argument('--benchmark',type=Path,help='Optional completed V46 full reports')
    a.add_argument('--v48',type=Path,help='Optional V48 complete full reports')
    a.add_argument('--v50',type=Path,help='Optional V50 complete full reports; required for positive research gate')
    args=a.parse_args()
    if args.dest is None: args.dest=Path('artifacts/v52')/args.mode
    if args.draws is None: args.draws=MIN_DRAWS if args.mode=='full' else 0
    if args.draws<0: a.error('Negative draw count')
    os.umask(0o077)
    with threadpool_limits(limits=1):
        run(args)


if __name__=='__main__':
    main()
