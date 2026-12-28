"""Standalone V48: three feature views, an honest survival forest, matched evaluation."""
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

from . import data, forest

PROTOCOL='v48_independent_honest_survival_forest_v1'
SEEDS={'registry_a':(8101,9203),'registry_b':(10301,11411)}
KEYS=['split','seed','fold']
NAMES=list(forest.NAMES)
PRIMARY=forest.PRIMARY
MIN_DRAWS=2000
MIN_GAIN=.002
DOMAIN_TOL=.005


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expected(mode):
    if mode=='smoke':
        return {(s,ns[0],1) for s,ns in SEEDS.items()}
    if mode=='screen':
        return {(s,ns[0],k) for s,ns in SEEDS.items() for k in range(1,6)}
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


def observe(cohort,a,b,seed,n_trees=forest.N_TREES):
    partition(cohort.patients,a,b)
    enc=data.Encoder().fit(cohort,a)
    source=enc.transform(cohort,a)
    query=enc.transform(cohort,b)
    y=cohort.patients.loc[a]
    preds,info,importance=forest.fit_views(source,query,y.PROGRESSDAY.to_numpy()-data.LANDMARK,
                                          y.PROGRESS.to_numpy(),seed,n_trees)
    if any(not f.index.equals(b) for f in preds.values()):
        raise ValueError('Held-out predictions misaligned')
    x=pd.DataFrame({name:preds[name].risk for name in NAMES},index=b)
    for h in (180,365,730):
        x[f'{PRIMARY}_risk_{h}']=preds[PRIMARY][f'risk_{h}']
    i,j=pairs(cohort.patients.loc[b]);c=credit(x[NAMES].to_numpy(float),i,j)
    pos=cohort.patients.index.get_indexer(b)
    event_time=cohort.patients.loc[b,'PROGRESSDAY'].to_numpy()-data.LANDMARK
    return x,c,pos[i],pos[j],event_time[i],info,importance


def bootstrap(n,blocks,draws):
    counts=np.random.default_rng(202648).multinomial(n,np.full(n,1./n),size=draws).astype(float)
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
    wanted_seeds={s:list(ns) for s,ns in SEEDS.items()}
    if version=='v46':
        core=m['core']
        sig=hashlib.sha256(json.dumps(core,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if m['signature']!=sig or core['protocol']!='v46_fresh_registry_shrinkage_v1' or core['seeds']!=wanted_seeds:
            raise ValueError('Unexpected V46 benchmark manifest')
        fingerprint=core['train_files'];cols={'v27_registry':'v27_registry','v45_primary':'v46_registry'}
        files=['train.csv',*(f'train/{n}.csv' for n in (*data.VISITS,*data.HISTORY))]
    elif version=='v47':
        if m['protocol']!='v47_independent_functional_piecewise_exponential_v1' or m['seeds']!=wanted_seeds:
            raise ValueError('Unexpected V47 benchmark manifest')
        fingerprint=m['source_files'];cols={'functional_tv':'v47_functional_tv'}
        files=['train.csv',*(f'train/{n}.csv' for n in data.VISITS)]
    else:
        raise ValueError('Unknown benchmark version')
    if m['mode']!='full' or any(fingerprint.get(rel)!=sha(root/rel) for rel in files):
        raise ValueError('Benchmark not full or source differs')
    result=[]
    for report,current,keys,scope in [('folds.csv',folds,KEYS,'fold'),('domain_holdouts.csv',holdouts,['domain'],'domain')]:
        if current.empty:
            continue
        file=path/report
        if m['output_sha256'].get(report)!=sha(file):
            raise ValueError('Benchmark report modified: '+report)
        old=pd.read_csv(file)
        wanted=expected('full') if scope=='fold' else {(f'{d}={v}',) for d in data.AXES for v in (0,1)}
        if set(old[keys].itertuples(index=False,name=None))!=wanted or len(old)!=len(wanted):
            raise ValueError('Incomplete benchmark grid: '+report)
        sizes=['fit_n','target_n','pairs']
        if not np.isfinite(old[list(cols)].to_numpy(float)).all() or not old[list(cols)].apply(lambda v:v.between(0,1)).all().all():
            raise ValueError('Invalid benchmark scores')
        joined=current[[*keys,*sizes,PRIMARY]].merge(old[[*keys,*sizes,*cols]].rename(columns=cols),
                    on=keys,how='left',validate='one_to_one',suffixes=('','_old'))
        if (len(joined)!=len(current) or joined[list(cols.values())].isna().any().any()
                or any(not joined[c].eq(joined[c+'_old']).all() for c in sizes)):
            raise ValueError('Benchmark partition sizes/pairs changed')
        for col in cols.values():
            joined[f'gain_over_{col}']=joined[PRIMARY]-joined[col]
        joined['scope']=scope
        result.append(joined.drop(columns=[c+'_old' for c in sizes]))
    return pd.concat(result,ignore_index=True)


def gate(mode,folds,summary,stable,paired,domain,fitinfo,matched):
    full=(mode=='full' and len(folds)==20 and set(folds[KEYS].itertuples(index=False,name=None))==expected('full')
          and len(domain)==6 and set(domain.domain)=={f'{a}={v}' for a in data.AXES for v in (0,1)})
    delta=summary.set_index('split')
    own={name:(delta[PRIMARY]-delta[name]).to_dict() for name in NAMES[:-1]}
    lower={(r.split,r.baseline):float(r.lower) for r in paired.itertuples() if r.draws>=MIN_DRAWS}
    broad_gain=delta.broad_forest-delta.clinical_forest
    hist_gain=delta[PRIMARY]-delta.broad_forest
    seeded=stable[PRIMARY]-stable.clinical_forest
    wins=folds.assign(win=folds[PRIMARY]>folds.clinical_forest).groupby('split').win.sum()
    domain_gain=domain[PRIMARY]-domain.clinical_forest if len(domain) else pd.Series(dtype=float)
    feature_grid=fitinfo.loc[fitinfo.scope.eq('fold')].pivot(index=KEYS,columns='model',values='features')
    primary_info=fitinfo.loc[fitinfo.model.eq(PRIMARY)]
    checks=dict(full_grid=bool(full),
        additional_feature_support=bool(len(feature_grid)==len(folds) and (feature_grid.broad_forest>feature_grid.clinical_forest).all()
                                        and (feature_grid[PRIMARY]>feature_grid.broad_forest).all()),
        forest_support=bool(primary_info.trees.eq(forest.N_TREES).all() and primary_info.mean_leaves.ge(2).all()
                            and (primary_info.mean_fallback_leaves<.5*primary_info.mean_leaves).all()),
        broad_increment=bool(len(broad_gain)==2 and broad_gain.gt(0).all()),
        history_increment=bool(len(hist_gain)==2 and hist_gain.gt(0).all()),
        material_gain=bool(len(delta)==2 and delta[PRIMARY].sub(delta.clinical_forest).ge(MIN_GAIN).all()),
        seed_consistency=bool(len(seeded)==4 and seeded.gt(0).all()),
        fold_consistency=bool(full and len(wins)==2 and wins.ge(8).all()),
        conditional_intervals=bool(all(lower.get((s,c),-1)>0 for s in SEEDS for c in NAMES[:-1])),
        domain_transport=bool(full and domain_gain.mean()>=.001 and domain_gain.min()>=-DOMAIN_TOL and domain_gain.gt(0).sum()>=4))
    inc={};benchmark_pass=False
    if 'v46' in matched:
        b=matched['v46']; outer=b.loc[b.scope.eq('fold')]
        inc.update(outer.groupby('split')[['gain_over_v27_registry','gain_over_v46_registry']].mean().to_dict())
        d=b.loc[b.scope.eq('domain'),'gain_over_v27_registry']
        benchmark_pass=bool(full and len(outer)==20 and len(d)==6 and
                            outer.groupby('split').gain_over_v27_registry.mean().ge(.001).all()
                            and outer.groupby('split').gain_over_v46_registry.mean().ge(0).all()
                            and d.min()>=-DOMAIN_TOL and d.mean()>=0)
    if 'v47' in matched:
        b=matched['v47'];inc.update(b.loc[b.scope.eq('fold')].groupby('split')[['gain_over_v47_functional_tv']].mean().to_dict())
    signal=bool(all(checks.values()))
    return dict(protocol=PROTOCOL,mode=mode,primary=PRIMARY,trees=forest.N_TREES,folds=len(folds),domain_holdouts=len(domain),
                checks=checks,research_signal=signal,benchmark_pass=benchmark_pass,next_stage=bool(signal and benchmark_pass),
                promote=False,submission_ready=False,gain_over_controls=own,
                broad_increment=broad_gain.to_dict(),history_increment=hist_gain.to_dict(),
                wins={s:int(v) for s,v in wins.items()},conditional_lower={f'{s}:{c}':v for (s,c),v in lower.items()},
                domain_mean_gain=float(domain_gain.mean()) if len(domain_gain) else None,
                domain_worst_gain=float(domain_gain.min()) if len(domain_gain) else None,
                gain_over_benchmarks=inc,
                note='Standalone raw-data forest. Honest structure/estimation patient partition within each tree. Benchmark scores are read only after fitting; no incumbent prediction or V13 feature/model used. Previously studied registry patients and matched seeds; not independently labeled trial validation. Conditional patient bootstrap omits training/model-selection uncertainty. V46 survey domain comparators retain their documented schema adapters. No paired incumbent interval, automatic promotion or submission.')


def run(args,n_trees=forest.N_TREES):
    root=args.root.resolve();dest=args.dest.resolve()
    for source in [root,*(x.resolve() for x in (args.benchmark,args.v47) if x)]:
        if source==dest or dest.is_relative_to(source) or source.is_relative_to(dest):
            raise ValueError('Output overlaps input')
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError('Output folder is not empty; choose a new --dest')
    input_files=[root/'train.csv',*(root/'train'/f'{n}.csv' for n in (*data.VISITS,*data.HISTORY))]
    fingerprints={str(path.relative_to(root)):sha(path) for path in input_files}
    cohort=data.load_source(root);p=cohort.patients
    requested=list(jobs(p,args.mode));holdouts=list(domains(cohort)) if args.mode=='full' else []
    print(f'V48 standalone honest forest; source={len(p)}, raw broad numeric={len(cohort.numeric["broad"].columns)}, trees/model={n_trees}, folds={len(requested)}, domains={len(holdouts)}',flush=True)
    records=[];drows=[];oof=[];fitinfo=[];importance=[];windows=[];blocks={}
    def evaluate(a,b,seed,identity):
        started=perf_counter()
        x,c,i,j,event_time,info,imp=observe(cohort,a,b,seed,n_trees)
        row=dict(**identity,fit_n=len(a),target_n=len(b),pairs=len(c),**dict(zip(NAMES,c.mean(0))))
        scope='domain' if 'domain' in identity else 'fold'
        fitinfo.extend([dict(scope=scope,**identity,**r) for r in info])
        importance.extend([dict(scope=scope,**identity,**r) for r in imp])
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
    print('All forest fits completed; paired patient bootstrap starting.',flush=True)
    paired=bootstrap(len(p),blocks,args.draws) if args.draws else pd.DataFrame(columns=['split','model','baseline','gain','lower','upper','wins','folds','draws'])
    matched={}
    for version,path in [('v46',args.benchmark),('v47',args.v47)]:
        if path:
            matched[version]=compare_benchmark(path,root,folds,domain,version)
    decision=gate(args.mode,folds,summary,stable,paired,domain,fitinfo,matched)
    if n_trees!=forest.N_TREES:
        # Internal test injection cannot pass an actual research gate.
        decision['trees']=n_trees
        decision.update(research_signal=False,benchmark_pass=False,next_stage=False)
    if any(sha(root/k)!=v for k,v in fingerprints.items()):
        raise ValueError('Raw input changed during run')
    dest.mkdir(parents=True,exist_ok=True,mode=0o700)
    report={'summary.csv':summary,'folds.csv':folds,'stability.csv':stable,'paired.csv':paired,
            'domain_holdouts.csv':domain,'fit_diagnostics.csv':fitinfo,'window_folds.csv':pd.DataFrame(windows),
            'split_importance.csv':pd.DataFrame(importance,columns=['scope',*KEYS,'domain','model','feature','splits','split_score_sum']),
            'oof.csv':pd.concat(oof,ignore_index=True)}
    for name,result in matched.items():
        report[f'benchmark_{name}.csv']=result
    for name,f in report.items():
        f.to_csv(dest/name,index=False)
    (dest/'feature_audit.json').write_text(json.dumps(cohort.audit,indent=2))
    manifest=dict(protocol=PROTOCOL,mode=args.mode,draws=args.draws,trees=n_trees,source_files=fingerprints,
                  code={q.name:sha(q) for q in sorted(Path(__file__).parent.glob('*.py')) if not q.name.startswith('test_')},
                  benchmark_manifests={k:sha(v/'manifest.json') for k,v in [('v46',args.benchmark),('v47',args.v47)] if v},
                  seeds=SEEDS,horizon=forest.HORIZON,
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
    a.add_argument('--v47',type=Path,help='Optional completed V47 full reports')
    args=a.parse_args()
    if args.dest is None: args.dest=Path('artifacts/v48')/args.mode
    if args.draws is None: args.draws=MIN_DRAWS if args.mode=='full' else 0
    if args.draws<0: a.error('Negative draw count')
    os.umask(0o077)
    with threadpool_limits(limits=1):
        run(args)


if __name__=='__main__':
    main()
