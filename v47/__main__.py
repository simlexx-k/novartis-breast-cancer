"""Standalone V47 evaluation; no V13 or incumbent model inputs."""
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

from . import data, model

PROTOCOL='v47_independent_functional_piecewise_exponential_v1'
# Match V46's held-out patient partitions for optional evaluation-only comparison.
# These are reused registry patients, not fresh external validation.
SEEDS={'registry_a':(8101,9203),'registry_b':(10301,11411)}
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
                    fit,query=p.index[a],p.index[b]
                    partition(p,fit,query)
                    yield (s,seed,k),fit,query


def domains(cohort):
    p=cohort.patients
    for axis in data.AXES:
        for value in (0,1):
            mask=cohort.flags[axis].eq(value)
            a,b=p.index[~mask],p.index[mask]
            partition(p,a,b)
            yield f'{axis}={value}',a,b


def pairs(y):
    t=y.PROGRESSDAY.to_numpy(float); e=y.PROGRESS.to_numpy(int)
    i,j=np.nonzero((e[:,None]==1)&((t[:,None]<t)|((t[:,None]==t)&(e[None,:]==0))))
    if not len(i):
        raise ValueError('No comparable pairs')
    return i,j


def credit(risk,i,j):
    a,b=risk[i],risk[j]
    return (a>b).astype(float)+.5*(a==b)


def observe(cohort,a,b):
    partition(cohort.patients,a,b)
    rep=data.Representation().fit(cohort,a)
    # Fitting and query transforms are explicit and separate. No outcomes from b
    # are given to the representation or survival fit.
    source=rep.transform(cohort,a)
    query=rep.transform(cohort,b)
    y=cohort.patients.loc[a]
    preds,info=model.fit_views(source,query,y.PROGRESSDAY.to_numpy()-data.LANDMARK,y.PROGRESS.to_numpy())
    if any(not frame.index.equals(b) for frame in preds.values()):
        raise ValueError('Prediction alignment failed')
    x=pd.DataFrame({name:preds[name].risk for name in NAMES},index=b)
    for h in (180,365,730):
        x[f'{PRIMARY}_risk_{h}']=preds[PRIMARY][f'risk_{h}']
    i,j=pairs(cohort.patients.loc[b])
    c=credit(x[NAMES].to_numpy(float),i,j)
    pos=cohort.patients.index.get_indexer(b)
    residual=cohort.patients.loc[b,'PROGRESSDAY'].to_numpy()-data.LANDMARK
    return x,c,pos[i],pos[j],residual[i],info,rep.support(cohort,b)


def bootstrap(n,blocks,draws):
    # Multiplicity bootstrap clustered at patient level, shared over all folds
    # and candidate/control predictions. Does not capture training uncertainty.
    counts=np.random.default_rng(202647).multinomial(n,np.full(n,1./n),size=draws).astype(float)
    out=[]
    for split,group in blocks.items():
        totals=np.zeros((draws,len(NAMES)))
        observed=[]
        for i,j,c in group:
            observed.append(c.mean(0))
            for start in range(0,draws,48):
                mult=counts[start:start+48]
                w=mult[:,i]*mult[:,j]
                denom=w.sum(1,keepdims=True)
                totals[start:start+len(w)]+=(w@c)/np.where(denom>0,denom,np.nan)
        totals/=len(group)
        observed=np.asarray(observed)
        for k,name in enumerate(NAMES[:-1]):
            delta=totals[:,-1]-totals[:,k]
            delta=delta[np.isfinite(delta)]
            if not len(delta):
                raise ValueError('No supported bootstrap draws')
            lo,hi=np.quantile(delta,[.025,.975])
            obs=observed[:,-1]-observed[:,k]
            out.append(dict(split=split,model=PRIMARY,baseline=name,gain=float(obs.mean()),
                       lower=float(lo),upper=float(hi),wins=int((obs>0).sum()),
                       folds=len(group),draws=len(delta)))
    return pd.DataFrame(out,columns=['split','model','baseline','gain','lower','upper','wins','folds','draws'])


def benchmark(path,root,folds,holdouts):
    """Compare only already-scored, verified V46 reporting tables after fitting."""
    path=Path(path)
    m=json.loads((path/'manifest.json').read_text())
    core=m['core']
    signature=hashlib.sha256(json.dumps(core,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if (m['mode']!='full' or m['signature']!=signature or core['protocol']!='v46_fresh_registry_shrinkage_v1'
            or core['seeds']!={s:list(ns) for s,ns in SEEDS.items()}):
        raise ValueError('Expected intact V46 full benchmark of identical fold seeds')
    for relative in ('train.csv',*(f'train/{t}.csv' for t in data.TABLES)):
        if core['train_files'].get(relative)!=sha(root/relative):
            raise ValueError('Benchmark source differs: '+relative)
    result=[]
    for report,current,keys,scope in [('folds.csv',folds,KEYS,'fold'),('domain_holdouts.csv',holdouts,['domain'],'domain')]:
        if current.empty:
            continue
        file=path/report
        if m['output_sha256'].get(report)!=sha(file):
            raise ValueError('Benchmark report changed: '+report)
        old=pd.read_csv(file)
        wanted=expected('full') if scope=='fold' else {(f'{d}={v}',) for d in data.AXES for v in (0,1)}
        if set(old[keys].itertuples(index=False,name=None))!=wanted or len(old)!=len(wanted):
            raise ValueError('Benchmark grid invalid: '+report)
        size=['fit_n','target_n','pairs']
        cols=['v27_registry','v45_primary']
        if not np.isfinite(old[cols].to_numpy(float)).all() or not old[cols].apply(lambda v:v.between(0,1)).all().all():
            raise ValueError('Invalid incumbent scores')
        joined=current[[*keys,*size,PRIMARY]].merge(old[[*keys,*size,*cols]],on=keys,
                    how='left',validate='one_to_one',suffixes=('','_old'))
        if len(joined)!=len(current) or joined[cols].isna().any().any() or any(
                not joined[c].eq(joined[c+'_old']).all() for c in size):
            raise ValueError('Benchmark counts or partitions do not match')
        for col in cols:
            joined[f'gain_over_{col}']=joined[PRIMARY]-joined[col]
        joined['scope']=scope
        result.append(joined.drop(columns=[c+'_old' for c in size]))
    if not result:
        raise ValueError('No matched benchmark rows')
    return pd.concat(result,ignore_index=True)


def gate(mode,folds,summary,stable,paired,domain,support,matched):
    full=(mode=='full' and len(folds)==20 and set(folds[KEYS].itertuples(index=False,name=None))==expected('full')
          and len(domain)==6 and set(domain.domain)=={f'{a}={v}' for a in data.AXES for v in (0,1)})
    delta=summary.set_index('split')
    own={name:(delta[PRIMARY]-delta[name]).to_dict() for name in NAMES[:-1]}
    lower={(row.split,row.baseline):row.lower for row in paired.itertuples() if row.draws>=MIN_DRAWS}
    # Point -> functional PH isolates trajectory representation; functional
    # PH -> functional TV isolates a time-varying effect. Prespecified primary.
    trajectory=(delta['functional_ph']-delta['point_ph'])
    time_gain=delta[PRIMARY]-delta['functional_ph']
    seeded=stable[PRIMARY]-stable['point_ph']
    wins=folds.assign(win=folds[PRIMARY]>folds.point_ph).groupby('split').win.sum()
    domain_gain=(domain[PRIMARY]-domain.point_ph) if len(domain) else pd.Series(dtype=float)
    supported=support.loc[support.scope.eq('fold') & support.used & support.fit_repeat.ge(30)]
    support_count=supported.groupby(KEYS).channel.nunique()
    checks=dict(full_grid=bool(full),trajectory_support=bool(len(support_count)==len(folds) and support_count.ge(3).all()),
                trajectory_increment=bool(len(trajectory)==2 and trajectory.ge(.001).all()),
                time_varying_increment=bool(len(time_gain)==2 and time_gain.gt(0).all()),
                material_gain=bool(len(delta)==2 and all(delta[PRIMARY].sub(delta[c]).ge(MIN_GAIN).all() for c in ('static_ph','point_ph'))),
                seed_consistency=bool(len(seeded)==4 and seeded.gt(0).all()),
                fold_consistency=bool(full and len(wins)==2 and wins.ge(8).all()),
                conditional_intervals=bool(all(lower.get((s,c),-1)>0 for s in SEEDS for c in ('static_ph','point_ph','functional_ph'))),
                domain_transport=bool(full and domain_gain.mean()>=.001 and domain_gain.min()>=-DOMAIN_TOL and domain_gain.gt(0).sum()>=4))
    inc={}; benchmark_pass=False
    if matched is not None:
        outer=matched.loc[matched.scope.eq('fold')]
        inc=outer.groupby('split')[['gain_over_v27_registry','gain_over_v45_primary']].mean().to_dict()
        d=matched.loc[matched.scope.eq('domain'),'gain_over_v27_registry']
        benchmark_pass=bool(full and len(outer)==20 and len(d)==6 and
                            outer.groupby('split').gain_over_v27_registry.mean().ge(.001).all()
                            and outer.groupby('split').gain_over_v45_primary.mean().ge(0).all()
                            and d.min()>=-DOMAIN_TOL and d.mean()>=0)
    signal=bool(all(checks.values()))
    return dict(protocol=PROTOCOL,mode=mode,primary=PRIMARY,folds=len(folds),domain_holdouts=len(domain),
                checks=checks,research_signal=signal,benchmark_supplied=matched is not None,
                benchmark_pass=benchmark_pass,next_stage=bool(signal and benchmark_pass),
                promote=False,submission_ready=False,gain_over_controls=own,
                trajectory_increment=trajectory.to_dict(),time_varying_increment=time_gain.to_dict(),
                wins={s:int(v) for s,v in wins.items()},
                conditional_lower={f'{s}:{c}':float(v) for (s,c),v in lower.items()},
                domain_mean_gain=float(domain_gain.mean()) if len(domain_gain) else None,
                domain_worst_gain=float(domain_gain.min()) if len(domain_gain) else None,
                gain_over_benchmarks=inc,
                note='Independent raw-data model, not independently labeled trial validation. No incumbent predictions, V13 features, or competition test data are used in fitting. Fixed residual 1095-day RMST risk; other horizons diagnostic only. Previously studied registry patients and matched seeds. Conditional bootstrap omits model refits and selection uncertainty. Optional benchmark uses fold/domain summaries only; two historical survey-domain references use documented schema adapters. No paired incumbent bootstrap, model selection, or automatic submission.')


def run(args):
    root=args.root.resolve(); dest=args.dest.resolve()
    if dest==root or dest.is_relative_to(root) or root.is_relative_to(dest):
        raise ValueError('Output must not overlap raw data')
    if args.benchmark:
        b=args.benchmark.resolve()
        if dest==b or dest.is_relative_to(b) or b.is_relative_to(dest):
            raise ValueError('Output must not overlap benchmark')
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError('Output folder is not empty; choose --dest for a new run')
    input_files=[root/'train.csv',*(root/'train'/f'{n}.csv' for n in data.TABLES)]
    fingerprints={str(path.relative_to(root)):sha(path) for path in input_files}
    cohort=data.load_source(root); p=cohort.patients
    requested=list(jobs(p,args.mode))
    holdouts=list(domains(cohort)) if args.mode=='full' else []
    print(f'V47 standalone raw landmark model; source={len(p)}, channels={len(cohort.channels)}, folds={len(requested)}, domains={len(holdouts)}',flush=True)
    records=[]; drows=[]; oof=[]; support=[]; fitinfo=[]; windows=[]; blocks={}
    def evaluate(a,b,identity):
        started=perf_counter()
        x,c,i,j,event_time,info,s=observe(cohort,a,b)
        row=dict(**identity,fit_n=len(a),target_n=len(b),pairs=len(c),**dict(zip(NAMES,c.mean(0))))
        scope='domain' if 'domain' in identity else 'fold'
        support.extend([dict(scope=scope,**identity,**r) for r in s])
        fitinfo.extend([dict(scope=scope,**identity,**r) for r in info])
        for label,mask in [('early',event_time<=365),('late',event_time>365)]:
            scores=dict(zip(NAMES,c[mask].mean(0))) if mask.any() else {m:np.nan for m in NAMES}
            windows.append(dict(scope=scope,**identity,window=label,pairs=int(mask.sum()),**scores))
        print(scope,' '.join(str(v) for v in identity.values()),'done',
              ' '.join(f'{n}={row[n]:.5f}' for n in NAMES),f'{perf_counter()-started:.1f}s',flush=True)
        return row,x,c,i,j
    for key,a,b in requested:
        identity=dict(zip(KEYS,key))
        print('outer',*key,'starting',flush=True)
        row,x,c,i,j=evaluate(a,b,identity)
        records.append(row)
        oof.append(x.reset_index().assign(**identity))
        blocks.setdefault(key[0],[]).append((i,j,c))
    for name,a,b in holdouts:
        print('domain',name,'starting',flush=True)
        row,*_=evaluate(a,b,dict(domain=name))
        drows.append(row)
    folds=pd.DataFrame(records); domain=pd.DataFrame(drows,columns=['domain','fit_n','target_n','pairs',*NAMES])
    summary=folds.groupby('split')[NAMES].mean().reset_index()
    stable=folds.groupby(['split','seed'])[NAMES].mean().reset_index()
    s=pd.DataFrame(support)
    print('All requested fits completed. Paired patient bootstrap starting.',flush=True)
    paired=bootstrap(len(p),blocks,args.draws) if args.draws else pd.DataFrame(
        columns=['split','model','baseline','gain','lower','upper','wins','folds','draws'])
    # Benchmark is deliberately not opened until all model fits and scores exist.
    matched=benchmark(args.benchmark,root,folds,domain) if args.benchmark else None
    decision=gate(args.mode,folds,summary,stable,paired,domain,s,matched)
    if any(sha(root/k)!=v for k,v in fingerprints.items()):
        raise ValueError('Raw source changed during run')
    dest.mkdir(parents=True,exist_ok=True,mode=0o700)
    reports={'summary.csv':summary,'folds.csv':folds,'stability.csv':stable,'paired.csv':paired,
             'domain_holdouts.csv':domain,'trajectory_support.csv':s,'fit_diagnostics.csv':pd.DataFrame(fitinfo),
             'window_folds.csv':pd.DataFrame(windows),'oof.csv':pd.concat(oof,ignore_index=True)}
    if matched is not None:
        reports['benchmark.csv']=matched
    for name,f in reports.items():
        f.to_csv(dest/name,index=False)
    manifest=dict(protocol=PROTOCOL,mode=args.mode,draws=args.draws,source_files=fingerprints,
                  code={q.name:sha(q) for q in sorted(Path(__file__).parent.glob('*.py')) if not q.name.startswith('test_')},
                  benchmark_manifest=sha(args.benchmark/'manifest.json') if args.benchmark else None,
                  seeds=SEEDS,horizon=model.HORIZON,
                  output_sha256={name:sha(dest/name) for name in reports})
    for name,obj in [('manifest.json',manifest),('choice.json',decision)]:
        temp=dest/(name+'.tmp')
        temp.write_text(json.dumps(obj,indent=2,allow_nan=False))
        temp.replace(dest/name)
    print(summary.to_string(index=False),'\n',json.dumps(decision,indent=2),flush=True)
    return decision


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('mode',choices=['smoke','screen','full'])
    a.add_argument('--root',type=Path,default=Path('data/raw'))
    a.add_argument('--dest',type=Path)
    a.add_argument('--draws',type=int)
    a.add_argument('--benchmark',type=Path,help='Optional completed V46 full report; read after fitting only')
    args=a.parse_args()
    if args.dest is None:
        args.dest=Path('artifacts/v47')/args.mode
    if args.draws is None:
        args.draws=MIN_DRAWS if args.mode=='full' else 0
    if args.draws<0:
        a.error('Negative draw count')
    os.umask(0o077)
    with threadpool_limits(limits=1):
        run(args)


if __name__=='__main__':
    main()
