"""Evaluate the V45 fixed registry overlay on new outer partitions and domains."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

import features
from v20 import search
from v20.report import bootstrap
from v45 import __main__ as prior
from . import instrument, replay

PROTOCOL='v46_fresh_registry_shrinkage_v1'
SEEDS={'registry_a':(8101,9203),'registry_b':(10301,11411)}
MIN_GAIN=.002
MIN_WINS=8
MIN_DRAWS=2000
MIN_DOMAIN_MEAN=.001
MAX_DOMAIN_LOSS=.005
MIN_DOMAIN_WINS=4
MIN_STRATUM_FOLDS=7
KEYS=search.KEYS
NAMES=prior.NAMES
DOMAINS={f'{axis}={k}' for axis in prior.AXES for k in (0,1)}
REPO=Path(__file__).resolve().parent.parent
DEPS=('features.py','peak_reference.py','probit.py','v14.py','v16.py','v17.py','v15.py','v15_report.py','nested_transfer.py',
      'v20/search.py','v20/inference.py','v20/report.py','v20/build.py','v24/instrument.py','v24/runtime.py','v45/__main__.py')


def dependency_versions():
    """Fingerprint required libraries and optional historical XGBoost metadata."""
    versions={'python':platform.python_version()}
    for name in ('numpy','pandas','scipy','scikit-learn','catboost','torch'):
        try:
            versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise RuntimeError(f"V46 required package metadata missing: {name}") from exc
    try:
        versions['xgboost']=importlib.metadata.version('xgboost')
    except importlib.metadata.PackageNotFoundError:
        # V19 included XGBoost in its historical fingerprint, but V46 does
        # not require it for the fingerprint. Record absence explicitly so
        # a later installation changes the cache signature. Actual worker
        # import errors still fail normally; no model/fitting fallback.
        versions['xgboost']=None
        print('V46 optional XGBoost metadata not available; recording null in cache signature.',flush=True)
    return versions


def expected(mode):
    if mode=='smoke': return {(s,ns[0],1) for s,ns in SEEDS.items()}
    if mode=='quick': return {(s,ns[0],k) for s,ns in SEEDS.items() for k in range(1,6)}
    if mode!='full': raise ValueError('Unknown V46 mode')
    return {(s,n,k) for s,ns in SEEDS.items() for n in ns for k in range(1,6)}


def jobs(p,mode):
    old={n for ns in search.SEEDS.values() for n in ns}|{4001,5011,6007,7001}
    new={n for ns in SEEDS.values() for n in ns}
    if len(new)!=4 or old.intersection(new): raise ValueError('V46 requires new seeds')
    wanted=expected(mode)
    for split,seeds in SEEDS.items():
        for seed in seeds:
            for k,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(p,p.PROGRESS),1):
                key=(split,seed,k)
                if key in wanted:
                    fit,query=p.index[a],p.index[b]
                    replay.validate_partition(p,fit,query)
                    yield key,fit,query,seed*100+k


def domains(p,flags):
    if not flags.index.equals(p.index) or tuple(flags)!=prior.AXES or flags.isna().any().any() or not flags.isin([0,1]).all().all():
        raise ValueError('Invalid registry domain flags')
    for k,axis in enumerate(prior.AXES):
        for value in (0,1):
            target=flags[axis].eq(value)
            a,b=p.index[~target],p.index[target]
            replay.validate_partition(p,a,b)
            yield f'{axis}={value}',a,b,46017+2*k+value


def verify_screen(root,oof,choice_file,reference,screen):
    """Verify frozen V20 choice and reconstruct the V45 decision from hashed summaries."""
    choice=prior.read_choice(choice_file,oof,root/'train.csv')
    search.reference_weights(reference)
    manifest=json.loads((screen/'manifest.json').read_text())
    decision=json.loads((screen/'choice.json').read_text())
    if manifest.get('protocol')!=prior.PROTOCOL or decision.get('protocol')!=prior.PROTOCOL:
        raise ValueError('Unexpected V45 protocol')
    required=(oof,choice_file,reference,root/'train.csv',*(root/'train'/f'{k}.csv' for k in features.VISITS))
    saved={Path(k).resolve():v for k,v in manifest['input_sha256'].items()}
    if set(saved)!=set(path.resolve() for path in required) or any(search.digest(path)!=saved[path.resolve()] for path in required):
        raise ValueError('V45 input provenance changed')
    files=('folds.csv','summary.csv','stability.csv','paired.csv','domain_pair_folds.csv','domain_pair_summary.csv')
    if set(manifest['output_sha256'])!=set(files) or any(search.digest(screen/name)!=manifest['output_sha256'][name] for name in files):
        raise ValueError('V45 report integrity failed')
    def read(name): return pd.read_csv(screen/name)
    summary=read('summary.csv').set_index('split'); stable=read('stability.csv').set_index(['split','seed'])
    current=prior.gate(summary,stable,read('folds.csv'),read('paired.csv'),read('domain_pair_summary.csv'),manifest['draws'])
    if (current['checks']!=decision.get('checks') or not current['screen_ready'] or not decision.get('screen_ready')
            or decision.get('promote') is not False or decision.get('submission_ready') is not False
            or decision.get('weight')!=prior.WEIGHT or decision.get('v20_weights')!=prior.V20_WEIGHTS
            or decision.get('folds')!=30 or set(summary.index)!=set(choice['score'])
            or not np.allclose(summary.v20,pd.Series(choice['score']).loc[summary.index],atol=1e-12,rtol=0)):
        raise ValueError('V45 screen did not pass the frozen gate')
    return dict(v45_manifest=search.digest(screen/'manifest.json'),v45_choice=search.digest(screen/'choice.json'),
                v20_choice=search.digest(choice_file),v19_oof=search.digest(oof))


def validate_data(root):
    p=features.read_table(root/'train.csv').set_index(features.ID)
    if (p.empty or not p.index.is_unique or p.index.hasnans or not p.STUDYTYPE.eq(2).all()
            or not p.PROGRESS.isin([0,1]).all() or not np.isfinite(p.PROGRESSDAY).all() or not p.PROGRESSDAY.gt(99).all()):
        raise ValueError('Invalid labeled registry source')
    files=[root/'train.csv']
    for k in (*features.VISITS,*features.HISTORY):
        path=root/'train'/f'{k}.csv'; t=features.read_table(path)
        if not t[features.ID].isin(p.index).all() or set(features.TARGETS+['STUDYTYPE']).intersection(t.columns):
            raise ValueError('Invalid source side table: '+k)
        files.append(path)
    flags=prior.data_flags(root,p)
    return p,flags,{str(path.relative_to(root)):search.digest(path) for path in files}


def observe(p,fit,query,seed,runner,domain=None):
    replay.validate_partition(p,fit,query)
    f,info=runner.predict(fit,query,seed,domain)
    if not f.index.equals(query): raise ValueError('Wrong held-out patients')
    y=p.loc[query]; i,j=search.pairs(y)
    block=search.Block((str(domain),0,0),f,f.rank(pct=True),i,j,y.PROGRESSDAY.to_numpy()[i]<=365)
    x=prior.controls(block)
    values=x.to_numpy(float); a,z=values[i],values[j]
    c=(a>z).astype(float)+.5*(a==z)
    pos=p.index.get_indexer(query)
    return block,x,c,pos[i],pos[j],info


def gate(summary,stable,folds,paired,group,domain,mode,draws):
    delta=summary.v45_primary-summary.v27_registry
    seed_gain=stable.v45_primary-stable.v27_registry
    wins=folds.assign(win=folds.v45_primary>folds.v27_registry).groupby('split').win.sum()
    base=paired.loc[paired.baseline.eq('v27_registry')]
    lower=base.set_index('split').lower
    supported=group.loc[~group.stratum.isin(['early','late']) & group.supported_folds.ge(MIN_STRATUM_FOLDS)]
    domain_gain=(domain.v45_primary-domain.v27_registry) if len(domain) else pd.Series(dtype=float)
    supported_domains=(len(domain)==6 and set(domain.domain)==DOMAINS and domain.pairs.ge(prior.MIN_PAIRS).all())
    full=mode=='full' and len(folds)==20 and set(folds[KEYS].itertuples(index=False,name=None))==expected('full')
    checks=dict(full_grid=bool(full and supported_domains),material_gain=bool(len(delta)==2 and delta.ge(MIN_GAIN).all()),
                seed_consistency=bool(len(seed_gain)==4 and seed_gain.gt(0).all()),
                fold_consistency=bool(full and len(wins)==2 and wins.ge(MIN_WINS).all()),
                conditional_intervals=bool(draws>=MIN_DRAWS and len(lower)==2 and lower.gt(0).all() and base.draws.ge(MIN_DRAWS).all()),
                domain_transport=bool(supported_domains and domain_gain.mean()>=MIN_DOMAIN_MEAN and domain_gain.min()>=-MAX_DOMAIN_LOSS and domain_gain.gt(0).sum()>=MIN_DOMAIN_WINS),
                collection_pair_support=bool(len(supported)==18),
                collection_pair_noninferiority=bool(len(supported)==18 and supported.gain.ge(-MAX_DOMAIN_LOSS).all()))
    return dict(protocol=PROTOCOL,mode=mode,folds=len(folds),domain_holdouts=len(domain),incumbent='V27',
        fixed_weight=prior.WEIGHT,v20_weights=prior.V20_WEIGHTS,checks=checks,
        submission_ready=bool(all(checks.values())),promote=False,
        gain_over_v27=delta.to_dict(),gain_over_v20=(summary.v45_primary-summary.v20).to_dict(),
        gain_over_v19_blend30=(summary.v45_primary-summary.v19_blend_30).to_dict(),
        wins={s:int(w) for s,w in wins.items()},conditional_lower=lower.to_dict(),
        seed_gain={f'{s}/{n}':float(v) for (s,n),v in seed_gain.items()},
        domain_mean_gain=float(domain_gain.mean()) if len(domain_gain) else None,
        domain_worst_gain=float(domain_gain.min()) if len(domain_gain) else None,
        domain_wins=int(domain_gain.gt(0).sum()),supported_strata=len(supported),
        worst_supported_stratum_gain=float(supported.gain.min()) if len(supported) else None,
        note='New stratified seeds, same previously studied registry patients. Actual Study 2 routing. Both compared ensembles use the same training-only compact adapter and, in the two survey domains, documented schema adapters. Domain holdouts exclude all target-group labels from fitting; domains overlap. Conditional bootstrap omits model-selection/training uncertainty. Study 1 unchanged by the fixed rule; no notebook, submission, automatic promotion, or independent clinical trial validation.')


def evaluate(p,flags,runner,mode,draws):
    rows,sl,by_split,drows=[],[],{},[]
    for key,a,b,seed in jobs(p,mode):
        start=perf_counter(); print('outer',*key,'starting',flush=True)
        block,x,c,i,j,info=observe(p,a,b,seed,runner)
        block.key=key
        means=dict(zip(NAMES,c.mean(axis=0)))
        rows.append(dict(zip(KEYS,key),fit_n=len(a),target_n=len(b),pairs=len(c),**info,**means))
        by_split.setdefault(key[0],[]).append((i,j,c))
        sl.extend(prior.mask_rows(block,flags,c))
        print(mode,*key,f"V27 {means['v27_registry']:.6f} V45 {means['v45_primary']:.6f} gain {means['v45_primary']-means['v27_registry']:.6f} reference_cache {info['reference_cache']} registry_cache {info['registry_cache']} {perf_counter()-start:.1f}s",flush=True)
    if mode=='full':
        for name,a,b,seed in domains(p,flags):
            start=perf_counter();print('domain',name,'starting',flush=True)
            _,x,c,_,_,info=observe(p,a,b,seed,runner,name)
            means=dict(zip(NAMES,c.mean(axis=0)))
            drows.append(dict(domain=name,fit_n=len(a),target_n=len(b),pairs=len(c),**info,**means))
            print('domain',name,'done',f"V27 {means['v27_registry']:.6f} V45 {means['v45_primary']:.6f} gain {means['v45_primary']-means['v27_registry']:.6f} {perf_counter()-start:.1f}s",flush=True)
    folds=pd.DataFrame(rows); domain=pd.DataFrame(drows)
    summary=folds.groupby('split')[list(NAMES)].mean()
    stable=folds.groupby(['split','seed'])[list(NAMES)].mean()
    detail=pd.DataFrame(sl); group=prior.summarize_strata(detail)
    print('All requested fits completed; paired patient bootstrap starting.',flush=True)
    paired=bootstrap(p,by_split,list(NAMES),draws) if draws else pd.DataFrame(columns=['split','model','baseline','gain','lower','upper','wins','folds','draws'])
    decision=gate(summary,stable,folds,paired,group,domain,mode,draws)
    reports={'summary.csv':summary.reset_index(),'stability.csv':stable.reset_index(),'folds.csv':folds,'paired.csv':paired,
             'domain_holdouts.csv':domain,'domain_pair_folds.csv':detail,'domain_pair_summary.csv':group}
    return reports,decision


def run(args):
    dest=Path(args.dest or Path('artifacts/v46')/args.mode)
    protected=(args.screen,args.root,args.oof.parent,args.choice.parent,args.reference.parent,args.cache)
    if any(dest.resolve()==q.resolve() or dest.resolve().is_relative_to(q.resolve()) for q in protected):
        raise ValueError('V46 output must not overwrite an upstream input or cache')
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    for name in ('choice.json','manifest.json'):(dest/name).unlink(missing_ok=True)
    prior_hashes=verify_screen(args.root,args.oof,args.choice,args.reference,args.screen)
    p,flags,files=validate_data(args.root)
    if len(p)!=1146: raise ValueError('Unexpected original registry cohort size')
    weights=search.reference_weights(args.reference); source=args.reference.read_text()
    scripts={str(d):instrument.digest(instrument.worker(source,d)) for d in (None,'surveys=0','surveys=1')}
    # Check every planned partition before the first expensive fit.
    outer=list(jobs(p,args.mode)); holdouts=list(domains(p,flags))
    deps={f:search.digest(REPO/f) for f in DEPS}
    deps.update({str(q.relative_to(REPO)):search.digest(q) for q in sorted((REPO/'v46').glob('*.py')) if not q.name.startswith('test_')})
    versions=dependency_versions()
    core=dict(protocol=PROTOCOL,source=search.REFERENCE_SHA,train_files=files,prior=prior_hashes,scripts=scripts,dependencies=deps,versions=versions,
              seeds=SEEDS,weight=prior.WEIGHT,v20_weights=prior.V20_WEIGHTS,threads={k:os.environ.get(k,'unset') for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','CUDA_VISIBLE_DEVICES')})
    signature=replay.key_of(core)
    cache=replay.Cache(args.cache/signature,signature)
    runner=replay.Replayer(args.root,source,weights,cache)
    print('Verified V45 frozen screen, true registry partitions, and all three pinned worker variants.',flush=True)
    print('V46 signature',signature,'outer folds',len(outer),'domain holdouts',len(holdouts) if args.mode=='full' else 0,flush=True)
    reports,decision=evaluate(p,flags,runner,args.mode,args.draws)
    if any(search.digest(args.root/path)!=sha for path,sha in files.items()) or search.digest(args.reference)!=search.REFERENCE_SHA:
        raise ValueError('Source files changed during run')
    if verify_screen(args.root,args.oof,args.choice,args.reference,args.screen)!=prior_hashes:
        raise ValueError('V45 provenance changed during run')
    for name,f in reports.items(): f.to_csv(dest/name,index=False)
    replay.atomic_json(dest/'manifest.json',dict(core=core,signature=signature,mode=args.mode,draws=args.draws,
                       output_sha256={name:search.digest(dest/name) for name in reports}))
    replay.atomic_json(dest/'choice.json',decision)
    print(reports['summary.csv'].to_string(index=False),'\n',json.dumps(decision,indent=2),flush=True)
    return decision


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['smoke','quick','full'])
    parser.add_argument('--root',type=Path,default=Path('data/raw'))
    parser.add_argument('--oof',type=Path,default=Path('artifacts/v19/full/oof.csv'))
    parser.add_argument('--choice',type=Path,default=Path('artifacts/v20/full/choice.json'))
    parser.add_argument('--reference',type=Path,default=Path('artifacts/research/peak/novartis-bc-v13-peak-072.py'))
    parser.add_argument('--screen',type=Path,default=Path('artifacts/v45/screen'))
    parser.add_argument('--cache',type=Path,default=Path('artifacts/v46/cache'))
    parser.add_argument('--dest',type=Path)
    parser.add_argument('--draws',type=int)
    args=parser.parse_args()
    args.draws=args.draws if args.draws is not None else (2000 if args.mode=='full' else 0)
    if args.draws<0: raise ValueError('Negative draw count')
    os.umask(0o077)
    with threadpool_limits(limits=1):run(args)


if __name__=='__main__':main()
