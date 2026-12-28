"""V54: domain-first validation of a fixed 80:10:10 independent ensemble."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from v48 import data
from v52 import features
from v53 import __main__ as audit
from . import model

PROTOCOL='v54_independent_fixed_trio_transport_v1'
SEEDS={'new_a':(14713,15727),'new_b':(16729,17737)}
MIN_GAIN=.002
DOMAIN_MEAN=.001
DOMAIN_WORST=-.003
DOMAIN_WINS=4
MIN_DRAWS=2000
MIN_WINS=8
KEYS=audit.KEYS
NAMES=list(model.NAMES)
HEADS=list(model.HEADS)
PRIMARY=model.PRIMARY


def dump(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)


def digest(obj):
    return hashlib.sha256(dump(obj).encode()).hexdigest()


def sha(path):
    return audit.sha(path)


def domain_jobs(c):
    p=c.patients
    for k,axis in enumerate(data.AXES):
        for value in (0,1):
            mask=c.flags[axis].eq(value)
            yield f'{axis}={value}',p.index[~mask],p.index[mask],48017+2*k+value


def outer_jobs(p):
    for split,seeds in SEEDS.items():
        for seed in seeds:
            for k,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(p,p.PROGRESS),1):
                yield (split,seed,k),p.index[a],p.index[b],seed*100+k


def check_partition(p,a,b):
    if (not a.is_unique or not b.is_unique or len(a.intersection(b))
            or set(a).union(b)!=set(p.index) or len(b)<2
            or p.loc[a,'PROGRESS'].value_counts().reindex([0,1],fill_value=0).min()<5):
        raise ValueError('Invalid source/query partition')


def fingerprints(root):
    return {k:sha(root/k) for k in audit.required_sources(52)}


def source_code():
    root=Path(__file__).resolve().parents[1]
    files=['v48/data.py','v49/metric.py','v49/model.py','v50/model.py','v51/model.py',
           'v52/features.py','v52/model.py','v53/__main__.py','v54/model.py','v54/__main__.py']
    return {k:sha(root/k) for k in files}


def verify_audit(path,raw):
    m=json.loads((path/'manifest.json').read_text())
    if m.get('protocol')!=audit.PROTOCOL or m.get('source_files')!=raw or m.get('seeds')!=json.loads(dump(audit.SEEDS)):
        raise ValueError('Unexpected V53 audit provenance')
    used=('choice.json','domain_comparison.csv')
    for name in used:
        if m.get('output_sha256',{}).get(name)!=sha(path/name):
            raise ValueError('V53 audit hash mismatch: '+name)
    decision=json.loads((path/'choice.json').read_text())
    if (decision.get('protocol')!=audit.PROTOCOL or decision.get('folds')!=30
            or decision.get('domain_holdouts')!=6 or not decision.get('diagnostic_only')
            or decision.get('fixed_blends',{}).get('blend_recent_20')!=model.WEIGHTS):
        raise ValueError('Unexpected V53 fixed diagnostic')
    d=audit.read_csv(path/'domain_comparison.csv')
    want=[(f'{axis}={value}',name) for axis in data.AXES for value in (0,1)
          for name in (model.JOINT,model.HISTORY)]
    current=d.loc[d.model.isin([model.JOINT,model.HISTORY])]
    audit.check_keys(current,['domain','model'],want,'V53 domain comparison')
    if not current[['baseline','score','gain']].apply(lambda x:np.isfinite(x).all()).all():
        raise ValueError('Nonfinite V53 scores')
    if not current[['baseline','score']].apply(lambda x:x.between(0,1).all()).all():
        raise ValueError('Invalid V53 domain scores')
    expected={}
    for dom,group in current.groupby('domain'):
        audit.close(group.baseline,group.baseline.iloc[0],dom+'/V53 baseline')
        expected[dom]={model.BASE:float(group.baseline.iloc[0]),**dict(zip(group.model,group.score))}
    return expected,{k:sha(path/k) for k in ('manifest.json',*used)}


def core(root,prior):
    raw=fingerprints(root)
    expected,prior_sha=verify_audit(prior,raw)
    obj=dict(protocol=PROTOCOL,source_files=raw,code=source_code(),v53=prior_sha,
             versions={'python':platform.python_version(),**{k:importlib.metadata.version(k) for k in
                        ('numpy','pandas','scipy','scikit-learn','threadpoolctl')}},
             weights=model.WEIGHTS,seeds=json.loads(dump(SEEDS)),domain_seed=48017,
             thresholds=dict(domain_mean=DOMAIN_MEAN,domain_worst=DOMAIN_WORST,domain_wins=DOMAIN_WINS,
                             min_gain=MIN_GAIN,min_draws=MIN_DRAWS,min_wins=MIN_WINS))
    return obj,expected


def validate_heads(f,b):
    if (not f.index.equals(b) or not f.index.is_unique or list(f.columns)!=HEADS
            or not np.isfinite(f.to_numpy(float)).all()
            or not f[model.HISTORY].between(0,1).all() or not f[model.BASE].between(0,1).all()):
        raise ValueError('Invalid component score capture')


def validate_search(search,info,n):
    for name,settings,folds,chosen in [(model.JOINT,model.ranker.PENALTIES,model.ranker.INNER_FOLDS,info['l2']),
                                        (model.HISTORY,model.horizon.STAGES,model.horizon.INNER_FOLDS,info['stage'])]:
        rows=[r for r in search if r['model']==name]
        if len(rows)!=len(settings)*folds or {(r['inner_fold'],r['setting']) for r in rows}!={(i,s) for i in range(1,folds+1) for s in settings}:
            raise ValueError('Incomplete nested search: '+name)
        if any(r['fit_n']+r['target_n']!=n or not 0<=r['cindex']<=1 or bool(r['selected'])!=(r['setting']==chosen) for r in rows):
            raise ValueError('Invalid nested search: '+name)
        calculated=max(settings,key=lambda q:np.mean([r['cindex'] for r in rows if r['setting']==q]))
        if chosen!=calculated:raise ValueError('Nested choice mismatch: '+name)


def capture(original,enriched,a,b,seed,cache,signature,identity):
    check_partition(original.patients,a,b)
    job=dict(signature=signature,identity=identity,seed=seed,source_ids=a.tolist(),target_ids=b.tolist())
    key=digest(job)
    path=cache/key
    if path.exists():
        m=json.loads((path/'manifest.json').read_text())
        if m.get('job')!=job or m.get('oof_sha256')!=sha(path/'heads.csv') or m.get('fit_sha256')!=sha(path/'fit.json'):
            raise ValueError('Corrupt cache: '+str(path))
        f=audit.read_csv(path/'heads.csv').set_index(data.ID)
        fit=json.loads((path/'fit.json').read_text())
        search,info=fit['search'],fit['info']
        validate_heads(f,b);validate_search(search,info,len(a))
        return f,search,info,True,key
    f,search,info=model.fit_outer(original,enriched,a,b,seed)
    validate_heads(f,b);validate_search(search,info,len(a))
    cache.mkdir(parents=True,exist_ok=True,mode=0o700)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        temp=Path(tmp)
        f.to_csv(temp/'heads.csv',index_label=data.ID)
        (temp/'fit.json').write_text(dump(dict(search=search,info=info)))
        (temp/'manifest.json').write_text(dump(dict(job=job,oof_sha256=sha(temp/'heads.csv'),fit_sha256=sha(temp/'fit.json'))))
        # A complete directory becomes visible at once; incomplete fits never become cache hits.
        temp.rename(path)
    return f,search,info,False,key


def observe(p,flags,a,b,head,identity):
    validate_heads(head,b)
    f=model.blend(head)
    i,j=audit.pairs(p.loc[b]);c=audit.credit(f[NAMES].to_numpy(float),i,j)
    row=dict(**identity,fit_n=len(a),target_n=len(b),pairs=len(i),**dict(zip(NAMES,c.mean(0))))
    row['gain']=float(row[PRIMARY]-row[model.BASE])
    d=p.loc[b,'PROGRESSDAY'].to_numpy(float)[i]-data.LANDMARK
    base=c[:,NAMES.index(model.BASE)]
    candidate=c[:,NAMES.index(PRIMARY)]
    rank=audit.rank01(f[model.BASE])
    near=np.abs(rank[i]-rank[j])<=.1+1e-12
    strata={'all':np.ones(len(i),bool),'early':d<=365,'late':d>365,'near':near,'far':~near}
    for axis in data.AXES:
        v=flags.loc[b,axis].to_numpy(bool)
        strata.update({axis+'=0':~v[i]&~v[j],axis+'=1':v[i]&v[j],axis+':mixed':v[i]!=v[j]})
    parts=[dict(**identity,stratum=k,pairs=int(mask.sum()),supported=bool(mask.sum()>=100),
                **(audit.decomposition(base[mask],candidate[mask]) if mask.any() else {})) for k,mask in strata.items()]
    pos=p.index.get_indexer(b)
    return row,parts,(pos[i],pos[j],c,NAMES),f


def verify_replay(row,expected):
    for head,value in expected.items():
        audit.close(row[head],value,row['domain']+'/'+head)


def domain_gate(rows):
    wanted={(f'{a}={v}',) for a in data.AXES for v in (0,1)}
    audit.check_keys(rows,['domain'],wanted,'V54 domains')
    gains=rows.gain.to_numpy(float)
    if not np.isfinite(gains).all():raise ValueError('Invalid domain gains')
    checks=dict(full_domains=len(rows)==6,mean_gain=bool(gains.mean()>=DOMAIN_MEAN),
                worst_gain=bool(gains.min()>=DOMAIN_WORST),domain_wins=bool((gains>0).sum()>=DOMAIN_WINS))
    return dict(domain_ready=bool(all(checks.values())),checks=checks,
                domain_mean_gain=float(gains.mean()),domain_worst_gain=float(gains.min()),domain_wins=int((gains>0).sum()))


def full_gate(folds,paired,domain_result):
    wanted={(s,n,k) for s,ns in SEEDS.items() for n in ns for k in range(1,6)}
    audit.check_keys(folds,KEYS,wanted,'V54 new folds')
    p=paired.loc[paired.model.eq(PRIMARY)].set_index('split')
    if set(p.index)!=set(SEEDS) or not p.index.is_unique:raise ValueError('Missing paired results')
    seeds=folds.groupby(['split','seed']).gain.mean()
    checks=dict(domain_ready=domain_result['domain_ready'],full_grid=True,
                material_gain=bool(p.gain.ge(MIN_GAIN).all()),seed_consistency=bool(seeds.gt(0).all()),
                fold_consistency=bool(p.wins.ge(MIN_WINS).all()),
                conditional_intervals=bool((p.lower.gt(0)&p.draws.ge(MIN_DRAWS)).all()))
    return dict(checks=checks,research_signal=bool(all(checks.values())),
                gain={s:float(p.loc[s,'gain']) for s in SEEDS},
                wins={s:int(p.loc[s,'wins']) for s in SEEDS},
                conditional_lower={s:float(p.loc[s,'lower']) for s in SEEDS},
                seed_gain={f'{s}/{n}':float(v) for (s,n),v in seeds.items()})


def verify_domain(path,signature,p,flags,expected):
    m=json.loads((path/'manifest.json').read_text())
    if m.get('signature')!=signature or m.get('mode')!='domain' or digest(m.get('core'))!=signature:
        raise ValueError('V54 domain signature differs; rerun domain stage')
    for n in ('domain_holdouts.csv','domain_oof.csv','choice.json'):
        if m.get('output_sha256',{}).get(n)!=sha(path/n):raise ValueError('V54 domain report hash differs: '+n)
    pred=audit.read_csv(path/'domain_oof.csv')
    scored=audit.read_csv(path/'domain_holdouts.csv')
    reported=json.loads((path/'choice.json').read_text())
    audit.check_keys(scored,['domain'],[(d,) for d in expected],'domain report')
    if pred.duplicated(['domain',data.ID]).any() or set(pred.domain)!=set(expected):
        raise ValueError('Invalid domain prediction keys')
    rows=[]
    for name in expected:
        axis,value=name.split('=');mask=flags[axis].eq(int(value));a,b=p.index[~mask],p.index[mask]
        f=pred.loc[pred.domain.eq(name)].set_index(data.ID)
        if set(f.index)!=set(b):raise ValueError('Domain membership differs: '+name)
        row,_,_,blend=observe(p,flags,a,b,f.loc[b,HEADS],dict(domain=name))
        verify_replay(row,expected[name])
        for col in NAMES:
            audit.rank_equal(blend[col],f.loc[b,col],name+'/'+col)
        old=scored.loc[scored.domain.eq(name)].iloc[0]
        audit.close([row[x] for x in ['fit_n','target_n','pairs',*NAMES,'gain']],
                    [old[x] for x in ['fit_n','target_n','pairs',*NAMES,'gain']],name+'/report')
        rows.append(row)
    result=domain_gate(pd.DataFrame(rows))
    if reported.get('domain_ready')!=result['domain_ready'] or reported.get('protocol')!=PROTOCOL:
        raise ValueError('Inconsistent V54 domain decision')
    if not result['domain_ready']:
        raise ValueError('V54 domain gate failed; full stage is blocked')
    return result,sha(path/'manifest.json')


def run(args):
    root=args.root.resolve();prior=args.v53.resolve();dest=args.dest.resolve()
    domain_path=args.domain.resolve();cache_root=args.cache.resolve()
    for source in [root,prior,cache_root,*( [domain_path] if args.mode=='full' else [])]:
        if dest==source or dest.is_relative_to(source) or source.is_relative_to(dest):
            raise ValueError('Output overlaps input/cache')
    for source in [root,prior,domain_path]:
        if cache_root==source or cache_root.is_relative_to(source) or source.is_relative_to(cache_root):
            raise ValueError('Cache overlaps input/domain reports')
    if dest.exists() and any(dest.iterdir()):raise FileExistsError('Output folder is not empty; use --dest')
    provenance,expected=core(root,prior);signature=digest(provenance)
    original=data.load_source(root);enriched=features.enrich(root);p=original.patients
    if not p.index.equals(enriched.patients.index) or not original.flags.equals(enriched.flags):
        raise ValueError('Control cohort mismatch')
    if args.mode=='full':
        domain_result,domain_hash=verify_domain(domain_path,signature,p,original.flags,expected)
        jobs=list(outer_jobs(p))
    else:
        domain_result=None;domain_hash=None;jobs=list(domain_jobs(original))
    cache=cache_root/signature
    print(f'V54 {args.mode}: fixed weights {model.WEIGHTS}; signature {signature[:12]}; jobs={len(jobs)}',flush=True)
    rows=[];search_rows=[];fit_rows=[];pair_rows=[];preds=[];blocks={}
    for key,a,b,seed in jobs:
        ident=dict(domain=key) if args.mode=='domain' else dict(zip(KEYS,key))
        started=perf_counter();print(args.mode,*ident.values(),'starting',flush=True)
        heads,search,info,hit,cache_key=capture(original,enriched,a,b,seed,cache,signature,ident)
        row,parts,block,f=observe(p,original.flags,a,b,heads,ident)
        if args.mode=='domain':verify_replay(row,expected[key])
        else:blocks.setdefault(key[0],[]).append(block)
        rows.append(dict(**row,cache_hit=hit,cache_key=cache_key))
        search_rows.extend(dict(**ident,**s) for s in search)
        fit_rows.append(dict(**ident,**info))
        pair_rows.extend(parts);preds.append(f.reset_index().assign(**ident))
        print(args.mode,*ident.values(),'done',f'V50 {row[model.BASE]:.6f} V54 {row[PRIMARY]:.6f} gain {row["gain"]:+.6f}',
              f'cache={hit}',f'{perf_counter()-started:.1f}s',flush=True)
    scores=pd.DataFrame(rows)
    reports={'fit_diagnostics.csv':pd.DataFrame(fit_rows),'inner_search.csv':pd.DataFrame(search_rows),
             'pair_folds.csv':pd.DataFrame(pair_rows)}
    decision=dict(protocol=PROTOCOL,mode=args.mode,weights=model.WEIGHTS,reference=model.BASE,
                  promote=False,submission_ready=False,
                  note='Fixed ensemble chosen retrospectively from V53; same registry patients, not independent trial validation. Source-only nested component tuning. Domain groups overlap; conditional bootstrap omits refit/selection uncertainty. No legacy predictions or competition test data, no Kaggle submission.')
    if args.mode=='domain':
        decision.update(domain_gate(scores),folds=0,domain_holdouts=6,research_signal=False)
        reports.update({'domain_holdouts.csv':scores,'domain_oof.csv':pd.concat(preds,ignore_index=True),
                        'summary.csv':pd.DataFrame([dict(scope='domain_mean',**scores[NAMES+['gain']].mean().to_dict())])})
    else:
        print('All new folds fitted; conditional paired patient bootstrap starting.',flush=True)
        paired=audit.bootstrap(len(p),blocks,args.draws)
        decision.update(full_gate(scores,paired,domain_result),folds=len(scores),domain_holdouts=6,
                        domain_ready=True,domain_mean_gain=domain_result['domain_mean_gain'],
                        domain_worst_gain=domain_result['domain_worst_gain'])
        reports.update({'folds.csv':scores,'oof.csv':pd.concat(preds,ignore_index=True),
                        'summary.csv':scores.groupby('split')[NAMES+['gain']].mean().reset_index(),
                        'stability.csv':scores.groupby(['split','seed'])[NAMES+['gain']].mean().reset_index(),
                        'paired.csv':paired})
    if core(root,prior)[0]!=provenance:raise ValueError('Inputs or code changed during run')
    if domain_hash is not None:
        _,current_domain_hash=verify_domain(domain_path,signature,p,original.flags,expected)
        if current_domain_hash!=domain_hash:raise ValueError('Domain manifest changed during run')
    dest.mkdir(parents=True,exist_ok=True,mode=0o700)
    for name,f in reports.items():f.to_csv(dest/name,index=False)
    (dest/'choice.json').write_text(json.dumps(decision,indent=2,allow_nan=False)+'\n')
    manifest=dict(protocol=PROTOCOL,mode=args.mode,signature=signature,core=provenance,
                  domain_manifest=domain_hash,draws=args.draws if args.mode=='full' else 0,
                  output_sha256={n:sha(dest/n) for n in [*reports,'choice.json']})
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print(reports['summary.csv'].to_string(index=False),'\n',json.dumps(decision,indent=2),flush=True)
    return decision


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['domain','full'])
    parser.add_argument('--root',type=Path,default=Path('data/raw'))
    parser.add_argument('--v53',type=Path,default=Path('artifacts/v53/audit'))
    parser.add_argument('--domain',type=Path,default=Path('artifacts/v54/domain'))
    parser.add_argument('--cache',type=Path,default=Path('artifacts/v54/cache'))
    parser.add_argument('--dest',type=Path)
    parser.add_argument('--draws',type=int,default=2000)
    args=parser.parse_args()
    if args.dest is None:args.dest=Path('artifacts/v54')/args.mode
    if args.draws<1:parser.error('Draws must be positive')
    os.umask(0o077)
    with threadpool_limits(limits=1):run(args)


if __name__=='__main__':main()
