"""V57: nested, cross-fitted supervised prognostic encodings; standalone evaluation."""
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
from v55 import encoding
from . import model

PROTOCOL='v57_direct_pairwise_encoding_v1'
SEEDS={'new_a':(14713,15727),'new_b':(16729,17737)}
KEYS=audit.KEYS
NAMES=list(model.NAMES)
PRIMARY=model.PRIMARY
BENCH=['v50_global','v54_primary']
ALL=NAMES+BENCH
MIN_DRAWS=2000
MIN_GAIN=.002
DOMAIN_TOL=.005
PAIRED_COLUMNS=['split','model','baseline','gain','lower','upper','wins','folds','draws']


def dump(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)


def digest(obj):
    return hashlib.sha256(dump(obj).encode()).hexdigest()


def sha(path):return audit.sha(path)


def raw_fingerprints(root):
    return {k:sha(root/k) for k in audit.required_sources(52)}


def provenance(root):
    parent=Path(__file__).resolve().parents[1]
    files=['v48/data.py','v49/metric.py','v49/model.py','v50/model.py','v51/model.py',
           'v52/features.py','v53/__main__.py','v55/encoding.py','v55/model.py','v57/model.py','v57/__main__.py']
    return dict(protocol=PROTOCOL,source_files=raw_fingerprints(root),
                code={k:sha(parent/k) for k in files},
                versions={'python':platform.python_version(),**{k:importlib.metadata.version(k) for k in
                          ('numpy','pandas','scipy','scikit-learn','threadpoolctl')}},
                seeds=json.loads(dump(SEEDS)),horizons=encoding.HORIZONS,
                parent_mass=encoding.PARENT_MASS,code_mass=encoding.CODE_MASS,
                crossfit_folds=encoding.CROSS_FOLDS,inner_folds=model.INNER_FOLDS,penalties=model.PENALTIES,
                budget=model.BUDGET,supervised_scale=model.SUPERVISED_SCALE)


def outer_jobs(p,mode):
    for split,seeds in SEEDS.items():
        for seed in seeds if mode=='full' else seeds[:1]:
            for k,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(p,p.PROGRESS),1):
                if mode=='smoke' and k!=1:continue
                yield (split,seed,k),p.index[a],p.index[b],seed*100+k


def domain_jobs(c):
    p=c.patients
    for k,axis in enumerate(data.AXES):
        for value in (0,1):
            mask=c.flags[axis].eq(value)
            yield f'{axis}={value}',p.index[~mask],p.index[mask],48017+2*k+value


def check_partition(p,a,b):
    if (not a.is_unique or not b.is_unique or len(a.intersection(b))
            or set(a).union(b)!=set(p.index) or len(b)<2
            or p.loc[a,'PROGRESS'].value_counts().reindex([0,1],fill_value=0).min()<5):
        raise ValueError('Invalid source/query partition')


def validate_capture(f,search,report,info,a,b):
    if not f.index.equals(b) or list(f.columns)!=NAMES or not np.isfinite(f.to_numpy(float)).all():
        raise ValueError('Invalid V57 prediction capture')
    for name in NAMES:
        rows=[r for r in search if r['model']==name]
        expected={(k,l2) for k in range(1,model.INNER_FOLDS+1) for l2 in model.PENALTIES}
        if len(rows)!=len(expected) or {(r['inner_fold'],r['l2']) for r in rows}!=expected:
            raise ValueError('Missing nested search rows')
        if any(r['fit_n']+r['target_n']!=len(a) or not 0<=r['cindex']<=1 or not r['converged'] for r in rows):
            raise ValueError('Invalid nested search result')
        choice=max(model.PENALTIES,key=lambda l2:np.mean([r['cindex'] for r in rows if r['l2']==l2]))
        if any(bool(r['selected'])!=(r['l2']==choice) for r in rows):raise ValueError('Nested selection mismatch')
        final=[r for r in info if r['model']==name]
        if len(final)!=1 or final[0]['l2']!=choice or not final[0]['converged']:
            raise ValueError('Invalid final model fitting info')
    for k in range(model.INNER_FOLDS+1):
        rows=[r for r in report if r['inner_fold']==k]
        cf=[r for r in rows if r['phase']=='crossfit']
        tr=[r for r in rows if r['phase']=='outer_transform']
        if len(cf)!=encoding.CROSS_FOLDS or {r['encoding_fold'] for r in cf}!=set(range(1,encoding.CROSS_FOLDS+1)) or len(tr)!=1:
            raise ValueError('Incomplete crossfit proof')
        n=tr[0]['fit_n'];m=tr[0]['target_n']
        if (n+m!=(len(a)+len(b) if k==0 else len(a)) or (k==0 and (n!=len(a) or m!=len(b)))
                or sum(r['target_n'] for r in cf)!=n or any(r['fit_n']+r['target_n']!=n for r in cf)
                or any(r['horizons']<1 or r['mass_error']>1e-7 or r['fields']<1 for r in rows)):
            raise ValueError('Invalid crossfit partition/support')
    if len(report)!=(model.INNER_FOLDS+1)*(encoding.CROSS_FOLDS+1):raise ValueError('Unexpected crossfit records')


def capture(c,fields,a,b,seed,identity,cache,signature):
    check_partition(c.patients,a,b)
    job=dict(signature=signature,identity=identity,seed=seed,source_ids=a.tolist(),target_ids=b.tolist())
    key=digest(job);path=cache/key
    if path.exists():
        m=json.loads((path/'manifest.json').read_text())
        if m.get('job')!=job or m.get('prediction_sha256')!=sha(path/'predictions.csv') or m.get('fit_sha256')!=sha(path/'fit.json'):
            raise ValueError('Corrupt V57 cache: '+str(path))
        f=audit.read_csv(path/'predictions.csv').set_index(data.ID)
        d=json.loads((path/'fit.json').read_text());search,report,info=d['search'],d['report'],d['info']
        validate_capture(f,search,report,info,a,b)
        return f,search,report,info,True,key
    preds,search,report,info=model.fit_outer(c,fields,a,b,seed)
    f=pd.DataFrame(preds,index=b)
    validate_capture(f,search,report,info,a,b)
    cache.mkdir(parents=True,exist_ok=True,mode=0o700)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        temp=Path(tmp);f.to_csv(temp/'predictions.csv',index_label=data.ID)
        (temp/'fit.json').write_text(dump(dict(search=search,report=report,info=info)))
        (temp/'manifest.json').write_text(dump(dict(job=job,prediction_sha256=sha(temp/'predictions.csv'),fit_sha256=sha(temp/'fit.json'))))
        temp.rename(path)
    return f,search,report,info,False,key


def read_benchmark(path,c,raw):
    """Evaluation-only: verify V54 original predictions, fold labels, domain manifest and scores."""
    p=c.patients
    paths={'full':path/'full','domain':path/'domain'}
    manifests={k:json.loads((v/'manifest.json').read_text()) for k,v in paths.items()}
    for mode,m in manifests.items():
        core=m.get('core',{})
        if (m.get('protocol')!='v54_independent_fixed_trio_transport_v1' or m.get('mode')!=mode
                or digest(core)!=m.get('signature') or core.get('source_files')!=raw
                or core.get('seeds')!=json.loads(dump(SEEDS))
                or core.get('weights')!={'v50_global':.8,'v51_joint':.1,'v52_shared':.1}):
            raise ValueError('V54 benchmark manifest mismatch: '+mode)
    if (manifests['full']['signature']!=manifests['domain']['signature']
            or manifests['full'].get('domain_manifest')!=sha(paths['domain']/'manifest.json')):
        raise ValueError('V54 domain/full provenance mismatch')
    result={};hashes={}
    for mode,pred_name,report_name,keys,jobs in [
        ('full','oof.csv','folds.csv',KEYS,list(outer_jobs(p,'full'))),
        ('domain','domain_oof.csv','domain_holdouts.csv',['domain'],list(domain_jobs(c)))]:
        folder=paths[mode];m=manifests[mode]
        hashes[mode]={'manifest.json':sha(folder/'manifest.json')}
        for n in (pred_name,report_name):
            value=sha(folder/n)
            if value!=m.get('output_sha256',{}).get(n):raise ValueError('V54 benchmark hash mismatch: '+mode+'/'+n)
            hashes[mode][n]=value
        pred=audit.read_csv(folder/pred_name);report=audit.read_csv(folder/report_name)
        want=[k if isinstance(k,tuple) else (k,) for k,*_ in jobs]
        audit.check_keys(report,keys,want,'V54 '+mode)
        if pred[data.ID].isna().any() or pred.duplicated(keys+[data.ID]).any() or set(pred[keys].itertuples(index=False,name=None))!=set(want):
            raise ValueError('Invalid benchmark prediction keys')
        if not np.isfinite(pred[BENCH].to_numpy(float)).all() or not pred[BENCH].apply(lambda x:x.between(0,1).all()).all():
            raise ValueError('Invalid benchmark score')
        for key,a,b,_ in jobs:
            vals=key if isinstance(key,tuple) else (key,)
            mask=np.ones(len(pred),bool);rmask=np.ones(len(report),bool)
            for col,val in zip(keys,vals):
                mask &= pred[col].eq(val).to_numpy();rmask &= report[col].eq(val).to_numpy()
            f=pred.loc[mask].set_index(data.ID)
            if len(f)!=len(b) or set(f.index)!=set(b):raise ValueError('V54 benchmark membership mismatch')
            f=f.loc[b,BENCH];i,j=audit.pairs(p.loc[b]);old=report.loc[rmask].iloc[0]
            audit.close(audit.credit(f.to_numpy(float),i,j).mean(0),old[BENCH].to_numpy(float),str(key)+'/V54')
            audit.close([len(a),len(b),len(i)],old[['fit_n','target_n','pairs']].to_numpy(float),str(key)+'/counts')
            result[key]=f
    print('Verified V54 benchmark: 20 folds, six domains (evaluation only).',flush=True)
    return result,hashes


def observe(c,a,b,f,benchmark,identity):
    x=f.join(benchmark,validate='one_to_one')[ALL]
    if not x.index.equals(b) or not np.isfinite(x.to_numpy()).all():raise ValueError('Invalid aligned benchmark')
    p=c.patients;i,j=audit.pairs(p.loc[b]);credit=audit.credit(x.to_numpy(float),i,j)
    row=dict(**identity,fit_n=len(a),target_n=len(b),pairs=len(i),**dict(zip(ALL,credit.mean(0))))
    pos=p.index.get_indexer(b)
    time=p.loc[b,'PROGRESSDAY'].to_numpy(float)[i]-data.LANDMARK
    base=credit[:,ALL.index('v54_primary')];candidate=credit[:,ALL.index(PRIMARY)]
    rank=audit.rank01(x.v54_primary)
    near=np.abs(rank[i]-rank[j])<=.1+1e-12
    strata={'all':np.ones(len(i),bool),'early':time<=365,'late':time>365,'near':near,'far':~near}
    for axis in data.AXES:
        flag=c.flags.loc[b,axis].to_numpy(bool)
        strata.update({axis+'=0':~flag[i]&~flag[j],axis+'=1':flag[i]&flag[j],axis+':mixed':flag[i]!=flag[j]})
    parts=[dict(**identity,stratum=k,pairs=int(mask.sum()),supported=bool(mask.sum()>=100),
                **(audit.decomposition(base[mask],candidate[mask]) if mask.any() else {})) for k,mask in strata.items()]
    return row,parts,(pos[i],pos[j],credit),x


def bootstrap(n,blocks,draws):
    if not draws:return pd.DataFrame(columns=PAIRED_COLUMNS)
    counts=np.random.default_rng(202657).multinomial(n,np.full(n,1/n),size=draws).astype(float)
    ratings=[];ref=ALL.index(PRIMARY)
    for split,group in blocks.items():
        total=np.zeros((draws,len(ALL)));obs=[]
        for i,j,c in group:
            delta=c[:,[ref]]-c
            obs.append(delta.mean(0))
            for start in range(0,draws,32):
                mult=counts[start:start+32];w=mult[:,i]*mult[:,j]
                denom=w.sum(1,keepdims=True)
                total[start:start+len(w)]+=(w@delta)/np.where(denom>0,denom,np.nan)
        total/=len(group);obs=np.asarray(obs)
        for k,name in enumerate(ALL):
            if name==PRIMARY:continue
            d=total[:,k];d=d[np.isfinite(d)]
            if not len(d):raise ValueError('No valid paired draws')
            lo,hi=np.quantile(d,[.025,.975])
            ratings.append(dict(split=split,model=PRIMARY,baseline=name,gain=float(obs[:,k].mean()),
                                lower=float(lo),upper=float(hi),wins=int((obs[:,k]>0).sum()),
                                folds=len(group),draws=len(d)))
        print('bootstrap',split,'done',flush=True)
    return pd.DataFrame(ratings,columns=PAIRED_COLUMNS)


def gate(mode,folds,domain,paired,report):
    if not len(folds):raise ValueError('Missing folds')
    score=folds.groupby('split')[ALL].mean()
    delta={name:{s:float(v) for s,v in (score[PRIMARY]-score[name]).items()} for name in ALL if name!=PRIMARY}
    full=(mode=='full' and len(folds)==20 and len(domain)==6)
    support=bool(len(report) and report[['frequency','flat','hierarchical']].gt(0).all().all()
                 and report.horizons.ge(1).all() and report.mass_error.le(1e-7).all())
    lower={}
    if len(paired):
        lower={f'{r.split}:{r.baseline}':float(r.lower) for r in paired.itertuples()}
    baseline='v54_primary'
    wins={s:int((g[PRIMARY]>g[baseline]).sum()) for s,g in folds.groupby('split')}
    seed_gain={f'{s}/{n}':float((g[PRIMARY]-g[baseline]).mean()) for (s,n),g in folds.groupby(['split','seed'])}
    domain_gain=domain[PRIMARY]-domain[baseline] if len(domain) else pd.Series(dtype=float)
    control_gain=domain[PRIMARY]-domain['marginal_rank'] if len(domain) else pd.Series(dtype=float)
    def material(name,threshold):return bool(len(score)==2 and all(v>=threshold for v in delta[name].values()))
    def positive(name):return bool(len(score)==2 and all(v>0 for v in delta[name].values()))
    def intervals(names):
        return bool(full and len(paired) and paired.draws.ge(MIN_DRAWS).all()
                    and all(lower.get(f'{s}:{n}',-1)>0 for s in SEEDS for n in names))
    checks=dict(full_grid=full,encoding_support=support,supervised_increment=positive('frequency_rank') and positive('raw_rank'),
                pairwise_increment=material('marginal_rank',.001),
                representation_intervals=intervals(['marginal_rank','frequency_rank']),
                representation_transport=bool(full and control_gain.mean()>=0 and control_gain.min()>=-DOMAIN_TOL),
                benchmark_gain=material(baseline,MIN_GAIN),
                seed_consistency=bool(full and all(v>0 for v in seed_gain.values())),
                fold_consistency=bool(full and all(w>=8 for w in wins.values())),
                benchmark_intervals=intervals([baseline]),
                benchmark_transport=bool(full and domain_gain.mean()>=0 and domain_gain.min()>=-DOMAIN_TOL))
    rep=all(checks[k] for k in ('full_grid','encoding_support','supervised_increment','hierarchy_increment','representation_intervals','representation_transport'))
    bench=all(checks[k] for k in ('full_grid','benchmark_gain','seed_consistency','fold_consistency','benchmark_intervals','benchmark_transport'))
    return dict(protocol=PROTOCOL,mode=mode,primary=PRIMARY,folds=len(folds),domain_holdouts=len(domain),checks=checks,
                research_signal=rep,benchmark_pass=bench,next_stage=bool(rep and bench),promote=False,submission_ready=False,
                gain_over_controls=delta,conditional_lower=lower,wins_over_v54=wins,seed_gain_over_v54=seed_gain,
                domain_mean_gain_over_v54=float(domain_gain.mean()) if len(domain_gain) else None,
                domain_worst_gain_over_v54=float(domain_gain.min()) if len(domain_gain) else None,
                domain_mean_gain_over_flat=float(control_gain.mean()) if len(control_gain) else None,
                domain_worst_gain_over_flat=float(control_gain.min()) if len(control_gain) else None,
                note='Joint sparse categorical and clinical direct pairwise ranking with source-only vocabulary and fixed rare-level shrinkage. Anonymous code families, not a clinical ontology or causal interpretation. Marginal control is cross-fitted; direct categorical design is outcome-free and coefficients are fitted on source pairs only. V54 predictions are loaded only for post-fit evaluation. Reused registry patients and V54 seeds, not independent trial validation. Conditional bootstrap excludes refit/selection uncertainty. No test or automatic submission.')


def run(args):
    root=args.root.resolve();dest=args.dest.resolve();bench=args.benchmark.resolve();cache_root=args.cache.resolve()
    for src in [root,bench,cache_root]:
        if src==dest or dest.is_relative_to(src) or src.is_relative_to(dest):raise ValueError('Output overlaps input/cache')
    for src in [root,bench]:
        if src==cache_root or cache_root.is_relative_to(src) or src.is_relative_to(cache_root):raise ValueError('Cache overlaps input')
    if dest.exists() and any(dest.iterdir()):raise FileExistsError('Output folder is not empty; use --dest')
    for path in (bench/'full'/'manifest.json',bench/'domain'/'manifest.json'):
        if not path.is_file():raise FileNotFoundError('Missing V54 benchmark: '+str(path))
    core=provenance(root);signature=digest(core);cache=cache_root/signature
    c=features.enrich(root);p=c.patients;fields=encoding.code_fields(c)
    jobs=[(k,a,b,seed,dict(zip(KEYS,k))) for k,a,b,seed in outer_jobs(p,args.mode)]
    if args.mode=='full':jobs.extend((k,a,b,seed,dict(domain=k)) for k,a,b,seed in domain_jobs(c))
    print(f'V57 {args.mode}: code fields={len(fields)}; signature={signature[:12]}; jobs={len(jobs)}',flush=True)
    captures={};search_rows=[];support_rows=[];fit_rows=[]
    for key,a,b,seed,ident in jobs:
        start=perf_counter();print(args.mode,*ident.values(),'starting',flush=True)
        f,search,report,info,hit,cache_key=capture(c,fields,a,b,seed,ident,cache,signature)
        captures[key]=(f,hit,cache_key)
        search_rows.extend(dict(**ident,**r) for r in search)
        support_rows.extend(dict(**ident,**r) for r in report)
        fit_rows.extend(dict(**ident,**r) for r in info)
        i,j=audit.pairs(p.loc[b]);scores=audit.credit(f.to_numpy(float),i,j).mean(0)
        print(args.mode,*ident.values(),'done',' '.join(f'{n}={v:.6f}' for n,v in zip(NAMES,scores)),
              f'cache={hit}',f'{perf_counter()-start:.1f}s',flush=True)
    # Benchmark predictions never enter model fitting or nested selection.
    benchmark,bench_hash=read_benchmark(bench,c,core['source_files'])
    rows=[];drows=[];oof=[];domain_oof=[];parts=[];blocks={}
    for key,a,b,_,ident in jobs:
        f,hit,cache_key=captures[key]
        row,sub,block,x=observe(c,a,b,f,benchmark[key],ident)
        row.update(cache_hit=hit,cache_key=cache_key)
        parts.extend(sub)
        if 'domain' in ident:
            drows.append(row);domain_oof.append(x.reset_index().assign(**ident))
        else:
            rows.append(row);oof.append(x.reset_index().assign(**ident));blocks.setdefault(key[0],[]).append(block)
    folds=pd.DataFrame(rows);domain=pd.DataFrame(drows,columns=['domain','fit_n','target_n','pairs',*ALL,'cache_hit','cache_key'])
    paired=bootstrap(len(p),blocks,args.draws)
    support=pd.DataFrame(support_rows);decision=gate(args.mode,folds,domain,paired,support)
    reports={'summary.csv':folds.groupby('split')[ALL].mean().reset_index(),
             'folds.csv':folds,'stability.csv':folds.groupby(['split','seed'])[ALL].mean().reset_index(),
             'domain_holdouts.csv':domain,'paired.csv':paired,'oof.csv':pd.concat(oof,ignore_index=True),
             'pair_folds.csv':pd.DataFrame(parts),'inner_search.csv':pd.DataFrame(search_rows),
             'encoding_support.csv':support,'fit_diagnostics.csv':pd.DataFrame(fit_rows)}
    if domain_oof:reports['domain_oof.csv']=pd.concat(domain_oof,ignore_index=True)
    if provenance(root)!=core or any(sha(bench/mode/k)!=h for mode,files in bench_hash.items() for k,h in files.items()):
        raise ValueError('Input or benchmark changed during run')
    dest.mkdir(parents=True,exist_ok=True,mode=0o700)
    for name,f in reports.items():f.to_csv(dest/name,index=False)
    (dest/'choice.json').write_text(json.dumps(decision,indent=2,allow_nan=False)+'\n')
    manifest=dict(protocol=PROTOCOL,mode=args.mode,core=core,signature=signature,draws=args.draws,
                  benchmark_sha256=bench_hash,output_sha256={name:sha(dest/name) for name in [*reports,'choice.json']})
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print(reports['summary.csv'].to_string(index=False),'\n',json.dumps(decision,indent=2),flush=True)
    return decision


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['smoke','screen','full'])
    parser.add_argument('--root',type=Path,default=Path('data/raw'))
    parser.add_argument('--benchmark',type=Path,default=Path('artifacts/v54'))
    parser.add_argument('--cache',type=Path,default=Path('artifacts/v57/cache'))
    parser.add_argument('--dest',type=Path)
    parser.add_argument('--draws',type=int)
    args=parser.parse_args()
    if args.dest is None:args.dest=Path('artifacts/v57')/args.mode
    if args.draws is None:args.draws=MIN_DRAWS if args.mode=='full' else 0
    if args.draws<0:parser.error('Draws cannot be negative')
    os.umask(0o077)
    with threadpool_limits(limits=1):run(args)


if __name__=='__main__':main()
