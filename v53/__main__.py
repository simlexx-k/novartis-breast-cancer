"""V53: verify cached OOF predictions and audit fixed independent-model blends."""
import argparse
import hashlib
import json
import os
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from v48 import data

PROTOCOL = 'v53_independent_complementarity_audit_v1'
MATCHED = {'registry_a': (8101, 9203), 'registry_b': (10301, 11411)}
ADDITIONAL = {'fresh_a': (12511,), 'fresh_b': (13613,)}
SEEDS = {**MATCHED, **ADDITIONAL}
KEYS = ['split', 'seed', 'fold']
BASE = 'v50_global'
# These controls are diagnostic, not candidates chosen by this audit.
SPECS = {
    47: ('v47_independent_functional_piecewise_exponential_v1', {'functional_tv': 'v47_functional'}),
    48: ('v48_independent_honest_survival_forest_v1', {'history_forest': 'v48_history'}),
    49: ('v49_independent_multiview_local_survival_v1', {'adaptive_local': 'v49_adaptive'}),
    50: ('v50_independent_concordance_metric_v1', {'rank_global': BASE, 'v49_control': 'v49_replay'}),
    51: ('v51_independent_landmark_rank_v1', {'v50_global': 'v50_replay51', 'joint_rank': 'v51_joint', 'additive_rank': 'v51_additive'}),
    52: ('v52_independent_shared_horizon_boost_v1', {'v50_global': 'v50_replay52', 'history_shared': 'v52_shared', 'history_separate': 'v52_separate'}),
}
FIXED = {
    'blend_v52_20': {BASE: .8, 'v52_shared': .2},
    'blend_v51_20': {BASE: .8, 'v51_joint': .2},
    'blend_recent_20': {BASE: .8, 'v51_joint': .1, 'v52_shared': .1},
    'blend_family_20': {BASE: .8, **{n: .04 for n in ('v47_functional', 'v48_history', 'v49_adaptive', 'v51_joint', 'v52_shared')}},
}
PRIMARY = 'blend_v52_20'
REPLAYS = ('v49_replay', 'v50_replay51', 'v50_replay52')
MIN_PAIRS = 100


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    # Exact float round trips matter for tied predictions and Harrell credit.
    return pd.read_csv(path, dtype={data.ID: str}, float_precision='round_trip')


def grid(p):
    result = {}
    for split, seeds in SEEDS.items():
        for seed in seeds:
            for fold, (_, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(p, p.PROGRESS), 1):
                result[split, seed, fold] = p.index[b]
    return result


def pairs(p):
    t = p.PROGRESSDAY.to_numpy(float)
    e = p.PROGRESS.to_numpy(int)
    i, j = np.nonzero((e[:, None] == 1) & ((t[:, None] < t) | ((t[:, None] == t) & (e[None, :] == 0))))
    if not len(i):
        raise ValueError('No comparable survival pairs')
    return i, j


def credit(x, i, j):
    return (x[i] > x[j]).astype(float) + .5 * (x[i] == x[j])


def rank01(x):
    return rankdata(np.asarray(x), method='average') / len(x)


def close(a, b, label):
    if not np.allclose(a, b, atol=1e-12, rtol=0):
        raise ValueError('Saved score or reference discrepancy: ' + label)


def rank_equal(a, b, label):
    if not np.array_equal(rank01(a), rank01(b)):
        raise ValueError('Refit rank discrepancy: ' + label)


def check_keys(frame, keys, expected, label):
    if frame.duplicated(keys).any() or set(frame[keys].itertuples(index=False, name=None)) != set(expected):
        raise ValueError('Unexpected keys: ' + label)


def required_sources(version):
    return ['train.csv', *(f'train/{n}.csv' for n in (*data.VISITS, *(() if version==47 else data.HISTORY)))]


def load_version(version, path, root, p, jobs, domains, fingerprints):
    protocol, columns = SPECS[version]
    label = f'V{version}'
    files = ['oof.csv', 'folds.csv', 'domain_holdouts.csv']
    m = json.loads((path/'manifest.json').read_text())
    seeds = MATCHED if version <= 50 else SEEDS
    if m.get('protocol') != protocol or m.get('mode') != 'full' or m.get('seeds') != {s:list(v) for s,v in seeds.items()}:
        raise ValueError('Unexpected full manifest: '+label)
    source = m.get('source_files', {})
    if set(source) != set(required_sources(version)) or any(source[k] != fingerprints[k] for k in source):
        raise ValueError('Raw source fingerprints differ: '+label)
    for name in files:
        if m.get('output_sha256', {}).get(name) != sha(path/name):
            raise ValueError('Output fingerprint differs: '+label+'/'+name)
    f, scores, d = (read_csv(path/name) for name in files)
    if f[data.ID].isna().any() or f.duplicated(KEYS+[data.ID]).any():
        raise ValueError('Invalid OOF patient keys: '+label)
    expected = {k:b for k,b in jobs.items() if k[0] in seeds}
    check_keys(scores, KEYS, expected, label+'/folds')
    if set(f[KEYS].itertuples(index=False,name=None)) != set(expected):
        raise ValueError('Unexpected OOF grid: '+label)
    check_keys(d, ['domain'], [(k,) for k in domains], label+'/domains')
    for df in (f, scores, d):
        if not np.isfinite(df[list(columns)].to_numpy(float)).all():
            raise ValueError('Nonfinite predictions or scores: '+label)
    for df in (scores, d):
        if not ((df[list(columns)] >= 0) & (df[list(columns)] <= 1)).to_numpy().all():
            raise ValueError('Invalid C-index: '+label)
    scores = scores.set_index(KEYS)
    d = d.set_index('domain')
    result = {}
    for key,b in expected.items():
        g = f.loc[(f.split==key[0]) & (f.seed==key[1]) & (f.fold==key[2])].set_index(data.ID)
        if set(g.index)!=set(b) or len(g)!=len(b):
            raise ValueError('OOF fold membership differs: '+label+'/'+str(key))
        g = g.loc[b,list(columns)].astype(float)
        i,j = pairs(p.loc[b])
        row = scores.loc[key]
        close(row[['fit_n','target_n','pairs']].to_numpy(float), [len(p)-len(b),len(b),len(i)], label+'/fold counts')
        close(credit(g.to_numpy(),i,j).mean(0), row[list(columns)].to_numpy(float), label+'/'+str(key))
        result[key] = g.rename(columns=columns)
    for name,b in domains.items():
        i,j = pairs(p.loc[b])
        close(d.loc[name,['fit_n','target_n','pairs']].to_numpy(float), [len(p)-len(b),len(b),len(i)], label+'/domain counts')
    return result, d[list(columns)].rename(columns=columns)


def combine(captures, jobs):
    result = {}
    for key,b in jobs.items():
        f = pd.concat([c[key] for c in captures.values() if key in c], axis=1)
        if not f.index.equals(b) or not f.columns.is_unique or not np.isfinite(f.to_numpy()).all():
            raise ValueError('Aligned capture mismatch: '+str(key))
        if BASE not in f:
            # Additional seeds only have the two exact V50 refits.
            f[BASE] = f.v50_replay51
        for name in ('v50_replay51','v50_replay52'):
            rank_equal(f[BASE], f[name], str(key)+'/'+name)
        if 'v49_replay' in f:
            rank_equal(f.v49_adaptive, f.v49_replay, str(key)+'/V49')
        f = f.drop(columns=list(REPLAYS),errors='ignore')
        r = f.apply(rank01)
        # Preserve actual standalone scores, use ranks only in fixed blends.
        for name,weights in FIXED.items():
            if set(weights).issubset(r):
                f[name] = sum(w*r[c] for c,w in weights.items())
        result[key] = f
    return result


def decomposition(base, candidate):
    delta=candidate-base
    return dict(baseline=float(base.mean()),score=float(candidate.mean()),
                gain=float(delta.mean()),rescue=float(np.maximum(delta,0).mean()),
                damage=float(np.maximum(-delta,0).mean()),
                changed_fraction=float((delta!=0).mean()),
                oracle_ceiling=float(np.maximum(base,candidate).mean()))


def fold_audit(p, flags, key, f):
    i,j = pairs(p.loc[f.index])
    c = credit(f.to_numpy(float),i,j)
    base = c[:,f.columns.get_loc(BASE)]
    r = f.apply(rank01)
    d = p.loc[f.index].PROGRESSDAY.to_numpy(float)[i]-data.LANDMARK
    near = np.abs(r[BASE].to_numpy()[i]-r[BASE].to_numpy()[j])<=.1+1e-12
    strata = {'all':np.ones(len(i),bool),'early':d<=365,'late':d>365,
              'near':near,'far':~near}
    for axis in data.AXES:
        v = flags.loc[f.index,axis].to_numpy(bool)
        strata.update({axis+'=0':~v[i]&~v[j],axis+'=1':v[i]&v[j],axis+':mixed':v[i]!=v[j]})
    identity = dict(zip(KEYS,key))
    rows = []
    for k,name in enumerate(f.columns):
        if name==BASE: continue
        for stratum,mask in strata.items():
            n=int(mask.sum())
            rec=dict(**identity,model=name,stratum=stratum,pairs=n,share=n/len(i),supported=n>=MIN_PAIRS)
            if n:
                rec.update(decomposition(base[mask],c[mask,k]))
            rows.append(rec)
    corr=r.corr()
    div=[]
    for a,b in combinations(f.columns,2):
        ca,cb=c[:,f.columns.get_loc(a)],c[:,f.columns.get_loc(b)]
        div.append(dict(**identity,model_a=a,model_b=b,spearman=corr.loc[a,b],
                        pair_disagreement=float((ca!=cb).mean()),
                        pair_oracle_ceiling=float(np.maximum(ca,cb).mean())))
    pos=p.index.get_indexer(f.index)
    return dict(**identity,pairs=len(i),**dict(zip(f.columns,c.mean(0)))),rows,div,(pos[i],pos[j],c,f.columns.tolist())


def pair_summary(rows):
    out=[]
    for (split,model,stratum),g in rows.groupby(['split','model','stratum'],sort=True):
        s=g.loc[g.supported]
        record=dict(split=split,model=model,stratum=stratum,folds=len(g),
                    supported_folds=len(s),pairs=int(g.pairs.sum()),supported_pairs=int(s.pairs.sum()),
                    mean_share=float(g.share.mean()))
        if len(s):
            for c in ('baseline','score','gain','rescue','damage','changed_fraction','oracle_ceiling'):
                record[c]=float(s[c].mean())
        out.append(record)
    return pd.DataFrame(out)


def bootstrap(n,blocks,draws):
    counts=np.random.default_rng(202653).multinomial(n,np.full(n,1/n),size=draws).astype(float)
    out=[]
    for split,group in blocks.items():
        names=group[0][3]
        idx=names.index(BASE)
        total=np.zeros((draws,len(names)))
        obs=[]
        for i,j,c,cols in group:
            if cols!=names: raise ValueError('Model coverage differs within split')
            delta=c-c[:,[idx]]
            obs.append(delta.mean(0))
            for start in range(0,draws,32):
                mult=counts[start:start+32]
                w=mult[:,i]*mult[:,j]
                denom=w.sum(1,keepdims=True)
                total[start:start+len(w)]+=(w@delta)/np.where(denom>0,denom,np.nan)
        total/=len(group)
        obs=np.asarray(obs)
        for k,name in enumerate(names):
            if name==BASE:continue
            d=total[:,k];d=d[np.isfinite(d)]
            if not len(d):raise ValueError('No valid bootstrap draws')
            lo,hi=np.quantile(d,[.025,.975])
            out.append(dict(split=split,model=name,baseline=BASE,gain=float(obs[:,k].mean()),
                            lower=float(lo),upper=float(hi),wins=int((obs[:,k]>0).sum()),
                            folds=len(group),draws=len(d)))
        print('bootstrap',split,'done',flush=True)
    return pd.DataFrame(out)


def domain_audit(domain_scores):
    f=pd.concat(list(domain_scores.values()),axis=1)
    for name in ('v50_replay51','v50_replay52'):
        close(f[BASE],f[name], 'domain/'+name)
    close(f.v49_adaptive,f.v49_replay,'domain/V49')
    f=f.drop(columns=list(REPLAYS))
    out=[]
    for name in f:
        if name==BASE:continue
        for domain in f.index:
            out.append(dict(domain=domain,model=name,baseline=f.loc[domain,BASE],
                            score=f.loc[domain,name],gain=f.loc[domain,name]-f.loc[domain,BASE]))
    rows=pd.DataFrame(out)
    summary=[]
    for name,g in rows.groupby('model'):
        summary.append(dict(model=name,domains=len(g),mean_gain=float(g.gain.mean()),
                            worst_gain=float(g.gain.min()),wins=int((g.gain>0).sum())))
    return rows,pd.DataFrame(summary)


def run(args):
    root=args.root.resolve(); dest=args.dest.resolve()
    paths={v:(args.artifacts/f'v{v}'/'full').resolve() for v in SPECS}
    for source in [root,*paths.values()]:
        if source==dest or dest.is_relative_to(source) or source.is_relative_to(dest):
            raise ValueError('Output overlaps input')
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError('Output folder is not empty; use a different --dest')
    fingerprints={k:sha(root/k) for k in required_sources(52)}
    cohort=data.load_source(root);p=cohort.patients
    jobs=grid(p)
    domains={f'{axis}={value}':p.index[cohort.flags[axis].eq(value)] for axis in data.AXES for value in (0,1)}
    captures={}; ds={}; provenance={}
    for v,path in paths.items():
        provenance[v]={name:sha(path/name) for name in ('manifest.json','oof.csv','folds.csv','domain_holdouts.csv')}
        captures[v],ds[v]=load_version(v,path,root,p,jobs,domains,fingerprints)
        print(f'Verified V{v}: {len(captures[v])} folds, {len(ds[v])} domain summaries',flush=True)
    aligned=combine(captures,jobs)
    rows=[];parts=[];diversity=[];blocks={}
    for key,f in aligned.items():
        row,sub,div,block=fold_audit(p,cohort.flags,key,f)
        rows.append(row);parts.extend(sub);diversity.extend(div)
        blocks.setdefault(key[0],[]).append(block)
        print('audit',*key,'done',flush=True)
    folds=pd.DataFrame(rows)
    scores=[n for n in folds if n not in KEYS+['pairs']]
    summary=folds.groupby('split')[scores].mean().reset_index()
    pair_folds=pd.DataFrame(parts); pair_summ=pair_summary(pair_folds)
    div=pd.DataFrame(diversity)
    correlations=div.groupby(['split','model_a','model_b'],as_index=False).agg(
        spearman=('spearman','mean'),supported_folds=('spearman','count'),
        pair_disagreement=('pair_disagreement','mean'),pair_oracle_ceiling=('pair_oracle_ceiling','mean'))
    print('Conditional paired patient bootstrap starting.',flush=True)
    paired=bootstrap(len(p),blocks,args.draws)
    domain_rows,domain_summary=domain_audit(ds)
    diag=paired.loc[paired.model.eq(PRIMARY)].set_index('split')
    signal=bool(set(diag.index)==set(SEEDS) and diag.gain.ge(.002).all() and diag.lower.gt(0).all()
                and diag.draws.ge(2000).all())
    decision=dict(protocol=PROTOCOL,diagnostic_only=True,no_fits=True,folds=len(jobs),matched_folds=20,
                  additional_folds=10,domain_holdouts=len(domains),domain_pair_predictions_available=False,
                  reference=BASE,fixed_blends=FIXED,primary_diagnostic=PRIMARY,
                  complementarity_signal=signal,requires_nested_refits_for_new_ensemble=True,
                  promote=False,submission_ready=False,
                  primary_gain={s:float(diag.loc[s,'gain']) for s in SEEDS},
                  primary_conditional_lower={s:float(diag.loc[s,'lower']) for s in SEEDS},
                  primary_wins={s:int(diag.loc[s,'wins']) for s in SEEDS},
                  note='Reused registry patients and previous folds, not independent labeled trial validation. Fixed diagnostic blends only; no weight selection. Pair strata and oracle ceilings are descriptive, not feasible model scores. Bootstrap conditional on existing fits and previous research selection. Additional folds lack V47–V49 captures; no imputation. Domain summaries are standalone scores only; no ensemble domain score or domain pair analysis. No competition test data or automatic submission.')
    if any(sha(root/k)!=v for k,v in fingerprints.items()) or any(sha(paths[v]/k)!=h for v,files in provenance.items() for k,h in files.items()):
        raise ValueError('Inputs changed during audit')
    dest.mkdir(parents=True,exist_ok=True,mode=0o700)
    reports={'summary.csv':summary,'folds.csv':folds,'pair_folds.csv':pair_folds,
             'pair_summary.csv':pair_summ,'correlations.csv':correlations,'paired.csv':paired,
             'domain_comparison.csv':domain_rows,'domain_summary.csv':domain_summary}
    for name,f in reports.items():
        f.to_csv(dest/name,index=False)
    (dest/'choice.json').write_text(json.dumps(decision,indent=2)+'\n')
    manifest=dict(protocol=PROTOCOL,source_files=fingerprints,input_sha256=provenance,seeds=SEEDS,
                  draws=args.draws,code_sha256=sha(__file__),
                  output_sha256={name:sha(dest/name) for name in [*reports,'choice.json']})
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(summary.to_string(index=False),'\n',json.dumps(decision,indent=2),flush=True)
    return decision


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['audit'])
    parser.add_argument('--root',type=Path,default=Path('data/raw'))
    parser.add_argument('--artifacts',type=Path,default=Path('artifacts'))
    parser.add_argument('--dest',type=Path,default=Path('artifacts/v53/audit'))
    parser.add_argument('--draws',type=int,default=2000)
    args=parser.parse_args()
    if args.draws<1:parser.error('draws must be positive')
    os.umask(0o077)
    with threadpool_limits(limits=1):
        run(args)


if __name__=='__main__':
    main()
