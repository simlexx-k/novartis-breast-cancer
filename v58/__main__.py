"""V58: read-only diagnostic audit; no fitting or submission."""
import argparse,json,os
from pathlib import Path
import numpy as np
import pandas as pd
from v57 import __main__ as prev
from v48 import data
from v52 import features
from v53 import __main__ as audit

MODELS=['v50_global','v54_primary','marginal_rank']
BASE='v54_primary'

def decompose(base,other):
    d=other-base
    return dict(base=float(base.mean()),candidate=float(other.mean()),
                gain=float(d.mean()),rescue=float(np.maximum(d,0).mean()),
                damage=float(np.maximum(-d,0).mean()),
                disagreement=float((d!=0).mean()),
                oracle=float(np.maximum(base,other).mean()))

def km_censor(t,e,h):
    g=1.
    for u in np.unique(t[t<=h]):
        g*=1-((t==u)&(e==0)).sum()/(t>=u).sum()
    return float(g)

def run(args):
    dest=args.dest.resolve()
    if dest.exists() and any(dest.iterdir()):raise FileExistsError(dest)
    src=args.v57.resolve();root=args.root.resolve();bench=args.benchmark.resolve()
    for p in (src,root,bench):
        if dest==p or dest.is_relative_to(p) or p.is_relative_to(dest):raise ValueError('Overlapping paths')
    m=json.loads((src/'manifest.json').read_text())
    core=m['core'];raw=prev.raw_fingerprints(root)
    if m['protocol']!=prev.PROTOCOL or m['mode']!='full' or prev.digest(core)!=m['signature'] or core['source_files']!=raw:
        raise ValueError('V57 provenance mismatch')
    hashes={n:prev.sha(src/n) for n in ('manifest.json','oof.csv','domain_oof.csv','folds.csv','domain_holdouts.csv')}
    for n in hashes:
        if n!='manifest.json' and hashes[n]!=m['output_sha256'][n]:raise ValueError('V57 hash mismatch '+n)
    c=features.enrich(root);p=c.patients
    verified,bhash=prev.read_benchmark(bench,c,raw)
    if m['benchmark_sha256']!=bhash:raise ValueError('Benchmark lineage mismatch')
    rows=[];corr=[];transport=[];influence=[]
    for mode,pred,report,keys,jobs in [
        ('fold','oof.csv','folds.csv',prev.KEYS,list(prev.outer_jobs(p,'full'))),
        ('domain','domain_oof.csv','domain_holdouts.csv',['domain'],list(prev.domain_jobs(c)))]:
        f=audit.read_csv(src/pred);r=audit.read_csv(src/report)
        expected=[k if isinstance(k,tuple) else (k,) for k,*_ in jobs]
        audit.check_keys(r,keys,expected,'V57 '+mode)
        if f.duplicated(keys+[data.ID]).any() or set(f[keys].itertuples(index=False,name=None))!=set(expected):raise ValueError('Prediction keys')
        for key,a,b,_ in jobs:
            vals=key if isinstance(key,tuple) else (key,)
            ident=dict(zip(keys,vals));ident['mode']=mode
            mask=np.ones(len(f),bool);rm=np.ones(len(r),bool)
            for col,val in zip(keys,vals):
                mask &= f[col].eq(val).to_numpy();rm &= r[col].eq(val).to_numpy()
            x=f.loc[mask].set_index(data.ID)
            if len(x)!=len(b) or set(x.index)!=set(b):raise ValueError('Membership mismatch')
            x=x.loc[b,MODELS]
            if not np.isfinite(x.to_numpy()).all():raise ValueError('Nonfinite scores')
            audit.close(x[prev.BENCH].to_numpy(),verified[key][prev.BENCH].to_numpy(),str(key)+' benchmark')
            i,j=audit.pairs(p.loc[b]);z=audit.credit(x.to_numpy(float),i,j)
            audit.close(z.mean(0),r.loc[rm,MODELS].iloc[0].to_numpy(float),str(key)+' scores')
            t=p.loc[b,'PROGRESSDAY'].to_numpy(float)-data.LANDMARK
            e=p.loc[b,'PROGRESS'].to_numpy(int)
            rank=audit.rank01(x[BASE]);near=np.abs(rank[i]-rank[j])<=.1+1e-12
            strata={'all':np.ones(len(i),bool),'early':t[i]<=365,'late':t[i]>365,'near':near,'far':~near}
            for axis in data.AXES:
                flag=c.flags.loc[b,axis].to_numpy(bool)
                strata.update({axis+'=0':~flag[i]&~flag[j],axis+'=1':flag[i]&flag[j],axis+':mixed':flag[i]!=flag[j]})
            base=z[:,MODELS.index(BASE)]
            for name in ('v50_global','marginal_rank'):
                other=z[:,MODELS.index(name)]
                corr.append(dict(**ident,model=name,spearman=x[BASE].corr(x[name],method='spearman')))
                for s,sel in strata.items():
                    if sel.any():rows.append(dict(**ident,model=name,stratum=s,pairs=int(sel.sum()),supported=bool(sel.sum()>=100),**decompose(base[sel],other[sel])))
                d=other-base
                count=np.bincount(i,minlength=len(b))+np.bincount(j,minlength=len(b))
                total=np.bincount(i,weights=d,minlength=len(b))+np.bincount(j,weights=d,minlength=len(b))
                valid=count<len(i)
                loo=(d.sum()-total[valid])/(len(i)-count[valid])-d.mean()
                influence.append(dict(**ident,model=name,max_abs_loo=float(np.max(np.abs(loo))),p95_abs_loo=float(np.quantile(np.abs(loo),.95))))
            for role,ids in [('source',a),('target',b)]:
                tt=p.loc[ids,'PROGRESSDAY'].to_numpy(float)-data.LANDMARK;ee=p.loc[ids,'PROGRESS'].to_numpy(int)
                transport.append(dict(**ident,role=role,n=len(ids),event_fraction=float(ee.mean()),median_observed_days=float(np.median(tt)),**{'censor_survival_'+str(h):km_censor(tt,ee,h) for h in (180,365,730)}))
    if prev.raw_fingerprints(root)!=raw or any(prev.sha(src/n)!=h for n,h in hashes.items()) or any(prev.sha(bench/mode/n)!=h for mode,fs in bhash.items() for n,h in fs.items()):raise ValueError('Inputs changed')
    dest.mkdir(parents=True,exist_ok=True,mode=0o700)
    pairs=pd.DataFrame(rows);fold=pairs[(pairs['mode']=='fold') & pairs.supported]
    summary=fold.groupby(['split','model','stratum'])[['base','candidate','gain','rescue','damage','disagreement','oracle']].mean().reset_index()
    reports={'pair_diagnostics.csv':pairs,'summary.csv':summary,'correlation.csv':pd.DataFrame(corr),'transport.csv':pd.DataFrame(transport),'influence.csv':pd.DataFrame(influence)}
    for n,f in reports.items():f.to_csv(dest/n,index=False)
    decision=dict(protocol='v58_diagnostic_v1',promote=False,submission_ready=False,fit=False,notes='Oracle is label-informed pairwise upper bound, not deployable. Repeated folds are descriptive; no new independent validation. Influence is fixed-prediction leave-one-patient-out, not refitting.')
    (dest/'choice.json').write_text(json.dumps(decision,indent=2))
    (dest/'manifest.json').write_text(json.dumps(dict(**decision,source_files=raw,v57_sha256=hashes,benchmark_sha256=bhash,code_sha256=prev.sha(Path(__file__)),output_sha256={n:prev.sha(dest/n) for n in [*reports,'choice.json']}),indent=2))
    print(summary[summary.stratum=='all'].to_string(index=False),flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('data/raw'))
    ap.add_argument('--v57',type=Path,default=Path('artifacts/v57/full'))
    ap.add_argument('--benchmark',type=Path,default=Path('artifacts/v54'))
    ap.add_argument('--dest',type=Path,default=Path('artifacts/v58/audit'))
    os.umask(0o077);run(ap.parse_args())
if __name__=='__main__':main()
