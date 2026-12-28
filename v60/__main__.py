"""V60 nested cross-fitted adaptive bounded refinement."""
import argparse,json,os,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from scipy.optimize import minimize
from scipy.special import expit
from dataclasses import replace
from v48 import data
from v52 import features
from v53 import __main__ as audit
from v54 import model as incumbent
from v55 import model as marginal,encoding
from v57 import __main__ as prev
SEEDS={'fresh_a':(39159,40163),'fresh_b':(41177,42179)}
NAMES=['v54_primary','v55_marginal','linear_fusion','v59_fixed','v60_constant_gate','v60_adaptive_gate']
PRIMARY=NAMES[-1]
LAM=.05
TAU=.15

def fuse(base,expert):
    a=audit.rank01(base);b=audit.rank01(expert)
    return np.column_stack([a,b,.9*a+.1*b,a+LAM*np.tanh((b-a)/TAU)])

def subset(c,ids):
    return replace(c,patients=c.patients.loc[ids],flags=c.flags.loc[ids],
                   numeric={k:v.loc[ids] for k,v in c.numeric.items()},
                   nominal={k:v.loc[ids] for k,v in c.nominal.items()},
                   history_codes={k:{i:v[i] for i in ids if i in v} for k,v in c.history_codes.items()})

def gate_features(a,b):
    return np.column_stack([np.ones(len(a)),2*a-1,2*b-1,2*np.abs(b-a),2*(b-a)])

def gate_score(a,b,beta):
    return a+LAM*expit(gate_features(a,b)@beta)*np.tanh((b-a)/TAU)

def learn_gate(groups,adaptive):
    dim=5 if adaptive else 1
    prior=np.zeros(dim);prior[0]=2.
    def objective(beta):
        loss=0.;grad=np.zeros(dim)
        for a,b,i,j in groups:
            x=gate_features(a,b)[:,:dim];g=expit(x@beta)
            d=LAM*np.tanh((b-a)/TAU)
            score=a+d*g
            v=(score[i]-score[j])/.05
            jac=(d*g*(1-g))[:,None]*x
            loss+=np.logaddexp(0,-v).mean()/len(groups)
            grad+=(-expit(-v)[:,None]*(jac[i]-jac[j])/.05).mean(0)/len(groups)
        loss+=.01*np.sum((beta-prior)**2)/2
        grad+=.01*(beta-prior)
        return loss,grad
    fit=minimize(objective,prior,jac=True,method='L-BFGS-B',bounds=[(-6,6)]*dim)
    if not fit.success or not np.isfinite(fit.x).all():raise ValueError('Gate fit failed: '+str(fit.message))
    return np.pad(fit.x,(0,5-dim))

def experts(original,c,a,b,seed):
    heads,_,info=incumbent.fit_outer(original,c,a,b,seed)
    if not info['rank_converged']:raise ValueError('Incumbent nonconvergence')
    pred,search,report,fit=marginal.fit_outer(c,encoding.code_fields(c),a,b,seed)
    if not all(r['converged'] for r in search+fit):raise ValueError('Marginal nonconvergence')
    return fuse(incumbent.blend(heads)[incumbent.PRIMARY],pred[marginal.PRIMARY])

def adaptive_fit(original,c,a,b,seed):
    source=subset(original,a);enriched=subset(c,a)
    groups=[]
    for k,(ii,jj) in enumerate(StratifiedKFold(3,shuffle=True,random_state=seed).split(a,source.patients.PROGRESS),1):
        si,qi=a[ii],a[jj]
        f=experts(source,enriched,si,qi,seed+k)
        i,j=audit.pairs(source.patients.loc[qi])
        groups.append((f[:,0],f[:,1],i,j))
    constant=learn_gate(groups,False);adaptive=learn_gate(groups,True)
    f=experts(original,c,a,b,seed)
    return np.column_stack([f,gate_score(f[:,0],f[:,1],constant),gate_score(f[:,0],f[:,1],adaptive)]),dict(constant=constant.tolist(),adaptive=adaptive.tolist())

def run(args):
    root=args.root.resolve();dest=args.dest.resolve();cache=args.cache.resolve()
    for a,b in [(root,dest),(root,cache),(dest,cache)]:
        if a==b or a.is_relative_to(b) or b.is_relative_to(a):raise ValueError('Overlapping paths')
    if dest.exists() and any(dest.iterdir()):raise FileExistsError(dest)
    def provenance():
        parent=Path(__file__).resolve().parents[1]
        files=[p for k in range(48,61) for p in (parent/('v'+str(k))).glob('*.py')]
        return dict(protocol='v60_adaptive_bounded_v1',upstream=prev.provenance(root),code={str(p.relative_to(parent)):prev.sha(p) for p in sorted(files)},seeds=SEEDS,lam=LAM,tau=TAU)
    core=provenance();sig=prev.digest(core)
    original=data.load_source(root);c=features.enrich(root);p=c.patients
    if not p.index.equals(original.patients.index) or not c.flags.equals(original.flags):raise ValueError('Cohort mismatch')
    fields=encoding.code_fields(c);jobs=[]
    for split,seeds in SEEDS.items():
        for seed in seeds if args.mode=='full' else seeds[:1]:
            for k,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(p,p.PROGRESS),1):
                if args.mode=='smoke' and k!=1:continue
                jobs.append((dict(split=split,seed=seed,fold=k),p.index[a],p.index[b],seed*100+k))
    if args.mode=='full':
        jobs.extend((dict(domain=k),a,b,seed) for k,a,b,seed in prev.domain_jobs(c))
    rows=[];domains=[];blocks={};parts=[];predictions=[];gates=[]
    for ident,a,b,seed in jobs:
        prev.check_partition(p,a,b)
        job=dict(signature=sig,identity=ident,source=a.tolist(),target=b.tolist(),seed=seed)
        folder=cache/sig/prev.digest(job)
        if folder.exists():
            m=json.loads((folder/'manifest.json').read_text())
            if m['job']!=job or m['sha']!=prev.sha(folder/'pred.csv'):raise ValueError('Cache mismatch')
            f=audit.read_csv(folder/'pred.csv').set_index(data.ID)
            gate=m['gate']
        else:
            values,gate=adaptive_fit(original,c,a,b,seed)
            f=pd.DataFrame(values,index=b,columns=NAMES)
            folder.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
                t=Path(tmp);f.to_csv(t/'pred.csv',index_label=data.ID)
                (t/'manifest.json').write_text(prev.dump(dict(job=job,sha=prev.sha(t/'pred.csv'),gate=gate)))
                t.rename(folder)
        if not f.index.equals(b) or list(f.columns)!=NAMES or not np.isfinite(f.to_numpy()).all():raise ValueError('Invalid predictions')
        i,j=audit.pairs(p.loc[b]);z=audit.credit(f.to_numpy(),i,j)
        row=dict(**ident,pairs=len(i),**dict(zip(NAMES,z.mean(0))))
        gates.append(dict(**ident,**gate))
        d=z[:,-1]-z[:,0];near=np.abs(f.iloc[i,0].to_numpy()-f.iloc[j,0].to_numpy())<=.1+1e-12
        if np.any(d[~near]!=0):raise ValueError('Far-pair preservation violated')
        t=p.loc[b,'PROGRESSDAY'].to_numpy()[i]-data.LANDMARK
        for name,mask in [('near',near),('far',~near),('early',t<=365),('late',t>365)]:
            if mask.any():parts.append(dict(**ident,stratum=name,pairs=int(mask.sum()),gain=float(d[mask].mean())))
        if 'domain' in ident:domains.append(row)
        else:
            rows.append(row);pos=p.index.get_indexer(b);blocks.setdefault(ident['split'],[]).append((pos[i],pos[j],z))
        predictions.append(f.reset_index().assign(**ident))
        print(row,flush=True)
    folds=pd.DataFrame(rows);domain=pd.DataFrame(domains,columns=['domain','pairs',*NAMES])
    paired=[]
    if args.mode=='full':
        counts=np.random.default_rng(202660).multinomial(len(p),np.full(len(p),1/len(p)),size=args.draws)
        for split,group in blocks.items():
            for k in range(len(NAMES)-1):
                obs=[];total=np.zeros(args.draws)
                for i,j,z in group:
                    d=z[:,-1]-z[:,k];obs.append(d.mean())
                    for start in range(0,args.draws,32):
                        w=counts[start:start+32,i]*counts[start:start+32,j];den=w.sum(1)
                        total[start:start+len(w)]+=(w@d)/np.where(den>0,den,np.nan)
                total/=len(group);valid=total[np.isfinite(total)]
                lo,hi=np.quantile(valid,[.025,.975])
                paired.append(dict(split=split,model=PRIMARY,baseline=NAMES[k],gain=float(np.mean(obs)),lower=float(lo),upper=float(hi),wins=int(np.sum(np.array(obs)>0)),draws=len(valid)))
    paired=pd.DataFrame(paired,columns=['split','model','baseline','gain','lower','upper','wins','draws'])
    q=paired[paired.baseline=='v59_fixed'];lin=paired[paired.baseline=='v60_constant_gate']
    dg=domain[PRIMARY]-domain['v59_fixed']
    seedgain=folds.assign(gain=folds[PRIMARY]-folds['v59_fixed']).groupby(['split','seed']).gain.mean()
    full=args.mode=='full' and len(folds)==20 and len(domain)==6
    checks=dict(full_grid=full,material_gain=bool(full and len(q)==2 and q.gain.ge(.002).all()),intervals=bool(full and len(q)==2 and q.lower.gt(0).all() and q.draws.ge(2000).all()),fold_wins=bool(full and q.wins.ge(8).all()),seed_consistency=bool(full and seedgain.gt(0).all()),transport=bool(full and dg.mean()>=0 and dg.min()>=-.005),adaptive_increment=bool(full and len(lin)==2 and lin.lower.gt(0).all()))
    decision=dict(protocol=core['protocol'],checks=checks,research_signal=all(checks.values()),promote=False,submission_ready=False,note='Source-only three-fold cross-fitted gate; fixed regularization; batch percentile ranks. Fresh seeds on reused patients; conditional bootstrap. Gate comparisons against V59 and constant gate.')
    if provenance()!=core:raise ValueError('Inputs changed')
    dest.mkdir(parents=True,exist_ok=True)
    reports={'summary.csv':folds.groupby('split')[NAMES].mean().reset_index(),'folds.csv':folds,'domain_holdouts.csv':domain,'paired.csv':paired,'pair_folds.csv':pd.DataFrame(parts),'oof.csv':pd.concat(predictions,ignore_index=True),'gate_coefficients.csv':pd.DataFrame(gates)}
    for n,f in reports.items():f.to_csv(dest/n,index=False)
    (dest/'choice.json').write_text(json.dumps(decision,indent=2))
    (dest/'manifest.json').write_text(prev.dump(dict(core=core,signature=sig,output_sha256={n:prev.sha(dest/n) for n in [*reports,'choice.json']})))
    print(reports['summary.csv'].to_string(index=False),json.dumps(decision,indent=2),flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=['smoke','full'])
    ap.add_argument('--root',type=Path,default=Path('data/raw'))
    ap.add_argument('--cache',type=Path,default=Path('artifacts/v60/cache'))
    ap.add_argument('--dest',type=Path)
    ap.add_argument('--draws',type=int,default=2000)
    a=ap.parse_args()
    if a.draws<2000 and a.mode=='full':ap.error('Full requires >=2000 draws')
    if a.dest is None:a.dest=Path('artifacts/v60')/a.mode
    os.umask(0o077)
    with threadpool_limits(limits=1):run(a)
if __name__=='__main__':main()
