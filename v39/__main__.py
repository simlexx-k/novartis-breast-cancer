"""Fresh-seed, exact trial-route V27 benchmark; no leaderboard tuning."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from v20 import search
from v20.report import bootstrap
from v23 import __main__ as prior,runtime as pfn
from v24.__main__ import versions
from v24.instrument import checked_source,digest as script_digest,fold_source
from v24.replay import proxy_replay,capture_path
from v24.runtime import read_capture,verify
from v26 import metrics
from v27 import __main__ as v27
from v28 import __main__ as v28
from . import model

PROTOCOL="v39_fresh_fixed_poly50_v1"
ROOT=Path("artifacts/v39")
SEEDS={"fresh_a":(4001,5011),"fresh_b":(6007,7001)}
MIN_GAIN=.002
MIN_WINS=8
MIN_DRAWS=2000
MIN_DOMAIN_GAIN=.001
MAX_DOMAIN_LOSS=.01
MAX_STRESS_LOSS=.005
MAX_KERNEL_STRESS_LOSS=.02
MAX_STRESS_DRIFT=.10
KEYS=search.KEYS
STRESS=("kernel_full","kernel_stress","kernel_gain","primary_full","primary_stress",
        "primary_gain","primary_drift","changed")
DKEYS={f"{c}={k}" for c in model.panel.DOMAINS for k in (0,1)}
FILES=("choice.json","folds.csv","summary.csv","oof.csv","paired.csv","stability.csv",
       "domain_holdouts.csv","domain_oof.csv","stress_folds.csv","stress_summary.csv","view_audit.csv")
REPO=Path(__file__).resolve().parent.parent
DEPS=("features.py","peak_reference.py","probit_tuning.py","probit.py",
      "v24/instrument.py","v24/replay.py","v24/runtime.py","v27/runtime.py",
      "v23/panel.py","v35/panel.py","v36/model.py","v33/model.py","v34/teacher.py",
      "v31/model.py","v26/metrics.py","v20/search.py","v20/report.py")


def read_json(p):
    return json.loads(p.read_text())


def atomic_json(p,d):
    t=p.with_suffix(p.suffix+".tmp")
    t.write_text(json.dumps(d,indent=2));t.replace(p)


def expected(mode):
    result={(s,n,k) for s,ns in SEEDS.items() for n in ns for k in range(1,6)}
    if mode=="smoke":
        return {(s,ns[0],1) for s,ns in SEEDS.items()}
    if mode=="quick":
        return {k for k in result if k[1]==SEEDS[k[0]][0]}
    if mode!="full":
        raise ValueError("Unknown V39 mode")
    return result


def jobs(p,mode):
    model.validate_labels(p)
    if p.empty or set(n for ns in SEEDS.values() for n in ns).intersection(
                   n for ns in search.SEEDS.values() for n in ns):
        raise ValueError("V39 folds must use fresh seeds")
    wanted=expected(mode)
    for s,ns in SEEDS.items():
        for n in ns:
            for k,(a,v) in enumerate(StratifiedKFold(5,shuffle=True,random_state=n).split(p,p.PROGRESS),1):
                key=s,n,k
                if key in wanted:
                    yield key,p.index[a],p.index[v]


def cache_key(signature,a,v):
    return prior.key_of(dict(signature=signature,fit=a.tolist(),query=v.tolist()))


def verified_receipt(p,signature,path,extra=None):
    r=read_json(p)
    if r!=dict(signature=signature,sha256=search.digest(path),**(extra or {})):
        raise ValueError("Changed or invalid V39 cache: "+str(path))


class Replayer:
    def __init__(self,engine,root,source,bundle,cache,signature,module,views,p):
        self.engine,self.root,self.source,self.bundle=engine,root,source,bundle
        self.cache,self.signature,self.module,self.views,self.p=cache,signature,module,views,p

    def exact(self,a,v):
        path=capture_path(self.cache,self.signature,a,v,"exact")
        r=path.with_suffix(".receipt.json")
        if path.is_file():
            if not r.is_file():
                raise ValueError("Unreceipted V39 exact cache; remove only this file then resume: "+str(path))
            verified_receipt(r,self.signature,path)
        elif r.exists():
            raise ValueError("Missing receipted V39 exact cache: "+str(path))
        f,hit=proxy_replay(self.engine,self.root,self.source,self.bundle,a,v,
                           self.cache,self.signature,"exact")
        if not hit:
            atomic_json(r,dict(signature=self.signature,sha256=search.digest(path)))
        return f,hit,search.digest(path)

    def kernel(self,a,v):
        key=cache_key(self.signature,a,v)
        d=self.cache/"kernel";d.mkdir(mode=0o700,parents=True,exist_ok=True)
        path=d/(key+".csv");r=d/(key+".receipt.json")
        if path.is_file():
            if not r.is_file():
                raise ValueError("Unreceipted V39 kernel cache: "+str(path))
            m=read_json(r)
            info=m["info"]
            verified_receipt(r,self.signature,path,dict(info=info))
            x=pd.read_csv(path,dtype={model.ID:str},
                          converters={k:float for k in model.panel.VIEWS}).set_index(model.ID)
            hit=True
        else:
            if r.exists():
                raise ValueError("Missing receipted V39 kernel cache: "+str(path))
            x,info=model.fit(self.module,self.views,self.p.loc[a],v)
            tmp=path.with_suffix(".tmp")
            x.to_csv(tmp,index_label=model.ID);tmp.replace(path)
            atomic_json(r,dict(signature=self.signature,sha256=search.digest(path),info=info))
            hit=False
        if (not x.index.equals(v) or list(x)!=list(model.panel.VIEWS)
                or not x.apply(lambda s:s.between(0,1)).all().all()
                or set(info["changed"])!=set(model.panel.VIEWS[1:])
                or not all(np.isfinite(z) and 0<=z<=1 for z in info["changed"].values())
                or not isinstance(info["cols"],int) or not isinstance(info["width"],int)
                or min(info["cols"],info["width"])<=0):
            raise ValueError("Invalid cached kernel scores")
        return x,info,hit,search.digest(path)


def observation(p,a,v,runner):
    if (not a.is_unique or not v.is_unique or a.hasnans or v.hasnans
            or len(a.intersection(v)) or set(a).union(v)!=set(p.index)):
        raise ValueError("Invalid exact held-out cohorts")
    f,exact_hit,eh=runner.exact(a,v)
    verify(f)
    if not f.index.equals(v):
        raise ValueError("Exact V27 query mismatch")
    r=v27.risk_scores(f.reference,f[v27.HEAD])
    h,info,kernel_hit,kh=runner.kernel(a,v)
    if not r.index.equals(h.index):
        raise ValueError("Kernel query mismatch")
    x=model.scores(r.trial_reference,r.v27_primary,h["full"])
    y=p.loc[v];i,j=search.pairs(y)
    c=metrics.credits(i,j,x)
    stress=[]
    for name in model.panel.VIEWS[1:]:
        # Component-only query stress: hold the reference predictions fixed.
        # This is NOT a full-ensemble rerun under measurement dropout.
        b=model.blend(x.v27_primary,h[name],model.PRIMARY_WEIGHT)
        kc=float(metrics.credits(i,j,h[name]).mean())
        bc=float(metrics.credits(i,j,b).mean())
        k0=float(c[:,model.COLUMNS.index("kernel_control")].mean())
        b0=float(c[:,-1].mean())
        stress.append(dict(view=name,kernel_full=k0,kernel_stress=kc,kernel_gain=kc-k0,
                           primary_full=b0,primary_stress=bc,primary_gain=bc-b0,
                           primary_drift=float((b-x.v39_primary).abs().mean()),
                           changed=float(info["changed"][name])))
    return x,c,i,j,stress,dict(exact_cache=exact_hit,kernel_cache=kernel_hit,
                               exact_sha256=eh,kernel_sha256=kh,features=info["cols"])


def gate(folds,paired,domains,stress,mode,draws):
    wanted=expected(mode)
    if (len(folds)!=len(wanted) or set(zip(folds.split,folds.seed,folds.fold))!=wanted
            or not folds[list(model.COLUMNS)].apply(lambda c:c.between(0,1)).all().all()
            or not folds.pairs.gt(0).all()):
        raise ValueError("Invalid V39 fold grid")
    stkeys=set(zip(stress.split,stress.seed,stress.fold,stress.view))
    if (len(stress)!=len(wanted)*len(model.panel.VIEWS[1:]) or
            stkeys!={(*k,v) for k in wanted for v in model.panel.VIEWS[1:]} or
            not np.isfinite(stress[list(STRESS)].to_numpy(float)).all()
            or not stress[["kernel_full","kernel_stress","primary_full","primary_stress",
                           "primary_drift","changed"]].apply(lambda c:c.between(0,1)).all().all()
            or not np.allclose(stress.kernel_gain,stress.kernel_stress-stress.kernel_full,rtol=0,atol=1e-12)
            or not np.allclose(stress.primary_gain,stress.primary_stress-stress.primary_full,rtol=0,atol=1e-12)):
        raise ValueError("Invalid V39 stress grid")
    by=folds.set_index(KEYS)
    for c,source in (("kernel_full","kernel_control"),("primary_full","v39_primary")):
        if not np.allclose(stress[c],by[source].reindex(pd.MultiIndex.from_frame(stress[KEYS])),
                           rtol=0,atol=1e-12):
            raise ValueError("Stress baselines differ from exact fold results")
    gain=folds.v39_primary-folds.v27_primary
    extra=folds.v39_primary-folds.v38_control
    means=gain.groupby(folds.split).mean()
    extras=extra.groupby(folds.split).mean()
    seeds=gain.groupby([folds.split,folds.seed]).mean()
    wins=gain.groupby(folds.split).agg(lambda s:int(s.gt(0).sum()))
    lower={};full=mode=="full"
    if full:
        if len(paired)!=len(SEEDS)*(len(model.BOOT)-1):
            raise ValueError("Incomplete V39 paired comparisons")
        for s in SEEDS:
            z=folds[folds.split.eq(s)]
            for name in model.BOOT[:-1]:
                g=z.v39_primary-z[name]
                r=paired[paired.split.eq(s)&paired.baseline.eq(name)]
                if len(r)!=1:
                    raise ValueError("Missing paired comparison")
                r=r.iloc[0]
                if (not np.isfinite([r.gain,r.lower,r.upper,r.draws]).all()
                        or not np.isclose(r.gain,g.mean(),rtol=0,atol=1e-12)
                        or r.wins!=int(g.gt(0).sum()) or r.folds!=len(z)
                        or r.lower>r.upper or not 0<r.draws<=draws or r.draws!=int(r.draws)):
                    raise ValueError("Invalid paired comparison")
                if name in ("v27_primary","v38_control") and r.draws>=MIN_DRAWS:
                    lower[f"{s}:{name}"]=float(r.lower)
        if (len(domains)!=len(DKEYS) or set(domains.domain)!=DKEYS
                or not domains[list(model.COLUMNS)].apply(lambda c:c.between(0,1)).all().all()
                or not domains.pairs.gt(0).all()):
            raise ValueError("Invalid V39 domain holdouts")
    elif not paired.empty or not domains.empty:
        raise ValueError("Preliminary runs cannot certify full gates")
    dg=domains.v39_primary-domains.v27_primary
    combined=stress[stress.view.eq(model.panel.HELD_VIEW)]
    st=combined.groupby("split")[["kernel_gain","primary_gain","primary_drift"]].mean()
    supported=stress.groupby(KEYS).changed.agg(lambda s:int(s.gt(0).sum()))
    checks=dict(full_grid=full,material_gain=bool(means.ge(MIN_GAIN).all()),
        seed_consistency=full and len(seeds)==4 and bool(seeds.gt(0).all()),
        fold_consistency=full and bool(wins.ge(MIN_WINS).all()),
        improvement_over_v38=bool(extras.gt(0).all()),
        conditional_intervals=full and draws>=MIN_DRAWS and len(lower)==4 and min(lower.values(),default=-1)>0,
        domain_transport=full and bool(dg.mean()>=MIN_DOMAIN_GAIN and dg.min()>=-MAX_DOMAIN_LOSS
                                       and dg.gt(0).sum()>=4),
        stress_support=bool(supported.ge(2).all() and combined.changed.gt(0).all()),
        component_stress=bool(st.kernel_gain.ge(-MAX_KERNEL_STRESS_LOSS).all()
                             and st.primary_gain.ge(-MAX_STRESS_LOSS).all()
                             and st.primary_drift.le(MAX_STRESS_DRIFT).all()))
    return dict(protocol=PROTOCOL,mode=mode,folds=len(folds),domain_holdouts=len(domains),
        primary_weight=model.PRIMARY_WEIGHT,weights=model.WEIGHTS,checks=checks,
        submission_ready=bool(all(checks.values())),promote=False,
        gain_over_v27=means.to_dict(),gain_over_v38=extras.to_dict(),
        wins={k:int(v) for k,v in wins.items()},conditional_lower=lower,
        seed_gain={f"{s}/{n}":float(v) for (s,n),v in seeds.items()},
        domain_mean_gain=float(dg.mean()) if len(dg) else None,
        domain_worst_gain=float(dg.min()) if len(dg) else None,
        combined_component_stress=st.to_dict(),
        note="Prespecified 50% overlay on fresh splits of reused registry patients. Other weights/standalone are diagnostics only. Exact domain holdouts compare complete unperturbed ensembles; stress varies only the kernel while holding V27 fixed. Not independent labeled trial validation. No automatic promotion or submission.")


def evaluate(p,flags,runner,mode,draws,dest):
    folds=[];predictions=[];stress=[];domains=[];domain_oof=[];boot={};hashes={}
    all_jobs=list(jobs(p,mode))
    domain_jobs=[]
    if mode=="full":
        if not flags.index.equals(p.index):
            raise ValueError("Invalid domain flags")
        domain_jobs=list(prior.holdouts(flags))
        if {name for name,_,_ in domain_jobs}!=DKEYS:
            raise ValueError("Incomplete V39 domain definitions")
    for key,a,v in all_jobs:
        start=perf_counter()
        print("outer",*key,"starting",flush=True)
        x,c,i,j,sv,info=observation(p,a,v,runner)
        row=dict(zip(KEYS,key));pos=p.index.get_indexer(v)
        boot.setdefault(key[0],[]).append((pos[i],pos[j],c))
        folds.append(dict(**row,fit_n=len(a),target_n=len(v),pairs=len(c),**info,**dict(zip(model.COLUMNS,c.mean(0)))))
        predictions.append(x.assign(**row))
        stress.extend(dict(**row,**z) for z in sv)
        hashes["/".join(map(str,key))]={k:info[k] for k in ("exact_sha256","kernel_sha256")}
        print(mode,*key,"V27",round(c[:,1].mean(),6),"kernel",round(c[:,2].mean(),6),
              "V38",round(c[:,3].mean(),6),"V39",round(c[:,-1].mean(),6),
              "gain",round((c[:,-1]-c[:,1]).mean(),6),
              "exact_cache",info["exact_cache"],"kernel_cache",info["kernel_cache"],
              f"{perf_counter()-start:.1f}s",flush=True)
    if mode=="full":
        for name,a,v in domain_jobs:
            start=perf_counter()
            print("domain",name,"starting",flush=True)
            x,c,i,j,_,info=observation(p,a,v,runner)
            domains.append(dict(domain=name,fit_n=len(a),target_n=len(v),pairs=len(c),**info,
                                **dict(zip(model.COLUMNS,c.mean(0)))))
            domain_oof.append(x.assign(domain=name))
            hashes["domain/"+name]={k:info[k] for k in ("exact_sha256","kernel_sha256")}
            print("domain",name,"done V27",round(c[:,1].mean(),6),"V39",round(c[:,-1].mean(),6),
                  "gain",round((c[:,-1]-c[:,1]).mean(),6),f"{perf_counter()-start:.1f}s",flush=True)
    f=pd.DataFrame(folds)
    d=pd.DataFrame(domains,columns=["domain","fit_n","target_n","pairs","exact_cache","kernel_cache",
                                   "exact_sha256","kernel_sha256","features",*model.COLUMNS])
    st=pd.DataFrame(stress)
    if mode=="full":
        print("All exact folds and domains completed; paired patient bootstrap starting.",flush=True)
    paired=(bootstrap(p,boot,list(model.BOOT),draws) if mode=="full" else
            pd.DataFrame(columns=["split","model","baseline","gain","lower","upper","wins","folds","draws"]))
    decision=gate(f,paired,d,st,mode,draws)
    f.to_csv(dest/"folds.csv",index=False)
    summary=f.groupby("split")[list(model.COLUMNS)].mean()
    summary.to_csv(dest/"summary.csv")
    pd.concat(predictions).to_csv(dest/"oof.csv",index_label=model.ID)
    paired.to_csv(dest/"paired.csv",index=False)
    f.groupby(["split","seed"])[list(model.COLUMNS)].mean().to_csv(dest/"stability.csv")
    d.to_csv(dest/"domain_holdouts.csv",index=False)
    (pd.concat(domain_oof) if domain_oof else
        pd.DataFrame(columns=[*model.COLUMNS,"domain"])).to_csv(dest/"domain_oof.csv",index_label=model.ID)
    st.to_csv(dest/"stress_folds.csv",index=False)
    st.groupby(["split","view"])[list(STRESS)].mean().to_csv(dest/"stress_summary.csv")
    print(summary.round(6).to_string(),flush=True)
    return decision,hashes


def protect(args):
    v28.check_dest(args)
    root=ROOT.resolve()
    for k in ("results","cache"):
        p=getattr(args,k).resolve()
        if root not in p.parents:
            raise ValueError("V39 paths must be inside artifacts/v39")
        for field,value in vars(args).items():
            if field in ("results","cache") or not isinstance(value,Path):
                continue
            q=value.resolve()
            if q==p or q in p.parents or p in q.parents:
                raise ValueError("V39 output overlaps protected "+field)
    a,b=args.results.resolve(),args.cache.resolve()
    if a==b or a in b.parents or b in a.parents:
        raise ValueError("V39 output overlaps cache")


def run(args):
    import features as engine
    import peak_reference
    protect(args)
    p,_,reference=v28.load_inputs(args)
    source=checked_source(args.source.read_text())
    bundle=pfn.locate_bundle(args.bundle)
    pfn.verify_bundle(bundle)
    peak_reference.SOURCE=args.source
    module=peak_reference.load_probit()
    module.torch.set_num_threads(1)
    views,flags,viewaudit=model.panel.load(module,engine,args.root,p)
    core=dict(protocol=PROTOCOL,reference=reference,train_files=prior.train_hashes(engine,args.root),
              worker_sha=script_digest(fold_source(source)),seeds={k:list(v) for k,v in SEEDS.items()},
              config=dict(weights=model.WEIGHTS,ridge=model.RIDGE,kernel_weights=model.KERNEL_WEIGHTS,
                 views=list(model.panel.VIEWS),minimum_gain=MIN_GAIN,minimum_wins=MIN_WINS,minimum_draws=MIN_DRAWS,
                 minimum_domain_gain=MIN_DOMAIN_GAIN,maximum_domain_loss=MAX_DOMAIN_LOSS,
                 maximum_stress_loss=MAX_STRESS_LOSS,maximum_kernel_stress_loss=MAX_KERNEL_STRESS_LOSS,
                 maximum_stress_drift=MAX_STRESS_DRIFT),
              versions=versions(),pf_checkpoint=pfn.PFN_CHECKPOINT,pf_source=pfn.PFN_SOURCE,
              dependencies={k:search.digest(REPO/k) for k in DEPS},
              code={q.name:search.digest(q) for q in sorted(Path(__file__).parent.glob("*.py"))
                    if not q.name.startswith("test_")})
    signature=prior.key_of(core)
    dest=args.results
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    for name in ("choice.json","manifest.json"):
        (dest/name).unlink(missing_ok=True)
    viewaudit.to_csv(dest/"view_audit.csv",index=False)
    cache=args.cache/signature
    runner=Replayer(engine,args.root,source,bundle,cache,signature,module,views,p)
    print("Verified V27 provenance. Fresh split signature",signature[:12],
          "exact replay and kernel cache",cache,flush=True)
    print("Primary fixed 50%; no selection among diagnostics. Outer folds:",len(expected(args.mode)),
          "domain holdouts:",6 if args.mode=="full" else 0,flush=True)
    with threadpool_limits(limits=1):
        decision,hashes=evaluate(p,flags,runner,args.mode,args.draws,dest)
    atomic_json(dest/"choice.json",decision)
    atomic_json(dest/"manifest.json",dict(**core,signature=signature,mode=args.mode,draws=args.draws,
                capture_hashes=hashes,result_hashes={k:search.digest(dest/k) for k in FILES}))
    print(json.dumps(decision,indent=2),flush=True)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("mode",choices=("smoke","quick","full"))
    v28.arguments(a)
    a.set_defaults(results=None)
    a.add_argument("--cache",type=Path,default=ROOT/"cache")
    a.add_argument("--bundle",type=Path)
    a.add_argument("--draws",type=int,default=MIN_DRAWS)
    args=a.parse_args();args.results=args.results or ROOT/args.mode
    if args.draws<MIN_DRAWS:
        a.error("V39 requires at least 2000 paired draws for full mode")
    os.umask(0o077)
    run(args)


if __name__=="__main__":main()
