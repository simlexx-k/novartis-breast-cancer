"""Matched outer validation, true proxy holdouts, and a strict V22 gate."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from v20.search import digest,load_blocks,REFERENCE_SHA
from v20.inference import weighted_ranks,checked_weights
from v20.report import bootstrap
from v21.__main__ import fixed_v20
from .panel import load,files,ID,DOMAINS
from .model import (credits,mean_c,select_fit,take,blend,domain_weights,PRIMARY_WEIGHT,CANDIDATES)
from .audit import audit

PROTOCOL="v22_nested_nonlinear_registry_v1"
DEFAULT_OOF=Path("artifacts/v19/full/oof.csv")
DEFAULT_CHOICE=Path("artifacts/v20/full/choice.json")
MIN_GAIN=.001
MIN_DRAWS=2000
MAX_DOMAIN_LOSS=.015
FULL_SEED=22017


def code_hashes(engine):
    package=Path(__file__).parent
    # Include dependencies involved in validation and the frozen V20 route.
    parent=package.parent
    paths=[*sorted(package.glob("*.py")),Path(engine.__file__),
           *(parent/"v20"/k for k in ("inference.py","search.py","report.py","build.py")),
           parent/"v21"/"__main__.py"]
    return {str(x.resolve().relative_to(parent.resolve())):digest(x) for x in paths}


def train_hashes(engine,root):
    return {str(x.relative_to(root)):digest(x) for x in files(engine,root,"train")}


def holdouts(flags):
    for name in DOMAINS:
        for v in (0,1):
            test=flags[name].eq(bool(v))
            if min(test.sum(),(~test).sum())<15:
                raise ValueError(f"Insufficient proxy domain: {name}={v}")
            yield f"{name}={v}",flags.index[~test],flags.index[test]


def gate(summary,domain,paired,mode,fold_count,draws):
    gain=summary.primary-summary.v20
    reference_gain=summary.primary-summary.reference
    d=domain.selected-domain.mixed if domain is not None else pd.Series(dtype=float)
    lower={}
    if paired is not None:
        for s in ("original","repeat"):
            row=paired.loc[paired.split.eq(s)&paired.baseline.eq("v20")]
            if len(row)==1:
                lower[s]=float(row.iloc[0].lower)
    checks=dict(full_grid=mode=="full" and fold_count==30,
        conditional_intervals=draws>=MIN_DRAWS and set(lower)=={"original","repeat"} and min(lower.values())>0,
        gain_both=bool((gain>=MIN_GAIN).all()),reference_both=bool((reference_gain>0).all()),
        domain_transport=len(d)==6 and d.mean()>=0 and d.min()>=-MAX_DOMAIN_LOSS)
    return dict(promote=bool(all(checks.values())),checks={k:bool(v) for k,v in checks.items()},
        primary_weight=PRIMARY_WEIGHT,primary_gain_over_v20=gain.to_dict(),
        primary_gain_over_reference=reference_gain.to_dict(),conditional_lower=lower,
        mean_domain_gain=float(d.mean()) if len(d) else None,
        worst_domain_gain=float(d.min()) if len(d) else None,folds=fold_count,protocol=PROTOCOL)


def evaluate(p,flags,views,blocks,weights,dest,mode,draws):
    if mode=="smoke":
        blocks=[next(b for b in blocks if b.key[0]==s) for s in ("original","repeat")]
    elif mode=="quick":
        blocks=[b for b in blocks if b.key[1] in (42,713)]
    rows=[];oof=[];details=[];boot={}
    columns=["reference","v20","kernel","wide","mixed","balanced","chosen","primary"]
    for b in blocks:
        s,n,k=b.key
        v=b.frame.index
        a=p.index[~p.index.isin(v)]
        pred,info=select_fit(take(views,a),p.loc[a],flags.loc[a],take(views,v),n*100+k)
        f=pd.DataFrame(dict(reference=b.frame.reference,v20=weighted_ranks(b.frame,weights)),index=v)
        f=f.join(pred)
        f["primary"]=blend(f.v20,f.chosen)
        f=f[columns]
        c=credits(b.i,b.j,f)
        meta=dict(split=s,seed=n,fold=k)
        pos=p.index.get_indexer(v)
        boot.setdefault(s,[]).append((pos[b.i],pos[b.j],c))
        rows.append(dict(**meta,chosen_head=info["chosen"],pairs=len(b.i),**dict(zip(columns,c.mean(0)))))
        details.append(dict(**meta,**info))
        oof.append(f.assign(**meta))
        print(s,n,k,"inner",info["chosen"],"v20",round(c[:,1].mean(),5),
            "new",round(c[:,-2].mean(),5),"primary",round(c[:,-1].mean(),5),flush=True)
    folds=pd.DataFrame(rows)
    folds.to_csv(dest/"folds.csv",index=False)
    pd.concat(oof).to_csv(dest/"oof.csv",index_label=ID)
    (dest/"inner_selection.json").write_text(json.dumps(details,indent=2))
    summary=folds.groupby("split")[columns].mean()
    summary.to_csv(dest/"summary.csv")
    paired=bootstrap(p,boot,columns,draws) if draws else None
    if paired is not None:
        paired.to_csv(dest/"paired.csv",index=False)
    else:
        (dest/"paired.csv").unlink(missing_ok=True)
    domain=None
    if mode!="smoke":
        domains=[]
        for idx,(name,a,v) in enumerate(holdouts(flags),1):
            seed=22000+idx
            # Target covariates only, for the separately reported density
            # experiment. They do not affect selection or the default head.
            ratio,diag=domain_weights(views["compact"].loc[a],views["compact"].loc[v],seed)
            pred,info=select_fit(take(views,a),p.loc[a],flags.loc[a],take(views,v),seed,ratio)
            scores=mean_c(p.loc[v],pred[["mixed","balanced","chosen","density"]])
            domains.append(dict(domain=name,fit_n=len(a),target_n=len(v),chosen_head=info["chosen"],
                mixed=scores[0],balanced=scores[1],selected=scores[2],density_research=scores[3],**diag))
            print("domain",name,info["chosen"],"mixed",round(scores[0],5),"selected",round(scores[2],5),
                "density",round(scores[3],5),flush=True)
        domain=pd.DataFrame(domains)
        domain["selected_gain"]=domain.selected-domain.mixed
        domain["density_gain"]=domain.density_research-domain.mixed
        domain.to_csv(dest/"domain_holdouts.csv",index=False)
    else:
        (dest/"domain_holdouts.csv").unlink(missing_ok=True)
    print(summary.round(6).to_string(),flush=True)
    if domain is not None:
        print(domain.round(5).to_string(index=False),flush=True)
    return gate(summary,domain,paired,mode,len(blocks),draws)


def run(mode,root,oof,choice,dest,draws,real_test=False,ref=None,v20=None):
    import features as engine
    dest.mkdir(mode=0o700,parents=True,exist_ok=True)
    (dest/"choice.json").unlink(missing_ok=True)
    (dest/"manifest.json").unlink(missing_ok=True)
    p,flags,views=load(engine,root,"train")
    # Fail before fitting on stale V19/V20 cache or mismatched folds.
    labels,blocks=load_blocks(oof,root/"train.csv")
    if not p.index.equals(labels.index) or not p[labels.columns].equals(labels):
        raise ValueError("Training labels or order changed")
    weights=checked_weights(fixed_v20(choice,oof,root/"train.csv"))
    diag=audit(engine,root,p,views,flags,dest,real_test,ref,v20)
    manifest=dict(protocol=PROTOCOL,mode=mode,reference_sha=REFERENCE_SHA,folds=len(blocks),
        patients=len(p),train_files=train_hashes(engine,root),v19_oof_sha256=digest(oof),
        v20_choice_sha256=digest(choice),weights=weights,code=code_hashes(engine),
        primary_weight=PRIMARY_WEIGHT,draws=draws,audit=diag,
        note="Registry-only; repeated patients; conditional intervals; no hidden trial labels")
    if mode!="audit":
        result=evaluate(p,flags,views,blocks,weights,dest,mode,draws)
        (dest/"choice.json").write_text(json.dumps(result,indent=2))
        manifest["choice_sha256"]=digest(dest/"choice.json")
        print("Promotion gate:",result,flush=True)
    (dest/"manifest.json").write_text(json.dumps(manifest,indent=2))


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("mode",choices=("audit","smoke","quick","full"))
    a.add_argument("--root",type=Path,default=Path("data/raw"))
    a.add_argument("--oof",type=Path,default=DEFAULT_OOF)
    a.add_argument("--choice",type=Path,default=DEFAULT_CHOICE)
    a.add_argument("--dest",type=Path)
    a.add_argument("--draws",type=int)
    a.add_argument("--real-test",action="store_true",help="Confirm nonsynthetic test inputs for diagnostics only")
    a.add_argument("--v18b-submission",type=Path)
    a.add_argument("--v20-submission",type=Path)
    args=a.parse_args()
    if args.draws is not None and args.draws<0:
        a.error("--draws must be nonnegative")
    os.umask(0o077)
    run(args.mode,args.root,args.oof,args.choice,args.dest or Path("artifacts/v22")/args.mode,
        args.draws if args.draws is not None else (MIN_DRAWS if args.mode=="full" else 0),
        args.real_test,args.v18b_submission,args.v20_submission)


if __name__=="__main__":
    main()
