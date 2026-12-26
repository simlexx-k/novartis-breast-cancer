"""Label-free distribution and saved-submission diagnostics, never model inputs."""
import numpy as np
import pandas as pd

from .panel import ID
from .model import domain_weights

MIN_REAL_TARGET = 50


def audit(engine,root,p,views,flags,dest,real_test=False,ref=None,v20=None):
    from .panel import load
    q,qflags,qviews=load(engine,root,"test")
    if len(p.index.intersection(q.index)):
        raise ValueError("Train/test patient overlap")
    frames=[]; rows=[]; shifts=[]
    for name,ids,fs,vs in [("train_registry",p.index,flags,views),
        ("test_trial",q.index[q.STUDYTYPE.eq(1)],qflags,qviews),
        ("test_registry",q.index[q.STUDYTYPE.eq(2)],qflags,qviews)]:
        x=vs["wide"].loc[ids]
        xflags=fs.loc[ids]
        rows.append(dict(cohort=name,patients=len(ids),mean_missing=x.isna().mean().mean(),
            **{c:float(xflags[c].mean()) for c in xflags}))
        # The distributed sample contains six synthetic patients. Never report
        # its shift as if it were the competition scoring cohort.
        if name=="train_registry" or not real_test or len(ids)<MIN_REAL_TARGET:
            continue
        a=views["wide"]
        b=x.reindex(columns=a.columns)
        denom=np.sqrt((a.var()+b.var())/2).replace(0,np.nan)
        z=(b.mean()-a.mean())/denom
        frames.append(pd.DataFrame(dict(cohort=name,feature=a.columns,
            source_missing=a.isna().mean().to_numpy(),target_missing=b.isna().mean().to_numpy(),
            standardized_mean_difference=z.to_numpy())))
        _,info=domain_weights(views["compact"],vs["compact"].loc[ids],22017)
        shifts.append(dict(cohort=name,**info))
    pd.DataFrame(rows).to_csv(dest/"cohorts.csv",index=False)
    if frames:
        pd.concat(frames).to_csv(dest/"feature_shift.csv",index=False)
        pd.DataFrame(shifts).to_csv(dest/"test_domain_auc.csv",index=False)
    else:
        for name in ("feature_shift.csv","test_domain_auc.csv"):
            (dest/name).unlink(missing_ok=True)
    note="Real-cohort diagnostic only" if frames else "Skipped real-cohort shift: local fixture or unconfirmed test data"
    print(note,flush=True)
    print(pd.DataFrame(rows).round(4).to_string(index=False),flush=True)
    if (ref is None)!=(v20 is None):
        raise ValueError("Supply both saved submission paths")
    if ref is not None:
        submission_audit(q.STUDYTYPE,ref,v20,dest)
    else:
        (dest/"submission_parity.csv").unlink(missing_ok=True)
        print("Saved submission parity not checked (optional paths not supplied)",flush=True)
    return dict(test_patients=len(q),real_test_shift=bool(frames),submission_audit=ref is not None)


def submission_audit(study,ref,v20,dest):
    def load(path):
        f=pd.read_csv(path,dtype={ID:str},converters={"prediction":float})
        if list(f)!=[ID,"prediction"] or not f[ID].is_unique or set(f[ID])!=set(study.index):
            raise ValueError(f"Submission IDs do not match supplied test table: {path}")
        x=f.set_index(ID).prediction.loc[study.index]
        if not x.between(0,1).all():
            raise ValueError("Invalid submission score")
        return x
    a,b=load(ref),load(v20)
    trial=study.index[study.eq(1)]
    if not a.loc[trial].equals(b.loc[trial]):
        raise ValueError("V18B/V20 saved trial predictions differ")
    rows=[]
    for s in (1,2):
        ix=study.index[study.eq(s)]
        if not len(ix):
            continue
        x,y=a.loc[ix],b.loc[ix]
        rows.append(dict(study=s,n=len(ix),exact_match=x.equals(y),spearman=x.corr(y,method="spearman") if len(ix)>1 else np.nan,
            ref_mean=x.mean(),v20_mean=y.mean(),ref_sd=x.std(ddof=0),v20_sd=y.std(ddof=0),
            mean_abs_rank_change=(x.rank(pct=True)-y.rank(pct=True)).abs().mean()))
    pd.DataFrame(rows).to_csv(dest/"submission_parity.csv",index=False)
    print("Saved trial parity: PASS" if len(trial) else "Saved trial parity: no trial rows",flush=True)
