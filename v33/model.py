"""Source-only trajectory augmentation of the two V13 polynomial rankers.

A single full-fit of each kernel per representation, not the exact 10x5
six-family Probit. The rank difference is a fixed residual screen on V27.
"""
import numpy as np
import pandas as pd

from v32 import model as eb, panel
from v31.model import rank

RIDGE=.015
KERNEL_WEIGHTS={"kernel":.26,"gap":.16}
RESIDUAL_WEIGHT=.20*sum(KERNEL_WEIGHTS.values())
SCORES=("kernel_control","kernel_ordinary","kernel_latent",
        "ordinary_thinned","latent_thinned")
PREFIX="v33_"


def thin(series):
    """Keep at most the latest available selected day per patient/marker."""
    t,y=series.arrays()
    last=np.max(np.where(np.isfinite(y),np.arange(3),-1),axis=1)
    keep=np.arange(3)==last[:,None]
    return panel.Series(pd.DataFrame(np.where(keep,t,np.nan),index=series.days.index),
                        pd.DataFrame(np.where(keep,y,np.nan),index=series.days.index))


def trajectory_blocks(views,train,query):
    """Same source-trained model and shared ordinary scaling for both variants."""
    if (not train.is_unique or not query.is_unique or len(train.intersection(query))
            or set(views)!=set(panel.FIELDS)):
        raise ValueError("Invalid source/query trajectory IDs")
    blocks={k:[] for k in ("ordinary_fit","latent_fit","ordinary_query","latent_query",
                          "ordinary_thinned","latent_thinned")}
    info={};names=[]
    for c in panel.FIELDS:
        a,b=views[c].take(train),views[c].take(query)
        param,detail=eb.learn(a)
        info[c]=detail
        if param is None:
            continue
        oa,la,ua=eb.projected(a,param)
        ob,lb,ub=eb.projected(b,param)
        ot,lt,ut=eb.projected(thin(b),param)
        if (ut+1e-8<ub).any():
            raise ValueError("Thinning unexpectedly reduced slope uncertainty")
        mu=oa.mean(0);sd=np.maximum(oa.std(0),.25)
        for k,x in zip(blocks,(oa,la,ob,lb,ot,lt)):
            blocks[k].append(np.clip((x-mu)/sd,-4,4))
        names.extend([f"{PREFIX}{c}_level",f"{PREFIX}{c}_slope"])
        detail.update(mean_slope_variance_fit=float(ua.mean()),
                      mean_slope_variance_query=float(ub.mean()),
                      mean_slope_variance_thinned=float(ut.mean()),
                      scaling_mean=mu.tolist(),scaling_sd=sd.tolist())
    for k,v in blocks.items():
        blocks[k]=np.column_stack(v) if v else np.empty((len(train) if k.endswith("_fit") else len(query),0))
    return blocks,dict(names=names,markers=len(names)//2,diagnostics=info)


def load_features(module,engine,root,patients):
    """Use the pinned clinical-v3 feature builder with outcome columns removed."""
    from probit import features_v3
    x=features_v3(module,root,"train")
    if (not x.index.equals(patients.index) or not x.columns.is_unique
            or {"USUBJID","PROGRESS","PROGRESSDAY","STUDYTYPE"}.intersection(x.columns)
            or any(str(c).startswith(PREFIX) for c in x.columns)):
        raise ValueError("Invalid pinned Probit feature schema")
    return x


def combine(module,raw):
    if (list(raw)!=list(KERNEL_WEIGHTS) or not raw.index.is_unique
            or not np.isfinite(raw.to_numpy(float)).all()):
        raise ValueError("Unexpected paired kernel scores")
    z=sum(w*np.asarray(module.probit_rank(raw[k].to_numpy(float)),float)
          for k,w in KERNEL_WEIGHTS.items())
    if z.shape!=(len(raw),):
        raise ValueError("Unexpected Probit rank dimensions")
    return rank(pd.Series(z,index=raw.index))


def fit(module,x,views,y,query,kernel_fit=None):
    """All outcomes and population-level preprocessing belong to source only."""
    if (not y.index.is_unique or not x.index.is_unique or not query.is_unique
            or len(y.index.intersection(query)) or {"USUBJID","PROGRESS","PROGRESSDAY","STUDYTYPE"}.intersection(x)
            or not y.STUDYTYPE.eq(2).all() or not y.PROGRESS.isin([0,1]).all()
            or not np.isfinite(y.PROGRESSDAY).all() or not y.PROGRESSDAY.gt(panel.DAY).all()):
        raise ValueError("Invalid V33 survival fit/query")
    if kernel_fit is None:
        from probit_tuning import fit_kernel_arrays
        kernel_fit=fit_kernel_arrays
    tr,te=x.loc[y.index],x.loc[query]
    cols=list(module.select_usable_c3(tr))
    if not cols or len(set(cols))!=len(cols) or not set(cols).issubset(tr):
        raise ValueError("Invalid C3 source-only column selection")
    state=module.prep_fit(tr[cols])
    a=np.asarray(module.prep_apply(state,tr[cols]),float)
    b=np.asarray(module.prep_apply(state,te[cols]),float)
    if (a.ndim!=2 or b.ndim!=2 or len(a)!=len(y) or len(b)!=len(query)
            or a.shape[1]!=b.shape[1] or not a.shape[1]
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Invalid pinned clinical-v3 preprocessing")
    z,info=trajectory_blocks(views,y.index,query)
    result=pd.DataFrame(index=query)
    # Fit exactly once for each representation, score ordinary and stress query
    # together; rank each query independently only AFTER scoring.
    raw=kernel_fit(a,y,b,query,[RIDGE])[RIDGE]
    if not raw.index.equals(query):
        raise ValueError("Mismatched control query")
    result["kernel_control"]=combine(module,raw)
    for name in ("ordinary","latent"):
        aa=np.column_stack([a,z[name+"_fit"]])
        bb=np.column_stack([b,z[name+"_query"]])
        tt=np.column_stack([b,z[name+"_thinned"]])
        q=pd.RangeIndex(2*len(query))
        raw=kernel_fit(aa,y,np.vstack([bb,tt]),
                       q,[RIDGE])[RIDGE]
        if not raw.index.equals(q):
            raise ValueError("Mismatched augmented kernel query")
        result["kernel_"+name]=combine(module,raw.iloc[:len(query)].set_axis(query))
        result[name+"_thinned"]=combine(module,raw.iloc[len(query):].set_axis(query))
    info["base_features"]=cols
    info["base_width"]=a.shape[1]
    return result[list(SCORES)],info


def correction(incumbent,control,augmented):
    """Nominal 0.084 rank-difference correction, NOT exact ensemble substitution."""
    if (not incumbent.index.equals(control.index) or not incumbent.index.equals(augmented.index)
            or not incumbent.index.is_unique or
            not all(s.between(0,1).all() for s in (incumbent,control,augmented))):
        raise ValueError("Invalid V33 residual inputs")
    # Zero correction recovers incumbent ordering exactly. Do not re-rank
    # incumbent before adding the difference: keep its existing rank-sum scale.
    return rank((incumbent+RESIDUAL_WEIGHT*(rank(augmented)-rank(control))).round(12))
