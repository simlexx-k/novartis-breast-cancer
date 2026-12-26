"""A frozen, bounded residual of V27, fitted only on inner cross-fit predictions."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

ID="USUBJID"
HEADS=("V1_Exact_C3","C3_DiscreteHaz","DK_Exact","Wide_Exact","Trio_ST1",
       "Day100_Trial","Wide_Clin_Super")
CLINICAL=("site_count","ECOG_last","ECOG_change","diagnosis_log_days","weight_pct","bmi")
INTER_HEADS=HEADS[:3]
INTER_CLINICAL=("site_count","ECOG_last","weight_pct")
INNER_FOLDS=3
INNER_SEED=30017
MAX_DELTA=.075
PAIR_MARGIN=2*MAX_DELTA
SCALE=12.
RIDGE=.035
MIN_PAIRS=100
NAMES=(*("d:"+h for h in HEADS),*("c:"+x for x in CLINICAL),
       *("i:"+h+":"+x for h in INTER_HEADS for x in INTER_CLINICAL))


def valid_y(y):
    if (not y.index.is_unique or y.index.hasnans or not y.STUDYTYPE.eq(2).all()
            or not y.PROGRESS.isin([0,1]).all() or not np.isfinite(y.PROGRESSDAY).all()
            or not y.PROGRESSDAY.gt(99).all()):
        raise ValueError("Invalid V30 registry survival labels")


def inner_splits(y):
    valid_y(y)
    if y.PROGRESS.value_counts().reindex([0,1],fill_value=0).min()<INNER_FOLDS:
        raise ValueError("Insufficient event/censor representation for three inner folds")
    cv=StratifiedKFold(INNER_FOLDS,shuffle=True,random_state=INNER_SEED)
    return [(y.index[a],y.index[v]) for a,v in cv.split(np.zeros(len(y)),y.PROGRESS)]


def baseline(terms):
    if (not terms.index.is_unique or terms.index.hasnans or terms.columns.has_duplicates
            or not {"reference",*HEADS}.issubset(terms)
            or not np.isfinite(terms[["reference",*HEADS]].to_numpy(float)).all()
            or not terms[["reference",*HEADS]].apply(lambda c:c.between(0,1)).all().all()):
        raise ValueError("Invalid V30 exact trial ranks")
    return (.8*terms.reference.rank(pct=True,method="average")
            +.2*terms[HEADS[0]].rank(pct=True,method="average")).round(12)


def scaler(x):
    """Fit source-only robust clinical scaling; unsupported fields are neutral."""
    if not x.index.is_unique or not x.columns.is_unique or not set(CLINICAL).issubset(x):
        raise ValueError("Invalid V30 scheduled clinical panel")
    out={}
    for c in CLINICAL:
        z=x[c].to_numpy(float);a=z[np.isfinite(z)]
        if len(a)<10 or np.unique(a).size<2:
            out[c]=[0.,0.,0.,1.]
        else:
            lo,med,hi=np.quantile(a,[.01,.5,.99])
            sd=np.clip(a,lo,hi).std()
            out[c]=[float(lo),float(med),float(hi),float(max(sd,1e-8))]
    return out


def design(terms,x,params):
    if not terms.index.equals(x.index) or not set(CLINICAL).issubset(x) or set(params)!=set(CLINICAL):
        raise ValueError("Mismatched V30 features")
    v27=baseline(terms)
    r=v27.rank(pct=True,method="average").to_numpy(float)
    ds={h:2*(terms[h].rank(pct=True,method="average").to_numpy(float)-r) for h in HEADS}
    cs={}
    for c in CLINICAL:
        lo,med,hi,sd=params[c]
        if not np.isfinite([lo,med,hi,sd]).all() or not lo<=med<=hi or sd<=0:
            raise ValueError("Invalid V30 scaling")
        z=x[c].to_numpy(float)
        cs[c]=np.clip((np.clip(np.where(np.isfinite(z),z,med),lo,hi)-med)/sd,-3,3)/3
    a=np.column_stack([*ds.values(),*cs.values(),
                       *(ds[h]*cs[c] for h in INTER_HEADS for c in INTER_CLINICAL)])
    if not np.isfinite(a).all(): raise ValueError("Invalid V30 design matrix")
    return v27,r,a


def block(y,terms,x,params):
    """All likelihood pairs belong to ONE cross-fitted inner query."""
    valid_y(y)
    if not y.index.equals(terms.index) or not x.index.equals(y.index):
        raise ValueError("Inner labels/features/ranks misaligned")
    _,r,a=design(terms,x,params)
    t=y.PROGRESSDAY.to_numpy(float);e=y.PROGRESS.to_numpy(int)
    i,j=np.nonzero((e[:,None]==1)&((t[:,None]<t)|((t[:,None]==t)&(e==0))))
    margin=r[i]-r[j]
    keep=np.abs(margin)<=PAIR_MARGIN
    i,j,margin=i[keep],j[keep],margin[keep]
    if len(i)<MIN_PAIRS: raise ValueError("Insufficient comparable inner near-margin pairs")
    w=np.exp(-np.abs(margin)/MAX_DELTA);w/=w.sum()
    return a,i,j,margin,w


def objective(beta,blocks):
    """Equal-inner-fold offset logistic loss and ridge, analytic gradient."""
    loss=0.;grad=np.zeros_like(beta)
    for a,i,j,margin,w in blocks:
        u=np.tanh(a@beta)
        delta=MAX_DELTA*u
        v=SCALE*(margin+delta[i]-delta[j])
        loss+=float(w@np.logaddexp(0.,-v))
        g=-SCALE*w*expit(-v)
        d=np.bincount(i,weights=g,minlength=len(a))-np.bincount(j,weights=g,minlength=len(a))
        grad+=a.T@(d*MAX_DELTA*(1-u*u))
    return loss/len(blocks)+.5*RIDGE*(beta@beta),grad/len(blocks)+RIDGE*beta


def fit(y,x,frames):
    valid_y(y)
    if not y.index.equals(x.index) or len(frames)!=INNER_FOLDS:
        raise ValueError("Invalid V30 residual training inputs")
    # Enforce the exact predefined inner query partition, including order.
    splits=inner_splits(y)
    if any(not f.index.equals(v) for f,(_,v) in zip(frames,splits)):
        raise ValueError("Unexpected V30 inner cross-fit partition")
    params=scaler(x)
    blocks=[block(y.loc[v],f,x.loc[v],params) for f,(_,v) in zip(frames,splits)]
    initial=np.zeros(len(NAMES))
    start=objective(initial,blocks)[0]
    result=minimize(objective,initial,args=(blocks,),method="L-BFGS-B",jac=True,
        options=dict(maxiter=250,ftol=1e-12,gtol=1e-7))
    if not result.success or not np.isfinite(result.x).all() or result.fun>start+1e-10:
        raise RuntimeError("V30 residual optimization failed: "+str(result.message))
    return dict(params=params,names=list(NAMES),beta=result.x.tolist(),
        inner_pairs=[len(b[1]) for b in blocks],iterations=int(result.nit),
        loss_before=float(start),loss_after=float(result.fun))


def predict(terms,x,model):
    v27,r,a=design(terms,x,model["params"])
    beta=np.asarray(model["beta"],float)
    if model["names"]!=list(NAMES) or beta.shape!=(len(NAMES),) or not np.isfinite(beta).all():
        raise ValueError("Invalid V30 residual parameters")
    delta=MAX_DELTA*np.tanh(a@beta)
    corrected=pd.Series(np.round(r+delta,12),index=terms.index)
    return pd.DataFrame(dict(trial_reference=terms.reference,v27_primary=v27,
        residual=delta,v30_primary=corrected.rank(pct=True,method="average")),index=terms.index)


def route(incumbent,study,terms,x,model):
    if (not incumbent.index.is_unique or incumbent.index.hasnans
            or not study.index.is_unique or study.index.hasnans or set(incumbent.index)!=set(study.index)
            or not study.isin([1,2]).all() or not incumbent.between(0,1).all()
            or not terms.index.is_unique or not x.index.is_unique):
        raise ValueError("Invalid V30 routing")
    ids=study.index[study.eq(1)]
    if set(ids)!=set(terms.index) or set(ids)!=set(x.index):
        raise ValueError("V30 trial cohort mismatch")
    out=incumbent.copy()
    if len(ids):
        pred=predict(terms.loc[ids],x.loc[ids],model)
        if not np.array_equal(pred.v27_primary.to_numpy(),incumbent.loc[ids].to_numpy()):
            raise ValueError("V30 V27 parity failed")
        out.loc[ids]=pred.v30_primary
    reg=study.index[study.eq(2)]
    if not out.loc[reg].equals(incumbent.loc[reg]) or not out.between(0,1).all():
        raise ValueError("V30 registry or result range failed")
    return out
