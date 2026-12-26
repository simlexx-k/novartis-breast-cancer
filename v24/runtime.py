"""Exact nested trial ranking reconstruction; no change to registry scores."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ID="USUBJID"
WEIGHTS={
    "Wide_Exact":.42,"Trio_ST1":.21,"Day100_Trial":.21,
    "V1_Exact_C3":.08,"C3_DiscreteHaz":.04,"DK_Exact":.02,"Wide_Clin_Super":.02,
}
DAY="Day100_Trial"
FIELDS=(*WEIGHTS,"d1_base","spfn_t1","reference")


def rank(x):
    a=np.asarray(x,float)
    if a.ndim!=1 or not np.isfinite(a).all():
        raise ValueError("Expected a finite rank vector")
    if len(a)<=1:
        return np.full_like(a,.5)
    return rankdata(a,method="average")/len(a)


def _check_frame(f):
    if (not f.index.is_unique or f.index.hasnans or list(f)!=list(FIELDS)
            or not np.isfinite(f.to_numpy(float)).all()
            or not f.drop(columns="d1_base").apply(lambda c:c.between(0,1)).all().all()
            or not f.d1_base.between(0,1).all()):
        raise ValueError("Invalid V18B trial capture")


def combine(frame):
    return rank(sum(w*rank(frame[k].to_numpy()) for k,w in WEIGHTS.items()))


def original_day(frame):
    return rank(.65*frame.d1_base.to_numpy()+.35*frame.spfn_t1.to_numpy())


def verify(frame,reference=None):
    _check_frame(frame)
    if not np.array_equal(original_day(frame),frame[DAY].to_numpy()):
        raise ValueError("Original Day-100 reconstruction mismatch")
    if not np.array_equal(combine(frame),frame.reference.to_numpy()):
        raise ValueError("Original trial ensemble reconstruction mismatch")
    if reference is not None and (not reference.index.equals(frame.index)
            or not np.array_equal(reference.to_numpy(float),frame.reference.to_numpy())):
        raise ValueError("Captured reference disagrees with V18B submission")
    return True


def read_capture(path,ids):
    f=pd.read_csv(path,dtype={ID:str},converters={k:float for k in FIELDS}).set_index(ID)
    if not f.index.is_unique or set(f.index)!=set(ids):
        raise ValueError("Trial capture IDs do not match expected cohort")
    f=f.loc[ids]
    verify(f)
    return f


def replacement(frame,head):
    verify(frame)
    if not head.index.equals(frame.index) or not np.isfinite(head.to_numpy()).all():
        raise ValueError("PFN ensemble is not aligned to trial capture")
    alt=frame.copy()
    alt[DAY]=rank(.65*frame.d1_base.to_numpy()+.35*rank(head.to_numpy()))
    return pd.Series(combine(alt),index=frame.index,name="prediction"),alt[DAY]


def route(reference,study,frame,head):
    if (not reference.index.is_unique or not study.index.is_unique or set(reference.index)!=set(study.index)
            or not study.isin([1,2]).all() or not reference.between(0,1).all()
            or not frame.index.is_unique or not head.index.is_unique):
        raise ValueError("Invalid study routing inputs")
    trial=study.index[study.eq(1)]
    if set(trial)!=set(frame.index) or set(trial)!=set(head.index):
        raise ValueError("Trial cohort mismatch")
    output=reference.copy()
    if len(trial):
        f=frame.loc[trial]
        verify(f,reference.loc[trial])
        risk,_=replacement(f,head.loc[trial])
        output.loc[trial]=risk
    reg=study.index[study.eq(2)]
    if not output.loc[reg].equals(reference.loc[reg]):
        raise ValueError("Registry changed")
    return output
