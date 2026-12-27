"""Frozen V37 polynomial control; fixed stronger routing, no model selection."""
import numpy as np
import pandas as pd

from probit_tuning import fit_kernel_arrays
from v31.model import rank
from v33.model import RIDGE,KERNEL_WEIGHTS,combine
from v34.teacher import validate_labels
from v35 import panel
from v36.model import prepare

ID=panel.ID
PRIMARY_WEIGHT=.50
WEIGHTS={"v38_control":.10,"blend_25":.25,"blend_75":.75,"v39_primary":PRIMARY_WEIGHT}
COLUMNS=("trial_reference","v27_primary","kernel_control",*WEIGHTS)
BOOT=COLUMNS


def blend(base,head,w):
    if (not base.index.equals(head.index) or not base.index.is_unique or base.index.hasnans
            or not 0<=w<=1 or not base.between(0,1).all() or not head.between(0,1).all()):
        raise ValueError("Invalid matched V39 ranks")
    return ((1-w)*rank(base)+w*rank(head)).round(12)


def scores(reference,incumbent,head):
    if not reference.index.equals(incumbent.index) or not incumbent.index.equals(head.index):
        raise ValueError("V39 scores are not aligned")
    x=pd.DataFrame(dict(trial_reference=reference,v27_primary=incumbent,kernel_control=head),
                   index=incumbent.index)
    for name,w in WEIGHTS.items():
        x[name]=blend(incumbent,head,w)
    if not x.apply(lambda z:z.between(0,1)).all().all():
        raise ValueError("Invalid V39 score")
    return x[list(COLUMNS)]


def fit(module,views,y,query):
    """Exactly the V37 kernel path, with all six query views in one cross-Gram."""
    validate_labels(y)
    a,target,cols=prepare(module,views,y.index,query)
    if not len(query):
        raise ValueError("Empty validation query")
    index=pd.RangeIndex(len(query)*len(panel.VIEWS))
    b=np.vstack([target[name] for name in panel.VIEWS])
    raw=fit_kernel_arrays(a,y,b,index,[RIDGE])[RIDGE]
    if not raw.index.equals(index) or list(raw)!=list(KERNEL_WEIGHTS):
        raise ValueError("Unexpected kernel output")
    result=pd.DataFrame({name:combine(module,raw.iloc[k*len(query):(k+1)*len(query)].set_axis(query))
                         for k,name in enumerate(panel.VIEWS)},index=query)
    if not result.apply(lambda z:z.between(0,1)).all().all():
        raise ValueError("Invalid query kernel ranks")
    info=dict(cols=len(cols),width=a.shape[1],changed={
        name:float(np.any(np.abs(z-target["full"])>1e-10,axis=1).mean())
        for name,z in target.items() if name!="full"})
    return result,info
