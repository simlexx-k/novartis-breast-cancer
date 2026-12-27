"""PairLogit tree rankers with explicit observable survival comparisons."""
import numpy as np
import pandas as pd

from probit_tuning import fit_kernel_arrays
from v20.search import pairs
from v31.model import rank
from v33.model import RIDGE,KERNEL_WEIGHTS,combine
from v34.teacher import validate_labels
from v35 import panel
from v36.model import prepare

SCORES=("kernel_control","tree_plain","tree_gap","tree_pair")
OVERLAY_WEIGHT=.10
TREE_PARAMS=dict(loss_function="PairLogit",eval_metric="PairLogit",
    task_type="CPU",iterations=240,depth=3,learning_rate=.04,l2_leaf_reg=20.,
    random_seed=3701,random_strength=0.,bootstrap_type="No",boosting_type="Plain",
    border_count=32,leaf_estimation_iterations=1,thread_count=3,
    allow_writing_files=False,verbose=False,use_best_model=False)


def pair_spec(y):
    """One pair per observable winner/loser. Never synthesize from labels."""
    t,e=validate_labels(y)
    i,j=pairs(y)
    p=np.column_stack([i,j]).astype(np.int64)
    if (not len(p) or not (e[i]==1).all() or not
            ((t[i]<t[j])|((t[i]==t[j])&(e[j]==0))).all() or (i==j).any()):
        raise ValueError("Invalid comparable survival pairs")
    gap=np.maximum(np.log(t[j]/t[i]),1e-3)
    weights={"kernel":np.ones(len(p),float),"gap":gap**.35}
    # Same objective weights as the polynomial rankers, up to a constant.
    # Mean one keeps the CatBoost pair-weight scale matched between modes.
    weights={k:w/w.mean() for k,w in weights.items()}
    if not all(np.isfinite(w).all() and (w>0).all() for w in weights.values()):
        raise ValueError("Invalid V37 pair weights")
    # CatBoost requires a numeric label vector. Use a nonconstant summary
    # of ONLY these explicit pairs, not -followup or uncensored pseudo-times.
    # PairLogit winners are determined by 'pairs', not these labels.
    labels=np.bincount(i,minlength=len(y))-np.bincount(j,minlength=len(y))
    if np.unique(labels).size<2:
        raise ValueError("Degenerate pair-degree labels")
    return p,weights,labels.astype(float)


def empirical_loss(s,p,w):
    d=s[p[:,1]]-s[p[:,0]]
    return float(np.average(np.logaddexp(0.,d),weights=w))


def fit_tree_arrays(a,b,y,index,tree_params=None):
    """Fit two matched trees on all pairs; rank after the query-view split.

    The optional explicit parameter dictionary is exclusively for synthetic
    tests. Production evaluate() calls the frozen TREE_PARAMS unmodified.
    """
    from catboost import CatBoostRanker,Pool
    if (a.ndim!=2 or b.ndim!=2 or len(a)!=len(y) or len(b)!=len(index)
            or not index.is_unique or not a.shape[1] or a.shape[1]!=b.shape[1]
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Invalid V37 tree matrices")
    p,weights,labels=pair_spec(y)
    params=dict(TREE_PARAMS if tree_params is None else tree_params)
    if (params.get("loss_function")!="PairLogit" or params.get("eval_metric")!="PairLogit"
            or params.get("use_best_model") is not False or params.get("task_type")!="CPU"):
        raise ValueError("Unexpected pairwise tree configuration")
    result={};fits={}
    for name,w in weights.items():
        # One contiguous artificial query group for all outer-source patients.
        # Its identifier is NOT a feature. There are no other patient groups.
        pool=Pool(a,label=labels,group_id=np.zeros(len(a),dtype=np.int64),
                  pairs=p,pairs_weight=w)
        if pool.num_pairs()!=len(p):
            raise ValueError("CatBoost did not retain the explicit pair count")
        m=CatBoostRanker(**params)
        m.fit(pool)
        if m.tree_count_!=params["iterations"] or m.get_all_params()["loss_function"]!="PairLogit":
            raise RuntimeError("Unexpected CatBoost fitted objective or tree count")
        s=np.asarray(m.predict(a),float)
        q=np.asarray(m.predict(b),float)
        if s.shape!=(len(a),) or q.shape!=(len(b),) or not np.isfinite(s).all() or not np.isfinite(q).all():
            raise ValueError("Invalid V37 fitted risks")
        loss=empirical_loss(s,p,w)
        result[name]=q
        fits[name]=dict(tree_count=int(m.tree_count_),train_pair_loss=loss,
                        weight_min=float(w.min()),weight_max=float(w.max()))
    return pd.DataFrame(result,index=index),dict(pairs=len(p),fits=fits,
        event_censor_time_ties=int((y.PROGRESSDAY.to_numpy()[p[:,0]]
                                   ==y.PROGRESSDAY.to_numpy()[p[:,1]]).sum()))


def overlay(incumbent,head):
    if (not incumbent.index.equals(head.index) or not incumbent.index.is_unique
            or incumbent.index.hasnans or not incumbent.between(0,1).all()
            or not head.between(0,1).all()):
        raise ValueError("Invalid V37 rank overlay")
    return ((1-OVERLAY_WEIGHT)*rank(incumbent)+OVERLAY_WEIGHT*rank(head)).round(12)


def fit(module,views,y,query):
    validate_labels(y)
    a,target,cols=prepare(module,views,y.index,query)
    index=pd.RangeIndex(len(query)*len(panel.VIEWS))
    b=np.vstack([target[name] for name in panel.VIEWS])
    control=fit_kernel_arrays(a,y,b,index,[RIDGE])[RIDGE]
    raw,info=fit_tree_arrays(a,b,y,index)
    result={}
    for k,name in enumerate(panel.VIEWS):
        sl=slice(k*len(query),(k+1)*len(query))
        c=control.iloc[sl].set_axis(query)
        r=raw.iloc[sl].set_axis(query)
        f=pd.DataFrame(dict(kernel_control=combine(module,c),
            tree_plain=rank(r.kernel),tree_gap=rank(r.gap),tree_pair=combine(module,r)),index=query)
        if not f.apply(lambda col:col.between(0,1)).all().all():
            raise ValueError("Invalid V37 query ranks")
        result[name]=f
    full=target["full"]
    info.update(base_features=cols,base_width=a.shape[1],
        query_changed={name:float(np.any(np.abs(z-full)>1e-10,axis=1).mean())
                       for name,z in target.items() if name!="full"})
    return result,info
