"""Production-only wrapper around the frozen V37 polynomial control.

No OOF records/coefficients, no tree fitting, no external data.
The notebook injects the pinned feature builder and the original helper
functions extracted verbatim from the verified repository files.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from threadpoolctl import threadpool_limits

ID="USUBJID"


def head_from_views(module,ops,views,y,query):
    ops.validate_labels(y)
    if not len(query):
        return pd.Series(dtype=float,index=query)
    a,target,cols=ops.prepare(module,views,y.index,query)
    # Match V37: calculate the cross-Gram for all six query-only views in
    # order, then combine/rank just the full view. No stress view is fitted.
    b=np.vstack([target[name] for name in ops.panel.VIEWS])
    index=pd.RangeIndex(len(query)*len(ops.panel.VIEWS))
    raw=ops.fit_kernel_arrays(a,y,b,index,[ops.RIDGE])[ops.RIDGE]
    if not raw.index.equals(index):
        raise ValueError("Unexpected kernel query order")
    head=ops.combine(module,raw.iloc[:len(query)].set_axis(query))
    if not head.index.equals(query) or not head.between(0,1).all():
        raise ValueError("Invalid V38 full-view kernel ranks")
    print("V38 exact polynomial control:",len(y),"source patients,",len(cols),
          "features, ridge",ops.RIDGE,"; two full-fit kernels",flush=True)
    return head


def prepare_inputs(module,engine,ops,root,study):
    """Audit exact production feature construction without fitting either kernel."""
    if not study.index.is_unique or study.index.hasnans or not study.isin([1,2]).all():
        raise ValueError("Invalid trial/registry routing")
    query=study.index[study.eq(1)]
    if not len(query):
        return None
    root=Path(root)
    tr=engine.read_table(root/"train.csv")
    te=engine.read_table(root/"test.csv")
    y=tr.set_index(ID)
    ops.validate_labels(y)
    if (not te[ID].is_unique or te[ID].isna().any()
            or not te.set_index(ID).STUDYTYPE.equals(study)
            or set(y.index).intersection(study.index)
            or set(engine.TARGETS).intersection(te.columns)):
        raise ValueError("Production cohort mismatch")
    src=tr.drop(columns=engine.TARGETS)
    qry=te.set_index(ID).loc[query].reset_index()
    if set(src.columns)!=set(qry.columns):
        raise ValueError("Train/test baseline schema differs")
    source_tabs={};tabs={}
    for k in (*engine.VISITS,*engine.HISTORY):
        a=engine.read_table(root/"train"/f"{k}.csv")
        b=engine.read_table(root/"test"/f"{k}.csv")
        if (not a[ID].isin(y.index).all() or not b[ID].isin(study.index).all()
                or set(a.columns)!=set(b.columns)):
            raise ValueError("Invalid production side table "+k)
        source_tabs[k]=a
        tabs[k]=pd.concat([a,b.loc[b[ID].isin(query),a.columns]],ignore_index=True)
    # The audited representation is patient-local and constructed on the
    # union before source-only fit/transform. Confirm that the selected
    # training values are identical with the query entirely absent.
    full=pd.concat([src,qry[src.columns]],ignore_index=True)
    with threadpool_limits(limits=1):
        views,_=ops.panel.build_views(module,engine,full,tabs)
        train_only=module.build_features_v3(src.copy(deep=True),
                         {k:f.copy(deep=True) for k,f in source_tabs.items()})
        if (not train_only.index.equals(y.index) or not train_only.columns.is_unique
                or {ID,"STUDYTYPE",*engine.TARGETS}.intersection(train_only.columns)):
            raise ValueError("Invalid source-only clinical-v3 frame")
        # Pandas versions differ in whether .loc with a named index
        # propagates that name to the selected rows. Check IDs and order
        # on both frames BEFORE normalizing both axis labels. No reindex
        # or data-value changes are made.
        tr_view=views["full"].loc[y.index]
        if not tr_view.index.equals(y.index):
            raise ValueError("Combined source clinical-v3 IDs or order changed")
        train_only=train_only.rename_axis(ID)
        tr_view=tr_view.rename_axis(ID)
        cols=list(module.select_usable_c3(tr_view))
        if cols!=list(module.select_usable_c3(train_only)) or not set(cols).issubset(train_only.columns):
            raise ValueError("Query changed source clinical-v3 feature selection")
        pd.testing.assert_frame_equal(tr_view[cols],train_only[cols].astype(float),
                                      check_exact=True,check_dtype=False)
        return views,y,query


def load_head(module,engine,ops,root,study):
    prepared=prepare_inputs(module,engine,ops,root,study)
    if prepared is None:
        return pd.Series(dtype=float,index=study.index[study.eq(1)])
    with threadpool_limits(limits=1):
        return head_from_views(module,ops,*prepared)
