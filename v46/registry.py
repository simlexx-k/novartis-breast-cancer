"""Source-only V18A registry correction on one isolated validation split."""
import numpy as np
import pandas as pd

import features
from v20.inference import check_scores


def fit_registry(folder, module, seed):
    """V16 candidates' fixed sequence/interaction, without unused selection.

    Outer query file has no outcomes. Conditioning features and clinical
    schema are built separately for source and query, with source-only column
    selection inside predict_families. All three inner fits are source-only.
    """
    from probit import features_v3, predict_families, probit_ranks
    from v14 import trajectory
    from v16 import candidates, interactions
    from v17 import train_proxy

    p = features.read_table(folder/'train.csv').set_index(features.ID)
    q = features.read_table(folder/'test.csv').set_index(features.ID)
    if (not p.index.is_unique or not q.index.is_unique or len(p.index.intersection(q.index))
            or not p.STUDYTYPE.eq(2).all() or not q.STUDYTYPE.eq(2).all()
            or set(features.TARGETS).intersection(q.columns)
            or not p.PROGRESS.isin([0,1]).all() or not p.PROGRESSDAY.gt(99).all()):
        raise ValueError('Invalid isolated registry correction split')
    x,z = features_v3(module,folder,'train'),features_v3(module,folder,'test')
    hist = []
    for name, table, values in [('train',p,x),('test',q,z)]:
        sites=table.filter(regex=r'^METALOC\d+$')
        if sites.empty:
            raise ValueError('Missing site indicators')
        h=trajectory(features.read_table(folder/name/'PriorMED.csv'),sites.sum(axis=1,min_count=1))
        # Structural absences in an isolated source/query may remove a fixed
        # interaction input entirely. Preserve the declared schema as missing;
        # v14.design learns imputation/support only from the fitting rows.
        needed=('p_high_grade','p_pr_neg','e_ECOG_last','p_recurrent_logdx')
        absent=[c for c in needed if c not in values.columns]
        if absent:
            print('V46 missing interaction inputs',name,absent,flush=True)
        hist.append(interactions(h,values.reindex(columns=[*values.columns,*absent])))
    design=pd.concat(hist)
    proxy=train_proxy(folder,p)
    expected=[]
    def predict(a,b):
        if (not a.is_unique or not b.is_unique or len(a.intersection(b))
                or not a.isin(p.index).all()):
            raise ValueError('Correction used held-out patients during training')
        if b.equals(q.index):
            if not a.equals(p.index):
                raise ValueError('Unexpected outer correction fit cohort')
            query=z
        else:
            if not b.isin(p.index).all() or set(a).union(b)!=set(p.index):
                raise ValueError('Unexpected inner correction split')
            query=x.loc[b]
        result=probit_ranks(module,predict_families(module,x.loc[a],p.loc[a],query))
        if not result.index.equals(b):
            raise ValueError('Correction prediction IDs changed')
        check_scores(result.to_frame('probit'))
        expected.append((len(a),len(b),b.equals(q.index)))
        print(f'V46 V18A Probit fit {len(a)} -> {len(b)} done',flush=True)
        return result
    module.torch.set_num_threads(1)
    estimator=module.CatBoostRegressor
    def single(**kwargs):
        kwargs['thread_count']=1
        return estimator(**kwargs)
    module.CatBoostRegressor=single
    try:
        score=candidates(p,q.index,design,proxy,predict,seed)
    finally:
        module.CatBoostRegressor=estimator
    if len(expected)!=4 or [t[2] for t in expected]!=[False,False,False,True]:
        raise ValueError('Unexpected V18A cross-fitting schedule')
    if not score.index.equals(q.index) or not np.isfinite(score[['sequence','interaction']].to_numpy(float)).all():
        raise ValueError('Invalid V18A fixed head')
    # V19 evaluate_terms uses the rank of the equally weighted raw corrections.
    registry=(.5*score.sequence+.5*score.interaction).rank(pct=True)
    check_scores(registry.to_frame('registry'))
    return registry
