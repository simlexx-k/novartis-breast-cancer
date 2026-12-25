"""V18A keeps the standalone Probit trial predictions and changes registry only."""
import pandas as pd
from features import ID, read_table
from probit import features_v3, probit_scores, predict_families, probit_ranks
from v16 import candidates, interactions
from v17 import history_for, train_proxy, study_ranks, mix


def isolate(base, study, registry_scores):
    trial = study.index[study.eq(1)]
    reg = study.index[study.eq(2)]
    if (not study.index.is_unique or not study.isin([1,2]).all()
            or not base.index.is_unique or set(base.index)!=set(study.index)
            or not base.between(0,1).all() or not registry_scores.index.equals(reg)):
        raise ValueError("Invalid study alignment")
    result = base.loc[study.index].astype(float).copy()
    if len(reg):
        result.loc[reg] = mix(registry_scores.sequence, registry_scores.interaction, .5).rank(pct=True)
    if not result.loc[trial].eq(base.loc[trial]).all() or not result.between(0,1).all():
        raise ValueError("Invalid V18A branch output")
    return result


def submit_a(root, module, output):
    p = read_table(root/"train.csv").set_index(ID)
    q = read_table(root/"test.csv").set_index(ID)
    sample = read_table(root/"sample_submission.csv")
    if (not p.index.is_unique or not q.index.is_unique or p.index.intersection(q.index).size
            or not p.STUDYTYPE.eq(2).all() or not p.PROGRESSDAY.gt(99).all()
            or not p.PROGRESS.isin([0,1]).all() or not q.STUDYTYPE.isin([1,2]).all()
            or list(sample)!=[ID,"prediction"] or not sample[ID].is_unique
            or set(sample[ID])!=set(q.index)):
        raise ValueError("Invalid competition data")
    x,z = features_v3(module,root,"train"),features_v3(module,root,"test")
    module.torch.set_num_threads(2)
    base = probit_scores(module,x,p,z,q.STUDYTYPE)
    reg = q.index[q.STUDYTYPE.eq(2)]
    scores = pd.DataFrame(index=reg)
    if len(reg):
        module.torch.set_num_threads(1)
        estimator = module.CatBoostRegressor

        def single(**kwargs):
            kwargs["thread_count"] = 1
            return estimator(**kwargs)

        def predict(a,b):
            if b.equals(reg):
                # Same joint query as V17. Only registry ranks enter the correction.
                raw = predict_families(module,x.loc[a],p.loc[a],z)
                return study_ranks(module,raw,q.STUDYTYPE).loc[reg]
            return probit_ranks(module,predict_families(module,x.loc[a],p.loc[a],x.loc[b]))

        hist = pd.concat([interactions(history_for(root,s,t),f)
                          for s,t,f in [("train",p,x),("test",q,z)]])
        module.CatBoostRegressor = single
        try:
            scores = candidates(p,reg,hist,train_proxy(root,p),predict,17017)
        finally:
            module.CatBoostRegressor = estimator
            module.torch.set_num_threads(2)
    sample["prediction"] = sample[ID].map(isolate(base,q.STUDYTYPE,scores))
    sample.to_csv(output,index=False)
