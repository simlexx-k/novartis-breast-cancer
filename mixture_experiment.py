"""Score the trial router on the same patients as the two public controls."""
import numpy as np
import pandas as pd

from domain_controls import holdouts, registry_views
from features import ID
from mixture import blend_experts, predict_mix, train_router
from peak_reference import load_probit
from transfer_checks import mask_questionnaires
from transfer_experiment import CHECKS
from trio_experiment import ROOT, OUT, folds
from validate import score

METRICS = ["probit","combined","fixed_core","equal","constant","adaptive"]


def blend_control(ref, risk):
    scores = blend_experts(ref.probit, risk)
    return ref[["probit","combined"]].join(scores)


def run():
    p,flags,views = registry_views(load_probit())
    x = views["scheduled"]
    controls = pd.read_csv(OUT/"domain_oof.csv",dtype={ID:str},
                           converters=dict.fromkeys(["probit","combined","core"],float))
    controls = controls.set_index(["seed","fold","scenario",ID]).sort_index()
    if not controls.index.is_unique:
        raise ValueError("Duplicate OOF controls")
    held, weight_rows, metrics = [], [], []
    for split,seed,fold,i,j in folds(p):
        meta = dict(split=split,seed=seed,fold=fold)
        train = x.iloc[i],p.iloc[i],flags.iloc[i]
        router = train_router(*train)
        risk,w = predict_mix(*train,x.iloc[j],router)
        weight_rows.append(w.assign(**meta))
        for scenario in CHECKS:
            ref = controls.loc[(seed,fold,scenario)]
            if not ref.split.eq(split).all():
                raise ValueError("Inconsistent split")
            pred = blend_control(ref,risk.loc[ref.index])
            np.testing.assert_allclose(pred.fixed_core,ref.core,atol=1e-12,rtol=0)
            held.append(pred.assign(**meta,scenario=scenario))
            y = p.loc[pred.index]
            metrics.append(dict(**meta,scenario=scenario,**{k:score(y,pred[k]) for k in METRICS}))
        print(split,seed,fold,flush=True)
    pd.concat(held).to_csv(OUT/"mixture_oof.csv")
    pd.concat(weight_rows).to_csv(OUT/"mixture_weights.csv")
    df = pd.DataFrame(metrics)
    df.to_csv(OUT/"mixture_folds.csv",index=False)
    print(df.groupby("split")[METRICS].mean().round(6).to_string(),flush=True)

    checks = pd.read_csv(OUT/"domain_controls.csv",dtype={ID:str},
                         converters={"probit":float,"combined":float})
    known = pd.read_csv(OUT/"domain_holdouts.csv").set_index(["group","scenario"])
    results = []
    for group,i,j in holdouts(p,flags):
        train = x.iloc[i],p.iloc[i],flags.iloc[i]
        router = train_router(*train)
        query = x.iloc[j]
        risk,w = predict_mix(*train,query,router)
        for name in (["normal","scheduled","no_qs"] if group.startswith("schedule") else ["normal"]):
            if name=="no_qs":
                risk,w = predict_mix(*train,mask_questionnaires(query),router)
            ref = checks[(checks.group==group)&(checks.scenario==name)].set_index(ID)
            pred = blend_control(ref,risk)
            values = {k:score(p.iloc[j],pred[k]) for k in METRICS}
            np.testing.assert_allclose([values[k] for k in METRICS[:3]],
                                       known.loc[(group,name),["probit","combined","core"]].to_numpy(float),
                                       rtol=0,atol=1e-12)
            results.append(dict(group=group,scenario=name,n=len(j),**values,
                                **{"w_"+k:v for k,v in w.mean().items()}))
        print(group,flush=True)
    pd.DataFrame(results).to_csv(OUT/"mixture_holdouts.csv",index=False)


if __name__ == "__main__":
    run()
