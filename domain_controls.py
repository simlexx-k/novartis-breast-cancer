"""Registry proxies for trial shift. Refit controls on disjoint patient groups."""
import numpy as np
import pandas as pd

from features import ID
from domain import domain_views
from peak_reference import load_probit
from probit import predict_families, probit_ranks
from transfer import trial_components, trial_scores
from transfer_checks import mask_questionnaires
from trio_experiment import ROOT, OUT, folds, single_thread


def registry_views(module):
    p, proxy, views = domain_views(module, ROOT, "train")
    views["no_qs"] = mask_questionnaires(views["normal"])
    return p, proxy, views


def holdouts(p, proxy):
    for name,mask in {"monitored":proxy.monitored, "less_monitored":~proxy.monitored,
                      "no_survey":~proxy.surveys,"therapy1":p.THERAPY1.eq(1),
                      "therapy2":proxy.therapy2}.items():
        yield name, np.flatnonzero(~mask), np.flatnonzero(mask)
    for _,seed,fold,i,j in folds(p):
        if seed == 713:
            yield f"schedule{fold}", i,j


def run():
    m = load_probit()
    m.torch.set_num_threads(1)
    m.CatBoostRegressor = single_thread(m.CatBoostRegressor)
    p,proxy,views = registry_views(m)
    print(proxy.groupby(["monitored","surveys","therapy2"]).size(),flush=True)
    old = pd.read_csv(OUT/"transfer_checks.csv",dtype={ID:str},converters={"probit":float,"no_qs":float})
    records = []
    for name,i,j in holdouts(p,proxy):
        x, y = views["normal"].iloc[i], p.iloc[i]
        names = list(views) if name.startswith("schedule") else ["normal"]
        query = pd.concat([views[k].iloc[j] for k in names])
        comps = trial_components(m,x,y,query)
        if name.startswith("therapy"):
            prev = old[old.group.eq(name.upper())].set_index(ID)
            if not prev.index.equals(query.index):
                raise ValueError("Stale therapy controls")
        else:
            raw = predict_families(m,x,y,query)
        for n,scenario in enumerate(names):
            idx = slice(n*len(j),(n+1)*len(j))
            risk = prev.probit if name.startswith("therapy") else probit_ranks(m,raw.iloc[idx])
            if name.startswith("schedule") and scenario != "scheduled":
                prev = old[old.group.eq("qs"+name[-1])].set_index(ID)
                col = "probit" if scenario=="normal" else "no_qs"
                np.testing.assert_array_equal(risk,prev.loc[risk.index,col])
            combined = trial_scores(risk,comps.iloc[idx]).combined
            records.append(pd.DataFrame(dict(probit=risk,combined=combined,group=name,scenario=scenario)))
        print(name,len(i),len(j),flush=True)
        pd.concat(records).to_csv(OUT/"domain_controls.csv")


if __name__ == "__main__":
    run()
