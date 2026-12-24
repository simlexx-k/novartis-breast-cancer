"""Matched trial comparisons and feature-block ablations. No hidden trial inputs."""
import numpy as np
import pandas as pd

from domain import BLOCKS, PANEL, VARIANTS, fit_panel, trial_blend
from domain_controls import registry_views, holdouts
from features import ID
from peak_reference import load_probit
from transfer_checks import mask_questionnaires
from transfer_experiment import CHECKS
from trio_experiment import ROOT, OUT, folds
from validate import score

METRICS = ["probit","combined",*VARIANTS]
KEYS = ["seed","fold",ID]


def controls():
    data = pd.read_csv(OUT/"oblique_oof.csv", dtype={ID:str},
                       converters={"probit":float,"combined":float})
    masks = pd.read_csv(OUT/"trial_inputs.csv",dtype={ID:str}).set_index(KEYS).sort_index()
    data = data.set_index(["seed","fold","scenario",ID]).sort_index()
    if not data.index.is_unique or not masks.index.is_unique:
        raise ValueError("Duplicate held-out predictions")
    return data,masks


def evaluate(p, proxy, x):
    data,masks = controls()
    rows, held, importance, coefficients = [], [], [], []
    for split,seed,fold,i,j in folds(p):
        meta = dict(split=split,seed=seed,fold=fold)
        val = p.index[j]
        panel, stats = fit_panel(x.iloc[i],p.iloc[i],proxy.iloc[i],x.iloc[j],ablate=True)
        coefficients.append(stats.assign(**meta))
        for name in CHECKS:
            key = "registry" if name in ["dense","therapy"] else name
            ref = data.loc[(seed,fold,key)].loc[val,["probit","combined"]]
            # All changed ECG and action fields are excluded from the panel.
            scores = ref.join(trial_blend(ref.probit,panel[VARIANTS]))
            if name != key:
                scores = scores.loc[masks.loc[(seed,fold)].loc[val,name]]
            y = p.loc[scores.index]
            rows.append(dict(**meta,scenario=name,**{k:score(y,scores[k]) for k in scores}))
            held.append(scores.assign(**meta,scenario=name))
            if name in ["registry","dense","therapy"]:
                ablation = {k:score(y,panel.loc[y.index,k]) for k in panel}
                importance.append(dict(**meta,scenario=name,**ablation))
        print(split,seed,fold,flush=True)
    metrics = pd.DataFrame(rows)
    by = ["split","seed","fold","scenario"]
    reference = pd.read_csv(OUT/"transfer_folds.csv").set_index(by)
    matched = metrics.set_index(by)[["probit","combined"]]
    np.testing.assert_allclose(matched,reference.loc[matched.index,matched.columns],atol=1e-12,rtol=0)
    metrics.to_csv(OUT/"domain_folds.csv",index=False)
    pd.concat(held).to_csv(OUT/"domain_oof.csv")
    pd.concat(coefficients).to_csv(OUT/"domain_coefficients.csv",index=False)
    pd.DataFrame(importance).to_csv(OUT/"domain_ablation.csv",index=False)
    print(metrics.groupby("split")[METRICS].mean().round(6).to_string(),flush=True)


def extra_checks(p, proxy, x):
    controls = pd.read_csv(OUT/"domain_controls.csv",dtype={ID:str},
                           converters={"probit":float,"combined":float})
    records = []
    for group,i,j in holdouts(p,proxy):
        variants = {"normal":x.iloc[j]}
        if group.startswith("schedule"):
            variants.update(scheduled=x.iloc[j],no_qs=mask_questionnaires(x.iloc[j]))
        for scenario,query in variants.items():
            ref = controls[(controls.group==group)&(controls.scenario==scenario)].set_index(ID)
            if not ref.index.equals(query.index):
                raise ValueError(f"Missing or mismatched controls for {group} {scenario}")
            panel,_ = fit_panel(x.iloc[i],p.iloc[i],proxy.iloc[i],query,ablate=True)
            models = ref[["probit","combined"]].join(trial_blend(ref.probit,panel[VARIANTS]))
            standalone = panel.add_prefix("raw_")
            scores = models.join(standalone)
            records.append(dict(group=group,scenario=scenario,n=len(j),
                                **{k:score(p.iloc[j],scores[k]) for k in scores}))
    extra = pd.DataFrame(records)
    extra.to_csv(OUT/"domain_holdouts.csv",index=False)
    print(extra.groupby([extra.group.str.replace(r"schedule\d","schedule",regex=True),
                         "scenario"])[METRICS].mean().round(6).to_string())


def visit_audit(views):
    """Quantify the feature changes due to choosing one visit per window."""
    rows = []
    for block, names in BLOCKS.items():
        for name in names:
            a, b = (views[key][name].to_numpy(float) for key in ("normal","scheduled"))
            rows.append(dict(block=block, feature=name, observed=np.isfinite(a).sum(),
                             kept=np.isfinite(b).sum(),
                             changed=(~np.isclose(a,b,equal_nan=True)).sum()))
    pd.DataFrame(rows).to_csv(OUT/"domain_visits.csv",index=False)


if __name__ == "__main__":
    m = load_probit()
    p, proxy, views = registry_views(m)
    x = views["scheduled"]
    missing = set(PANEL)-set(x)
    if missing:
        raise ValueError(f"Unexpected missing training fields {missing}")
    visit_audit(views)
    evaluate(p,proxy,x)
    extra_checks(p,proxy,x)
