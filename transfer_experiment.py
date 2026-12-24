"""Select a trial challenger on original splits and report matched sensitivity checks."""
import numpy as np
import pandas as pd

from compare import paired_bootstrap
from features import ID, read_table
from peak_reference import load_probit
from probit import features_v3
from probit_report import matched_inputs
from ranking import comparable_pairs
from transfer import RECIPES, trial_components, trial_scores
from transfer_checks import extra_splits, mask_questionnaires
from trio_experiment import ROOT, OUT, folds
from validate import score

CHECKS = ["registry", "no_codes", "no_ecg", "dense", "therapy"]


def periods(y, risk):
    t = y.PROGRESSDAY.to_numpy() - 99
    i,j = comparable_pairs(t, y.PROGRESS.to_numpy())
    diff = risk.to_numpy()[i] - risk.to_numpy()[j]
    wins = .5 + .5*np.sign(diff)
    for name, mask in (("early", t[i] <= 365), ("late", t[i] > 365)):
        yield name, dict(zip(risk.columns, wins[mask].mean(axis=0)))


def run():
    m = load_probit()
    p = read_table(ROOT / "train.csv").set_index(ID)
    x = features_v3(m, ROOT, "train")
    data = matched_inputs(p).sort_index()
    assert x.index.equals(p.index)
    metrics, held = [], []
    def evaluate(label, name, risks):
        y = p.loc[risks.index]
        values = {k: score(y, risks[k]) for k in risks}
        metrics.append(dict(**label, scenario=name, **values))
        if name == "registry":
            for key, row in periods(y, risks):
                metrics.append(dict(**label, scenario=key, **row))
            capped = y.copy()
            capped.loc[capped.PROGRESSDAY > 99+730, "PROGRESS"] = 0
            capped["PROGRESSDAY"] = capped.PROGRESSDAY.clip(upper=99+730)
            metrics.append(dict(**label, scenario="two_year",
                                **{k: score(capped, risks[k]) for k in risks}))
        if name in CHECKS:
            held.append(risks.assign(**label, scenario=name))

    for group, seed, fold, i, j in folds(p):
        label = dict(split=group, seed=seed, fold=fold)
        valid = x.iloc[j]
        rows = data.loc[(seed,fold)].loc[valid.index]
        # None of the compact fields uses ECG or dose actions.
        raw = trial_components(m, x.iloc[i], p.iloc[i], valid)
        for name in CHECKS:
            ref = "registry" if name in ["dense","therapy"] else name
            pred = trial_scores(rows["probit_"+ref], raw)
            if name != ref:
                pred = pred.loc[rows[name]]
            evaluate(label, name, pred)
        print(group,seed,fold,flush=True)

    summary = pd.DataFrame(metrics)
    summary.to_csv(OUT / "transfer_folds.csv",index=False)
    screen = summary[summary.scenario.isin(CHECKS)].groupby("split")[list(RECIPES)].mean()
    winner = screen.loc["original"].drop("probit").idxmax()
    print(screen.to_string(), "Best new trial mix:", winner, flush=True)
    print(summary.groupby(["split","scenario"])[list(RECIPES)].mean().round(6).to_string(),flush=True)
    cohorts = {s: p.index if s not in ["therapy","dense"] else data[data[s]].index.unique(ID)
               for s in CHECKS}
    report = []
    for split, block in pd.concat(held).groupby("split"):
        for key in list(RECIPES)[1:]:
            delta, (lo, hi) = paired_bootstrap(p, block.assign(baseline=block.probit,
                                                        hybrid=block[key]), cohorts=cohorts)
            np.testing.assert_allclose(delta, screen.loc[split,key]-screen.loc[split,'probit'],atol=1e-10)
            report.append(dict(split=split, recipe=key, selected=key==winner, delta=delta,
                               low=lo, high=hi, probit=screen.loc[split,'probit'], score=screen.loc[split,key]))
    pd.DataFrame(report).to_csv(OUT / "transfer_summary.csv",index=False)
    print(pd.DataFrame(report).round(6).to_string(index=False), flush=True)
    controls = pd.read_csv(OUT / "transfer_checks.csv",dtype={ID:str},converters={"probit":float,"no_qs":float})
    diagnostic = []
    for name, i, j in extra_splits(p):
        test = x.iloc[j]
        rows = controls[controls.group == name].set_index(ID)
        assert rows.index.equals(test.index)
        if name.startswith("qs"):
            old = data.loc[(713,int(name[-1]))].loc[test.index]
            np.testing.assert_allclose(rows.probit,old.probit_registry,atol=1e-12)
        raw = trial_components(m, x.iloc[i], p.iloc[i], pd.concat([test,mask_questionnaires(test)]))
        for label, base, component in [("normal",rows.probit,raw.iloc[:len(test)]),
                                        ("no_qs",rows.no_qs,raw.iloc[len(test):])]:
            risk = trial_scores(base,component)
            diagnostic.append(dict(group=name, scenario=label,
                                   **{k: score(p.iloc[j],risk[k]) for k in risk}))
    extra = pd.DataFrame(diagnostic)
    extra.to_csv(OUT / "transfer_diagnostics.csv",index=False)
    print(extra.groupby([extra.group.str.replace(r"qs\d","qs",regex=True),"scenario"])[list(RECIPES)].mean())


if __name__ == "__main__":
    run()
