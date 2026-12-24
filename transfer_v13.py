"""Five-fold reference using all seven V13 trial terms with reduced inner bagging."""
import ast
from types import ModuleType
import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit

from features import ID, TARGETS
from peak_core import rank
from peak_experiment import inputs, configure
from peak_reference import parse_reference, reviewed_tree, load_probit, load_wide
from probit import features_v3
from probit_report import matched_inputs
from trio_experiment import ROOT, OUT, folds, single_thread
from validate import score


def components(wide):
    scripts, weights = parse_reference()
    def embedded(name, **context):
        m = ModuleType(name)
        m.__dict__.update(context)
        lines = [s for s in scripts[name + ".py"].splitlines()
                 if not s.startswith(("from public_wide import ", "from common import "))]
        exec(compile("\n".join(lines), name, "exec"), m.__dict__)
        return m

    dk = embedded("public_dk", cox_negloglik=wide.cox_negloglik, martingale_target=wide.martingale_target)
    pm = embedded("pub_models", rank01=rank)
    functions = {"fit_pred_opp_cox", "opponent_counts", "fit_pred_bal_pair", "fit_pred_discrete_haz_one"}
    nodes = [n for n in reviewed_tree().body if (isinstance(n, ast.FunctionDef) and n.name in functions)
             or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "EDGES")]
    helpers = ModuleType("v13_heads")
    helpers.__dict__.update(np=np, pm=pm, expit=expit, minimize=minimize, rank01=rank,
                            CatBoostClassifier=single_thread(CatBoostClassifier))
    exec(compile(ast.Module(nodes, type_ignores=[]), "v13_heads", "exec"), helpers.__dict__)
    return dk, pm, helpers, weights["W_T1"]


def run():
    wide = load_wide()
    dk, pm, helpers, weights = components(wide)
    m = load_probit()
    base, tabs = inputs(ROOT, "train")
    y = base.set_index(ID)
    cached = matched_inputs(y)
    wcache = pd.read_csv(OUT / "peak_oof.csv", dtype={ID:str}).set_index(["seed", "fold", ID]).sort_index()
    frame = base.drop(columns=TARGETS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
        full = wide.build_features(frame, tabs)
        d = dk.build(frame, tabs).loc[y.index]
        c3 = features_v3(m, ROOT, "train")
    assert all(a.index.equals(y.index) for a in [full, d, c3])
    records = []
    for _, seed, fold, i, j in folds(y):
        if seed != 713:
            continue
        p = y.iloc[j]
        old = cached.loc[(seed,fold)].loc[p.index]
        w = rank(wcache.loc[(seed,fold)].loc[p.index].wide)
        t,e = y.PROGRESSDAY.to_numpy(float)[i],y.PROGRESS.to_numpy(int)[i]
        a,b = full.iloc[i].reset_index(drop=True), full.iloc[j].reset_index(drop=True)
        configure(wide,a)
        cols = wide.clinical_fields
        cox = wide.CoxRidge(l2=.15, cols=cols).fit(a,t,e).predict(b)
        opp = helpers.fit_pred_opp_cox(a[cols],t,e,b[cols])
        pair = helpers.fit_pred_bal_pair(a[cols],t,e,b[cols])
        model = pm.Imputed(pm.Horizons(cols=cols, horizons=(180,250,350,450,600,800,1100)),cols)
        model.fit(a,t,e)
        hz = model.predict(b)
        trial = rank(.65*rank(cox)+.35*rank(opp))
        day = rank(.65*(.65*w+.35*trial)+.35*rank(old.pfn))
        dk_test = d.iloc[j].copy()
        dk_test[dk.ZERO_IF_ABSENT] = dk_test[dk.ZERO_IF_ABSENT].fillna(0)
        dk_preds = []
        for fit in dk.members().values():
            fit.fit(d.iloc[i],t,e)
            dk_preds.append(rank(fit.predict(dk_test)))
        x = c3[m.select_usable_c3(c3.iloc[i])].to_numpy(float)
        haz, = helpers.fit_pred_discrete_haz_one(x[i],t,e,[x[j]])
        parts = dict(Wide_Exact=w, Trio_ST1=old.trio_registry, Day100_Trial=day,
                     V1_Exact_C3=old.probit_registry, C3_DiscreteHaz=haz,
                     DK_Exact=np.mean(dk_preds,axis=0),
                     Wide_Clin_Super=.4*rank(opp)+.3*rank(pair)+.3*rank(hz))
        assert parts.keys() == weights.keys()
        v13 = pd.Series(rank(sum(weights[k]*rank(v) for k,v in parts.items())),index=p.index)
        row = dict(fold=fold,probit=score(p,old.probit_registry),v13=score(p,v13),
                   v13_20=score(p,.8*old.probit_registry+.2*v13))
        records.append(row)
        print(row,flush=True)
    print(pd.DataFrame(records).mean())
    pd.DataFrame(records).to_csv(OUT / "transfer_v13.csv",index=False)


if __name__ == "__main__":
    run()
