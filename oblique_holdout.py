"""Hold each major therapy group out of fitting and check the saved Probit control."""
import numpy as np
import pandas as pd

from features import ID, read_table
from oblique import treatment_history
from oblique_experiment import augment, forest_predictions
from peak_reference import load_probit
from probit import features_v3, predict_families, probit_ranks
from transfer import trial_components, trial_scores
from transfer_checks import extra_splits
from trio_experiment import ROOT, OUT, single_thread


def holdouts():
    m = load_probit()
    m.torch.set_num_threads(1)
    m.CatBoostRegressor = single_thread(m.CatBoostRegressor)
    p = read_table(ROOT / "train.csv").set_index(ID)
    hx = treatment_history(read_table(ROOT / "train/PriorMED.csv"),p.index)
    x = features_v3(m,ROOT,"train").join(hx)
    control = pd.read_csv(OUT / "transfer_checks.csv",dtype={ID:str},converters={"probit":float})
    results = []
    for group,i,j in extra_splits(p):
        if not group.startswith("THERAPY"):
            continue
        fit,labels,test = x.iloc[i],p.iloc[i],x.iloc[j]
        raw = predict_families(m,fit,labels,test)
        ref = control.loc[control.group.eq(group)].set_index(ID).probit
        assert ref.index.equals(test.index)
        np.testing.assert_array_equal(probit_ranks(m,raw),ref)
        raw[["kernel","gap"]] = augment(m,fit,labels,hx.columns,test)
        forest = forest_predictions(m,fit,labels,test,hx.columns)
        combined = trial_scores(ref,trial_components(m,fit,labels,test)).combined
        results.append(forest.assign(probit=ref,combined=combined,enhanced=probit_ranks(m,raw),group=group))
        print(group, len(test), flush=True)
    pd.concat(results).to_csv(OUT / "oblique_holdout.csv")


if __name__ == "__main__":
    holdouts()
