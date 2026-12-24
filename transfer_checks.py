"""Additional splits for trial transfer and missing questionnaire diagnostics."""
import pandas as pd
import numpy as np

from features import ID, read_table
from peak_reference import load_probit
from probit import features_v3, predict_families, probit_ranks
from trio_experiment import ROOT, OUT, folds, single_thread


def extra_splits(p):
    for treatment in ["THERAPY1", "THERAPY2"]:
        held = p[treatment].eq(1).to_numpy()
        yield treatment, np.flatnonzero(~held), np.flatnonzero(held)
    for _, seed, fold, fit, val in folds(p):
        if seed == 713:
            yield f"qs{fold}", fit, val


def mask_questionnaires(frame):
    x = frame.copy()
    x[x.filter(regex="^q_").columns] = np.nan
    return x


if __name__ == "__main__":
    m = load_probit()
    m.torch.set_num_threads(1)
    m.CatBoostRegressor = single_thread(m.CatBoostRegressor)
    p = read_table(ROOT / "train.csv").set_index(ID)
    x = features_v3(m, ROOT, "train")
    assert x.index.equals(p.index)
    records = []
    for name, fit, val in extra_splits(p):
        test = x.iloc[val]
        query = pd.concat([test, mask_questionnaires(test)])
        raw = predict_families(m, x.iloc[fit], p.iloc[fit], query)
        ranks = probit_ranks(m, raw.iloc[:len(val)])
        masked = probit_ranks(m, raw.iloc[len(val):])
        records.append(pd.DataFrame(dict(probit=ranks, no_qs=masked, group=name)))
        print(name, len(fit), len(val), flush=True)
    pd.concat(records).to_csv(OUT / "transfer_checks.csv")
