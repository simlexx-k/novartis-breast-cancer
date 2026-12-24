"""Build an independent sample prediction using the previous Probit fixture."""
import sys

import pandas as pd

from features import ID, read_table
from peak_reference import load_probit
from probit import features_v3
from transfer import trial_components, trial_scores
from trio_experiment import ROOT, OUT


def candidate(recipe):
    module = load_probit()
    p = read_table(ROOT / "train.csv").set_index(ID)
    studies = read_table(ROOT / "test.csv").set_index(ID).STUDYTYPE
    before = pd.read_csv(OUT / "probit_only_submission.csv", dtype={ID: str},
                         converters={"prediction": float}).set_index(ID).prediction
    train = features_v3(module, ROOT, "train")
    valid = features_v3(module, ROOT, "test").loc[studies.eq(1)]
    extra = trial_components(module, train, p, valid)
    result = before.copy()
    result.loc[valid.index] = trial_scores(before.loc[valid.index], extra)[recipe]
    assert result.loc[studies.eq(2)].equals(before.loc[studies.eq(2)])
    if not result.between(0, 1).all() or set(result.index) != set(studies.index):
        raise ValueError("Invalid fixture")
    result.to_csv(OUT / "transfer_submission.csv")


if __name__ == "__main__":
    candidate(sys.argv[1])
