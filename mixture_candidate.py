"""Check both study branches against the previously verified Probit fixture."""
import pandas as pd

from domain import domain_submission
from features import ID, read_table
from mixture import mixture_trial
from peak_reference import load_probit
from trio_experiment import OUT, ROOT


if __name__ == "__main__":
    before = pd.read_csv(OUT/"probit_only_submission.csv",dtype={ID:str},
                         converters={"prediction":float}).set_index(ID).prediction
    path = OUT/"mixture_submission.csv"
    domain_submission(ROOT,load_probit(),None,path,control=before,trial_predictor=mixture_trial)
    after = pd.read_csv(path,dtype={ID:str},converters={"prediction":float}).set_index(ID).prediction
    registry = read_table(ROOT/"test.csv").set_index(ID).STUDYTYPE.eq(2)
    pd.testing.assert_series_equal(before.loc[registry],after.loc[registry])
    print("Registry predictions preserved")
