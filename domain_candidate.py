"""Compute the expected trial adjustment from the previously verified Probit fixture."""
import sys

import pandas as pd

from domain import domain_submission
from features import ID, read_table
from peak_reference import load_probit
from trio_experiment import ROOT, OUT


if __name__ == "__main__":
    before = pd.read_csv(OUT/"probit_only_submission.csv",dtype={ID:str},
                         converters={"prediction":float}).set_index(ID).prediction
    path = OUT/"domain_submission.csv"
    domain_submission(ROOT,load_probit(),sys.argv[1],path,control=before)
    after = pd.read_csv(path,dtype={ID:str},converters={"prediction":float}).set_index(ID).prediction
    registry = read_table(ROOT/"test.csv").set_index(ID).STUDYTYPE.eq(2)
    pd.testing.assert_series_equal(before.loc[registry],after.loc[registry])
    print("Registry sample predictions preserved")
