import pandas as pd

GRID = (0,5,10,15,20,30)


def blend(base, candidate, percent):
    if percent not in GRID or not base.index.equals(candidate.index):
        raise ValueError("Invalid blend")
    if percent==0:
        return base.copy()
    return (100-percent)*base.rank(pct=True)/100 + percent*candidate.rank(pct=True)/100


def route_v19(reference, candidate, study, percent):
    if not study.index.is_unique or not study.isin([1,2]).all():
        raise ValueError("Invalid study assignments")
    for scores in (reference, candidate):
        if (not scores.index.is_unique or set(scores.index)!=set(study.index)
                or not scores.between(0,1).all()):
            raise ValueError("Invalid input scores")
    reg = study.index[study.eq(2)]
    result = reference.copy().astype(float)
    result.loc[reg] = blend(reference.loc[reg],candidate.loc[reg],percent)
    return result


def read_scores(path):
    return pd.read_csv(path,dtype={"USUBJID":str},converters={"prediction":float}).set_index("USUBJID").prediction
