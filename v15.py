"""V15 registry challengers. No outer query outcomes enter the estimators."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from features import ID, VISITS
from v14 import CONTROL, SEQUENCE, correct, design, pairs

WINDOWS = ("early", "middle", "late")
MODELS = ["probit", "sequence", "coverage", "longitudinal", "horizons", "stack"]


def trends(tables, index):
    """Median pairwise change per month with shrinkage for short observation spans."""
    out = pd.DataFrame(index=index, dtype=float)
    for name in ("ECOG", "VS", "QS1", "QS2"):
        day, fields = VISITS[name]
        if name == "VS":
            fields = ["WEIGHT", "HRTRATE"]
        t = tables[name]
        if t[day].gt(99).any() or not t[ID].isin(index).all():
            raise ValueError("Unexpected visit date or patient")
        daily = t.groupby([ID, day])[fields].median()
        for field in fields:
            slope, persistent = {}, {}
            for pid, s in daily[field].dropna().groupby(level=0):
                if len(s) < 2:
                    continue
                d = s.index.get_level_values(1).to_numpy(float)
                v = s.to_numpy(float)
                if field == "WEIGHT":
                    if v[0] <= 0:
                        continue
                    v = -100 * v / v[0]
                i, j = np.triu_indices(len(s), 1)
                span = d[-1] - d[0]
                slope[pid] = np.median((v[j]-v[i])/(d[j]-d[i])) * 30 * span/(span+30)
                if len(s) >= 3:
                    persistent[pid] = float(np.all(v[-2:] > v[0])) - float(np.all(v[-2:] < v[0]))
            out[field+"_trend"] = pd.Series(slope, dtype=float)
            out[field+"_persistent"] = pd.Series(persistent, dtype=float)
    out["joint_decline"] = (out.ECOG_trend.clip(lower=0) * out.WEIGHT_trend.clip(lower=0))
    return out


def horizon_pairs(y):
    # Both members are still at risk at the start of the event's window.
    i, j = pairs(y)
    bins = np.searchsorted([280, 465], y.PROGRESSDAY.to_numpy()[i], side="left")
    for k in range(3):
        yield i[bins == k], j[bins == k]


def experts(y, features, query):
    x, z = design(features.loc[y.index], features.loc[query])
    result = pd.DataFrame(index=query)
    for name, (i, j) in zip(WINDOWS, horizon_pairs(y)):
        risk = np.zeros(len(query))
        if len(i):
            risk = correct(x, z, np.zeros(len(x)), risk, i, j)
        result[name] = pd.Series(risk, index=query).rank(pct=True)
    return result


def fit(y, history, visits, query, predict, seed):
    ids = y.index
    if not ids.is_unique or not query.is_unique or len(ids.intersection(query)):
        raise ValueError("Duplicate or overlapping patients")
    features = history[CONTROL+SEQUENCE].join(visits, validate="one_to_one")

    def level_one(a, b):
        risk = predict(a, b)
        if not risk.index.equals(b) or not risk.between(0, 1).all():
            raise ValueError("Invalid Probit predictions")
        return experts(y.loc[a], features, b).assign(probit=risk)

    blocks, left, right = [], [], []
    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
    for train, val in cv.split(ids, y.PROGRESS):
        blocks.append(level_one(ids[train], ids[val]))
        i, j = pairs(y.iloc[val])
        left.append(val[i])
        right.append(val[j])
    inner = pd.concat(blocks).loc[ids]
    outer = level_one(ids, query)
    base = outer.probit
    horizons = list(WINDOWS)
    meta = features.join(pd.concat([inner, outer])[horizons])

    def residual(cols):
        x, z = design(meta.loc[ids, cols], meta.loc[query, cols])
        return correct(x, z, inner.probit.to_numpy(), base.to_numpy(),
                       np.concatenate(left), np.concatenate(right))

    seq = residual(CONTROL+SEQUENCE)
    gate = ((history.loc[query, "episodes"]-1)/2).clip(0, 1)
    return pd.DataFrame(dict(probit=base, sequence=seq, coverage=base+gate*(seq-base),
                             longitudinal=residual(list(visits)), horizons=residual(horizons),
                             stack=residual(list(meta))), index=query)
