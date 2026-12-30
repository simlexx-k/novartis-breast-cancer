"""Post-hoc coverage audit. Project the held-out rankings onto each available field set."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from v64.model import concordance, pairs
from v70 import source as S
from v72.fit import partition
from v73.evaluate import bootstrap
from v79.model import panel79
from .evaluate import linear_control
from v80.evaluate import earlier
from v80.reference import anchor80
from .model import adjust81, fit81, groups81, panel81
from .external import cohorts, DEST


def proxy(x, target, scores):
    """Estimate how much score variance a linear approximation can recover out of fold."""
    def predict(train, query):
        center = train.mean()
        a = (train-center).fillna(0.).to_numpy()
        z = (query-center).fillna(0.).to_numpy()
        y = scores.loc[train.index].to_numpy()
        return y.mean(axis=0) + z @ np.linalg.lstsq(a, y-y.mean(axis=0), rcond=None)[0]

    oof = np.zeros(scores.shape)
    for train, held in KFold(5, shuffle=True, random_state=8103).split(x):
        oof[held] = predict(x.iloc[train], x.iloc[held])
    r2 = 1 - ((scores-oof)**2).sum() / ((scores-scores.mean())**2).sum()
    return r2, pd.DataFrame(predict(x, target), columns=scores.columns)


def main():
    train, tabs, query, visits, _ = partition()
    query = query.assign(STUDYTYPE=1)
    z = panel81(query, visits)
    labels = train.set_index(S.ID)[S.TARGETS]
    fit = fit81(panel81(train, tabs), labels, groups81(train, tabs))
    linear = linear_control(panel79(train, tabs), panel79(query, visits), labels)
    anchor = anchor80("full", z.index)
    ranks = dict(v70=anchor, v77=earlier("full", z.index), linear=linear, v81=adjust81(anchor, fit, z))
    scores = pd.DataFrame({k: S.scores_of(v) for k, v in ranks.items()}, index=z.index)
    # Counterfactual data coverage within registry. No claim that a study has these fields.
    wide = S.landmark_table(query, visits)
    extra = {
        "five": [],
        "history": ["prior", "lines", "setting1", "setting2", "setting3", "pd", "free",
                    "ended_lately", "radiation", "surgery", "since"],
        "pathology": [*S.SITES, *S.RECEPTORS, "grade_high"],
        "therapy": [f"THERAPY{i}" for i in range(1, 5)],
        "followup": ["ECOG_last", "burden_base", "burden_last", "WEIGHT_last", "HRTRATE_last"],
    }
    extra["all"] = sum(extra.values(), [])
    coverage = {}
    for group, fields in extra.items():
        x = z.join(wide[fields])
        coverage[group] = proxy(x, x, scores)[0]
    table = pd.DataFrame(coverage).T
    print(table.round(4))
    table.to_csv(DEST / "coverage.csv")
    rows = []
    studies = dict(cohorts(False))
    for study, data in [*studies.items(), ("Park+prior", studies["Park"])]:
        panel = z.join(wide[["prior"]]) if study == "Park+prior" else z
        columns = panel.columns.intersection(data.columns)
        r2, risk = proxy(panel[columns], data[columns], scores)
        ij = pairs(data.time.to_numpy(), data.event.to_numpy())
        row = dict(study=study, fields=len(columns))
        for name in ranks:
            row[name+"_r2"] = r2[name]
            row[name+"_c"] = concordance(ij, risk[name])
        row["low"], row["high"] = bootstrap(ij, risk.v70.to_numpy(), risk.v81.to_numpy())
        if study == "Park":
            original = risk.v70.to_numpy()
        if study == "Park+prior":
            row["prior_low"], row["prior_high"] = bootstrap(ij, original, risk.v70.to_numpy())
        rows.append(row)
    report = pd.DataFrame(rows)
    report.to_csv(DEST / "projection.csv", index=False)
    print(report.round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
