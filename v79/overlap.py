"""How many locally corrected pairs repeat the changes in V77?"""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from v64.model import concordance
from v70 import source as S
from v72.audit import read_votes
from v72.fit import partition
from v73.reference import DEST as FULL
from v74.model import FEATURES
from v74.reference import DEST as QUICK, splits
from v77.evaluate import DEST as V77, features
from v77.model import HEADS77, blend77, heads77
from v78.model import graph78
from .diagnostic import normalized_panel
from .evaluate import periods
from .model import moments79
from .reference import DEST


def changes(ij, baseline, old, candidate):
    """Split the candidate's concordance change by whether V77 made the same change."""
    i, j = ij
    def order(risk):
        return np.sign(risk[i]-risk[j])
    a, b, c = map(order, (baseline, old, candidate))
    shared = (c != a) & (c == b)
    delta = .5*(c-a)
    return dict(pairs=len(i), old_change=(b != a).sum(), new_change=(c != a).sum(),
                same_change=shared.sum(), disagreement=(b != c).mean(),
                delta=delta.mean(), shared_gain=delta[shared].sum()/len(i),
                other_gain=delta[~shared].sum()/len(i))


def compare(key, train, labels, target, y, anchor, archive, expected):
    if not train.index.equals(labels.index) or not target.index.equals(y.index):
        raise ValueError("Mismatched labels")
    ranks = heads77(train, labels, target)
    weights = np.array([archive["weight_"+name] for name in HEADS77])
    old = blend77(anchor, ranks, weights)
    x, z = normalized_panel(train.drop(columns=list(FEATURES)), target.drop(columns=list(FEATURES)))
    gram, h = moments79(x, graph78(labels)[0])
    score = z @ np.linalg.solve(gram + 4*.015*x.shape[1]*np.eye(x.shape[1]), h)
    rows = []
    for period, ij in periods(y):
        if period == "overall":
            observed = [concordance(ij, risk) for risk in (anchor, old, score)]
            np.testing.assert_allclose(observed, [archive.baseline, archive.v77, expected],
                                       atol=1e-10, rtol=0)
        row = changes(ij, anchor, old, score)
        row.update(key=key, period=period, kernel_disagreement=changes(
            ij, anchor, ranks[:, 0], score)["disagreement"])
        rows.append(row)
    return rows


def main():
    diagnostic = pd.read_csv(DEST / "diagnostic.csv")
    expected = diagnostic[diagnostic.period == "overall"].set_index("key").normalized
    train, tabs, query, visits, y = partition()
    if not query.index.equals(y.index):
        raise ValueError("Misaligned holdout")
    source, _ = features(train, tabs)
    target, _ = features(query.assign(STUDYTYPE=1), visits)
    labels = train.set_index(S.ID)[S.TARGETS]
    anchor = read_votes(FULL / "reference.csv", target.index)["trial"]
    archive = pd.read_csv(V77 / "full.csv").iloc[0]
    rows = compare("full", source, labels, target, y.set_axis(target.index), anchor,
                   archive, expected.loc["full"])
    base, tabs = S.load_split("data/raw", "train")
    x, _ = features(base, tabs)
    labels = base.set_index(S.ID)[S.TARGETS]
    archive = pd.read_csv(V77 / "folds.csv").set_index("key")
    for seed, k, fit, held in splits(base):
        key = f"{seed}_{k}"
        anchor = read_votes(QUICK / f"trial_{key}.csv", x.index[held])["trial"]
        rows.extend(compare(key, x.iloc[fit], labels.iloc[fit], x.iloc[held], labels.iloc[held],
                            anchor, archive.loc[key], expected.loc[key]))
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "overlap.csv", index=False)
    print(table[table.period.eq("overall")].round(6).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
