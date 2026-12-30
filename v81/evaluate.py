"""Compare the complete correction on matched V70 splits with paired uncertainty."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from v64.model import concordance, pairs
from v70 import source as S
from v72.fit import partition
from v73.evaluate import bootstrap
from v74.evaluate import breakdown, cv_interval, features
from v74.reference import splits
from v78.model import graph78
from v79.diagnostic import normalized_panel
from v79.model import moments79, panel79
from v79.overlap import changes
from v79.reference import SEED
from v80.evaluate import earlier
from v80.reference import DEST as V80, anchor80
from .external import DEST
from .model import adjust81, fit81, groups81, panel81, transform81


def panels(base, tabs):
    x = panel81(base, tabs)
    g = groups81(base, tabs)
    _, flags = features(base, tabs)
    np.testing.assert_array_equal(g, 2*flags.therapy2 + flags.monitored)
    return x, g, panel79(base, tabs), flags


def linear_control(wide, test, labels):
    a, b = normalized_panel(wide, test)
    gram, h = moments79(a, graph78(labels)[0])
    return b @ np.linalg.solve(gram + .06*a.shape[1]*np.eye(a.shape[1]), h)


def compare(kind, key, source, target, labels, y):
    x, groups, wide, _ = source
    z, _, test, flags = target
    if not y.index.equals(z.index) or len(x.index.intersection(z.index)):
        raise ValueError("Mismatched or overlapping patients")
    anchor = anchor80(key, z.index)
    fit = fit81(x, labels, groups)
    pooled = fit81(x, labels, groups * 0)
    new = adjust81(anchor, fit, z)
    linear = linear_control(wide, test, labels)
    ranks = dict(v70=anchor, linear=linear, matched=transform81(fit, z)[1],
                 pooled=transform81(pooled, z)[1], ungrouped=adjust81(anchor, pooled, z), v81=new)
    ij = pairs(*y[S.TARGETS].to_numpy().T)
    row = dict(kind=kind, key=key, n=len(z), pairs=len(ij[0]))
    if kind != "check":
        ranks["v77"] = earlier(key, z.index)
        row.update(changes(ij, anchor, ranks["v77"], new))
    row.update({name: concordance(ij, risk) for name, risk in ranks.items()})
    row["delta"] = row["v81"] - row["v70"]
    archive = pd.read_csv(V80 / f"{kind}.csv")
    ref = archive[(archive.key == key) & (archive.period == "overall")].iloc[0]
    for score, field in (("v70", "anchor"), ("linear", "core"), ("v77", "v77")):
        if score in row:
            np.testing.assert_allclose(row[score], ref[field], atol=1e-10, rtol=0)
    shifts = breakdown(ij, y, flags, anchor, new, key).rename(columns={"v74": "v81"})
    return row, shifts, (ij, anchor, new)


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    train, tabs, query, visits, outcomes = partition()
    source = panels(train, tabs)
    target = panels(query.assign(STUDYTYPE=1), visits)
    if not query.index.equals(outcomes.index):
        raise ValueError("Misaligned holdout")
    row, shifts, block = compare("full", "full", source, target, train.set_index(S.ID)[S.TARGETS],
                                 outcomes.set_axis(target[0].index))
    print("Full", row, bootstrap(*block), flush=True)
    rows, groups, blocks = [row], [shifts], []
    base, tabs = S.load_split("data/raw", "train")
    data = panels(base, tabs)
    y = base.set_index(S.ID)[S.TARGETS]
    for seed, k, fit, held in splits(base, (8101, 9203, SEED)):
        row, shifts, block = compare("check" if seed == SEED else "folds", f"{seed}_{k}",
                                     [x.iloc[fit] for x in data], [x.iloc[held] for x in data],
                                     y.iloc[fit], y.iloc[held])
        rows.append(row)
        groups.append(shifts)
        blocks.append((held, block))
    df = pd.DataFrame(rows)
    df.to_csv(DEST / "registry.csv", index=False)
    pd.concat(groups).to_csv(DEST / "groups.csv", index=False)
    folds = df.iloc[1:]
    print("Folds", (folds.delta > 0).sum(), folds.mean(numeric_only=True).round(6).to_dict(),
          cv_interval(len(base), blocks))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
