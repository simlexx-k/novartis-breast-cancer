"""Post-hoc comparison of linear regularization, preprocessing, loss and interactions."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from v64.model import pairs, concordance
from v70 import source as S
from v72.fit import partition
from v74.evaluate import features, cv_interval
from v78.model import graph78, scale78
from .evaluate import periods
from .model import panel79, moments79
from .reference import DEST, SEED


def linear_logit(x, z, y, penalty):
    """V39 logistic objectives in the primal, with only the linear kernel term."""
    t, e = y[S.TARGETS].to_numpy().T
    i, j = pairs(t, e)
    gap = np.maximum(np.log(t[j]/t[i]), 1e-3)
    results = []
    for power in (0., .35):
        weights = gap**power
        weights /= weights.sum()

        def loss(beta):
            score = x @ beta
            d = score[j] - score[i]
            g = weights * expit(d)
            grad = np.bincount(j, g, len(x)) - np.bincount(i, g, len(x))
            return (weights @ np.logaddexp(0., d) + .5 * penalty * (beta @ beta),
                    x.T @ grad + penalty * beta)

        fit = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                       options={"ftol": 1e-11, "gtol": 1e-7})
        if not fit.success:
            raise RuntimeError(fit.message)
        results.append(z @ fit.x)
    return results[0], .26*S.probit(results[0]) + .16*S.probit(results[1])


def supported(train):
    return [c for c in train if train[c].nunique() > 1 and
            (train[c].fillna(0) != train[c].fillna(0).mode().iloc[0]).sum() >= 10]


def normalized_panel(train, query):
    scale = S.ProbitScale(train[supported(train)])
    return scale(train), scale(query)


def controls(train, y, query):
    if not train.index.equals(y.index) or len(train.index.intersection(query.index)):
        raise ValueError("Misaligned diagnostic split")
    x, z = normalized_panel(train, query)
    a, b, _ = scale78(train, query, True)
    edges, _ = graph78(y)
    # The kernel divides the linear dot product by p. Logistic curvature at zero is 1/4.
    penalty = .015 * x.shape[1]

    def ridge(source, target, strength):
        g, h = moments79(source, edges)
        return target @ np.linalg.solve(g + strength*np.eye(source.shape[1]), h)

    plain, gap = linear_logit(x, z, y, penalty)
    return dict(pooled=ridge(a, b, .7), strong=ridge(a, b, 4*penalty),
                normalized=ridge(x, z, 4*penalty), logistic=plain, linear_gap=gap)


def jobs(base, flags):
    for seed in (8101, 9203, SEED):
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        for k, (_, held) in enumerate(cv.split(base, base.PROGRESS), 1):
            yield "check" if seed == SEED else "folds", f"{seed}_{k}", flags.index[held]
    for name in flags:
        for val in (0, 1):
            yield "v27_exclusions", f"{name}={val}", flags.index[flags[name].eq(val)]
    for (therapy, monitor), held in flags.groupby(["therapy2", "monitored"]).groups.items():
        yield "joint", f"therapy2={int(therapy)},monitored={int(monitor)}", held


def main():
    train, tabs, query, visits, outcomes = partition()
    if not query.index.equals(outcomes.index):
        raise ValueError("Misaligned holdout")
    x = panel79(train, tabs)
    z = panel79(query.assign(STUDYTYPE=1), visits)
    rows, blocks = [], {}

    def compare(kind, key, train, labels, target, y):
        if not target.index.equals(y.index):
            raise ValueError("Misaligned targets")
        scores = controls(train, labels, target)
        for period, ij in periods(y):
            row = dict(kind=kind, key=key, period=period)
            row.update({name: concordance(ij, pred) for name, pred in scores.items()})
            rows.append(row)
            if kind in ("folds", "check") and period in ("overall", "late"):
                for left, right in (("pooled", "strong"), ("strong", "normalized"),
                                    ("normalized", "logistic"), ("logistic", "linear_gap")):
                    blocks.setdefault((kind, period, left, right), []).append(
                        (flags.index.get_indexer(target.index), (ij, scores[left], scores[right])))

    compare("full", "full", x, train.set_index(S.ID)[S.TARGETS], z, outcomes.set_axis(z.index))
    base, tabs = S.load_split("data/raw", "train")
    _, flags = features(base, tabs)
    wide = panel79(base, tabs)
    y = base.set_index(S.ID)[S.TARGETS]
    for kind, key, held in jobs(base, flags):
        fit = wide.index[~wide.index.isin(held)]
        compare(kind, key, wide.loc[fit], y.loc[fit], wide.loc[held], y.loc[held])
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "diagnostic.csv", index=False)
    print(table[table.period.isin(["overall", "late"])].groupby(["kind", "period"])
          .mean(numeric_only=True).round(6).to_string())
    intervals = []
    for (kind, period, left, right), block in blocks.items():
        low, high = cv_interval(len(base), block)
        intervals.append(dict(kind=kind, period=period, source=left, target=right, low=low, high=high))
    pd.DataFrame(intervals).to_csv(DEST / "diagnostic_intervals.csv", index=False)


def verify():
    diagnostic = pd.read_csv(DEST / "diagnostic.csv")
    for kind, frame in diagnostic.groupby("kind"):
        prior = pd.read_csv(DEST / f"{kind}.csv")
        matched = frame.merge(prior, on=["key", "period"], validate="1:1")
        if len(matched) != len(prior) or len(matched) != len(frame):
            raise ValueError("Mismatched diagnostic splits")
        np.testing.assert_allclose(matched.pooled_x, matched.pooled_y, atol=1e-10, rtol=0)
        gap = matched.loc[matched.period.eq("overall")]
        print(kind, "polynomial minus linear gap", (gap.kernel - gap.linear_gap).mean())


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1):
        main()
        if (DEST / "check.csv").exists():
            verify()
