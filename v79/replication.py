"""Follow-up on two extra partitions. No selection or deployment of the controls."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from v64.model import concordance
from v70 import source as S
from v74.evaluate import cv_interval
from v74.reference import splits
from v77.model import kernel77
from v78.model import scale78
from .diagnostic import normalized_panel, supported
from .evaluate import periods
from .model import fit79, panel79
from .reference import DEST

SEEDS = (79031, 79043)
COMPARISONS = (("pooled", "strong"), ("strong", "normalized"), ("normalized", "balanced"),
               ("normalized", "kernel"), ("normalized", "no_survey"), ("strong", "fixed"),
               ("fixed", "selected"), ("selected", "unclipped"), ("unclipped", "median"),
               ("median", "normalized"))


def preprocessing(train, target):
    """Walk from V78 scaling to ProbitScale, holding the penalty fixed."""
    a, b, _ = scale78(train, target, False)
    yield "fixed", a, b
    cols = supported(train)
    x, z = train[cols], target[cols]
    lo, hi = x.quantile(.01), x.quantile(.99)
    x, z = x.clip(lo, hi, axis=1), z.clip(lo, hi, axis=1)

    def standardize(u, v):
        mean, sd = u.mean(), u.std().replace(0., 1.).fillna(1.)
        return tuple(((t - mean) / sd).fillna(0.).to_numpy() for t in (u, v))

    a, b = standardize(x, z)
    yield "selected", a.clip(-3, 3), b.clip(-3, 3)
    yield "unclipped", a, b
    median = train[cols].median().clip(lo, hi)
    yield "median", *standardize(x.fillna(median), z.fillna(median))


def replicate(train, labels, target):
    if not train.index.equals(labels.index) or len(train.index.intersection(target.index)):
        raise ValueError("Invalid replication split")
    x, z = normalized_panel(train, target)
    strength = 4*.015*x.shape[1]
    a, b, _ = scale78(train, target, True)
    balanced, normalized = fit79(x, labels, strength)
    # Keep the same penalty when removing survey inputs from both sides.
    cols = [c for c in train if not c.startswith("q_")]
    p, q = normalized_panel(train[cols], target[cols])
    scores = dict(pooled=b @ fit79(a, labels)[1], strong=b @ fit79(a, labels, strength)[1],
                  normalized=z @ normalized, balanced=z @ balanced, kernel=kernel77(train, labels, target),
                  no_survey=q @ fit79(p, labels, strength)[1])
    for key, source, query in preprocessing(train, target):
        scores[key] = query @ fit79(source, labels, strength)[1]
    return scores


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    base, tabs = S.load_split("data/raw", "train")
    panel = panel79(base, tabs)
    y = base.set_index(S.ID)[S.TARGETS]
    rows, blocks = [], {}
    for seed, k, fit, held in splits(base, SEEDS):
        scores = replicate(panel.iloc[fit], y.iloc[fit], panel.iloc[held])
        for period, ij in periods(y.iloc[held]):
            row = dict(seed=seed, fold=k, period=period, pairs=len(ij[0]))
            for name, score in scores.items():
                if not np.isfinite(score).all() or np.ptp(score) <= 1e-12:
                    raise ValueError("Invalid comparison")
                row[name] = concordance(ij, score)
            rows.append(row)
            if period in ("overall", "late"):
                for left, right in COMPARISONS:
                    sample = (ij, scores[left], scores[right])
                    blocks.setdefault((period, left, right), []).append((held, sample))
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "replication.csv", index=False)
    print(table.groupby("period")[list(scores)].mean().round(6).to_string())
    intervals = []
    for (period, left, right), block in blocks.items():
        low, high = cv_interval(len(base), block)
        group = table[table.period.eq(period)]
        diff = group[right] - group[left]
        intervals.append(dict(period=period, source=left, target=right, wins=(diff > 0).sum(),
                              delta=diff.mean(), low=low, high=high))
    result = pd.DataFrame(intervals)
    result.to_csv(DEST / "replication_intervals.csv", index=False)
    print(result.round(6).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
