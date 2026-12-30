"""Matched reference scores, exclusion tests and fixed additional splits for V82."""
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from v64.model import concordance
from v70 import source as S
from v72.fit import partition
from v73.evaluate import bootstrap
from v74.evaluate import cv_interval, features
from v74.reference import splits
from v79.evaluate import periods
from v79.overlap import changes
from v79.reference import SEED
from v80.evaluate import earlier
from v80.reference import anchor80
from .model import ablations82, fit82, panel82

DEST = Path("artifacts/v82")
EXTRA = (82019, 82037, 82051, 82067)


def compare(kind, key, x, y, z, truth):
    if not z.index.equals(truth.index):
        raise ValueError("Misaligned held-out subjects")
    score = ablations82(x, y, z)
    score["v82"] = fit82(x, y, z)
    if kind in ("full", "folds"):
        score["v70"] = anchor80(key, z.index)
        if not key.startswith(str(SEED)+"_"):
            score["v77"] = earlier(key, z.index)
    rows = []
    for period, ij in periods(truth):
        row = dict(kind=kind, key=key, period=period, n=len(z), pairs=len(ij[0]))
        row.update({k: concordance(ij, v) for k, v in score.items()})
        row["gain"] = row["v82"] - row["linear"]
        if "v77" in score:
            row.update(changes(ij, score["v70"], score["v77"], score["v82"]))
        rows.append(row)
        if period == "overall":
            block = (ij, score)
    return rows, block


def summarize(kind, rows, blocks, n):
    df = pd.DataFrame(rows)
    df.to_csv(DEST / f"{kind}.csv", index=False)
    group = df[df.period == "overall"]
    if kind in ("full", "folds"):
        refs = pd.read_csv("artifacts/v81/registry.csv").set_index("key").loc[group.key]
        for c in ("v70", "linear", "v77"):
            np.testing.assert_allclose(group[c], refs[c], atol=1e-10, rtol=0)
    print(kind, int((group.gain > 0).sum()), "/", len(group),
          group.mean(numeric_only=True).round(6).to_dict(), flush=True)
    intervals = []
    for name in ("linear", "v70", "v77"):
        samples = [(ix, (ij, score[name], score["v82"])) for ix, (ij, score) in blocks if name in score]
        if samples:
            lo, hi = bootstrap(*samples[0][1]) if kind == "full" else cv_interval(n, samples)
            intervals.append(dict(reference=name, low=lo, high=hi))
    if intervals:
        pd.DataFrame(intervals).to_csv(DEST / f"{kind}_intervals.csv", index=False)


def evaluate(base, tabs, data):
    y = base.set_index(S.ID)[S.TARGETS]
    _, flags = features(base, tabs)
    rows = []
    for col in flags:
        for value in (0, 1):
            ix = flags[col].eq(value)
            result, _ = compare("exclusions", f"{col}={value}", data[~ix], y[~ix], data[ix], y[ix])
            rows.extend(result)
    summarize("exclusions", rows, [], len(base))
    for kind, seeds in (("folds", (8101, 9203, SEED)), ("extra", EXTRA)):
        rows, blocks = [], []
        for seed, k, fit, held in splits(base, seeds):
            result, block = compare(kind, f"{seed}_{k}", data.iloc[fit], y.iloc[fit],
                                    data.iloc[held], y.iloc[held])
            rows.extend(result)
            blocks.append((held, block))
        summarize(kind, rows, blocks, len(base))


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    train, tabs, query, visits, outcomes = partition()
    if not query.index.equals(outcomes.index):
        raise ValueError("Misaligned holdout")
    x = panel82(train, tabs)
    z = panel82(query.assign(STUDYTYPE=1), visits)
    rows, block = compare("full", "full", x, train.set_index(S.ID)[S.TARGETS], z, outcomes.set_axis(z.index))
    summarize("full", rows, [(np.arange(len(z)), block)], len(z))
    base, tabs = S.load_split("data/raw", "train")
    evaluate(base, tabs, panel82(base, tabs))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
