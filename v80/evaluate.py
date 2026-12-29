"""Evaluate the added value of timing separately from the V70 correction."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from v64.model import concordance
from v70 import source as S
from v72.audit import read_votes
from v72.fit import partition
from v73.evaluate import bootstrap, history
from v74.evaluate import cv_interval, features
from v74.reference import splits
from v79.evaluate import periods
from v79.overlap import changes
from v79.reference import DEST as V79, SEED
from .model import adjust80, fit80, panel80
from .reference import DEST, anchor80


def by_coverage(ij, covered, before, after):
    """Partition pair changes by how many patients have two or more history types."""
    i, j = ij
    count = covered[i].astype(int) + covered[j].astype(int)
    change = .5 * (np.sign(after[i]-after[j]) - np.sign(before[i]-before[j]))
    return {f"coverage_{n}": change[count == n].sum()/len(i) for n in range(3)}


def compare(kind, key, x, labels, z, y, anchor=None, previous=None):
    if not z.index.equals(y.index):
        raise ValueError("Mismatched evaluation rows")
    core, prior, joint, sigma = fit80(x, labels, z)
    scores = dict(core=core, prior=prior, joint=joint)
    if anchor is not None:
        scores["anchor"] = anchor
        scores["adjusted"] = adjust80(anchor, prior, joint, sigma)
        scores["history_only"] = adjust80(anchor, core, prior, sigma)
    if previous is not None:
        scores["v77"] = previous
    covered = z.filter(regex="^hist_.*_both$").any(axis=1).to_numpy()
    rows, blocks = [], {}
    for period, ij in periods(y):
        row = dict(kind=kind, key=key, period=period, n=len(y), pairs=len(ij[0]))
        row.update({name: concordance(ij, risk) for name, risk in scores.items()})
        row["timing_gain"] = row["joint"] - row["prior"]
        if anchor is not None:
            row["delta"] = row["adjusted"] - row["anchor"]
            row.update(by_coverage(ij, covered, anchor, scores["adjusted"]))
        if previous is not None:
            new = scores["adjusted"]
            row.update(changes(ij, anchor, previous, new))
            i, j = ij
            wrong = previous[i] < previous[j]
            row["rescued"] = int(np.sum(wrong & (anchor[i] < anchor[j]) & (new[i] > new[j])))
            row["lost"] = int(np.sum((previous[i] > previous[j]) & (anchor[i] > anchor[j]) & (new[i] < new[j])))
        rows.append(row)
        if period in ("overall", "late"):
            blocks[period, "timing"] = ij, prior, joint
            if anchor is not None:
                blocks[period, "adjustment"] = ij, anchor, scores["adjusted"]
    return rows, blocks


def report(kind, rows, blocks, n):
    data = pd.DataFrame(rows)
    overall = data[data.period == "overall"]
    if kind != "fresh":
        prior = pd.read_csv(V79 / "diagnostic.csv")
        refs = prior[prior.kind == kind].set_index(["key", "period"])
        values = data.set_index(["key", "period"])
        np.testing.assert_allclose(values.core, refs.loc[values.index, "normalized"], atol=1e-10, rtol=0)
    if kind in ("full", "folds", "check"):
        ref = pd.read_csv(V79 / f"{kind}.csv").set_index(["key", "period"])
        np.testing.assert_allclose(values.anchor, ref.loc[values.index, "baseline"], atol=1e-10, rtol=0)
    data.to_csv(DEST / f"{kind}.csv", index=False)
    print(kind, "timing wins", (overall.timing_gain > 0).sum(), "/", len(overall))
    if "delta" in overall:
        print(kind, "adjustment wins", (overall.delta > 0).sum(), "/", len(overall))
    print(overall.mean(numeric_only=True).round(6).to_dict(), flush=True)
    if not blocks:
        return
    intervals = []
    for period, comparison in blocks[0][1]:
        samples = [(ix, b[period, comparison]) for ix, b in blocks]
        low, high = bootstrap(*samples[0][1]) if kind == "full" else cv_interval(n, samples)
        intervals.append(dict(period=period, comparison=comparison, low=low, high=high))
    pd.DataFrame(intervals).to_csv(DEST / f"{kind}_intervals.csv", index=False)


def earlier(key, ids):
    return read_votes(DEST / f"v77_{key}.csv", ids)["v77"]


def full():
    train, tabs, query, visits, outcomes = partition()
    if not query.index.equals(outcomes.index):
        raise ValueError("Misaligned holdout")
    x = panel80(train, tabs)
    z = panel80(query.assign(STUDYTYPE=1), visits)
    labels = train.set_index(S.ID)[S.TARGETS]
    rows, block = compare("full", "full", x, labels, z, outcomes.set_axis(z.index),
                          anchor80("full", z.index), earlier("full", z.index))
    report("full", rows, [(np.arange(len(z)), block)], len(z))


def folds(base, x, y, kind, seeds):
    rows, blocks = [], []
    for seed, k, fit, held in splits(base, seeds):
        key = f"{seed}_{k}"
        ids = x.index[held]
        anchor = anchor80(key, ids) if kind != "fresh" else None
        old = earlier(key, ids) if kind == "folds" else None
        result, block = compare(kind, key, x.iloc[fit], y.iloc[fit], x.iloc[held], y.iloc[held], anchor, old)
        rows.extend(result)
        blocks.append((held, block))
    report(kind, rows, blocks, len(x))


def exclusions(x, y, flags):
    rows = []
    for kind, key, held, controls in history(y, flags, True):
        if kind == "exclusion":
            fit = x.index[~x.index.isin(held)]
            result, _ = compare("v27_exclusions", key, x.loc[fit], y.loc[fit], x.loc[held], y.loc[held],
                                controls["v27_primary"])
            rows.extend(result)
    report("v27_exclusions", rows, [], len(x))
    rows = []
    for (therapy, monitor), held in flags.groupby(["therapy2", "monitored"]).groups.items():
        fit = x.index[~x.index.isin(held)]
        key = f"therapy2={int(therapy)},monitored={int(monitor)}"
        result, _ = compare("joint", key, x.loc[fit], y.loc[fit], x.loc[held], y.loc[held])
        rows.extend(result)
    report("joint", rows, [], len(x))


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    full()
    base, tabs = S.load_split("data/raw", "train")
    x = panel80(base, tabs)
    _, flags = features(base, tabs)
    y = base.set_index(S.ID)[S.TARGETS]
    print("Cross-table coverage", int(x.filter(regex="_both$").any(axis=1).sum()))
    folds(base, x, y, "folds", (8101, 9203))
    folds(base, x, y, "check", (SEED,))
    exclusions(x, y, flags)
    folds(base, x, y, "fresh", (80021, 80039))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
