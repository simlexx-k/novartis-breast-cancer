"""Evaluate the fixed 50% V77 trial blend on the archived V74 protocol."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from v64.model import pairs, concordance
from v70 import source as S
from v72.audit import read_votes
from v72.fit import partition
from v73.evaluate import bootstrap, history
from v73.reference import DEST as FULL
from v74.evaluate import breakdown, cv_interval, stress_mix
from v74.model import panel
from v74.reference import DEST as QUICK, splits
from .model import HEADS77, clinical77, stack77, blend77

DEST = Path("artifacts/v77")


def features(base, tabs):
    x, flags = panel(base, tabs, S.recency_table, S.landmark_table)
    return x.join(clinical77(base, tabs)), flags


def compare(key, x, labels, flags, z, y, groups, anchor, kernel=None):
    if not z.index.equals(y.index) or not z.index.equals(groups.index):
        raise ValueError("Misaligned evaluation rows")
    ranks, weights, plain = stack77(x, labels, flags, z)
    if kernel is not None:
        np.testing.assert_allclose(ranks[:, 0], kernel, atol=1e-10, rtol=0)
    ij = pairs(*y[S.TARGETS].to_numpy().T)
    risk = blend77(anchor, ranks, weights)
    old, new = concordance(ij, anchor), concordance(ij, risk)
    row = dict(key=key, n=len(y), baseline=old, v77=new, delta=new-old,
               standalone=concordance(ij, ranks @ weights))
    row.update({"weight_"+name: w for name, w in zip(HEADS77, weights)})
    controls = {}
    by_group = breakdown(ij, y, groups, anchor, risk, key).rename(columns={"v74": "v77"})
    alternatives = dict(equal=np.full(3, 1/3), no_penalty=plain, **dict(zip(HEADS77, np.eye(3))))
    for name, w in alternatives.items():
        mixed = blend77(anchor, ranks, w)
        controls[name] = (ij, mixed, risk)
        row["blend_"+name] = concordance(ij, mixed)
        by_group[name + "_blend"] = breakdown(ij, y, groups, anchor, mixed, key)["v74"]
    print(key, "change", round(new-old, 6), flush=True)
    return row, by_group, {"baseline": (ij, anchor, risk), **controls}


def save(name, rows, groups):
    frame = pd.DataFrame(rows)
    frame.to_csv(DEST / f"{name}.csv", index=False)
    pd.concat(groups).to_csv(DEST / f"{name}_groups.csv", index=False)
    print(name, "wins", (frame.delta > 0).sum(), frame.mean(numeric_only=True).round(6).to_dict())


def holdout():
    train, tabs, query, visits, y = partition()
    if not query.index.equals(y.index):
        raise ValueError("Mismatched outcomes")
    x, flags = features(train, tabs)
    z, held = features(query.assign(STUDYTYPE=1), visits)
    y = y.set_axis(z.index)
    labels = train.set_index(S.ID)[S.TARGETS]
    refs = read_votes(FULL / "reference.csv", z.index)
    anchor = refs["trial"]
    row, groups, blocks = compare("full", x, labels, flags, z, y, held, anchor)
    np.testing.assert_allclose(row["baseline"], .6406947615570202, atol=1e-10, rtol=0)
    block = blocks["baseline"]
    for name, sample in blocks.items():
        row[name+"_low"], row[name+"_high"] = bootstrap(*sample)
    save("full", [row], [groups])
    mix = stress_mix(block, held).rename(columns={"v74": "v77"})
    mix.to_csv(DEST / "mix.csv", index=False)
    rows = []
    for flag in flags:
        for value in (0, 1):
            fit = flags.index[flags[flag].ne(value)]
            target = held[flag].eq(value).to_numpy()
            ranks, weights, _ = stack77(x.loc[fit], labels.loc[fit], flags.loc[fit], z)
            risk = blend77(anchor, ranks, weights)
            ij = pairs(*y.loc[target, S.TARGETS].to_numpy().T)
            old, new = concordance(ij, anchor[target]), concordance(ij, risk[target])
            rows.append(dict(group=f"{flag}={value}", baseline=old, v77=new, delta=new-old))
    pd.DataFrame(rows).to_csv(DEST / "transfer.csv", index=False)


def folds():
    base, tabs = S.load_split("data/raw", "train")
    x, flags = features(base, tabs)
    y = base.set_index(S.ID)[S.TARGETS]
    rows, groups, blocks = [], [], []
    for seed, k, fit, held in splits(base):
        key = f"{seed}_{k}"
        anchor = read_votes(QUICK / f"trial_{key}.csv", x.index[held])["trial"]
        row, group, block = compare(key, x.iloc[fit], y.iloc[fit], flags.iloc[fit], x.iloc[held], y.iloc[held],
                                    flags.iloc[held], anchor)
        rows.append(row)
        groups.append(group)
        blocks.append((held, block))
    previous = pd.read_csv(QUICK / "folds.csv").set_index("key")
    for row in rows:
        np.testing.assert_allclose(previous.loc[row["key"], "baseline"], row["baseline"], rtol=0, atol=1e-10)
    save("folds", rows, groups)
    intervals = []
    for name in blocks[0][1]:
        low, high = cv_interval(len(y), [(ix, b[name]) for ix, b in blocks])
        intervals.append(dict(against=name, low=low, high=high))
    pd.DataFrame(intervals).to_csv(DEST / "interval.csv", index=False)


def exclusions():
    base, tabs = S.load_split("data/raw", "train")
    x, flags = features(base, tabs)
    y = base.set_index(S.ID)[S.TARGETS]
    rows, groups = [], []
    for kind, key, held, controls in history(y, flags, True):
        if kind == "exclusion":
            fit = x.index[~x.index.isin(held)]
            row, group, _ = compare(key, x.loc[fit], y.loc[fit], flags.loc[fit], x.loc[held], y.loc[held],
                                    flags.loc[held], controls["v27_primary"], controls["kernel_control"])
            rows.append(row)
            groups.append(group)
    save("v27_exclusions", rows, groups)


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        tasks = {"holdout": holdout, "folds": folds, "exclusions": exclusions}
        parser = argparse.ArgumentParser()
        parser.add_argument("task", nargs="?", choices=tasks)
        task = parser.parse_args().task
        for run in ([tasks[task]] if task else tasks.values()):
            run()
