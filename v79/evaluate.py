"""Evaluate a fixed V79 rule against V70, V78 linear and same-panel controls."""
import argparse

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from v64.model import pairs, concordance
from v70 import source as S
from v72.audit import read_votes
from v72.fit import partition
from v73.evaluate import bootstrap, history
from v73.reference import DEST as FULL
from v74.evaluate import cv_interval, features
from v74.reference import DEST as QUICK, splits
from v77.model import kernel77
from v78.evaluate import DEST as PRIOR
from v78.model import graph78, projection78, scale78
from .model import panel79, predict79
from .reference import DEST, SEED


def periods(y):
    i, j = pairs(*y[S.TARGETS].to_numpy().T)
    days = y.PROGRESSDAY.to_numpy()[i] - 99
    yield "overall", (i, j)
    for name, mask in (("year1", days <= 365), ("year2", (days > 365) & (days <= 730)),
                       ("year3plus", days > 730), ("late", days > 365)):
        if mask.any():
            yield name, (i[mask], j[mask])


def compare(key, fit, held, compact, wide, labels, reference, kernel=None):
    y = labels.loc[fit]
    x, z = wide.loc[fit], wide.loc[held]
    raw, pooled = predict79(x, y, z)
    fixed, _ = predict79(x, y, z, adapt=False)
    a, b, _ = scale78(compact.loc[fit], compact.loc[held], True)
    linear = b @ projection78(a, graph78(y)[0])
    if kernel is None:
        kernel = kernel77(x, y, z)
    scores = dict(baseline=reference, linear=linear, pooled=pooled, fixed=fixed, kernel=kernel, v79=raw)
    for risk in scores.values():
        if np.shape(risk) != (len(held),) or not np.isfinite(risk).all() or np.ptp(risk) <= 1e-12:
            raise ValueError("Invalid comparison ranking")
    rows, blocks = [], {}
    for period, ij in periods(labels.loc[held]):
        row = dict(key=key, period=period, train_n=len(fit), n=len(held), pairs=len(ij[0]))
        row.update({name: concordance(ij, risk) for name, risk in scores.items()})
        row["delta"] = row["v79"] - row["baseline"]
        rows.append(row)
        if period in ("overall", "late"):
            for name, risk in scores.items():
                if name != "v79":
                    blocks[period, name] = ij, risk, raw
    print(key, "overall", round(rows[0]["delta"], 6), "late", round(rows[-1]["delta"], 6), flush=True)
    return rows, blocks


def save(name, rows):
    table = pd.DataFrame(rows)
    table.to_csv(DEST / f"{name}.csv", index=False)
    overall = table[table.period == "overall"]
    print(name, "wins", int((overall.delta > 0).sum()), "/", len(overall))
    print(table.groupby("period")[["baseline", "linear", "pooled", "fixed", "kernel", "v79", "delta"]]
          .mean().round(6).to_string())
    if name in ("full", "folds", "joint", "v27_exclusions"):
        previous = pd.read_csv(PRIOR / f"{name}.csv").set_index("key")
        for field in ("baseline", "linear"):
            np.testing.assert_allclose(overall[field], previous.loc[overall.key, field], rtol=0, atol=1e-10)


def full():
    train, tabs, query, visits, y = partition()
    if not query.index.equals(y.index):
        raise ValueError("Misaligned evaluation rows")
    query = query.assign(STUDYTYPE=1)
    x, _ = features(train, tabs)
    z, _ = features(query, visits)
    wide = pd.concat([panel79(train, tabs), panel79(query, visits)])
    labels = pd.concat([train.set_index(S.ID)[S.TARGETS], y.set_axis(z.index)])
    anchor = read_votes(FULL / "reference.csv", z.index)["trial"]
    rows, blocks = compare("full", x.index, z.index, pd.concat([x, z]), wide, labels, anchor)
    save("full", rows)
    intervals = []
    for (period, name), block in blocks.items():
        low, high = bootstrap(*block)
        intervals.append(dict(period=period, against=name, low=low, high=high))
    pd.DataFrame(intervals).to_csv(DEST / "full_intervals.csv", index=False)


def folds(base, compact, wide, labels, check):
    source, seeds, name = (DEST, (SEED,), "check") if check else (QUICK, (8101, 9203), "folds")
    rows, blocks = [], []
    for seed, k, train, held in splits(base, seeds):
        key = f"{seed}_{k}"
        target = labels.index[held]
        anchor = read_votes(source / f"trial_{key}.csv", target)["trial"]
        result, block = compare(key, labels.index[train], target, compact, wide, labels, anchor)
        rows.extend(result)
        blocks.append((held, block))
    save(name, rows)
    intervals = []
    for period, control in blocks[0][1]:
        low, high = cv_interval(len(labels), [(ix, b[period, control]) for ix, b in blocks])
        intervals.append(dict(period=period, against=control, low=low, high=high))
    pd.DataFrame(intervals).to_csv(DEST / f"{name}_intervals.csv", index=False)


def exclusions(compact, wide, labels, flags):
    rows = []
    for kind, key, held, controls in history(labels, flags, True):
        if kind == "exclusion":
            fit = labels.index[~labels.index.isin(held)]
            result, _ = compare(key, fit, held, compact, wide, labels,
                                controls["v27_primary"], controls["kernel_control"])
            rows.extend(result)
    save("v27_exclusions", rows)
    rows = []
    for (therapy, monitor), held in flags.groupby(["therapy2", "monitored"]).groups.items():
        fit = labels.index[~labels.index.isin(held)]
        key = f"therapy2={int(therapy)},monitored={int(monitor)}"
        kernel = kernel77(wide.loc[fit], labels.loc[fit], wide.loc[held])
        result, _ = compare(key, fit, held, compact, wide, labels, kernel, kernel)
        rows.extend(result)
    save("joint", rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", nargs="?", default="all", choices=["main", "check", "all"])
    task = parser.parse_args().task
    DEST.mkdir(parents=True, exist_ok=True)
    if task != "check":
        full()
    base, tabs = S.load_split("data/raw", "train")
    compact, flags = features(base, tabs)
    wide = panel79(base, tabs)
    labels = base.set_index(S.ID)[S.TARGETS]
    if task != "check":
        exclusions(compact, wide, labels, flags)
        folds(base, compact, wide, labels, False)
    if task != "main":
        folds(base, compact, wide, labels, True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
