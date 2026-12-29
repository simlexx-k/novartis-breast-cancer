"""Evaluate the fixed 50% V75 trial blend on the archived V74 protocol."""
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from v64.model import pairs, concordance
from v70 import source as S
from v72.audit import read_votes
from v72.fit import partition
from v73.evaluate import bootstrap, history
from v73.reference import DEST as FULL
from v74.evaluate import features, breakdown, cv_interval, stress_mix
from v74.model import combine
from v74.reference import DEST as QUICK, splits
from .model import v75_predict

DEST = Path("artifacts/v75")


def compare(key, x, labels, z, y, groups, anchor):
    if not z.index.equals(y.index) or not z.index.equals(groups.index):
        raise ValueError("Misaligned evaluation rows")
    preds, share = v75_predict(x, labels, z)
    ij = pairs(*y[S.TARGETS].to_numpy().T)
    risk = combine(anchor, preds[share], "trial")
    old, new = concordance(ij, anchor), concordance(ij, risk)
    row = dict(key=key, share=share, n=len(y), baseline=old, v75=new, delta=new-old,
               standalone=concordance(ij, preds[share]))
    for name, r in preds.items():
        row[f"blend_{name}"] = concordance(ij, combine(anchor, r, "trial"))
    by_group = breakdown(ij, y, groups, anchor, risk, key).rename(columns={"v74": "v75"})
    for name in ("pooled", "early", "second", "later"):
        mixed = combine(anchor, preds[name], "trial")
        by_group[name + "_blend"] = breakdown(ij, y, groups, anchor, mixed, key)["v74"]
    return row, by_group, (ij, anchor, risk)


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
    np.testing.assert_array_equal(combine(refs["registry"], None, "registry"), refs["registry"])
    anchor = refs["trial"]
    row, groups, block = compare("full", x, labels, z, y, held, anchor)
    np.testing.assert_allclose(row["baseline"], .6406947615570202, atol=1e-10, rtol=0)
    row["low"], row["high"] = bootstrap(*block)
    save("full", [row], [groups])
    mix = stress_mix(block, held).rename(columns={"v74": "v75"})
    mix.to_csv(DEST / "mix.csv", index=False)
    rows = []
    for flag in flags:
        for value in (0, 1):
            fit = flags.index[flags[flag].ne(value)]
            target = held[flag].eq(value).to_numpy()
            preds, share = v75_predict(x.loc[fit], labels.loc[fit], z)
            risk = combine(anchor, preds[share], "trial")
            ij = pairs(*y.loc[target, S.TARGETS].to_numpy().T)
            old, new = concordance(ij, anchor[target]), concordance(ij, risk[target])
            rows.append(dict(group=f"{flag}={value}", share=share, baseline=old, v75=new, delta=new-old))
    pd.DataFrame(rows).to_csv(DEST / "transfer.csv", index=False)


def benchmark():
    base, tabs = S.load_split("data/raw", "train")
    x, flags = features(base, tabs)
    y = base.set_index(S.ID)[S.TARGETS]
    rows, groups, blocks = [], [], []
    for seed, k, fit, held in splits(base):
        key = f"{seed}_{k}"
        anchor = read_votes(QUICK / f"trial_{key}.csv", x.index[held])["trial"]
        row, group, block = compare(key, x.iloc[fit], y.iloc[fit], x.iloc[held], y.iloc[held],
                                    flags.iloc[held], anchor)
        rows.append(row)
        groups.append(group)
        blocks.append((held, block))
    previous = pd.read_csv(QUICK / "folds.csv").set_index("key")
    for row in rows:
        np.testing.assert_allclose(previous.loc[row["key"], "baseline"], row["baseline"], rtol=0, atol=1e-10)
    save("folds", rows, groups)
    low, high = cv_interval(len(x), blocks)
    pd.DataFrame([dict(low=low, high=high)]).to_csv(DEST / "interval.csv", index=False)
    rows, groups = [], []
    for kind, key, held, controls in history(y, flags, True):
        if kind == "exclusion":
            fit = x.index[~x.index.isin(held)]
            row, group, _ = compare(key, x.loc[fit], y.loc[fit], x.loc[held], y.loc[held],
                                    flags.loc[held], controls["v27_primary"])
            rows.append(row)
            groups.append(group)
    save("v27_exclusions", rows, groups)


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        holdout()
        benchmark()
