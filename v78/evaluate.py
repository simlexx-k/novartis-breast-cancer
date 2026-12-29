"""Compare a standalone trial ranker with frozen baselines on registry data."""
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
from v74.evaluate import breakdown, cv_interval, features
from v74.model import DEVICE, FUNCTION
from v74.reference import DEST as QUICK, splits
from v75.model import candidates
from v77.model import clinical77, kernel77
from .model import predict78

DEST = Path("artifacts/v78")


def compare(key, x, labels, z, y, controls):
    if not y.index.equals(z.index):
        raise ValueError("Misaligned evaluation rows")
    raw, linear, reliability, ess = predict78(x, labels, z)
    plain = predict78(x, labels, z, adapt=False)[0]
    local = predict78(x, labels, z, balance=False)[0]
    scores = {**controls, "v78": raw, "linear": linear, "no_adaptation": plain,
              "no_balance": local, "cox": candidates(x, labels, z)["pooled"]}
    ij = pairs(*y[S.TARGETS].to_numpy().T)
    row = dict(key=key, train_n=len(x), query_n=len(z), pairs=len(ij[0]), median_ess=np.median(ess))
    for name, pred in scores.items():
        if np.shape(pred) != (len(z),) or not np.isfinite(pred).all():
            raise ValueError("Invalid evaluation vector")
        row[name] = concordance(ij, pred)
    row["delta"] = row["v78"] - row["baseline"]
    detail = reliability.rename("reliability").rename_axis("feature").reset_index().assign(key=key)
    print(key, "gain", round(row["delta"], 6), flush=True)
    return row, detail, (ij, scores)


def save(name, rows, details):
    frame = pd.DataFrame(rows)
    frame.to_csv(DEST / f"{name}.csv", index=False)
    pd.concat(details).to_csv(DEST / f"{name}_features.csv", index=False)
    print(name, int((frame.delta > 0).sum()), "/", len(rows), frame.mean(numeric_only=True).round(6).to_dict())


def full():
    train, tabs, query, visits, y = partition()
    x, flags = features(train, tabs)
    z, held = features(query.assign(STUDYTYPE=1), visits)
    if not query.index.equals(y.index):
        raise ValueError("Misaligned reference")
    labels = train.set_index(S.ID)[S.TARGETS]
    y = y.set_axis(z.index)
    anchor = read_votes(FULL / "reference.csv", z.index)["trial"]
    row, detail, (ij, scores) = compare("full", x, labels, z, y, {"baseline": anchor})
    np.testing.assert_allclose(row["baseline"], .6406947615570202, rtol=0, atol=1e-10)
    for name, pred in scores.items():
        if name != "v78":
            row[name+"_low"], row[name+"_high"] = bootstrap(ij, pred, scores["v78"])
    save("full", [row], [detail])
    breakdown(ij, y, held, anchor, scores["v78"], "full").rename(
        columns={"v74": "v78"}).to_csv(DEST / "groups.csv", index=False)

    rows, details = [], []
    for key, cols in (("devices", DEVICE), ("function", FUNCTION), ("both", DEVICE+FUNCTION)):
        masked = z.copy()
        masked[list(cols)] = np.nan
        row, d, _ = compare(key, x, labels, masked, y, {"baseline": scores["v78"]})
        rows.append(row)
        details.append(d)
    save("mask", rows, details)

    # The V70 anchor stays fixed. Only the challenger loses the group from training.
    rows, details = [], []
    for name in flags:
        for val in (0, 1):
            fit, target = flags[name].ne(val), held[name].eq(val)
            row, d, _ = compare(f"{name}={val}", x.loc[fit], labels.loc[fit], z.loc[target],
                                y.loc[target], {"baseline": anchor[target.to_numpy()]})
            rows.append(row)
            details.append(d)
    save("transfer", rows, details)


def folds(base, x, y):
    previous = pd.read_csv(QUICK / "folds.csv").set_index("key")
    rows, details, blocks = [], [], []
    for seed, k, fit, held in splits(base):
        key = f"{seed}_{k}"
        anchor = read_votes(QUICK / f"trial_{key}.csv", x.index[held])["trial"]
        row, detail, block = compare(key, x.iloc[fit], y.iloc[fit], x.iloc[held], y.iloc[held],
                                     {"baseline": anchor})
        np.testing.assert_allclose(row["baseline"], previous.loc[key, "baseline"], rtol=0, atol=1e-10)
        rows.append(row)
        details.append(detail)
        blocks.append((held, block))
    save("folds", rows, details)
    intervals = []
    for name in blocks[0][1][1]:
        if name != "v78":
            low, high = cv_interval(len(x), [(ix, (ij, s[name], s["v78"])) for ix, (ij, s) in blocks])
            intervals.append(dict(against=name, low=low, high=high))
    pd.DataFrame(intervals).to_csv(DEST / "interval.csv", index=False)


def exclusions(base, tabs, x, y, flags):
    rows, details = [], []
    for kind, key, held, controls in history(y, flags, True):
        if kind != "exclusion":
            continue
        fit = x.index[~x.index.isin(held)]
        row, detail, _ = compare(key, x.loc[fit], y.loc[fit], x.loc[held], y.loc[held],
                                 dict(baseline=controls["v27_primary"], kernel=controls["kernel_control"]))
        rows.append(row)
        details.append(detail)
    save("v27_exclusions", rows, details)

    # Four disjoint queries. Neither model sees outcomes in the held-out cell.
    clinical = clinical77(base, tabs)
    rows, details = [], []
    for (therapy, monitor), held in flags.groupby(["therapy2", "monitored"]).groups.items():
        fit = x.index[~x.index.isin(held)]
        key = f"therapy2={int(therapy)},monitored={int(monitor)}"
        kernel = kernel77(clinical.loc[fit], y.loc[fit], clinical.loc[held])
        row, detail, _ = compare(key, x.loc[fit], y.loc[fit], x.loc[held], y.loc[held],
                                 dict(baseline=kernel))
        rows.append(row)
        details.append(detail)
    save("joint", rows, details)


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    full()
    base, tabs = S.load_split("data/raw", "train")
    x, flags = features(base, tabs)
    y = base.set_index(S.ID)[S.TARGETS]
    exclusions(base, tabs, x, y, flags)
    folds(base, x, y)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
