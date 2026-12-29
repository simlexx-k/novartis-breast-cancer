"""Evaluate the original V20 recipe separately from the trial stack."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from v63.panel import compute_domain_flags
from v64.model import pairs, concordance
from v65.teacher import build_teacher_data, teacher
from v70 import source as S
from v71.evaluate import proxy, replay
from v72.audit import read_votes
from v72.fit import partition
from v73.evaluate import bootstrap
from v73.reference import DEST as FULL
from v74.evaluate import breakdown, cv_interval

DEST = Path("artifacts/v77")


def registry_holdout():
    train, tabs, query, visits, y = partition()
    if not query.index.equals(y.index):
        raise ValueError("Holdout outcome mismatch")
    ids = pd.Index(query[S.ID])
    labels = train.set_index(S.ID)[S.TARGETS]
    flags = compute_domain_flags(train, tabs)
    ref = read_votes(FULL / "reference.csv", ids)["registry"]
    pred = teacher(build_teacher_data(), labels, ids, flags.monitored, 65017)
    if not pred.index.equals(ids):
        raise ValueError("V20 ranks out of order")
    pd.DataFrame({"v20": pred.v20, "v70": ref}, index=ids).to_csv(DEST / "registry_reference.csv")
    print("Saved V20 holdout", len(ids), flush=True)


def compare(ij, ref, other):
    mix = rankdata(rankdata(ref) + rankdata(other)) / len(ref)
    old = concordance(ij, ref)
    new = concordance(ij, mix)
    return dict(v70=old, v20=concordance(ij, other), equal=new, delta=new-old), mix


def evaluate_full():
    _, _, query, visits, y = partition()
    ids = pd.Index(query[S.ID])
    scores = read_votes(DEST / "registry_reference.csv", ids)
    ref = read_votes(FULL / "reference.csv", ids)["registry"]
    np.testing.assert_allclose(scores["v70"], ref, atol=1e-12, rtol=0)
    ij = pairs(*y[S.TARGETS].to_numpy().T)
    row, mix = compare(ij, ref, scores["v20"])
    row["low"], row["high"] = bootstrap(ij, ref, mix)
    pd.DataFrame([row]).to_csv(DEST / "registry_full.csv", index=False)
    group = breakdown(ij, y, compute_domain_flags(query, visits), ref, mix, "full")
    group.rename(columns={"v74": "equal"}).to_csv(DEST / "registry_full_groups.csv", index=False)
    print("Registry holdout", row)


def evaluate_folds():
    base, tabs = S.load_split("data/raw", "train")
    y = base.set_index(S.ID)[S.TARGETS]
    flags = compute_domain_flags(base, tabs)
    _, v20 = proxy(y, flags)
    summary, blocks = replay(y, v20)
    rows, groups, draws = [], [], []
    for record, (ix, ij, pred) in zip(summary.itertuples(), blocks, strict=True):
        key = f"{record.seed}_{record.fold}"
        row, mix = compare(ij, pred["anchor"], pred["v20"])
        rows.append(dict(key=key, **row))
        groups.append(breakdown(ij, y.iloc[ix], flags.iloc[ix], pred["anchor"], mix, key))
        draws.append((ix, (ij, pred["anchor"], mix)))
    frame = pd.DataFrame(rows)
    frame.to_csv(DEST / "registry_folds.csv", index=False)
    pd.concat(groups).rename(columns={"v74": "equal"}).to_csv(DEST / "registry_folds_groups.csv", index=False)
    low, high = cv_interval(len(y), draws)
    pd.DataFrame([dict(low=low, high=high)]).to_csv(DEST / "registry_interval.csv", index=False)
    print("Registry quick", frame.mean(numeric_only=True).to_dict(), (frame.delta > 0).sum(), low, high)


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        registry_holdout()
        evaluate_full()
        evaluate_folds()
