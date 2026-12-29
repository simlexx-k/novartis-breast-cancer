"""One matched, training-only holdout. Keep all patient-level outputs private."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from v70 import source as S
from v70.evaluate import _subset

DEST = Path("artifacts/v72")
SEED = 72001
SIZE = 574


def partition(root="data/raw"):
    base, tabs = S.load_split(root, "train")
    if (len(base) != 1146 or not base.STUDYTYPE.eq(2).all() or not base[S.ID].is_unique
            or base[S.ID].isna().any() or not base.PROGRESSDAY.gt(99).all()
            or not base.PROGRESS.isin([0, 1]).all()):
        raise ValueError("Unexpected registry cohort")
    plan = StratifiedShuffleSplit(n_splits=1, test_size=SIZE, random_state=SEED)
    train, held = next(plan.split(base, base.PROGRESS))
    fit, fit_tabs = _subset(base, tabs, np.sort(train))
    val, val_tabs = _subset(base, tabs, np.sort(held))
    if set(fit[S.ID]) & set(val[S.ID]):
        raise ValueError("Patient overlap")
    return fit, fit_tabs, val.drop(columns=S.TARGETS), val_tabs, val[S.TARGETS]


@contextmanager
def first_repeat(seven):
    """Both repeated CV generators have identical first repeats in quick and full."""
    probit = seven.probit
    hazard = seven.hazard
    bags, bag = probit.bags, hazard.bag
    if len(bag) != 25 or not bags or any(len(ms) != 50 for ms in bags.values()):
        raise ValueError("Expected full hazard and Probit ensembles")
    try:
        hazard.bag = bag[:5]
        probit.bags = {name: ms[:5] for name, ms in bags.items()}
        yield
    finally:
        hazard.bag, probit.bags = bag, bags


def save(query, votes, name):
    if not votes or any(np.shape(v) != (len(query),) or not np.isfinite(v).all()
                        for v in votes.values()):
        raise ValueError("Malformed rank vector")
    matrix = pd.DataFrame(votes, index=pd.Index(query[S.ID]))
    DEST.mkdir(exist_ok=True, parents=True)
    path = DEST / f"{name}.csv"
    tmp = path.with_suffix(".tmp")
    matrix.to_csv(tmp)
    tmp.replace(path)
    print("Saved", name, matrix.shape, flush=True)


def shared():
    """Fit every registry component except P once. SurvivalPFN is trial-only."""
    fit, tabs, query, visits, _ = partition()
    start = time.monotonic()
    original = S.BLOCKS
    try:
        S.BLOCKS = ("K", "W")
        model = S.fit_model(fit, tabs, quick=False)
    finally:
        S.BLOCKS = original
    model.prepare(query, visits)
    rows = np.arange(len(query))
    with first_repeat(model.seven):
        save(query, model.rankings(query, visits, rows, "registry"), "quick")
    save(query, model.rankings(query, visits, rows, "registry"), "full")
    print("Registry fit and scoring seconds", round(time.monotonic()-start))


def pfn():
    """Isolate P so both repeat settings can use the same expensive vote."""
    import torch
    torch.set_num_threads(S.THREADS)
    fit, tabs, query, visits, _ = partition()
    start = time.monotonic()
    model = S.StackedBlend()
    model.layout = {k: list(t.columns) for k, t in tabs.items()}
    wide = model.features(fit, tabs)
    model.columns = S.usable_columns(wide)
    tables = S.night_tables(wide[model.columns], wide[model.columns])
    model.names = {k: list(t.columns) for k, t in tables.items()}
    spec = S.blocks(model.columns, model.names["DOM"])["P"]
    if len(spec) != 9:
        raise ValueError("Unexpected TabPFN recipe")
    qwide = model.features(query, visits)
    qt = {k: t.reindex(columns=model.names[k]) for k, t in S.night_tables(qwide, qwide).items()}
    days, events = fit.PROGRESSDAY.to_numpy(float), fit.PROGRESS.to_numpy(int)
    ranks = []
    for idx, (weight, build, table) in enumerate(spec):
        member = build().fit(tables[table], days, events)
        scores = S.raw_votes(member, qt[table])
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite PFN output")
        ranks.append(weight*S.rank01(np.mean([S.rank01(v) for v in scores], axis=0)))
        print("TabPFN member", idx+1, "elapsed", round(time.monotonic()-start), flush=True)
    save(query, {"P": S.rank01(sum(ranks))}, "pfn")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("block", choices=["shared", "pfn"])
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    S.THREADS = args.threads
    {"shared": shared, "pfn": pfn}[args.block]()
