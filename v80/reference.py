"""Rebuild the V77 comparison without using its scores to train V80."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from v64.model import pairs, concordance
from v70 import source as S
from v72.audit import read_votes
from v72.fit import partition
from v73.reference import DEST as FULL
from v74.reference import DEST as QUICK, splits
from v77.evaluate import DEST as V77, features
from v77.model import HEADS77, blend77, heads77
from v79.reference import DEST as V79, SEED

DEST = Path("artifacts/v80")


def anchor80(key, ids):
    if key == "full":
        path = FULL / "reference.csv"
    else:
        source = V79 if key.startswith(f"{SEED}_") else QUICK
        path = source / f"trial_{key}.csv"
    return read_votes(path, ids)["trial"]


def replay(key, x, labels, z, y, archive):
    if not x.index.equals(labels.index) or not z.index.equals(y.index):
        raise ValueError("Misaligned replay")
    anchor = anchor80(key, z.index)
    ranks = heads77(x, labels, z)
    weights = np.array([archive["weight_"+name] for name in HEADS77])
    old = blend77(anchor, ranks, weights)
    ij = pairs(*y[S.TARGETS].to_numpy().T)
    scores = [concordance(ij, v) for v in (anchor, old)]
    np.testing.assert_allclose(scores, [archive.baseline, archive.v77], atol=1e-10, rtol=0)
    pd.DataFrame({"v77": old}, index=z.index).to_csv(DEST / f"v77_{key}.csv")
    print(key, scores, flush=True)


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    train, tabs, query, visits, y = partition()
    if not query.index.equals(y.index):
        raise ValueError("Misaligned holdout")
    x, _ = features(train, tabs)
    z, _ = features(query.assign(STUDYTYPE=1), visits)
    replay("full", x, train.set_index(S.ID)[S.TARGETS], z, y.set_axis(z.index),
           pd.read_csv(V77 / "full.csv").iloc[0])
    base, tabs = S.load_split("data/raw", "train")
    x, _ = features(base, tabs)
    labels = base.set_index(S.ID)[S.TARGETS]
    archive = pd.read_csv(V77 / "folds.csv").set_index("key")
    for seed, k, fit, held in splits(base):
        key = f"{seed}_{k}"
        replay(key, x.iloc[fit], labels.iloc[fit], x.iloc[held], labels.iloc[held], archive.loc[key])


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        main()
