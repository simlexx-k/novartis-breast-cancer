"""Rebuild the trial route from the V70 quick registry archive on matched folds."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from v70 import source as S
from v70.evaluate import _subset
from v71.evaluate import SCREEN, anchor_from_votes
from v73.reference import trial_votes

DEST = Path("artifacts/v74")


def splits(base, seeds=(8101, 9203)):
    for seed in seeds:
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        for k, (train, held) in enumerate(cv.split(base, base.PROGRESS), 1):
            yield seed, k, train, held


def reconstruct(base, tabs, seed, k, train, held, *, archive=SCREEN, split="registry_a"):
    fit, history = _subset(base, tabs, train)
    val, visits = _subset(base, tabs, held)
    ids = pd.Index(val[S.ID])
    stem = f"{split}_{seed}_{k}.csv"
    path = archive / "parts" / ("quick_" + stem)
    if not path.exists():
        # The historical screen predates explicit mode prefixes.
        path = path.with_name(stem)
        if json.loads((archive / "run.json").read_text())["quick"] is not True:
            raise ValueError("Unverified V70 archive mode")
    block = pd.read_csv(path, dtype={S.ID: str}).set_index(S.ID)
    if (not ids.is_unique or not ids.equals(block.index) or not block.seed.eq(seed).all()
            or not block.fold.eq(k).all() or not block.split.eq(split).all()
            or not np.array_equal(block[["t", "e"]], val[S.TARGETS])):
        raise ValueError("Mismatched archived fold")
    votes = {col[5:]: S.rank01(block[col].to_numpy()) for col in block if col.startswith("vote_")}
    if "P" in votes or not np.isfinite(np.stack(list(votes.values()))).all():
        raise ValueError("Expected quick archive without TabPFN")
    np.testing.assert_allclose(anchor_from_votes(votes, len(val)), block.stage_final, atol=1e-12, rtol=0)
    query = val.drop(columns=S.TARGETS).assign(STUDYTYPE=1)
    trial = trial_votes(fit, history, query, visits, votes)
    stages, z, _, _ = S.public_stages(trial, "trial", fit.drop(columns=S.TARGETS), query, visits)
    return pd.DataFrame({"trial": S.day99_final(stages, z, "trial")}, index=ids)


def main():
    torch.set_num_threads(1)
    S.THREADS = 1
    base, tabs = S.load_split("data/raw", "train")
    DEST.mkdir(parents=True, exist_ok=True)
    for job in splits(base):
        seed, k = job[:2]
        result = reconstruct(base, tabs, *job)
        path = DEST / f"trial_{seed}_{k}.csv"
        result.to_csv(path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        print("Rebuilt trial baseline", seed, k, len(result), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
