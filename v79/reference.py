"""Reconstruct V70 quick trial scores for a third five-fold partition."""
import json
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from v70 import source as S
from v74.reference import reconstruct, splits

DEST = Path("artifacts/v79")
ARCHIVE = Path("artifacts/v71/check_b")
SEED = 10301


def main():
    run = json.loads((ARCHIVE / "run.json").read_text())
    if run["quick"] is not True or run["seeds"] != [SEED] or run["folds"] != 5:
        raise ValueError("Unexpected check archive")
    torch.set_num_threads(1)
    S.THREADS = 1
    base, tabs = S.load_split("data/raw", "train")
    DEST.mkdir(parents=True, exist_ok=True)
    for job in splits(base, (SEED,)):
        seed, k = job[:2]
        result = reconstruct(base, tabs, *job, archive=ARCHIVE, split="registry_b")
        path = DEST / f"trial_{seed}_{k}.csv"
        result.to_csv(path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        print("Rebuilt", seed, k, len(result), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
