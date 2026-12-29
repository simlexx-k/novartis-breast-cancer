"""Nested V20 teacher prediction cache. Outer targets never enter teacher fitting."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from v63.panel import load_panel, ID, LABELS
from v64.benchmark import jobs
from .teacher import build_teacher_data, teacher, peak_reference

CACHE = Path("artifacts/v65/cache")
INNER_SEED = 65017


def splits(y):
    cv = StratifiedKFold(2, shuffle=True, random_state=INNER_SEED)
    for k, (a, b) in enumerate(cv.split(y, y.PROGRESS)):
        yield k, y.index[a], y.index[b]


def signature():
    paths = [Path(p) for p in ("v65/teacher.py", "v65/crossfit.py", "features.py", "probit.py",
                              "v14.py", "v16.py", "peak_reference.py", "v46/instrument.py",
                              "v20/inference.py", "v63/panel.py", "data/raw/train.csv")]
    paths.extend(sorted(Path("data/raw/train").glob("*.csv")))
    return hashlib.sha256(b"".join(hashlib.sha256(p.read_bytes()).digest() for p in paths)
                          + peak_reference.SOURCE_SHA.encode()).hexdigest()


def path_for(fit, query, sig):
    key = json.dumps([sig, list(fit), list(query)], separators=(",", ":"))
    return CACHE/(hashlib.sha256(key.encode()).hexdigest()+".csv")


def read(path, query):
    if path.with_suffix(".sha256").read_text() != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("Teacher cache digest mismatch")
    frame = pd.read_csv(path, dtype={ID:str}, converters={"v20":float}).set_index(ID)
    if not frame.index.equals(query) or not frame.v20.between(0,1).all():
        raise ValueError("Invalid teacher predictions")
    return frame.v20


def targets(y, sig):
    pieces = []
    for k, fit, query in splits(y):
        score = read(path_for(fit, query, sig), query)
        pieces.append(pd.DataFrame({"group":k, "risk":score.rank(pct=True)}))
    return pd.concat(pieces).loc[y.index]


def _init():
    global DATA
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
        DATA = build_teacher_data()


def _run(args):
    path, y, query, monitored = args
    result = teacher(DATA, y, query, monitored, INNER_SEED)
    tmp = path.with_suffix(".tmp")
    result.to_csv(tmp, index_label=ID)
    tmp.replace(path)
    path.with_suffix(".sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest())
    read(path, query)


def selected(p, flags, mode):
    for job in jobs(p, flags, True):
        if mode == "full" or job[2] <= 1:
            yield job


def prepare(mode, workers):
    start = time.monotonic()
    p, _, flags = load_panel("data/raw")
    sig = signature()
    CACHE.mkdir(exist_ok=True, parents=True)
    pending = []
    for split, seed, fold, tr, te in selected(p, flags, mode):
        source = p.iloc[tr][LABELS]
        for k, fit, query in splits(source):
            if len(p.index[te].intersection(fit.union(query))):
                raise ValueError("Outer leakage")
            path = path_for(fit, query, sig)
            if path.exists() and path.with_suffix(".sha256").exists():
                read(path, query)
            else:
                pending.append(((split, seed, fold, k), (path, source.loc[fit], query, flags.monitored.loc[fit])))
    print(f"{len(pending)} teacher fits required", flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(_run, args):key for key, args in pending}
        for n, future in enumerate(as_completed(futures),1):
            future.result()
            print(f"{n}/{len(pending)} {futures[future]} {time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("screen","full"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    prepare(args.mode, args.workers)
