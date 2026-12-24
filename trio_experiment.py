"""Matched patient validation for the public Clinical Cox Trio."""
import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from features import ID, TARGETS
from peak_reference import SOURCE_SHA, load_trio

ROOT = Path("data/raw")
OUT = Path("artifacts")
SEEDS = (512, 539, 584, 617, 701)
SPLITS = {"original": (42, 137, 2026), "repeat": (713, 1597, 3109)}


def folds(patients):
    for group, seeds in SPLITS.items():
        for seed in seeds:
            cv = StratifiedKFold(5, shuffle=True, random_state=seed)
            for fold, (fit, val) in enumerate(cv.split(patients, patients.PROGRESS), 1):
                yield group, seed, fold, fit, val


def cache_dir():
    # Raw member predictions are reusable when changing the number of bagging seeds.
    digest = hashlib.sha256(SOURCE_SHA.encode())
    for path in [ROOT / "train.csv", *sorted((ROOT / "train").glob("*.csv"))]:
        digest.update(path.read_bytes())
    return OUT / "trio_cache" / digest.hexdigest()[:16]


def single_thread(estimator):
    def create(**kwargs):
        kwargs["thread_count"] = 1
        return estimator(**kwargs)
    return create


def predict_fold(module, fit, val, seeds, folder):
    """Cache each stochastic fit before averaging, as in the original fit_predict."""
    if np.intersect1d(fit, val).size:
        raise ValueError("Fitting and held-out patients overlap")
    frame = module.train.iloc[val].drop(columns=TARGETS)
    views = {k: v.iloc[val] for k, v in module.X.items()}
    folder.mkdir(parents=True, exist_ok=True)
    original = module.predict_model

    def cached(spec, fit_idx, evaluation, seed):
        if not np.array_equal(fit_idx, fit) or not evaluation.index.equals(frame.index):
            raise ValueError("Trio member uses different patients")
        key = f"{spec[0]}_{spec[1]}_{seed}"
        path = folder / f"{key}.npy"
        if path.exists():
            risk = np.load(path, allow_pickle=False)
        else:
            risk = original(spec, fit_idx, evaluation, seed)
            if not np.isfinite(risk).all():
                raise ValueError(f"Invalid predictions from {key}")
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, risk, allow_pickle=False)
            tmp.replace(path)
        if risk.shape != (len(val),) or not np.isfinite(risk).all():
            raise ValueError(f"Invalid cache entry {path}")
        return risk

    module.predict_model = cached
    try:
        predict = module.fit_predict(fit, frame, views, (1, 2), seeds=seeds)
        keep = np.ones(len(val), dtype=bool)
        return pd.DataFrame({"trio": predict(2, keep), "trial_recipe": predict(1, keep)},
                            index=frame.index)
    finally:
        module.predict_model = original


def run_seed(group, seed, module_data, jobs, seeds, cache):
    module = load_trio()
    module.train, module.X, module.time, module.event = module_data
    for name in ("CatBoostRegressor", "CatBoostClassifier"):
        setattr(module, name, single_thread(getattr(module, name)))
    results = []
    for fold, fit, val in jobs:
        start = perf_counter()
        pred = predict_fold(module, fit, val, seeds, cache / f"{seed}_{fold}")
        results.append(pred.assign(split=group, seed=seed, fold=fold))
        print(seed, fold, len(seeds), "model seeds", f"{perf_counter()-start:.1f}s", flush=True)
    return pd.concat(results)


def run(count, workers):
    module = load_trio()
    module.setup(ROOT)
    if not module.train.index.is_unique or not module.train.STUDYTYPE.eq(2).all():
        raise ValueError("Expected unique registry patients")
    data = module.train, module.X, module.time, module.event
    cache = cache_dir()
    jobs = {}
    for group, seed, fold, fit, val in folds(module.train):
        jobs.setdefault((group, seed), []).append((fold, fit, val))
    print("Trio", SEEDS[:count], cache, flush=True)
    result = Parallel(n_jobs=workers)(
        delayed(run_seed)(group, seed, data, tasks, SEEDS[:count], cache)
        for (group, seed), tasks in jobs.items())
    pd.concat(result).to_csv(OUT / f"trio_{count}_oof.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, choices=[1, 5], default=5)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run(args.seeds, args.workers)
