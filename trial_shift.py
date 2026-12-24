"""Five-seed Trio trial weights under three changes in registry data collection."""
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from features import ID, TARGETS
from peak_reference import load_trio
from trio_experiment import ROOT, OUT, SEEDS, cache_dir, folds, single_thread

SCENARIOS = ("registry", "fixed_schedule", "no_codes", "no_ecg")


def shift_views(views):
    """Change visit metadata without changing any measured values for fixed_schedule."""
    full = views["full"]
    fixed = full.copy()
    for table, visits, last in [("ECG", 3, 28), ("VS", 5, 84), ("ECOG", 4, 84)]:
        present = full[table + "_visits"] > 0
        fixed.loc[present, table + "_visits"] = visits
        fixed.loc[present, table + "_last_day"] = last
        fixed.loc[present, table + "_first_day"] = 0
        fixed.loc[present, table + "_span"] = last
        fixed.loc[present, table + "_followup_visits"] = visits - 1
    uncoded = fixed.copy()
    uncoded[fixed.filter(regex=r"^(SAE|CTC|MH|CM|AEACNRIB)").columns] = 0.
    sparse = fixed.copy()
    sparse[fixed.filter(regex=r"^ECG_").columns] = np.nan
    sparse[["ECG_visits", "ECG_followup_visits"]] = 0.
    stacked = pd.concat([full, fixed, uncoded, sparse], ignore_index=True)
    return {name: stacked[x.columns] for name, x in views.items()}


def stress_trio(module, fit, val, folder):
    if np.intersect1d(fit, val).size:
        raise ValueError("Patient overlap")
    held = module.train.iloc[val].drop(columns=TARGETS)
    frame = pd.concat([held] * len(SCENARIOS), ignore_index=True)
    views = shift_views({name: x.iloc[val] for name, x in module.X.items()})
    original = module.predict_model

    def predict_member(spec, train_idx, query, seed):
        # Reuse raw predictions only for identical features in the same patient order.
        path = folder / f"{spec[0]}_{spec[1]}_{seed}.npy"
        if spec[0] == "core" and path.is_file():
            expected = pd.concat([module.X["core"].iloc[val]] * len(SCENARIOS), ignore_index=True)
            if not query.equals(expected) or not np.array_equal(train_idx, fit):
                raise ValueError("Clinical input changed")
            return np.tile(np.load(path, allow_pickle=False), len(SCENARIOS))
        return original(spec, train_idx, query, seed)

    module.predict_model = predict_member
    try:
        score = module.fit_predict(fit, frame, views, (1,), seeds=SEEDS)
        group = np.repeat(np.arange(len(SCENARIOS)), len(held))
        return pd.DataFrame({name: score(1, group == i) for i, name in enumerate(SCENARIOS)},
                            index=held.index)
    finally:
        module.predict_model = original


def run_split(seed, tasks, cache, saved, data):
    module = load_trio()
    module.train, module.X, module.time, module.event = data
    for name in ("CatBoostRegressor", "CatBoostClassifier"):
        setattr(module, name, single_thread(getattr(module, name)))
    pieces = []
    for fold, fit, val in tasks:
        start = perf_counter()
        folder = cache / f"{seed}_{fold}"
        path = folder / "trial_shifts.csv"
        if path.exists():
            result = pd.read_csv(path, dtype={ID: str}, converters=dict.fromkeys(SCENARIOS, float)).set_index(ID)
        else:
            result = stress_trio(module, fit, val, folder)
        expected = saved[saved.fold == fold].set_index(ID).trial_recipe
        if (not result.index.is_unique or set(result.index) != set(expected.index)
                or not np.isfinite(result.to_numpy()).all()):
            raise ValueError("Invalid held-out predictions")
        np.testing.assert_allclose(result.registry, expected.loc[result.index], atol=1e-12, rtol=0)
        if not path.exists():
            folder.mkdir(exist_ok=True, parents=True)
            result.to_csv(path)
        pieces.append(result.assign(seed=seed, fold=fold))
        print(seed, fold, "verified", f"{perf_counter()-start:.1f}s", flush=True)
    return pd.concat(pieces)


if __name__ == "__main__":
    saved = pd.read_csv(OUT / "trio_5_oof.csv", dtype={ID: str}, converters={"trial_recipe": float})
    module = load_trio()
    module.setup(ROOT)
    data = module.train, module.X, module.time, module.event
    jobs = {}
    for _, seed, fold, fit, val in folds(module.train):
        jobs.setdefault(seed, []).append((fold, fit, val))
    cache = cache_dir()
    parts = Parallel(n_jobs=2)(delayed(run_split)(seed, tasks, cache, saved[saved.seed == seed], data)
                               for seed, tasks in jobs.items())
    pd.concat(parts).to_csv(OUT / "trial_trio_shifts.csv")
