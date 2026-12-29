"""Matched-fold evaluation of the exact Day 99 V19 pipeline (``v70``).

Each job fits ``StackedBlend`` on the training part of a ``StratifiedKFold``
fold of the registry data, then walks ``public_stages`` and ``day99_final``
on the held-out rows. Every intermediate ranking and every raw vote is kept so
that alternative blends can be scored without refitting.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

SEEDS = {
    "registry_a": (8101, 9203),
    "registry_b": (10301, 11411),
    "fresh_a": (49157, 50177),
    "fresh_b": (51193, 52201),
}
STAGES = ("seven", "v15", "v17", "fixed", "core", "G", "final")
REFERENCE = Path("artifacts/v63/full")
REF_COLUMNS = (
    "v63_noqs", "v63_primary", "ref_v20", "ref_registry", "ref_compact",
    "ref_v27_registry", "ref_v45_primary",
)

_STATE: dict = {}


def _data(root):
    from v70 import source as S

    if _STATE.get("root") != root:
        _STATE["base"], _STATE["tabs"] = S.load_split(root, "train")
        _STATE["root"] = root
    return _STATE["base"], _STATE["tabs"]


def _subset(patients, tabs, rows):
    chosen = patients.iloc[rows].reset_index(drop=True)
    keep = set(chosen["USUBJID"])
    tables = {
        name: table[table["USUBJID"].isin(keep)].reset_index(drop=True)
        for name, table in tabs.items()
    }
    return chosen, tables


def evaluate_fold(job):
    from v70 import source as S

    root, split, seed, fold, quick, threads = job
    base, tabs = _data(root)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(base, base["PROGRESS"]))
    fit_rows, val_rows = folds[fold - 1]
    train, train_tabs = _subset(base, tabs, fit_rows)
    val, val_tabs = _subset(base, tabs, val_rows)

    S.THREADS = threads
    begin = time.time()
    model = S.fit_model(train, train_tabs, quick=quick)
    fit_seconds = time.time() - begin
    begin = time.time()
    query = val.drop(columns=S.TARGETS)
    model.prepare(query, val_tabs)
    rows = np.arange(len(val))
    votes = model.rankings(query, val_tabs, rows, "registry")
    stages, z, _, _ = S.public_stages(votes, "registry", train.drop(columns=S.TARGETS), query, val_tabs)
    final = S.day99_final(stages, z, "registry")
    score_seconds = time.time() - begin

    engine = S.PairEngine(val.PROGRESSDAY.to_numpy(float), val.PROGRESS.to_numpy(bool))
    scores = {name: engine(stages[name]) for name in STAGES if name != "final"}
    scores["final"] = engine(final)
    total = fit_seconds + score_seconds
    print(f"{split} seed {seed} fold {fold}: final {scores['final']:.5f} "
          f"({fit_seconds:.0f}s fit + {score_seconds:.0f}s score)", flush=True)

    record = {
        "USUBJID": val["USUBJID"].to_numpy(),
        "split": split, "seed": seed, "fold": fold,
        "t": val.PROGRESSDAY.to_numpy(float), "e": val.PROGRESS.to_numpy(int),
    }
    for name in STAGES:
        record[f"stage_{name}"] = final if name == "final" else stages[name]
    for key in sorted(votes):
        record[f"vote_{key}"] = np.asarray(votes[key], float)

    row = {"split": split, "seed": seed, "fold": fold, "fit_n": len(train),
           "target_n": len(val), "pairs": len(engine.i), "seconds": round(total, 1)}
    row.update({f"stage_{k}": float(v) for k, v in scores.items()})
    row["tabpfn"] = int("P" in votes)
    return row, pd.DataFrame(record)


def jobs(root, splits, quick, threads, seeds=None, folds=None):
    for split in splits:
        seed_list = tuple(seeds) if seeds else SEEDS[split]
        for seed in seed_list:
            for fold in (folds or range(1, 6)):
                yield root, split, seed, fold, quick, threads


def _stem(split, seed, fold, quick):
    # Legacy parts have no trustworthy mode marker. Keep them for explicit
    # historical replays, but never silently use them to satisfy a new fit.
    mode = "quick" if quick else "full"
    return f"{mode}_{split}_{seed}_{fold}"


def _write_part(dest, split, seed, fold, quick, row, frame):
    parts = dest / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    stem = _stem(split, seed, fold, quick)
    frame_path = parts / f"{stem}.csv"
    row_path = parts / f"{stem}.json"
    frame.to_csv(frame_path.with_suffix(".csv.tmp"), index=False)
    frame_path.with_suffix(".csv.tmp").replace(frame_path)
    row_path.with_suffix(".json.tmp").write_text(json.dumps(row, default=float) + "\n")
    row_path.with_suffix(".json.tmp").replace(row_path)


def _read_part(dest, split, seed, fold, quick):
    parts = dest / "parts"
    stem = _stem(split, seed, fold, quick)
    row = json.loads((parts / f"{stem}.json").read_text())
    frame = pd.read_csv(parts / f"{stem}.csv")
    return row, frame


def _done(dest, split, seed, fold, quick):
    parts = dest / "parts"
    stem = _stem(split, seed, fold, quick)
    return (parts / f"{stem}.json").exists() and (parts / f"{stem}.csv").exists()


def reference_folds(folds):
    path = REFERENCE / "folds.csv"
    if not path.exists():
        return None
    table = pd.read_csv(path)
    keys = ["split", "seed", "fold"]
    table = folds[keys].merge(table[table["seed"].notna()], on=keys, validate="1:1")
    if len(table) != len(folds):
        return None
    cols = [c for c in REF_COLUMNS if c in table]
    table = table.groupby("split", sort=False)[cols].mean()
    return table


def report(folds, oof):
    summary = folds.groupby("split", sort=False)[[f"stage_{s}" for s in STAGES]].mean()
    print(summary.round(5).to_string())
    print("overall", folds[[f"stage_{s}" for s in STAGES]].mean().round(5).to_dict())
    ref = reference_folds(folds)
    if ref is not None:
        print()
        print(f"Reference means for {len(folds)} matched fold(s)")
        print(ref.round(5).to_string())
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/raw")
    parser.add_argument("--splits", default="registry_a")
    parser.add_argument("--seeds", default="", help="comma list restricting the seeds (all splits)")
    parser.add_argument("--folds", default="", help="comma list restricting folds, e.g. 1,2")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--full", action="store_true", help="use quick=False")
    parser.add_argument("--rerun", action="store_true", help="ignore saved per-fold parts")
    parser.add_argument("--dest", default="artifacts/v70/screen")
    args = parser.parse_args(argv)

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] or None
    fold_list = [int(s) for s in args.folds.split(",") if s.strip()] or None
    everything = list(jobs(args.root, splits, not args.full, args.threads, seeds, fold_list))
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    if args.rerun:
        todo = everything
    else:
        todo = [j for j in everything if not _done(dest, *j[1:5])]
    print(f"{len(everything)} fold jobs, {len(everything) - len(todo)} already saved, "
          f"{len(todo)} to run", flush=True)
    rows, frames = [], []
    start = time.time()
    if todo:
        if args.workers == 1:
            results = map(evaluate_fold, todo)
            pool = None
        else:
            pool = ProcessPoolExecutor(
                max_workers=args.workers,
                mp_context=multiprocessing.get_context("spawn"),
            )
            results = pool.map(evaluate_fold, todo)
        try:
            for position, (row, frame) in enumerate(results, 1):
                _write_part(dest, row["split"], row["seed"], row["fold"], not args.full, row, frame)
                print(f"[{position}/{len(todo)}] {time.time() - start:.0f}s elapsed", flush=True)
        finally:
            if pool is not None:
                pool.shutdown()

    for _root, split, seed, fold, quick, _threads in everything:
        row, frame = _read_part(dest, split, seed, fold, quick)
        rows.append(row)
        frames.append(frame)

    folds = pd.DataFrame(rows)
    oof = pd.concat(frames, ignore_index=True)
    folds.to_csv(dest / "folds.csv", index=False)
    oof.to_csv(dest / "oof.csv", index=False)
    (dest / "run.json").write_text(json.dumps(
        {"folds": len(folds), "quick": not args.full, "workers": args.workers,
         "threads": args.threads, "seconds": round(time.time() - start, 1),
         "splits": splits, "seeds": seeds, "folds_filter": fold_list}, indent=2) + "\n")
    report(folds, oof)


if __name__ == "__main__":
    main()
