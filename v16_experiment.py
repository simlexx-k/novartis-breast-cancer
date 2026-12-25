"""Registry research only. No test data or submission generation."""
import argparse
import hashlib
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

import pandas as pd

from features import read_table
from nested_transfer import holdouts
from v14 import trajectory
from v16 import MODELS, fit, interactions, diagnostics
from v15_report import bootstrap, groups


def cached_predict(predict, folder, fingerprint):
    """Keep only held-out ranks, keyed by ordered fitting and query IDs."""
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)

    def run(a, b):
        if len(a.intersection(b)) or not a.is_unique or not b.is_unique:
            raise ValueError("Invalid prediction split")
        key = json.dumps([fingerprint, list(a), list(b)]).encode()
        path = folder/(hashlib.sha256(key).hexdigest()+".npy")
        if path.exists():
            ranks = pd.Series(np.load(path, allow_pickle=False), index=b)
        else:
            ranks = predict(a,b)
            if not ranks.index.equals(b) or not ranks.between(0,1).all():
                raise ValueError("Invalid ranks for cache")
            temp = path.with_suffix(f".{os.getpid()}.tmp.npy")
            np.save(temp, ranks.to_numpy(float), allow_pickle=False)
            temp.replace(path)
        return ranks
    return run


def fingerprint(root, source_sha, *, prior_code=None):
    digest = hashlib.sha256((sys.version+source_sha).encode())
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "catboost", "torch"):
        digest.update(version(package).encode())
    for path in [root/"train.csv", *sorted((root/"train").glob("*.csv")), *sorted(Path(".").glob("*.py"))]:
        digest.update(path.name.encode())
        if prior_code and path.parent == Path(".") and path.name in prior_code:
            digest.update(bytes.fromhex(prior_code[path.name]))
        else:
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def evaluate(p, history, features, proxy, predict, jobs, dest, draws=2000):
    if not (p.index.is_unique and p.STUDYTYPE.eq(2).all() and p.PROGRESSDAY.gt(99).all()
            and p.PROGRESS.isin([0, 1]).all()):
        raise ValueError("Expected unique labeled registry patients")
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    choices, sensitivity = [], []
    predictions, reports, blocks = [], [], {}
    for split, seed, fold, train, val in jobs:
        meta = dict(split=split, seed=seed, fold=fold)
        y = p.iloc[val]
        scores, inner = fit(p.iloc[train], y.index, features, proxy, predict, seed*100+fold)
        choices.append(inner.assign(**meta))
        sensitivity.extend(dict(**meta, **row) for row in diagnostics(p.iloc[train], y, scores))
        predictions.append(scores.assign(**meta))
        reports.extend(dict(**meta, **row) for row in groups(y, history, scores, MODELS))
        blocks.setdefault(split, []).append(scores)
        print(split, seed, fold, "complete", flush=True)
    pd.concat(choices).to_csv(dest/"selection.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(dest/"censoring.csv", index=False)
    pd.concat(predictions).to_csv(dest/"oof.csv", index_label="USUBJID")
    detail = pd.DataFrame(reports)
    detail.to_csv(dest/"folds.csv", index=False)
    summary = detail.groupby(["split", "group"])[MODELS].mean()
    summary["vs_probit"] = summary["robust"] - summary.probit
    summary["vs_sequence"] = summary["robust"] - summary.sequence
    summary.to_csv(dest/"summary.csv")
    print(summary.xs("all", level="group").to_string(), flush=True)
    if draws:
        ci = pd.concat([bootstrap(p, frames, draws, MODELS).assign(split=split)
                        for split, frames in blocks.items()], ignore_index=True)
        ci.to_csv(dest/"paired.csv", index=False)
        print(ci.to_string(index=False))


def main():
    from domain import domain_views
    from peak_reference import SOURCE_SHA, load_probit
    from probit import predict_families, probit_ranks
    from trio_experiment import ROOT, OUT, folds, single_thread

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["quick", "full", "domains"])
    mode = parser.parse_args().mode
    module = load_probit()
    module.torch.set_num_threads(1)
    module.CatBoostRegressor = single_thread(module.CatBoostRegressor)
    p, proxy, views = domain_views(module, ROOT, "train")
    sites = p.filter(regex=r"^METALOC\d+$")
    if sites.empty:
        raise ValueError("Missing site indicators")
    history = trajectory(read_table(ROOT/"train/PriorMED.csv"), sites.sum(axis=1, min_count=1))
    features = interactions(history, views["normal"])

    def predict(a, b):
        x = views["normal"]
        raw = predict_families(module, x.loc[a], p.loc[a], x.loc[b])
        return probit_ranks(module, raw)

    predict_cached = cached_predict(predict, OUT/"v16"/"cache", fingerprint(ROOT, SOURCE_SHA))
    jobs = list(folds(p))
    if mode == "quick":
        jobs = jobs[:5]
    elif mode == "domains":
        jobs = [(name, 150, k, a, b) for k, (name, a, b) in enumerate(holdouts(proxy), 1)]
    evaluate(p, history, features, proxy, predict_cached, jobs, OUT/"v16"/mode)


if __name__ == "__main__":
    main()
