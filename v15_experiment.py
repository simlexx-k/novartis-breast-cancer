"""Registry research only. No test data or submission generation."""
import argparse

import pandas as pd

from features import read_table
from nested_transfer import holdouts
from v14 import trajectory
from v15 import MODELS, fit, trends
from v15_report import bootstrap, groups


def evaluate(p, history, visits, predict, jobs, dest, draws=2000):
    if not (p.index.is_unique and p.STUDYTYPE.eq(2).all() and p.PROGRESSDAY.gt(99).all()
            and p.PROGRESS.isin([0, 1]).all()):
        raise ValueError("Expected unique labeled registry patients")
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    predictions, reports, blocks = [], [], {}
    for split, seed, fold, train, val in jobs:
        meta = dict(split=split, seed=seed, fold=fold)
        y = p.iloc[val]
        scores = fit(p.iloc[train], history, visits, y.index, predict, seed*100+fold)
        predictions.append(scores.assign(**meta))
        reports.extend(dict(**meta, **row) for row in groups(y, history, scores))
        blocks.setdefault(split, []).append(scores)
        print(split, seed, fold, "complete", flush=True)
    pd.concat(predictions).to_csv(dest/"oof.csv", index_label="USUBJID")
    detail = pd.DataFrame(reports)
    detail.to_csv(dest/"folds.csv", index=False)
    summary = detail.groupby(["split", "group"])[MODELS].mean()
    summary["vs_probit"] = summary["stack"] - summary.probit
    summary["vs_sequence"] = summary["stack"] - summary.sequence
    summary.to_csv(dest/"summary.csv")
    print(summary.xs("all", level="group").to_string(), flush=True)
    if draws:
        ci = pd.concat([bootstrap(p, frames, draws).assign(split=split)
                        for split, frames in blocks.items()], ignore_index=True)
        ci.to_csv(dest/"paired.csv", index=False)
        print(ci.to_string(index=False))


def main():
    from domain import domain_views
    from peak_reference import load_probit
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
    visits = trends({k: read_table(ROOT/"train"/f"{k}.csv")
                     for k in ("VS", "ECOG", "QS1", "QS2")}, p.index)

    def predict(a, b):
        x = views["normal"]
        raw = predict_families(module, x.loc[a], p.loc[a], x.loc[b])
        return probit_ranks(module, raw)

    jobs = list(folds(p))
    if mode == "quick":
        jobs = jobs[:5]
    elif mode == "domains":
        jobs = [(name, 150, k, a, b) for k, (name, a, b) in enumerate(holdouts(proxy), 1)]
    evaluate(p, history, visits, predict, jobs, OUT/"v15"/mode)


if __name__ == "__main__":
    main()
