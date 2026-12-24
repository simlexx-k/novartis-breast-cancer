"""Registry-only V14 research. Never load test patients or write submissions."""
import argparse

import pandas as pd

from features import ID, read_table
from v14 import anatomy, challenge, trajectory


def reference(path, column):
    frame = pd.read_csv(path, dtype={ID: str})
    scores = frame.set_index(["split", "seed", "fold", ID])[column]
    if not scores.index.is_unique:
        raise ValueError(f"Duplicate held-out prediction in {path}")
    return scores.sort_index()


def evaluate(p, history, jobs, predict, clinical, refs, out):
    if not p.index.is_unique or not p.STUDYTYPE.eq(2).all() or not p.PROGRESSDAY.gt(99).all():
        raise ValueError("Expected unique day-99 registry patients")
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    history.episodes.clip(upper=3).value_counts().sort_index().rename("patients").to_csv(
        out/"coverage.csv", index_label="episodes_capped_at_3")
    repeated = {}
    records, predictions, correlations = [], [], []
    for split, seed, fold, fit, val in jobs:
        meta = dict(split=split, seed=seed, fold=fold)
        train, test = p.iloc[fit], p.iloc[val]
        scores = challenge(train, history, test.index, predict, seed*100+fold)
        scores["core"] = clinical(train, test.index)
        for key, ref in refs.items():
            block = ref.loc[(split, seed, fold)]
            if set(block.index) != set(test.index):
                raise ValueError(f"Stale {key} predictions")
            scores[key] = block
        records.extend({**meta, **row} for row in anatomy(test, scores, history, repeated))
        predictions.append(scores.assign(**meta))
        correlations.append(scores.corr(method="spearman").rename_axis("model").assign(**meta))
        print(split, seed, fold, "complete", flush=True)
    persistent = [(a, b, n, fixed) for (a, b), (n, missed, fixed) in repeated.items()
                  if n >= 2 and missed == n]
    pd.DataFrame(persistent, columns=["earlier_id", "other_id", "comparisons", "fixed"]).to_csv(
        out/"persistent_errors.csv", index=False)
    table = pd.DataFrame(records)
    table["gain"] = table.sequence - table.probit
    table["sequence_increment"] = table.sequence - table.history
    table.to_csv(out/"pairs.csv", index=False)
    pd.concat(predictions).to_csv(out/"oof.csv", index_label=ID)
    pd.concat(correlations).to_csv(out/"correlations.csv")
    summary = table.loc[table.group.eq("all")].groupby("split")[
        [*scores, "gain", "sequence_increment", "oracle", "all_wrong", "disagreement"]].mean()
    summary.to_csv(out/"summary.csv")
    print("Registry mean across folds only")
    print(summary.to_string())


def main():
    from domain import domain_views, fit_panel
    from peak_reference import load_probit
    from probit import predict_families, probit_ranks
    from trio_experiment import ROOT, OUT, folds, single_thread

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="First five folds only")
    parser.add_argument("--references", action="store_true", help="Include peak and Trio OOF files")
    args = parser.parse_args()
    refs = {}
    if args.references:
        refs["wide_day"] = reference(OUT/"peak_oof.csv", "wide_day")
        refs["trio"] = reference(OUT/"trio_5_oof.csv", "trio")
    module = load_probit()
    module.torch.set_num_threads(1)
    module.CatBoostRegressor = single_thread(module.CatBoostRegressor)
    p, proxy, views = domain_views(module, ROOT, "train")
    sites = p.filter(regex=r"^METALOC\d+$")
    if sites.empty:
        raise ValueError("Missing metastatic site indicators")
    history = trajectory(read_table(ROOT/"train/PriorMED.csv"), sites.sum(axis=1, min_count=1))
    print("Patients by episode count", history.episodes.value_counts().sort_index(), flush=True)

    def predict(a, b):
        x = views["normal"]
        return probit_ranks(module, predict_families(module, x.loc[a], p.loc[a], x.loc[b]))

    def clinical(train, query):
        x = views["scheduled"]
        panel, _ = fit_panel(x.loc[train.index], train, proxy.loc[train.index], x.loc[query])
        return panel.core

    jobs = list(folds(p))
    dest = "quick" if args.quick else "full"
    if args.references:
        dest += "_references"
    evaluate(p, history, jobs[:5] if args.quick else jobs, predict, clinical, refs, OUT/"v14"/dest)


if __name__ == "__main__":
    main()
