"""Registry diagnostic for the trial-only compact PFN representation in V13."""

from features import ID, TARGETS
from peak_experiment import OUT, inputs
from peak_reference import load_wide
from pfn import load_pfn
from pfn_experiment import evaluate_pfn


def compact_panel(wide, base, tabs):
    x = wide.compact_features(base.drop(columns=TARGETS, errors="ignore"), tabs)
    return x.set_axis(base[ID])


def run():
    base, tabs = inputs("data/raw", "train")
    x = compact_panel(load_wide(), base, tabs)
    patients = base.set_index(ID)
    estimator = load_pfn(seed=19)
    print("Compact PFN columns", x.shape[1], flush=True)
    for group, seeds in [("original", (42, 137, 2026)), ("repeat", (713, 1597, 3109))]:
        folds, pred = evaluate_pfn(patients, x, estimator, group, seeds)
        folds.to_csv(OUT / f"peak_pfn_{group}_folds.csv", index=False)
        pred.to_csv(OUT / f"peak_pfn_{group}_oof.csv")
        print(folds[["baseline", "pfn", "hybrid"]].mean(), flush=True)


if __name__ == "__main__":
    run()
