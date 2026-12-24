"""Compare SurvivalPFN with fixed out-of-fold predictions from make experiment."""
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from compare import paired_bootstrap
from features import ID, load_split
from pfn import load_pfn, pfn_features, pfn_predict, pfn_blend
from validate import score

OUT = Path("artifacts")


def evaluate_pfn(patients, panel, estimator, label, seeds):
    path = OUT / f"{label}_ranking_oof.csv"
    if not path.exists():
        raise FileNotFoundError("Run make experiment to generate the paired v1 predictions.")
    saved = pd.read_csv(path, dtype={ID: str}, converters={"hybrid": float})
    records, predictions = [], []
    for seed in seeds:
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        for fold, (fit, val) in enumerate(cv.split(panel, patients.PROGRESS), 1):
            start = perf_counter()
            valid = patients.iloc[val]
            old = saved[(saved.seed == seed) & (saved.fold == fold)].set_index(ID)
            if not old.index.is_unique or set(old.index) != set(valid.index):
                raise ValueError("Inconsistent validation folds. Rerun make experiment.")
            base = old.hybrid.reindex(valid.index)
            risk = pfn_predict(estimator, panel.iloc[fit], patients.iloc[fit], panel.iloc[val])
            ranks = risk.groupby(valid.STUDYTYPE).rank(pct=True)
            pred = ranks.assign(baseline=base, pfn=ranks.mean(axis=1),
                                hybrid=pfn_blend(base, risk, valid.STUDYTYPE, weight=.25))
            row = {col: score(valid, pred[col]) for col in pred}
            records.append(dict(seed=seed, fold=fold, **row))
            predictions.append(pred.assign(seed=seed, fold=fold))
            print(seed, fold, {k: round(float(v), 5) for k,v in row.items()},
                  f"{perf_counter()-start:.1f}s", flush=True)
    return pd.DataFrame(records), pd.concat(predictions)


if __name__ == "__main__":
    p, x = load_split("data/raw", "train")
    panel = pfn_features(x)
    estimator = load_pfn()
    results = []
    for label, seeds in [("original", (42, 137, 2026)), ("repeat", (713, 1597, 3109))]:
        folds, oof = evaluate_pfn(p, panel, estimator, label, seeds)
        folds.to_csv(OUT / f"pfn_{label}_folds.csv", index=False)
        oof.to_csv(OUT / f"pfn_{label}_oof.csv")
        delta, (low, high) = paired_bootstrap(p, oof)
        np.testing.assert_allclose(delta, (folds.hybrid - folds.baseline).mean(), atol=1e-10)
        metrics = folds.drop(columns=["seed", "fold"]).mean().to_dict()
        results.append(dict(split=label, **metrics, gain=delta, low=low, high=high,
                            wins=int((folds.hybrid > folds.baseline).sum())))
        print(pd.DataFrame(results).round(5).to_string(index=False), flush=True)
        pd.DataFrame(results).to_csv(OUT / "pfn_summary.csv", index=False)
