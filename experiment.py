"""Paired comparison with the original registry model on fixed and reshuffled folds."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from features import load_split, without_questionnaires
from models import blend, predict_models
from ranking import panel_ranks, rank_candidates
from validate import score


def evaluate(p, x, seeds):
    scores, oof = [], []
    x = without_questionnaires(x)
    for seed in seeds:
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        for fold, (fit, val) in enumerate(cv.split(x, p.PROGRESS), 1):
            study = p.iloc[val].STUDYTYPE
            args = (x.iloc[fit], x.iloc[val], p.iloc[fit], seed + fold)
            original = predict_models(*args)
            pred = rank_candidates(*args)
            panel = panel_ranks(pred, study)
            reduced = panel_ranks(rank_candidates(*args, recency=False), study)
            baseline = blend(original, study)
            pred = pred.assign(panel=panel, baseline=baseline, hybrid=(baseline + panel) / 2,
                               hybrid_without_recency=(baseline + reduced) / 2)
            row = {name: float(score(p.iloc[val], values)) for name, values in pred.items()}
            scores.append(dict(seed=seed, fold=fold, **row))
            oof.append(pred.assign(seed=seed, fold=fold))
            print(seed, fold, {k: round(v, 4) for k, v in row.items()}, flush=True)
    return pd.DataFrame(scores), pd.concat(oof)


if __name__ == "__main__":
    out = Path("artifacts")
    out.mkdir(mode=0o700, exist_ok=True)
    p, x = load_split("data/raw", "train")
    for label, seeds in [("repeat", (713, 1597, 3109)), ("original", (42, 137, 2026))]:
        folds, oof = evaluate(p, x, seeds)
        folds.to_csv(out / f"{label}_ranking_folds.csv", index=False)
        oof.to_csv(out / f"{label}_ranking_oof.csv")
        print(label, folds.drop(columns=["seed", "fold"]).agg(["mean", "std"]).T.round(5))
        print("Hybrid wins:", (folds.hybrid > folds.baseline).sum(), "of", len(folds), flush=True)
