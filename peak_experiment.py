"""Matched patient folds for the largest V13 component and its registry day-100 blend."""
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from features import ID, VISITS, HISTORY, read_table
from peak_reference import load_wide
from validate import score

OUT = Path("artifacts")


def inputs(root, split):
    root = Path(root)
    frame = read_table(root / f"{split}.csv")
    tabs = {name: read_table(root / split / f"{name}.csv") for name in [*VISITS, *HISTORY]}
    return frame, tabs


def configure(wide, train, omit_qs=False):
    # Match public_wide.prepare, selecting nonconstant fields on the fit fold only.
    keep = wide.usable_columns(train)
    if omit_qs:
        keep = [c for c in keep if not c.startswith("q_")]
    groups = wide.feature_groups(keep)
    wide.NOSCHED = [c for c in keep if c not in groups["schedule"]]
    wide.CORE = [c for c in wide.NOSCHED if c not in groups["sparse"]]
    wide.clinical_fields = [c for c in wide.CORE if c.startswith(("p_", "m_", "r_", "s_", "e_", "q_"))]


def wide_scores(wide, train, valid, labels, omit_qs=False):
    configure(wide, train, omit_qs)
    time = labels.PROGRESSDAY.to_numpy(float)
    event = labels.PROGRESS.to_numpy(int)
    fitted = wide.fit_clinical_rankers(train, time, event)
    w = wide.rank01(wide.score_clinical_panel(valid, fitted))
    if omit_qs:
        return {"no_qs": w}
    models = wide.horizon_risk(train, time, event, wide.clinical_fields)
    prob = [m.predict_proba(valid[wide.clinical_fields])[:, 1] for m in models]
    h = wide.rank01(np.mean(prob, axis=0))
    day = wide.rank01(.65 * w + .35 * h)
    return {"wide": w, "horizon": h, "day100": day,
            "wide_day": wide.rank01(.39 * w + .19 * day)}


def run():
    source = load_wide()
    base, tabs = inputs("data/raw", "train")
    p = base.set_index(ID)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
        features = source.build_features(base.drop(columns=["PROGRESSDAY", "PROGRESS"]), tabs)
    assert features.index.equals(p.index)
    configure(source, features)
    print("Total/Core/NoSchedule/Clinical", features.shape[1], len(source.CORE),
          len(source.NOSCHED), len(source.clinical_fields), flush=True)
    records, oof = [], []
    for group, seeds in [("original", (42, 137, 2026)), ("repeat", (713, 1597, 3109))]:
        saved = pd.read_csv(OUT / f"{group}_ranking_oof.csv", dtype={ID: str}, converters={"hybrid": float})
        for seed in seeds:
            splitter = StratifiedKFold(5, shuffle=True, random_state=seed)
            for fold, (fit, val) in enumerate(splitter.split(features, p.PROGRESS), 1):
                start = perf_counter()
                old = saved[(saved.seed == seed) & (saved.fold == fold)].set_index(ID)
                y = p.iloc[val]
                if set(old.index) != set(y.index) or not old.index.is_unique:
                    raise ValueError("Stale baseline. Rerun make experiment.")
                train, valid = features.iloc[fit].reset_index(drop=True), features.iloc[val].reset_index(drop=True)
                pred = pd.DataFrame(wide_scores(source, train, valid, p.iloc[fit]), index=y.index)
                pred["no_qs"] = wide_scores(source, train, valid, p.iloc[fit], True)["no_qs"]
                pred["baseline"] = old.hybrid
                pred["hybrid"] = .5 * pred.baseline.rank(pct=True) + .5 * pred.wide_day
                metrics = {c: score(y, pred[c]) for c in pred}
                records.append(dict(split=group, seed=seed, fold=fold, **metrics))
                oof.append(pred.assign(split=group, seed=seed, fold=fold))
                pd.DataFrame(records).to_csv(OUT / "peak_folds.csv", index=False)
                pd.concat(oof).to_csv(OUT / "peak_oof.csv")
                print(seed, fold, {k: round(float(v),4) for k,v in metrics.items()},
                      f"{perf_counter()-start:.2f}s", flush=True)
    print(pd.DataFrame(records).groupby("split")[list(metrics)].mean().to_string())


if __name__ == "__main__":
    run()
