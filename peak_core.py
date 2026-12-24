"""Reconstruct the three largest V13 components on the local test fixture."""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from features import ID, TARGETS, read_table
from peak_experiment import OUT, inputs
from peak_pfn import compact_panel
from peak_reference import load_opponent_cox, load_trio, load_wide, parse_reference
from pfn import load_pfn, pfn_predict


def rank(raw):
    x = np.asarray(raw, float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected a finite risk vector")
    return rankdata(x) / len(x) if len(x) > 1 else np.full_like(x, .5)


def core_ranks(study, weights, wide, trio, *, clinical=None, opponent=None, pfn=None, horizon=None):
    """Apply V13's nested ranks within one study, retaining only its top three terms."""
    w = rank(wide)
    if study == 1:
        cox = rank(.65 * rank(clinical) + .35 * rank(opponent))
        day = rank(.65 * (.65 * w + .35 * cox) + .35 * rank(pfn))
        day_name = "Day100_Trial"
    elif study == 2:
        day = rank(.65 * w + .35 * rank(horizon))
        day_name = "Day100_Reg"
    else:
        raise ValueError("Unknown study")
    parts = {"Wide_Exact": w, f"Trio_ST{study}": rank(trio), day_name: day}
    return rank(sum(weights[k] * rank(x) for k, x in parts.items()))


def predict(root):
    _, weights = parse_reference()
    wide, trio = load_wide(), load_trio()
    base, tabs = inputs(root, "train")
    test, tables = inputs(root, "test")
    y, query = base.set_index(ID), test.set_index(ID)
    t, e = y.PROGRESSDAY.to_numpy(float), y.PROGRESS.to_numpy(int)
    studies = sorted(query.STUDYTYPE.unique())
    if not set(studies) <= {1, 2} or not query.index.is_unique:
        raise ValueError("Invalid study codes or duplicate IDs")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
        train, x = wide.prepare(base.drop(columns=TARGETS), tabs, test, tables)
    panel = wide.fit_clinical_rankers(train, t, e)
    print("Fitted wide panel", flush=True)
    trio.setup(root)
    query.index = query.index.astype("string")
    score_trio = trio.fit_predict(np.arange(len(y)), query, trio.views(query, "test"), studies,
                                  seeds=(512, 539, 584, 617, 701))
    print("Fitted five-seed trio", flush=True)
    result = pd.Series(index=query.index, dtype=float)
    cols = wide.clinical_fields
    for study in studies:
        mask = query.STUDYTYPE.to_numpy() == study
        valid = x.iloc[mask]
        if study == 1:
            clinical = wide.CoxRidge(l2=.15, cols=cols).fit(train, t, e).predict(valid)
            opponent = load_opponent_cox()(train[cols], t, e, valid[cols])
            risk = pfn_predict(load_pfn(seed=19), compact_panel(wide, base, tabs), y,
                               compact_panel(wide, test, tables).iloc[mask])
            extra = dict(clinical=clinical, opponent=opponent, pfn=risk.rank(pct=True).mean(axis=1))
        else:
            models = wide.horizon_risk(train, t, e, cols)
            extra = dict(horizon=np.mean([m.predict_proba(valid[cols])[:, 1] for m in models], axis=0))
        result.iloc[mask] = core_ranks(study, weights[f"W_T{study}"],
                                       wide.score_clinical_panel(valid, panel),
                                       score_trio(study, mask), **extra)
    return result


if __name__ == "__main__":
    root = Path("data/raw")
    template = read_table(root / "sample_submission.csv")
    risk = predict(root)
    template["prediction"] = template[ID].map(risk)
    if (not template[ID].is_unique or set(template[ID]) != set(risk.index)
            or not template.prediction.between(0, 1).all()):
        raise ValueError("Invalid predictions or mismatched template")
    template.to_csv(OUT / "peak_core.csv", index=False)
    print("Verified", len(template), "rows in artifacts/peak_core.csv")
