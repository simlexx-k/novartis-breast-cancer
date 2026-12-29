"""Rebuild V70 trial-specific components on the fixed V72 proxy split."""
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from v70 import source as S
from v72.audit import read_votes, paired
from v72.fit import partition, DEST as CACHE

DEST = Path("artifacts/v73")


def trial_votes(fit, tabs, query, visits, shared):
    """Reuse only study-independent votes. Refit both study versions of the trio."""
    t, e = fit.PROGRESSDAY.to_numpy(float), fit.PROGRESS.to_numpy(int)
    model = S.StudyEnsemble()
    model.layout = {key: list(frame) for key, frame in tabs.items()}
    a, b = model.tables(fit, tabs), model.tables(query, visits)
    cols = S.usable_columns(a["wide"])
    wide, test = a["wide"][cols], b["wide"].reindex(columns=cols)
    clinical = [c for c in S.feature_sets(cols)["CORE"]
                if c.startswith(("p_", "m_", "r_", "s_", "e_", "q_"))]

    def rank(obj, key=None):
        x, z = (a[key], b[key]) if key else (wide, test)
        return S.rank01(obj.fit(x, t, e).predict(z))

    trio = S.ClinicalTrio().fit(a["trio"], t, e)
    np.testing.assert_allclose(S.rank01(trio.predict(b["trio"], "registry")),
                               shared["Cox trio"], atol=1e-12, rtol=0)
    votes = dict(shared)
    votes["Cox trio"] = S.rank01(trio.predict(b["trio"], "trial"))
    cox = rank(S.CoxRidge(.15, clinical))
    opponents = rank(S.LineCox(.25, clinical, by_opponents=True))
    pfn = rank(S.SurvivalPFN(), "landmark")
    mix = S.rank01(.65 * cox + .35 * opponents)
    votes["Day 100"] = S.rank01(.65 * (.65 * votes["F"] + .35 * mix) + .35 * pfn)
    pairs = rank(S.LinePairs(.30, clinical, balance=True))
    horizons = rank(S.Filled(S.ByDay(S.WEEKS), clinical))
    votes["Study model"] = S.rank01(.40 * opponents + .30 * pairs + .30 * horizons)
    parts = pd.DataFrame({name: votes[name] for name in S.SHARES.index})
    votes["Equal shares"] = S.rank01(parts.mean(axis=1))
    votes["blend"] = S.rank01(np.ascontiguousarray(parts.to_numpy()) @ S.SHARES.trial.to_numpy())
    rmst = S.ProgressionFreeTime().fit(S.time_tables(fit, tabs)["trial"], t, e)
    votes["Free time"] = S.rank01(rmst.predict(S.time_tables(query, visits)["trial"]))
    return votes


def run():
    import torch
    torch.set_num_threads(2)
    S.THREADS = 2
    fit, tabs, query, visits, _ = partition()
    ids = pd.Index(query[S.ID])
    shared = {**read_votes(CACHE / "full.csv", ids), **read_votes(CACHE / "pfn.csv", ids)}
    if "P" not in shared:
        raise ValueError("Missing TabPFN block")
    # Restore exact rational ranks after the CSV round trip.
    shared = {k: S.rank01(v) for k, v in shared.items()}
    registry, _ = paired(shared)
    query = query.assign(STUDYTYPE=1)
    votes = trial_votes(fit, tabs, query, visits, shared)
    stages, z, _, _ = S.public_stages(votes, "trial", fit.drop(columns=S.TARGETS), query, visits)
    result = pd.DataFrame({"registry": registry, "trial": S.day99_final(stages, z, "trial"),
                           "seven": votes["blend"]}, index=ids)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Invalid reference predictions")
    DEST.mkdir(parents=True, exist_ok=True)
    result.to_csv(DEST / "reference.csv")
    print("Saved V70 reference", result.shape)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
