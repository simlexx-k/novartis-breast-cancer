"""Post-hoc V64 family diagnostics using the frozen penalties and tree scores."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from threadpoolctl import threadpool_limits

from v63.panel import ID, LANDMARK, load_panel
from .aft import FAMILIES, ScaleAFT, event_grid
from .benchmark import jobs
from .model import matrices, rank_mean, pairs, concordance

DEST = Path("artifacts/v64/full")


def refit(args):
    p, x, job, penalties, cached = args
    split, seed, fold, tr, te = job
    row = dict(split=split, seed=seed, fold=fold)
    with threadpool_limits(limits=1):
        X, G, Z, H = matrices(x.iloc[tr], x.iloc[te])
        t = p.PROGRESSDAY.to_numpy(float)-LANDMARK
        e = p.PROGRESS.to_numpy(float)
        grid, mass = event_grid(t[tr], e[tr])
        ij = pairs(t[te], e[te])
        heads = {}
        for fam in FAMILIES:
            single = ScaleAFT(fam, *penalties, False).fit(X, G, t[tr], e[tr])
            mix = ScaleAFT(fam, *penalties, True).fit(X, G, t[tr], e[tr], initial=single)
            ll = mix.log_likelihood(Z, H, t[te], e[te])
            row[f"ll_{fam}"] = ll.mean()
            row[f"min_ll_{fam}"] = ll.min()
            row[f"below_minus20_{fam}"] = (ll < -20).sum()
            heads[fam] = (1-mix.survival(Z, H, grid)) @ mass
        tree = rankdata(cached.tree)
        full = rankdata(tree + rank_mean(heads.values()))
        if not np.array_equal(full, rankdata(cached.v64)):
            raise ValueError("Cannot reconstruct the saved V64 hybrid")
        row["v64"] = concordance(ij, full)
        for omit in FAMILIES:
            reduced = rank_mean([a for name, a in heads.items() if name != omit])
            row[f"omit_{omit}"] = concordance(ij, tree+reduced)
        if seed and "v63_noqs" in cached:
            base = rankdata(cached.v63_noqs)
            row["rho"] = spearmanr(full, base).statistic
            row["v63_noqs"] = concordance(ij, base)
            row["blend20"] = concordance(ij, 4*base + full)
            row["blend50"] = concordance(ij, base + full)
    return row


def run():
    p, x, flags = load_panel("data/raw")
    keys = ["split", "seed", "fold"]
    rows = pd.concat([pd.read_csv(DEST/name) for name in ("folds.csv", "domain_holdouts.csv")])
    params = rows.set_index(keys)
    pred = pd.concat([pd.read_csv(DEST/name, dtype={ID: str}).set_index(ID)
                      for name in ("oof.csv", "domain_predictions.csv")]).groupby(keys)
    tasks = []
    for job in jobs(p, flags, True):
        key = job[:3]
        penalties = tuple(params.loc[key, ["ridge", "scale_ridge"]])
        cached = pred.get_group(key).loc[p.index[job[-1]]]
        tasks.append((p, x, job, penalties, cached))
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn")) as pool:
        out = pd.DataFrame(pool.map(refit, tasks))
    out.to_csv(DEST/"family_diagnostics.csv", index=False)
    print(out.groupby(out.seed.ne(0)).mean(numeric_only=True).T)


if __name__ == "__main__":
    run()
