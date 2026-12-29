"""Run paired validation on V63 splits. All fits use registry training data only."""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from v63.panel import ID, LABELS, LANDMARK, load_panel
from .model import predict, concordance, pairs

SEEDS = {"registry_a": (8101, 9203), "registry_b": (10301, 11411),
         "fresh_a": (49157, 50177), "fresh_b": (51193, 52201)}
REF = Path("artifacts/v63/full")


def jobs(p, flags, full):
    for split, seeds in SEEDS.items():
        for seed in seeds:
            cv = StratifiedKFold(5, shuffle=True, random_state=seed)
            for fold, (fit, val) in enumerate(cv.split(p, p.PROGRESS), 1):
                yield split, seed, fold, fit, val
                if not full:
                    return
    for name in flags:
        for v in (0, 1):
            mask = flags[name].to_numpy() == v
            yield f"{name}={v}", 0, 0, np.flatnonzero(~mask), np.flatnonzero(mask)


def evaluate(args):
    p, x, job = args
    split, seed, fold, tr, te = job
    with threadpool_limits(limits=1):
        scores, info, (models, z, h) = predict(x.iloc[tr], p.iloc[tr][LABELS],
                                              x.iloc[te], p.iloc[te].STUDYTYPE, controls=True)
        held = p.iloc[te]
        t = held.PROGRESSDAY.to_numpy(float)-LANDMARK
        e = held.PROGRESS.to_numpy(float)
        ij = pairs(t, e)
        row = dict(split=split, seed=seed, fold=fold, fit_n=len(tr), target_n=len(te),
                   pairs=len(ij[0]), **info)
        for col in scores:
            row[col] = concordance(ij, scores[col])
        for name in ("single", "mix", "fixed"):
            ll = [group[name].log_likelihood(z, h, t, e).mean() for group in models.values()]
            row[f"ll_{name}"] = np.mean(ll)
        if not np.isfinite(list(row.values())[1:]).all():
            raise ValueError(f"Nonfinite metrics for {split}")
    return row, scores.assign(split=split, seed=seed, fold=fold)


def add_reference(oof, folds, domains, p):
    """Check fold identities and recompute V63 scores before reporting differences."""
    if not (REF/"oof.csv").exists():
        return
    keys = [ID, "split", "seed", "fold"]
    old = pd.read_csv(REF/"oof.csv", dtype={ID: str}).set_index(keys)
    expected = pd.read_csv(REF/"folds.csv").set_index(keys[1:])
    new = oof.reset_index().set_index(keys)
    if not old.index.is_unique or not new.index.is_unique or not new.index.isin(old.index).all():
        raise ValueError("V63 fold membership mismatch")
    oof["v63_noqs"] = old.v63_noqs.reindex(new.index).to_numpy()
    for idx, row in folds.iterrows():
        key = tuple(row[k] for k in keys[1:])
        ref = expected.loc[key]
        sub = oof[(oof.seed == row.seed) & (oof.fold == row.fold)]
        y = p.loc[sub.index]
        ij = pairs(y.PROGRESSDAY.to_numpy(), y.PROGRESS.to_numpy())
        score = concordance(ij, sub.v63_noqs)
        if len(sub) != ref.target_n or len(ij[0]) != ref.pairs or abs(score-ref.v63_noqs) > 1e-10:
            raise ValueError("V63 score mismatch")
        folds.loc[idx, "v63_noqs"] = score
    if len(domains):
        old_dom = pd.read_csv(REF/"domain_holdouts.csv").set_index("domain").loc[domains.split]
        if not np.array_equal(domains[["fit_n","target_n","pairs"]].values,
                              old_dom[["fit_n","target_n","pairs"]].values):
            raise ValueError("V63 domain split mismatch")
        domains["v63_noqs"] = old_dom.v63_noqs.to_numpy()


def paired(oof, p, draws):
    """Conditional patient bootstrap. Reuse each patient's count across all splits."""
    refs = [c for c in ("v63_noqs", "no_scale", "no_mixture", "no_trend") if c in oof]
    rng = np.random.default_rng(64002)
    counts = rng.multinomial(len(p), np.full(len(p), 1/len(p)), size=draws).astype(float)
    delta = np.zeros((draws, len(refs)))
    points = []
    for _, sub in oof.groupby(["seed", "fold"]):
        y = p.loc[sub.index]
        i, j = pairs(y.PROGRESSDAY.to_numpy(), y.PROGRESS.to_numpy())
        def credit(c):
            a = sub[c].to_numpy()
            return (a[i] > a[j]) + .5*(a[i] == a[j])
        diff = credit("v64")[:, None] - np.column_stack([credit(c) for c in refs])
        points.append(diff.mean(0))
        # Dense quadratic forms avoid materializing draws x pairs arrays.
        matrices = np.zeros((1+len(refs), len(sub), len(sub)))
        matrices[0, i, j] = 1
        matrices[1:, i, j] = diff.T
        w = np.ascontiguousarray(counts[:, p.index.get_indexer(sub.index)])
        totals = np.array([((w @ a)*w).sum(1) for a in matrices])
        delta += (totals[1:]/totals[0]).T
    delta /= len(points)
    lo, hi = np.quantile(delta, [.025, .975], axis=0)
    return pd.DataFrame(dict(reference=refs, gain=np.mean(points, axis=0), lo=lo, hi=hi,
                             wins=(np.array(points)>0).sum(0), folds=len(points)))


def run(full, workers, draws, dest):
    start = perf_counter()
    p, x, flags = load_panel("data/raw", "train")
    todo = list(jobs(p, flags, full))
    rows, predictions = [], []
    dest.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for row, pred in pool.map(evaluate, ((p, x, job) for job in todo)):
            rows.append(row)
            predictions.append(pred)
            print(f"{len(rows)}/{len(todo)} {row['split']} {row['seed']} {row['fold']} "
                  f"v64={row['v64']:.5f} ({perf_counter()-start:.1f}s)", flush=True)
    folds = pd.DataFrame([r for r in rows if r["seed"]])
    domains = pd.DataFrame([r for r in rows if not r["seed"]])
    oof = pd.concat([r for r in predictions if r.seed.iloc[0]])
    add_reference(oof, folds, domains, p)
    folds.to_csv(dest/"folds.csv", index=False)
    oof.to_csv(dest/"oof.csv")
    summary = folds.groupby("split", sort=False).mean().loc[:, "v64":]
    if full:
        domains.to_csv(dest/"domain_holdouts.csv", index=False)
        pd.concat([r for r in predictions if not r.seed.iloc[0]]).to_csv(dest/"domain_predictions.csv")
        summary.loc["domains"] = domains.loc[:, "v64":].mean()
        with threadpool_limits(limits=1):
            comparisons = paired(oof, p, draws)
        comparisons.to_csv(dest/"paired.csv", index=False)
        print(comparisons.to_string(index=False))
    summary.to_csv(dest/"summary.csv")
    print(summary.round(6).to_string())
    config = dict(folds=len(folds), domains=len(domains), draws=draws if full else 0,
                  seconds=round(perf_counter()-start, 2))
    (dest/"run.json").write_text(json.dumps(config, indent=2)+"\n")
