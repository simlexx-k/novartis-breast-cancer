"""Audit exact V70 quick folds, registry corrections and a separate V46 proxy."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from v20.inference import COMPACT, weighted_ranks
from v63.__main__ import _build_cache_index, V46_FULL_DIR
from v63.panel import ID, load_panel
from v64.model import pairs, concordance
from v66.frontier import cached
from v70 import source
from .ranking import registry_teacher, restricted_rank, v71_rank

DEST = Path("artifacts/v71")
SCREEN = Path("artifacts/v70/screen_a")
KEYS = ["split", "seed", "fold"]


def compare(y, anchor, votes, control):
    ij = pairs(y.PROGRESSDAY.to_numpy(), y.PROGRESS.to_numpy())
    i, j = ij
    teacher = registry_teacher(votes)
    primary = v71_rank(anchor, votes, "registry")
    predictions = dict(anchor=anchor, compact=votes["Study model"], broad=votes["M"],
                       teacher=teacher, conservative=restricted_rank(anchor, teacher, .04),
                       primary=primary, v20=control)
    scores = {k: concordance(ij, x) for k, x in predictions.items()}
    def order(s, u, v):
        return np.sign(s[u]-s[v])
    u, v = np.triu_indices(len(y), 1)
    changed = order(anchor, u, v) != order(primary, u, v)
    delta = .5 * (order(primary, i, j) - order(anchor, i, j))
    scores.update(n=len(y), pairs=len(i), turnover=changed.mean(),
                  gained=delta.clip(0).mean(), lost=(-delta).clip(0).mean())
    return scores, predictions


def v46_components(row, held, indexes):
    a, b = indexes
    broad = cached(a[row.registry_sha256], row.registry_sha256, held, "registry")
    compact = cached(b[row.reference_sha256], row.reference_sha256, held, "Compact_IPCW_P")
    ref = cached(b[row.reference_sha256], row.reference_sha256, held, "reference")
    inputs = pd.DataFrame({"registry": broad, COMPACT: compact})
    v20 = weighted_ranks(inputs, {"registry": .46, COMPACT: .54})
    return (ref.to_numpy(), {"M": broad.to_numpy(), "Study model": compact.to_numpy()},
            v20.to_numpy())


def proxy(p, flags):
    indexes = (_build_cache_index("registry"), _build_cache_index("reference"))
    results, v20 = [], {}
    for domain in (False, True):
        rows = pd.read_csv(V46_FULL_DIR / ("domain_holdouts.csv" if domain else "folds.csv"))
        for row in rows.itertuples():
            if domain:
                name, value = row.domain.split("=")
                held = p.index[flags[name].eq(int(value))]
                key = row.domain
            else:
                cv = StratifiedKFold(5, shuffle=True, random_state=row.seed)
                held = p.index[list(cv.split(p, p.PROGRESS))[row.fold-1][1]]
                key = row.split, row.seed, row.fold
            anchor, votes, control = v46_components(row, held, indexes)
            scores, _ = compare(p.loc[held], anchor, votes, control)
            if (abs(scores["anchor"] - row.v27_registry) > 1e-10 or
                    abs(scores["v20"] - row.v20) > 1e-10 or scores["pairs"] != row.pairs):
                raise ValueError("V46 score mismatch")
            if not domain:
                v20[key] = pd.Series(control, index=held)
            results.append(dict(group="exclusion" if domain else "fold", key=str(key), **scores))
    frame = pd.DataFrame(results)
    if len(v20) != 20 or len(frame) != 26:
        raise ValueError("Incomplete V46 proxy grid")
    return frame, v20


def anchor_from_votes(votes, n):
    stages, z, _, _ = source.public_stages(votes, "registry", None, range(n), None)
    return source.day99_final(stages, z, "registry")


def replay(p, v20, path=SCREEN, *, check=False):
    if check:
        expected = {("registry_b", 10301, f) for f in range(1, 6)}
    else:
        expected = {("registry_a", s, f) for s in (8101, 9203) for f in range(1, 6)}
    run = json.loads((path / "run.json").read_text())
    if run["quick"] is not True or run["folds"] != len(expected):
        raise ValueError("Unexpected V70 evaluation mode or fold count")
    folds = pd.read_csv(path / "folds.csv").set_index(KEYS)
    if not folds.index.is_unique or set(folds.index) != expected or folds.tabpfn.ne(0).any():
        raise ValueError("Unexpected V70 screen or PFN configuration")
    rows, blocks = [], []
    prefix = "quick_" if check or any((path / "parts").glob("quick_*.csv")) else ""
    for key in sorted(expected):
        stem = prefix + "_".join(map(str, key))
        block = pd.read_csv(path / "parts" / (stem + ".csv"), dtype={ID: str}).set_index(ID)
        if (not block.index.is_unique or set(block.index) != set(v20[key].index)
                or not block[KEYS].eq(list(key)).all().all()):
            raise ValueError("V70 split membership mismatch")
        y = p.loc[block.index]
        if not np.array_equal(block[["t", "e"]], y[["PROGRESSDAY", "PROGRESS"]]):
            raise ValueError("Held-out label mismatch")
        votes = {c[5:]: block[c].to_numpy() for c in block if c.startswith("vote_")}
        if "P" in votes or not np.isfinite(np.stack(list(votes.values()))).all():
            raise ValueError("Unexpected V70 vote matrix")
        anchor = anchor_from_votes(votes, len(block))
        np.testing.assert_allclose(anchor, block.stage_final, atol=1e-12, rtol=0)
        scores, pred = compare(y, anchor, votes, v20[key].loc[block.index].to_numpy())
        ref = folds.loc[key]
        if abs(scores["anchor"] - ref.stage_final) > 1e-10 or scores["pairs"] != ref.pairs:
            raise ValueError("V70 score mismatch")
        # Substitute existing votes in the missing P slot to test sensitivity.
        # These are counterfactual weights, never treated as PFN predictions.
        for alt in ("W", "M", "C", "Study model"):
            shifted = anchor_from_votes({**votes, "P": votes[alt]}, len(block))
            stress, _ = compare(y, shifted, votes, pred["v20"])
            scores["delta_P_as_"+alt] = stress["primary"] - stress["anchor"]
        rows.append(dict(zip(KEYS, key), **scores))
        blocks.append((p.index.get_indexer(y.index), pairs(block.t.to_numpy(), block.e.to_numpy()), pred))
    return pd.DataFrame(rows), blocks


def uncertainty(n, blocks, draws=2000):
    """All occurrences of a patient get the same bootstrap or subsample weight."""
    rng = np.random.default_rng(7102)
    boot = rng.multinomial(n, np.full(n, 1/n), size=draws)
    subsample = np.zeros((draws, n))
    for row in subsample:
        row[rng.choice(n, round(.35*n), replace=False)] = 1
    weights = np.vstack([boot, subsample])
    results = []
    for idx, (i, j), pred in blocks:
        w = np.ascontiguousarray(weights[:, idx])
        def credit(name):
            d = pred[name][i] - pred[name][j]
            return (d > 0) + .5*(d == 0)
        def total(values):
            mat = np.zeros((len(idx), len(idx)))
            mat[i, j] = values
            return ((w @ mat)*w).sum(1)
        denom = total(1.)
        if np.any(denom == 0):
            raise ValueError("No comparable pairs in resample")
        results.append([total(credit("primary") - credit(name))/denom
                        for name in ("anchor", "v20", "teacher")])
    values = np.array(results).mean(axis=0)
    rows = []
    for name, x in zip(("anchor", "v20", "teacher"), values):
        for kind, d in (("bootstrap", x[:draws]), ("subset35", x[draws:])):
            lo, hi = np.quantile(d, [.025, .975])
            rows.append(dict(reference=name, kind=kind, draws=draws, low=lo, high=hi,
                             share_positive=(d > 0).mean()))
    return pd.DataFrame(rows)


def run():
    DEST.mkdir(parents=True, exist_ok=True)
    p, _, flags = load_panel("data/raw")
    with threadpool_limits(limits=1):
        other, v20 = proxy(p, flags)
        table, blocks = replay(p, v20)
        intervals = uncertainty(len(p), blocks)
        if (DEST / "check_b" / "run.json").is_file():
            check, check_blocks = replay(p, v20, DEST / "check_b", check=True)
            check.to_csv(DEST / "check_b_scores.csv", index=False)
            uncertainty(len(p), check_blocks).to_csv(DEST / "check_b_intervals.csv", index=False)
            print("Separate registry_b check")
            print(check[["anchor", "primary", "teacher", "v20"]].to_string(index=False))
            print(check.mean(numeric_only=True).round(6).to_string())
    for name, frame in (("registry",table), ("proxy",other), ("intervals",intervals)):
        frame.to_csv(DEST / f"{name}.csv", index=False)
    for name, group in [("registry", table), *other.groupby("group")]:
        delta = group.primary - group.anchor
        print(name, len(group), "wins", (delta > 0).sum(), "worst", delta.min())
        print(group.mean(numeric_only=True).round(6).to_string())
    print(intervals.to_string(index=False))


if __name__ == "__main__":
    run()
