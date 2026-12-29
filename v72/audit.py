"""Paired registry audit. All labels are from the competition training split."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from v63.panel import ID, load_panel
from v64.model import pairs, concordance
from v70 import source as S
from v71.ranking import registry_teacher, v71_rank
from .fit import DEST, SIZE, partition


def paired(votes):
    n = len(votes["M"])
    if any(np.shape(v) != (n,) or not np.isfinite(v).all() for v in votes.values()):
        raise ValueError("Invalid vote array")
    stages, z, _, _ = S.public_stages(votes, "registry", None, range(n), None)
    a = S.day99_final(stages, z, "registry")
    b = v71_rank(a, votes, "registry")
    return a, b


def public_masks(n, size, draws, seed):
    """Uniform sampling without replacement within the registry stratum."""
    if not 1 < size < n - 1:
        raise ValueError("Both sides need at least two patients")
    rng = np.random.default_rng(seed)
    keep = np.zeros((draws, n), dtype=float)
    for row in keep:
        row[rng.choice(n, size, replace=False)] = 1.
    return keep


def split_scores(ij, keep, predictions):
    """Compute both subsets' pair scores without refitting or reranking.

    For a pair credit matrix Q and selected indicator w, the complement
    gets sum(Q) - w'(Q + Q')1 + w'Qw. Cross-subset pairs never count.
    """
    i, j = ij
    n = keep.shape[1]
    def sum_pairs(credit):
        mat = np.zeros((n, n))
        mat[i, j] = credit
        pub = ((keep @ mat)*keep).sum(axis=1)
        rest = mat.sum() - keep @ (mat.sum(0) + mat.sum(1)) + pub
        return np.column_stack([pub, rest])
    den = sum_pairs(1.)
    if np.any(den <= 0):
        raise ValueError("Empty comparable set")
    scores = []
    for risk in predictions:
        if np.shape(risk) != (n,) or not np.isfinite(risk).all():
            raise ValueError("Expected one finite score per patient")
        d = risk[i] - risk[j]
        scores.append(sum_pairs((d > 0) + .5*(d == 0)) / den)
    return np.stack(scores, axis=0)


def summarize(values, phase=None):
    a, b = values
    diff = b - a
    pub, private = diff.T
    low, high = np.quantile(pub, [.025, .975])
    neg = pub < 0
    # Conditional illustration. Assume a uniformly random rounding phase
    # within the original combined score bin and exactly fixed trial C.
    if phase is None:
        ticks = -pub / .02
        p_minus_one = np.maximum(0., 1. - np.abs(ticks - 1.))
    else:
        # The selection experiment must reuse its original rounding phase.
        shown = np.rint((.5 * values[:, :, 0] + phase) * 100)
        p_minus_one = (shown[1] - shown[0]) == -1
    return dict(draws=len(pub), public_mean=pub.mean(), public_low=low, public_high=high,
                public_loss=neg.mean(), minus_one=p_minus_one.mean(),
                private_mean=private.mean(), private_loss=(private < 0).mean(),
                private_gain_given_public_loss=(private[neg] > 0).mean() if neg.any() else np.nan)


def analyze(y, votes, keep):
    ij = pairs(y.PROGRESSDAY.to_numpy(), y.PROGRESS.to_numpy())
    a, b = paired(votes)
    i, j = ij
    u, v = np.triu_indices(len(y), 1)
    def change(i, j):
        return .5 * (np.sign(b[i]-b[j]) - np.sign(a[i]-a[j]))
    credit = change(i, j)
    scores = split_scores(ij, keep, [a, b])
    row = dict(n=len(a), public_n=int(keep[0].sum()), pairs=len(i), v70=concordance(ij, a),
               v71=concordance(ij, b), uncapped=concordance(ij, registry_teacher(votes)),
               delta=credit.mean(), changed=(change(u, v) != 0).mean(),
               comparable_changed=(credit != 0).mean(), gain=credit.clip(0).mean(),
               loss=(-credit).clip(0).mean(), **summarize(scores))
    return row, scores


def historical(draws):
    """Measure the effect of averaging across the earlier repeated folds."""
    base, _, _ = load_panel("data/raw")
    rows, scores = [], []
    for seed in (8101, 9203, 10301):
        old = seed != 10301
        root = Path("artifacts/v70/screen_a") if old else Path("artifacts/v71/check_b")
        split = "registry_a" if old else "registry_b"
        table = pd.read_csv(root / "folds.csv").set_index(["split", "seed", "fold"])
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        for fold, (_, test) in enumerate(cv.split(base, base.PROGRESS), 1):
            key = (split, seed, fold)
            stem = f"{split}_{seed}_{fold}.csv"
            path = root / "parts" / ("quick_" + stem)
            if old and not path.exists():
                path = root / "parts" / stem
            df = pd.read_csv(path, dtype={ID: str}).set_index(ID)
            if (not df.index.is_unique or set(df.index) != set(base.index[test])
                    or not df[["split", "seed", "fold"]].eq(list(key)).all().all()):
                raise ValueError("Fold membership mismatch")
            y = base.loc[df.index, S.TARGETS]
            if not np.array_equal(y.to_numpy(), df[["t","e"]].to_numpy()):
                raise ValueError("Outcome mismatch")
            votes = {k[5:]: df[k].to_numpy() for k in df if k.startswith("vote_")}
            if "P" in votes or table.loc[key, "tabpfn"]:
                raise ValueError("Expected historical quick model without P")
            a, _ = paired(votes)
            np.testing.assert_allclose(a, df.stage_final, atol=1e-12, rtol=0)
            keep = public_masks(len(y), round(.35*len(y)), draws, 100*seed + fold)
            row, sample = analyze(y, votes, keep)
            if abs(row["v70"] - table.loc[key, "stage_final"]) > 1e-10:
                raise ValueError("Historical V70 score mismatch")
            rows.append(dict(seed=seed, fold=fold, **row))
            scores.append(sample)
    return pd.DataFrame(rows), np.concatenate(scores, axis=1)


def read_votes(path, ids):
    frame = pd.read_csv(path, dtype={ID: str}).set_index(ID)
    if (not frame.index.is_unique or set(frame.index) != set(ids)
            or not np.isfinite(frame.to_numpy()).all()):
        raise ValueError(f"Invalid predictions in {path}")
    return {c: frame.loc[ids, c].to_numpy() for c in frame}


def diagnostic_groups(y, flags, votes):
    """Compare outcomes within prespecified recording and follow-up strata."""
    a, b = paired(votes)
    t, e = y.PROGRESSDAY.to_numpy(), y.PROGRESS.to_numpy()
    def score(name, t, e, a, b):
        ij = pairs(t, e)
        c, d = concordance(ij, a), concordance(ij, b)
        return dict(group=name, patients=len(t), pairs=len(ij[0]), v70=c, v71=d, delta=d-c)
    groups = [score("all", t, e, a, b)]
    for flag in ("monitored", "therapy2", "surveys"):
        for value in (0, 1):
            idx = flags[flag].eq(value).to_numpy()
            groups.append(score(f"{flag}={value}", t[idx], e[idx], a[idx], b[idx]))
    for days in (180, 365, 730, 1095):
        cutoff = 99 + days
        # Keep comparisons involving earlier events only. Do not manufacture
        # equal-time event/censor pairs by rounding later follow-up down.
        ij = pairs(t, e)
        mask = t[ij[0]] <= cutoff
        early = tuple(x[mask] for x in ij)
        c, d = concordance(early, a), concordance(early, b)
        groups.append(dict(group=f"event_by_{days}", patients=len(y), pairs=mask.sum(),
                           v70=c, v71=d, delta=d-c))
    return pd.DataFrame(groups)


def sampling_stress(y, flags, votes, draws):
    """Keep rankings fixed. Vary scored sample size or the patient mix."""
    ij = pairs(y.PROGRESSDAY.to_numpy(), y.PROGRESS.to_numpy())
    risks = paired(votes)
    n = len(y)
    size = round(.35*n)
    rows = []
    for k in (80, size):
        keep = public_masks(n, k, draws, 7202)
        rows.append(dict(setting=f"uniform_{k}", n=k,
                         **summarize(split_scores(ij, keep, risks))))
    # The first k arrival times in independent exponential races sample
    # without replacement. Triple a group's draw rate, keeping others at 1.
    times = np.random.default_rng(7203).exponential(size=(draws, n))
    for name in ("monitored", "surveys", "therapy2"):
        for value in (0, 1):
            group = flags[name].eq(value).to_numpy()
            arrival = times / np.where(group, 3., 1.)
            idx = np.argpartition(arrival, size-1, axis=1)[:, :size]
            keep = np.zeros_like(times)
            np.put_along_axis(keep, idx, 1., axis=1)
            rows.append(dict(setting=f"{name}={value}", n=size,
                             original_share=group.mean(), selected_share=group[idx].mean(),
                             **summarize(split_scores(ij, keep, risks))))
    return pd.DataFrame(rows)


def other_draw_control(delta, winner):
    """Evaluate each draw using the winners of all other draws, with multiplicity."""
    count, draws = delta.shape
    if draws < 2:
        raise ValueError("The control requires at least two draws")
    weights = np.bincount(winner, minlength=count)[:, None] - (
        np.arange(count)[:, None] == winner[None, :])
    total = draws * (draws - 1)
    return dict(control_loss=(weights * (delta < 0)).sum() / total,
                control_mean=(weights * delta).sum() / total)


def selection(y, votes, keep, candidates=32):
    """Local simulation of choosing among alternative signed linear blends.

    Perturb the anchor in prechosen vote directions with no outcome input.
    Treat each random 35% subset as a model-selection set, then score the
    *same* selected model and its V71 correction on the disjoint remainder.
    This is a hypothetical stress test, not a reconstruction of V70 tuning.
    """
    a, b = paired(votes)
    ij = pairs(y.PROGRESSDAY.to_numpy(), y.PROGRESS.to_numpy())
    basis = ["blend", "M", "Study model", "Free time", "Y", "K", "W", "F", "V1", "C"]
    z = np.column_stack([S.scores_of(votes[name]) for name in basis])
    rng = np.random.default_rng(7204)
    acc = [split_scores(ij, keep, [a, b])]
    for _ in range(candidates-1):
        direction = rng.normal(size=z.shape[1])
        direction -= direction.mean()
        perturb = z @ direction
        if perturb.std() < 1e-10:
            raise ValueError("Degenerate contrast")
        alt = rankdata(S.scores_of(a) + .25 * perturb / perturb.std()) / len(y)
        acc.append(split_scores(ij, keep, [alt, v71_rank(alt, votes, "registry")]))
    scores = np.stack(acc)
    rows = []
    phase = rng.uniform(0, .01, len(keep))
    for count in (1, 4, 16, 32):
        if count > candidates:
            continue
        pool = scores[:count]
        delta = pool[:, 1, :, 0] - pool[:, 0, :, 0]
        for precision in ("rounded", "exact"):
            observed = pool[:, 0, :, 0]
            if precision == "rounded":
                observed = np.round(.5*observed + phase, 2)
            winner = observed.argmax(axis=0)
            # Break ties by the first model, with the original anchor first.
            selected = pool[winner, :, np.arange(len(keep)), :].transpose(1, 0, 2)
            rows.append(dict(count=count, precision=precision, original_wins=(winner==0).mean(),
                             selected_public=selected[0,:,0].mean(),
                             selected_private=selected[0,:,1].mean(),
                             **other_draw_control(delta, winner),
                             **summarize(selected, phase=phase if precision == "rounded" else None)))
    return pd.DataFrame(rows)


def audit(draws=4000, history_only=False, holdout_only=False):
    DEST.mkdir(exist_ok=True, parents=True)
    if not holdout_only:
        folds, single = historical(draws)
        folds.to_csv(DEST / "historical.csv", index=False)
        print("One historical fold at a time", summarize(single), flush=True)
    if history_only:
        return
    _, _, query, _, y = partition()
    ids = pd.Index(query[ID])
    _, _, flags = load_panel("data/raw")
    keep = public_masks(SIZE, round(.35*SIZE), draws, 7202)
    pfn = read_votes(DEST/"pfn.csv", ids)
    if set(pfn) != {"P"}:
        raise ValueError("Missing TabPFN vote")
    rows = []
    for mode in ("quick", "full"):
        shared = read_votes(DEST / f"{mode}.csv", ids)
        if "P" in shared:
            raise ValueError("Expected independent P vote")
        for use_p in (False, True):
            votes = {**shared, **pfn} if use_p else shared
            row, _ = analyze(y, votes, keep)
            rows.append(dict(mode=mode, tabpfn=use_p, **row))
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False), flush=True)
    table.to_csv(DEST / "factorial.csv", index=False)
    groups = diagnostic_groups(y, flags.loc[ids], votes)
    print(groups.round(6).to_string(index=False), flush=True)
    groups.to_csv(DEST / "groups.csv", index=False)
    mix = sampling_stress(y, flags.loc[ids], votes, draws)
    print(mix.round(6).to_string(index=False), flush=True)
    mix.to_csv(DEST / "sampling.csv", index=False)
    stress = selection(y, votes, keep)
    print(stress.round(6).to_string(index=False), flush=True)
    stress.to_csv(DEST / "selection.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--history-only", action="store_true")
    scope.add_argument("--holdout-only", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        audit(history_only=args.history_only, holdout_only=args.holdout_only)
