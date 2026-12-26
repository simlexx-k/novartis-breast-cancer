"""Exploratory stability and patient bootstrap conditional on fixed OOF scores."""
import numpy as np
import pandas as pd

from .inference import COMPACT, COLUMNS, ID, weighted_ranks
from .search import KEYS, select


def report(p, blocks, chosen, scores, configs, dest, draws):
    names = ["reference", "registry", "compact", "blend_30", "selected"]
    by_split, rows, predictions, corr = {}, [], [], []
    for b in blocks:
        frame = pd.DataFrame({
            "reference": b.frame.reference, "registry": b.frame.registry,
            "compact": b.frame[COMPACT], "blend_30": b.frame.blend_30,
            "selected": weighted_ranks(b.frame, chosen.weights),
        })
        values = frame.to_numpy()
        a, z = values[b.i], values[b.j]
        credit = (a > z).astype(float) + .5 * (a == z)
        pos = p.index.get_indexer(frame.index)
        by_split.setdefault(b.key[0], []).append((pos[b.i], pos[b.j], credit))
        meta = dict(zip(KEYS, b.key))
        for window, mask in [("all", np.ones(len(b.i), bool)), ("early", b.early), ("late", ~b.early)]:
            if mask.any():
                rows.append(dict(**meta, window=window, pairs=int(mask.sum()),
                                 **dict(zip(names, credit[mask].mean(0)))))
        predictions.append(frame.assign(**meta))
        corr.append(b.ranks.corr(method="spearman").to_numpy())
    detail = pd.DataFrame(rows)
    detail.to_csv(dest/"folds.csv", index=False)
    pd.concat(predictions).to_csv(dest/"oof.csv", index_label=ID)
    pd.DataFrame(np.mean(corr, axis=0), index=COLUMNS, columns=COLUMNS).to_csv(dest/"correlations.csv")
    windows = detail.groupby(["split", "window"])[names].mean()
    windows.to_csv(dest/"windows.csv")
    all_folds = detail.loc[detail.window.eq("all")]
    summary = all_folds.groupby("split")[names].mean()
    summary.to_csv(dest/"summary.csv")
    stable = all_folds.groupby(["split","seed"])[names].mean()
    stable.to_csv(dest/"stability.csv")
    # Selection stability; same cohort appears under every seed. Not nested CV.
    original = scores.loc[scores.split.eq("original")]
    rows = []
    for seed in sorted(original.seed.unique()):
        cfg = select(original.loc[original.seed.ne(seed)], configs)
        hold = original.loc[original.seed.eq(seed) & original.candidate.eq(cfg.name), "cindex"]
        rows.append(dict(held_out_seed=seed, candidate=cfg.name, cindex=hold.mean()))
    pd.DataFrame(rows).to_csv(dest/"selection_stability.csv", index=False)
    if draws:
        bootstrap(p, by_split, names, draws).to_csv(dest/"paired.csv", index=False)
    return summary


def bootstrap(p, blocks, names, draws):
    # Same patient multiplicities in every fold, seed, and model.
    rng = np.random.default_rng(20020)
    counts = rng.multinomial(len(p), np.full(len(p), 1/len(p)), size=draws).astype(float)
    rows = []
    for split, group in blocks.items():
        total = np.zeros((draws, len(names)))
        observed = []
        for i, j, c in group:
            observed.append(c.mean(0))
            for start in range(0, draws, 64):
                mult = counts[start:start+64]
                w = mult[:, i] * mult[:, j]
                denom = w.sum(axis=1, keepdims=True)
                total[start:start+len(w)] += (w @ c) / np.where(denom > 0, denom, np.nan)
        total /= len(group)
        obs = np.asarray(observed)
        for k in range(len(names)-1):
            delta = total[:, -1] - total[:, k]
            valid = delta[np.isfinite(delta)]
            if not len(valid):
                raise ValueError("No valid bootstrap draws")
            lo, hi = np.quantile(valid, [.025, .975])
            diff = obs[:, -1] - obs[:, k]
            rows.append(dict(split=split, model="selected", baseline=names[k], gain=diff.mean(),
                             lower=lo, upper=hi, wins=int((diff>0).sum()), folds=len(group), draws=len(valid)))
    return pd.DataFrame(rows)
