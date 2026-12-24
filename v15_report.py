"""Matched fold estimates and patient-level bootstrap conditional on OOF scores."""
import numpy as np
import pandas as pd

from v14 import pairs
from v15 import MODELS


def credits(y, scores, models=MODELS):
    if not scores.index.equals(y.index) or not np.isfinite(scores[models].to_numpy()).all():
        raise ValueError("Invalid held-out scores")
    i, j = pairs(y)
    if not len(i):
        raise ValueError("No comparable pairs")
    r = scores[models].to_numpy()
    return i, j, (r[i] > r[j]).astype(float) + .5*(r[i] == r[j])


def groups(y, history, scores, models=MODELS):
    i, j, c = credits(y, scores, models)
    days = y.PROGRESSDAY.to_numpy()[i]
    n = history.loc[y.index, "episodes"].to_numpy().clip(max=3)
    sites = history.loc[y.index, "sites"].to_numpy()
    masks = dict(all=days > 99, early=days <= 280, middle=(days > 280) & (days <= 465),
                 late=days > 465, mixed_coverage=n[i] != n[j],
                 high_sites=(sites[i]>=3) & (sites[j]>=3),
                 low_sites=(sites[i]<3) & (sites[j]<3))
    for k, name in enumerate(["none", "one", "two", "three_plus"]):
        masks[name] = (n[i] == k) & (n[j] == k)
    for name, mask in masks.items():
        if mask.any():
            yield dict(group=name, pairs=int(mask.sum()), **dict(zip(models, c[mask].mean(0))))


def bootstrap(p, blocks, draws=2000, models=MODELS):
    # One multiplicity vector per draw shared by every seed, fold and model.
    rng = np.random.default_rng(15015)
    counts = rng.multinomial(len(p), np.full(len(p), 1/len(p)), size=draws).astype(np.float64)
    total = np.zeros((draws, len(models)))
    observed = []
    for frame in blocks:
        y = p.loc[frame.index]
        i, j, credit = credits(y, frame, models)
        observed.append(credit.mean(0))
        pos = p.index.get_indexer(frame.index)
        for start in range(0, draws, 64):
            batch = counts[start:start+64]
            w = batch[:, pos[i]] * batch[:, pos[j]]
            denom = w.sum(axis=1, keepdims=True)
            total[start:start+len(batch)] += (w @ credit) / np.where(denom, denom, np.nan)
    total /= len(observed)
    observed = np.array(observed)
    rows = []
    for k, name in enumerate(models[1:], 1):
        for b in range(min(k, 2)):
            delta = total[:, k] - total[:, b]
            valid = delta[np.isfinite(delta)]
            if not len(valid):
                raise ValueError("No valid bootstrap draws")
            lo, hi = np.quantile(valid, [.025, .975])
            diff = observed[:, k] - observed[:, b]
            rows.append(dict(model=name, baseline=models[b], gain=diff.mean(), lower=lo,
                             upper=hi, wins=int((diff>0).sum()), folds=len(diff), draws=len(valid)))
    return pd.DataFrame(rows)
