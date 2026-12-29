"""One recipe for evaluation and offline inference."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from v63.inference import CLIN_BASE, GATE_NO_QS
from v63.panel import FitFoldScaler, MEAS_NO_QS, LANDMARK
from .aft import ScaleAFT, FAMILIES, event_grid
from .trees import tree_risk

PANEL = CLIN_BASE + MEAS_NO_QS
TREE_SEEDS = (64, 164, 264)
PENALTIES = ((.45, 6.), (.45, 1.), (.12, 6.), (.12, 1.), (1.5, 6.), (1.5, 1.))


def pairs(t, e):
    event = np.flatnonzero(e)
    diff = t[None, :] - t[event, None]
    i, j = np.where((diff > 0) | ((diff == 0) & (e[None, :] == 0)))
    if not len(i):
        raise ValueError("No comparable pairs")
    return event[i], j


def concordance(ij, pred):
    i, j = ij
    d = np.asarray(pred)[i] - np.asarray(pred)[j]
    return np.mean((d > 0) + .5*(d == 0))


def matrices(train, target):
    scaler = FitFoldScaler(PANEL, add_miss_flags=False).fit(train)
    x, z = scaler.transform(train), scaler.transform(target)
    gate = np.isin(scaler.state_["out_cols"], GATE_NO_QS)
    return x, x[:, gate], z, z[:, gate]


def tune(train, t, e):
    """Choose shared penalties with a low-cost one-component lognormal proxy."""
    cv = StratifiedKFold(3, shuffle=True, random_state=64001)
    scores = np.zeros(len(PENALTIES))
    for fit, val in cv.split(train, e):
        x, g, z, h = matrices(train.iloc[fit], train.iloc[val])
        grid, mass = event_grid(t[fit], e[fit])
        ij = pairs(t[val], e[val])
        for j, (ridge, scale) in enumerate(PENALTIES):
            model = ScaleAFT("lognormal", ridge, scale, False).fit(x, g, t[fit], e[fit])
            scores[j] += concordance(ij, (1-model.survival(z, h, grid)) @ mass)
    return PENALTIES[scores.argmax()]


def rank_mean(heads):
    return rankdata(np.mean([rankdata(h) for h in heads], axis=0), method="average")


def combine(heads, study, controls=False):
    if (not heads.index.equals(study.index) or not study.index.is_unique or study.index.hasnans
            or not study.isin([1, 2]).all() or not np.isfinite(heads.to_numpy()).all()):
        raise ValueError("Invalid predictions or cohort alignment")
    blocks = []
    for _, part in heads.groupby(study):
        def block(name, count):
            return rank_mean([part[f"{name}_{k}"] for k in range(count)])
        def blend(a, b):
            # Integer or half-integer ranks preserve exact ties.
            return rankdata(a + b)
        mix = block("mix", len(FAMILIES))
        tree = block("tree", len(TREE_SEEDS))
        result = {"v64": blend(mix, tree)}
        if controls:
            fixed = block("fixed", len(FAMILIES))
            single = block("single", len(FAMILIES))
            flat = block("flat", len(TREE_SEEDS))
            result.update(mix=mix, tree=tree, single=single, fixed=fixed, flat=flat,
                          no_scale=blend(fixed, tree), no_mixture=blend(single, tree),
                          no_trend=blend(mix, flat))
        blocks.append((pd.DataFrame(result, index=part.index)-.5)/len(part))
    return pd.concat(blocks).loc[heads.index]


def predict(train, labels, target, study, *, controls=False):
    if (not train.index.equals(labels.index) or not train.index.is_unique
            or not train.index.intersection(target.index).empty
            or not labels.PROGRESS.isin([0, 1]).all() or not labels.PROGRESSDAY.gt(LANDMARK).all()):
        raise ValueError("Invalid training labels or overlapping patients")
    t = labels.PROGRESSDAY.to_numpy(float) - LANDMARK
    e = labels.PROGRESS.to_numpy(float)
    grid, mass = event_grid(t, e)
    fitted, heads = {}, {}
    with threadpool_limits(limits=1):
        ridge, scale = tune(train, t, e)
        x, g, z, h = matrices(train, target)
        for k, fam in enumerate(FAMILIES):
            single = ScaleAFT(fam, ridge, scale, False).fit(x, g, t, e)
            mix = ScaleAFT(fam, ridge, scale, True).fit(x, g, t, e, initial=single)
            group = {"mix": mix}
            if controls:
                base = ScaleAFT(fam, ridge, None, False).fit(x, g, t, e)
                group.update(single=single, fixed=ScaleAFT(fam, ridge, None, True).fit(
                    x, g, t, e, initial=base))
                fitted[fam] = group
            for name, model in group.items():
                heads[f"{name}_{k}"] = (1-model.survival(z, h, grid)) @ mass
        for k, seed in enumerate(TREE_SEEDS):
            heads[f"tree_{k}"] = tree_risk(x, z, t, e, (grid, mass), seed=seed)
            if controls:
                heads[f"flat_{k}"] = tree_risk(x, z, t, e, (grid, mass), seed=seed, varying=False)
    scores = combine(pd.DataFrame(heads, index=target.index), study, controls)
    return scores, dict(ridge=ridge, scale_ridge=scale), (fitted, z, h)
