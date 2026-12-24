"""Day-99 treatment trajectories and cross-fitted pairwise risk corrections."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

from features import ID

CONTROL = ["episodes", "last_duration", "recency", "signals", "sites"]
SEQUENCE = ["log_ratio", "acceleration", "gap", "class_change", "repeat_signal",
            "signal_interval", "ratio_sites"]


def trajectory(med, sites):
    if not sites.index.is_unique or not med[ID].isin(sites.index).all():
        raise ValueError("Unmatched medication history")
    dates = ["PTMEDSTARTDAY", "PTMEDENDDAY"]
    if med[dates].gt(99).any().any():
        raise ValueError("Medication after day 99")
    valid = med.dropna(subset=dates).sort_values(dates)
    valid = valid.loc[valid.PTMEDENDDAY >= valid.PTMEDSTARTDAY]
    out = pd.DataFrame(np.nan, index=sites.index, columns=CONTROL + SEQUENCE)
    out["sites"] = sites
    out["episodes"] = 0.
    for pid, rows in valid.groupby(ID):
        episodes = []
        for r in rows.itertuples():
            start, end = r.PTMEDSTARTDAY, r.PTMEDENDDAY
            if not episodes or start > episodes[-1]["end"]:
                episodes.append(dict(start=start, end=end, classes=set(), signals=[]))
            ep = episodes[-1]
            ep["end"] = max(ep["end"], end)
            if pd.notna(r.PTMEDNAM):
                ep["classes"].add(r.PTMEDNAM)
            if pd.notna(r.PTMEDREAS) or pd.notna(r.PTMEDBRESP):
                ep["signals"].append((pd.notna(r.PTMEDREAS) and r.PTMEDREAS == 1) or
                                     (pd.notna(r.PTMEDBRESP) and r.PTMEDBRESP == 4))
        duration = np.array([e["end"] - e["start"] + 1 for e in episodes])
        signals = [any(e["signals"]) if e["signals"] else None for e in episodes]
        times = [e["end"] for e, s in zip(episodes, signals) if s]
        out.loc[pid, CONTROL[:4]] = [len(episodes), duration[-1], 99-episodes[-1]["end"],
                                     len(times) if any(s is not None for s in signals) else np.nan]
        if len(episodes) < 2:
            continue
        a, b = episodes[-2:]
        change = np.diff(np.log(duration))
        out.loc[pid, SEQUENCE] = [
            change[-1], change[-1]-change[-2] if len(change)>1 else np.nan,
            b["start"]-a["end"]-1,
            float(a["classes"] != b["classes"]) if a["classes"] and b["classes"] else np.nan,
            float(all(signals[-2:])) if None not in signals[-2:] else np.nan,
            times[-1]-times[-2] if len(times)>1 else np.nan, change[-1]*sites.loc[pid]]
    return out


def pairs(y):
    t = y.PROGRESSDAY.to_numpy()
    e = y.PROGRESS.to_numpy()
    if not np.isfinite(t).all() or not np.isin(e, [0, 1]).all():
        raise ValueError("Invalid survival outcomes")
    # Same event/censor tie convention as validate.concordance.
    return np.nonzero((e[:, None] == 1) & ((t[:, None] < t) |
                      ((t[:, None] == t) & (e == 0))))


def design(train, query):
    median = train.median().fillna(0)
    train, query = train.fillna(median), query.fillna(median)
    sd = train.std(ddof=0)
    keep = sd > 1e-8
    return tuple(((frame - train.mean()) / sd.where(keep)).loc[:, keep]
                 .clip(-4, 4).to_numpy(float) for frame in (train, query))


def correct(x, z, base, test, i, j, *, weights=None):
    # A fixed rank offset preserves the baseline when the correction is zero.
    offset = 3 * (base[i] - base[j])
    if not len(i):
        raise ValueError("No comparable fitting pairs")
    if not x.shape[1]:
        return test.copy()

    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != i.shape or not np.isfinite(weights).all() or min(weights) <= 0:
            raise ValueError("Expected positive finite pair weights")
        weights = weights / weights.mean()

    def objective(w):
        delta = x @ w
        margin = offset + delta[i] - delta[j]
        d = -expit(-margin) / len(i)
        loss = np.logaddexp(0, -margin)
        if weights is not None:
            d *= weights
            loss *= weights
        gradient = np.bincount(i, d, len(x)) - np.bincount(j, d, len(x))
        return loss.mean() + .25*(w @ w), x.T @ gradient + .5*w

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(fit.message)
    return test + (z @ fit.x)/3


def challenge(y, history, query, predict, seed):
    """predict(fit_ids, query_ids) returns ranks from a fresh Probit fit."""
    ids = y.index
    if not ids.is_unique or not query.is_unique or len(ids.intersection(query)):
        raise ValueError("Patient overlap or duplicate IDs")
    def ranks(a, b):
        pred = predict(a, b)
        if not pred.index.equals(b) or not pred.between(0, 1).all():
            raise ValueError("Invalid Probit ranks")
        return pred.to_numpy(float)

    inner = StratifiedKFold(3, shuffle=True, random_state=seed)
    base = np.empty(len(y))
    left, right = [], []
    for fit, val in inner.split(ids, y.PROGRESS):
        base[val] = ranks(ids[fit], ids[val])
        i, j = pairs(y.iloc[val])
        left.append(val[i])
        right.append(val[j])
    test = ranks(ids, query)
    out = pd.DataFrame({"probit": test}, index=query)
    for name, cols in [("history", CONTROL), ("sequence", CONTROL + SEQUENCE)]:
        x, z = design(history.loc[ids, cols], history.loc[query, cols])
        out[name] = correct(x, z, base, test, np.concatenate(left), np.concatenate(right))
    return out


def anatomy(y, scores, history, repeated=None):
    if not scores.index.equals(y.index) or not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Invalid held-out scores")
    i, j = pairs(y)
    if not len(i):
        raise ValueError("No comparable evaluation pairs")
    risks = scores.to_numpy()
    credit = (risks[i] > risks[j]).astype(float) + .5*(risks[i] == risks[j])
    if repeated is not None:
        for a, b, miss, corrected in zip(y.index[i], y.index[j], credit[:, 0] == 0, credit[:, 2] == 1):
            counts = repeated.setdefault((a, b), [0, 0, 0])
            counts[0] += 1
            counts[1] += int(miss)
            counts[2] += int(miss and corrected)
    h = history.loc[y.index]
    masks = {"all": np.ones(len(i), bool), "event_by_day_280": y.PROGRESSDAY.to_numpy()[i] <= 280,
             "event_after_day_280": y.PROGRESSDAY.to_numpy()[i] > 280,
             "later_censored": y.PROGRESS.to_numpy()[j] == 0,
             "later_event": y.PROGRESS.to_numpy()[j] == 1}
    for name, mask in {"multiple": h.episodes.ge(2), "single": h.episodes.eq(1),
                       "none": h.episodes.eq(0), "high_sites": h.sites.ge(3),
                       "low_sites": h.sites.lt(3)}.items():
        masks[name] = mask.to_numpy()[i] & mask.to_numpy()[j]
    for group, mask in masks.items():
        if not mask.any():
            continue
        c = credit[mask]
        yield dict(group=group, pairs=len(c), **dict(zip(scores, c.mean(axis=0))),
                   oracle=c.max(axis=1).mean(), all_wrong=(c.max(axis=1)==0).mean(),
                   disagreement=(np.ptp(c, axis=1)>0).mean(),
                   fixed=((c[:,0]==0)&(c[:,2]==1)).sum(),
                   broken=((c[:,0]==1)&(c[:,2]==0)).sum())
