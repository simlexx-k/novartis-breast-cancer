"""Estimate the incremental rank contribution of cross-table timing."""
import numpy as np
import pandas as pd

from v70.source import ProbitScale, rank01, scores_of
from v78.model import graph78
from v79.diagnostic import supported
from v79.model import moments79, panel79


def dates80(table, start, end):
    """Deduplicate observed intervals, retaining point dates and fractional days."""
    cols = ["USUBJID", start] if start == end else ["USUBJID", start, end]
    frame = table[cols].dropna().drop_duplicates()
    values = frame[[start, end]].to_numpy(float)
    if not np.isfinite(values).all() or (values > 99).any():
        raise ValueError("Invalid history date")
    frame = frame[frame[start].le(frame[end])].sort_values(cols)
    return {key: group[[start, end]].to_numpy(float) for key, group in frame.groupby("USUBJID")}


def timing80(a, b):
    """Each distinct interval pair has equal mass. Shared endpoints count as overlap."""
    first, last = a[:, 0, None], a[:, 1, None]
    before = b[:, 0] - last
    after = first - b[:, 1]
    gap = np.maximum(0., np.maximum(before, after))
    order = (before > 0).astype(float) - (after > 0)
    recent = np.exp((np.maximum(last, b[:, 1]) - 99.) / 730.)
    close = np.exp(-gap / 180.)
    return dict(overlap=np.mean(order == 0), order=order.mean(), close=close.mean(),
                close_order=(order * close).mean(), recent_close=(recent * close).mean(),
                recent_order=(recent * order).mean())


def history80(ids, tabs):
    groups = {"med": dates80(tabs["PriorMED"], "PTMEDSTARTDAY", "PTMEDENDDAY"),
              "rad": dates80(tabs["PriorRAD"], "RADIOSTARTDAY", "RADIOENDDAY"),
              "sur": dates80(tabs["PriorSUR"], "SURGERYDAY", "SURGERYDAY")}
    empty = np.empty((0, 2))
    rows = []
    for who in ids:
        row = {}
        for name, mapping in groups.items():
            dates = mapping.get(who, empty)
            prefix = "hist_" + name + "_"
            row[prefix+"count"] = len(dates)
            row[prefix+"recency"] = np.exp((dates[:, 1].max()-99.)/730.) if len(dates) else 0.
            row[prefix+"span"] = np.log1p(dates[:, 1].max()-dates[:, 0].min()) if len(dates) else 0.
        for a, b in (("med", "rad"), ("med", "sur"), ("rad", "sur")):
            left, right = groups[a].get(who, empty), groups[b].get(who, empty)
            prefix = a+"_"+b+"_"
            present = bool(len(left) and len(right))
            row["hist_"+prefix+"both"] = float(present)
            if present:
                row.update({"time_"+prefix+k: v for k, v in timing80(left, right).items()})
        rows.append(row)
    cols = ["time_"+pair+"_"+name for pair in ("med_rad", "med_sur", "rad_sur")
            for name in ("overlap", "order", "close", "close_order", "recent_close", "recent_order")]
    result = pd.DataFrame(rows, index=ids)
    return result.reindex(columns=sorted(set(result.columns).union(cols))).fillna(0.)


def panel80(base, tabs):
    clinical = panel79(base, tabs)
    return clinical.join(history80(clinical.index, tabs))


def fit80(train, labels, query):
    if (not train.index.equals(labels.index) or not len(query)
            or not train.index.is_unique or not query.index.is_unique
            or train.index.hasnans or query.index.hasnans or len(train.index.intersection(query.index))
            or not train.columns.equals(query.columns) or not train.columns.is_unique
            or {"USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY"}.intersection(train.columns)):
        raise ValueError("Invalid feature layout or patient alignment")
    keep = supported(train)
    core = [c for c in keep if not c.startswith(("hist_", "time_"))]
    history = [c for c in keep if c.startswith("hist_")]
    timing = [c for c in keep if c.startswith("time_")]
    if not core:
        raise ValueError("No clinical support")
    scale = ProbitScale(train[core+history+timing])
    x, z = scale(train), scale(query)
    gram, direction = moments79(x, graph78(labels)[0])
    # Hold regularization fixed so adding a null feature cannot rescale the old fit.
    regularized = gram + .06 * len(core) * np.eye(len(keep))

    def solve(width):
        beta = np.linalg.solve(regularized[:width, :width], direction[:width])
        return z[:, :width] @ beta, (x[:, :width] @ beta).std()

    clinical, _ = solve(len(core))
    prior, sigma = solve(len(core)+len(history))
    joint, _ = solve(len(keep))
    if not np.isfinite([clinical, prior, joint]).all() or not np.isfinite(sigma):
        raise ValueError("Nonfinite predictions")
    return clinical, prior, joint, sigma


def adjust80(anchor, before, after, sigma):
    """Apply only the incremental score change in training standard deviations."""
    if (np.ndim(anchor) != 1 or not len(anchor) or np.shape(anchor) != np.shape(before)
            or np.shape(before) != np.shape(after) or not np.isfinite([anchor, before, after]).all()
            or not np.isfinite(sigma) or sigma < 0):
        raise ValueError("Invalid rank correction")
    if sigma <= 1e-10 or np.ptp(after-before) <= 1e-12:
        return np.asarray(anchor).copy()
    shift = np.clip((after-before) / sigma, -.5, .5)
    risk = rank01(scores_of(anchor) + shift)
    return risk if np.ptp(risk) else np.asarray(anchor).copy()
