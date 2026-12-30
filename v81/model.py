"""Trial-only correction using five baseline contrasts learned in the registry."""
import numpy as np
import pandas as pd
from v70.source import scores_of, rank01


def panel81(base, tabs):
    b = base.set_index("USUBJID")
    if not b.index.is_unique or b.index.hasnans:
        raise ValueError("Invalid subjects")
    e = tabs["ECOG"]
    early = e[e.ECOGDAY.between(-45, 14)].dropna(subset=["ECOG"])
    first = early.groupby(["USUBJID", "ECOGDAY"]).ECOG.median().groupby(level=0).first()
    ecog = first.reindex(b.index)
    count = b[[f"METALOC{i}" for i in range(1, 7)]].sum(axis=1, min_count=6)
    return pd.DataFrame({
        "older": b.AGEGROUP.ge(3).where(b.AGEGROUP.between(1, 5)),
        "post": b.MENOSTAT.eq(2).where(b.MENOSTAT.isin([1, 2])),
        "denovo": b.STAGEINIT.eq(8).where(b.STAGEINIT.between(0, 8)),
        "impaired": ecog.ge(1).where(ecog.notna()),
        "multiple": count.ge(3).where(count.notna()),
    }, index=b.index).astype(float)


def groups81(base, tabs):
    b = base.set_index("USUBJID")
    monitored = pd.Series(True, index=b.index)
    for table, day, minimum in (("VS", "VSTESTDAY", 3), ("ECG", "ECGDAY", 2), ("ECOG", "ECOGDAY", 2)):
        t = tabs[table]
        if t[day].gt(99).any():
            raise ValueError("Post-landmark record")
        monitored &= t.groupby("USUBJID")[day].nunique().reindex(b.index, fill_value=0).ge(minimum)
    return 2*b.THERAPY2.eq(1).astype(int) + monitored.astype(int)


def fit81(x, labels, groups):
    """Give each therapy x monitoring stratum equal mass in a pairwise ridge fit."""
    if not x.index.equals(labels.index) or not x.index.equals(groups.index) or groups.isna().any():
        raise ValueError("Unaligned training rows")
    t, e = labels[["PROGRESSDAY", "PROGRESS"]].to_numpy().T
    if not (t > 99).all() or not np.isin(e, [0, 1]).all():
        raise ValueError("Invalid outcome")
    center = x.mean().fillna(0.)
    scale = x.std(ddof=0).fillna(0.).clip(lower=.2)
    a = ((x-center)/scale).fillna(0.).to_numpy()
    gram = np.zeros((a.shape[1], a.shape[1]))
    rhs = np.zeros(a.shape[1])
    used = 0
    for g in groups.unique():
        ix = np.flatnonzero(groups.to_numpy() == g)
        event = ix[e[ix] == 1]
        gap = t[ix][None, :] - t[event, None]
        i, j = np.where((gap > 0) | ((gap == 0) & (e[ix][None, :] == 0)))
        if not len(i):
            continue
        d = a[event[i]] - a[ix[j]]
        gram += d.T @ d / len(i)
        rhs += d.mean(axis=0)
        used += 1
    if not used:
        raise ValueError("No within-group comparisons")
    beta = np.linalg.solve(gram + .25*used*np.eye(len(rhs)), rhs)
    return center, scale, beta


def transform81(fit, query):
    center, scale, beta = fit
    if not query.columns.equals(center.index):
        raise ValueError("Mismatched baseline fields")
    z = ((query-center)/scale).fillna(0.).to_numpy()
    return z, z @ beta


def adjust81(anchor, fit, query):
    """Rotate half the linear baseline component, retaining the V70 residual."""
    z, portable = transform81(fit, query)
    if len(z) != len(anchor) or not np.isfinite(anchor).all():
        raise ValueError("Bad anchor")
    if len(z) < 30 or portable.std() < 1e-10:
        return anchor
    z = z - z.mean(axis=0)
    a = scores_of(anchor)
    projected = z @ np.linalg.solve(z.T @ z + .1*len(z)*np.eye(z.shape[1]), z.T @ a)
    replacement = (portable - portable.mean()) * (projected.std()/portable.std())
    return rank01(a + .5*(replacement-projected))
