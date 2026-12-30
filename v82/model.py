"""Feature-family regularization for a comparable-pair survival ranker."""
import numpy as np
import pandas as pd
from v70.source import ProbitScale
from v78.model import graph78
from v79.diagnostic import supported
from v79.model import moments79, panel79


def clocks82(base, tabs):
    """A record starts one exposure. Keep unknown ends separate from observed stops."""
    ids = pd.Index(base.USUBJID)
    med = tabs["PriorMED"]
    if med[["PTMEDSTARTDAY", "PTMEDENDDAY"]].gt(99).any().any():
        raise ValueError("Future medication")
    start, end = med.PTMEDSTARTDAY, med.PTMEDENDDAY
    who = med.USUBJID
    # Distinct calendar scales must survive preprocessing.
    out = {}
    for name, date in (("start", start), ("stop", end)):
        lag = (99. - date.groupby(who).max()).reindex(ids)
        for years in (1, 3, 8):
            out[f"clock_{name}_{years}"] = np.exp(-lag/(365.25*years)).fillna(0.)
    known = start.notna() & end.ge(start)
    days = (end-start).where(known)
    recency = np.exp(-(99.-end)/730.5)
    failure = med.PTMEDREAS.eq(1) | med.PTMEDBRESP.eq(4)
    # Split completed courses by duration and recorded outcome, per-patient maximum.
    short = np.exp(-days/365.25)
    for group, mask in (("progress", failure), ("other", ~failure & med.PTMEDREAS.notna())):
        for length, value in (("short", short), ("long", 1.-short)):
            event = (recency*value).where(mask & known)
            out[f"clock_{group}_{length}"] = event.groupby(who).max().reindex(ids).fillna(0.)
    open_start = start.where(end.isna()).groupby(who).max().reindex(ids)
    out["clock_open"] = np.exp(-(99.-open_start)/730.5).fillna(0.)
    return pd.DataFrame(out, index=ids)


def panel82(base, tabs):
    x = panel79(base, tabs)
    return x.join(clocks82(base, tabs), validate="one_to_one")


def prior82(col):
    """Relative prior variances, shared across all folds."""
    if col in ("p_grade", "p_high_grade", "p_grade1", "p_rec1", "p_rec2", "p_rec3",
               "p_pr_neg", "p_er_or_pr_neg", "p_high_grade_x_pr_neg", "p_liver_x_grade",
               "p_liver_x_pr_neg", "p_metaloc4", "p_liver_or_brain"):
        return 3.
    if col.startswith(("q_", "g_", "r_", "s_", "p_prior_", "p_ae_", "p_ther")):
        return .35
    if col.startswith("v_"):
        return .65
    return 1.


def redundancy82(x):
    """A block of k identical standardized columns gets the weight of one."""
    norm = np.linalg.norm(x, axis=0)
    u = np.divide(x, norm, out=np.zeros_like(x, dtype=float), where=norm > 0)
    return np.maximum(1., ((u.T @ u)**4).sum(axis=1))


def check82(train, labels, query):
    if (not train.index.equals(labels.index) or not train.columns.equals(query.columns)
            or not train.index.is_unique or not query.index.is_unique or not train.columns.is_unique
            or len(train.index.intersection(query.index)) or not len(query)
            or {"USUBJID", "STUDYTYPE", "PROGRESSDAY", "PROGRESS"}.intersection(train.columns)):
        raise ValueError("Invalid feature layout")


def ablations82(train, labels, query):
    check82(train, labels, query)
    core = supported(train.loc[:, ~train.columns.str.startswith("clock_")])
    times = supported(train.filter(regex="^clock_"))
    scaler = ProbitScale(train[core])
    a, b = scaler(train), scaler(query)
    if not np.isfinite(train[times]).all().all() or not np.isfinite(query[times]).all().all():
        raise ValueError("Invalid treatment clock")
    mu = train[times].mean()
    sd = train[times].std().clip(lower=.10)
    x, z = [np.column_stack((v, ((frame[times]-mu)/sd).to_numpy()))
            for v, frame in ((a, train), (b, query))]
    gram, h = moments79(x, graph78(labels)[0])
    variance = np.array([prior82(c) for c in core+times])
    counts = redundancy82(x)
    width = len(core)

    def solve(size, penalty):
        beta = np.linalg.solve(gram[:size, :size] + np.diag(penalty), h[:size])
        return z[:, :size] @ beta

    # Fixed base precision with a variance discount for redundant features.
    risk = solve(len(h), 3.*counts/variance)
    if not np.isfinite(risk).all():
        raise ValueError("Nonfinite score")
    old_counts = redundancy82(a)
    return dict(initial=risk, linear=solve(width, np.full(width, .06*width)),
                ridge=solve(width, np.full(width, 3.)), dedup=solve(width, 3.*old_counts),
                initial_no_clocks=solve(width, 3.*old_counts/variance[:width]),
                with_clocks=solve(len(h), 9./variance),
                no_prior=solve(len(h), 3.*counts))


def fit82(train, labels, query):
    """Fit the selected prior using the original clinical panel and no new clocks."""
    check82(train, labels, query)
    cols = supported(train.loc[:, ~train.columns.str.startswith("clock_")])
    if not cols:
        return np.zeros(len(query))
    scale = ProbitScale(train[cols])
    x, z = scale(train), scale(query)
    penalty = 9. / np.array([prior82(c) for c in cols])
    gram, h = moments79(x, graph78(labels)[0])
    risk = z @ np.linalg.solve(gram + np.diag(penalty), h)
    if not np.isfinite(risk).all():
        raise ValueError("Nonfinite prediction")
    return risk
