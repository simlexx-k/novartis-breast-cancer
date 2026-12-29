"""Nested rank stacking with correlated pair errors and group stress penalties."""
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold

from probit_tuning import fit_kernel_arrays
from v70.source import probit, probit_table, ProbitScale
from v74.model import FEATURES, matrices
from v75.model import cox_fit
from v76.model import survival_indices, survival_loss


HEADS77 = ("kernel", "early", "static")


def clinical77(base, tabs):
    """Restore the V39 clinical interactions on V70's Probit features."""
    p = probit_table(base.drop(columns=["PROGRESS", "PROGRESSDAY"], errors="ignore"), tabs)
    b = base.set_index("USUBJID")
    if not b.index.equals(p.index) or not p.index.is_unique:
        raise ValueError("Patient order changed")
    p = p.rename(columns={"m_early_res": "m_endo_res", "m_early_primary_res": "m_endo_primary_res"})
    site = p.p_metaloc4
    negative = b.RECSTATUS2.eq(0)
    p["p_liver_or_brain"] = site.eq(1) | b.METALOC3.eq(1)
    p["p_visceral_cnt"] = b[["METALOC1", "METALOC3", "METALOC4", "METALOC5"]].sum(axis=1)
    p["p_bone_only"] = b.METALOC2.eq(1) & p.p_nmeta.eq(1)
    p["p_liver_and_multi"] = site.eq(1) & p.p_nmeta.ge(2)
    p["p_liver_non_denovo"] = site.eq(1) & p.p_recurrent.eq(1)
    p["p_pr_neg"] = negative.astype(float).where(b.RECSTATUS2.notna())
    p["p_er_or_pr_neg"] = negative | b.RECSTATUS3.eq(0)
    p["p_liver_x_grade"] = site * p.p_grade.fillna(2.)
    p["p_liver_x_pr_neg"] = site * negative
    p["p_liver_x_young"] = site * b.AGEGROUP.le(2)
    p["p_liver_x_ecog"] = site * (p.e_ECOG_last.fillna(.5) + .5)
    p["p_high_grade_x_pr_neg"] = p.p_grade.ge(3) & negative
    p["p_fulv_x_pm"] = p.p_ther1 * p.m_has
    p["p_fulv_x_pm_rec"] = p.p_ther1 * p.m_recency_end_365
    p["p_liver_x_pm_rec"] = site * p.m_recency_start_730
    return p.astype(float)


def kernel77(train, labels, query):
    cols = [c for c in train if train[c].nunique() > 1 and
            (train[c].fillna(0) != train[c].fillna(0).mode().iloc[0]).sum() >= 10]
    scale = ProbitScale(train[cols])
    raw = fit_kernel_arrays(scale(train), labels, scale(query), query.index, [.015])[.015]
    return .26 * probit(raw.kernel) + .16 * probit(raw.gap)


def static77(x, y, z):
    """The V76 static control, without fitting or allocating a Transformer."""
    indices = survival_indices(y, "cpu")
    weight = torch.zeros(x.shape[1], 1, requires_grad=True)
    optimizer = torch.optim.AdamW([weight], lr=.025)
    for _ in range(32):
        loss = survival_loss((x @ weight).flatten(), indices) + .22 * weight.square().sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return (z @ weight.detach()).flatten().numpy()


def heads77(train, labels, target):
    x, z = matrices(train[list(FEATURES)], target[list(FEATURES)])
    t = labels.PROGRESSDAY.to_numpy(float) - 99
    event = labels.PROGRESS.to_numpy(bool) & (t <= 365)
    beta, _, _ = cox_fit(x.numpy().astype(float), np.minimum(t, 365), event)
    kernel = kernel77(train.drop(columns=list(FEATURES)), labels, target.drop(columns=list(FEATURES)))
    raw = np.column_stack([kernel, z.numpy() @ beta, static77(x, labels, z)])
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite V77 head")
    return rankdata(raw, axis=0) / len(target)


def errors77(ranks, labels, flags):
    """Evaluate only comparisons between patients scored by the same inner fit."""
    t, e = labels.PROGRESSDAY.to_numpy(), labels.PROGRESS.to_numpy()
    cases = np.flatnonzero(e)
    u, j = np.where((t[cases, None] < t) | ((t[cases, None] == t) & (e == 0)))
    i = cases[u]
    if not len(i):
        raise ValueError("No comparable pairs")
    errors = .5 - .5 * np.sign(ranks[i] - ranks[j])
    masks = [t[i] > 464]
    for flag in flags.to_numpy(bool).T:
        if flag.any() and not flag.all():
            masks.extend([flag[i] & flag[j], ~flag[i] & ~flag[j]])
    groups = [errors[m].mean(0) for m in masks if m.sum() >= 50]
    return errors, groups


def weights77(parts, penalty=.25):
    """Minimize pooled and worst subgroup error plus covariance of pair errors."""
    err = np.vstack([p[0] for p in parts])
    avg = err.mean(0)
    centered = err - avg
    cov = centered.T @ centered / len(err)
    groups = np.stack([g for _, rows in parts for g in rows] or [avg])
    temp = .04

    def objective(w):
        scaled = groups @ w / temp
        worst = temp * (logsumexp(scaled) - np.log(len(groups)))
        value = .65 * (avg @ w) + .35 * worst + penalty * (w @ cov @ w)
        grad = .65 * avg + .35 * (softmax(scaled) @ groups) + 2 * penalty * (cov @ w)
        return value, grad

    n = len(avg)
    result = minimize(objective, np.full(n, 1/n), jac=True, method="SLSQP",
                      constraints={"type": "eq", "fun": lambda w: w.sum()-1},
                      bounds=[(0., 1.)]*n, options={"ftol": 1e-12})
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(result.message)
    w = np.maximum(result.x, 0.)
    return w / w.sum()


def stack77(train, labels, flags, target):
    if (not train.index.equals(labels.index) or not train.index.equals(flags.index)
            or not train.index.is_unique or not target.index.is_unique
            or len(train.index.intersection(target.index)) or not len(target)
            or not train.columns.equals(target.columns) or not train.columns.is_unique
            or {"USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY"}.intersection(train.columns)
            or not labels.PROGRESSDAY.gt(99).all() or not labels.PROGRESS.isin([0, 1]).all()):
        raise ValueError("Invalid V77 input")
    parts = []
    cv = StratifiedKFold(3, shuffle=True, random_state=7701)
    for fit, held in cv.split(train, labels.PROGRESS):
        ranks = heads77(train.iloc[fit], labels.iloc[fit], train.iloc[held])
        parts.append(errors77(ranks, labels.iloc[held], flags.iloc[held]))
    weights = weights77(parts)
    unpenalized = weights77(parts, penalty=0.)
    return heads77(train, labels, target), weights, unpenalized


def blend77(anchor, ranks, weights):
    """Keep half the score on V70. Do not rerank the challenger before blending."""
    if (np.shape(ranks) != (len(anchor), len(weights)) or not len(anchor)
            or np.shape(anchor) != (len(anchor),) or not np.isfinite(anchor).all()
            or not np.isfinite(ranks).all() or np.any(weights < 0) or not np.isclose(weights.sum(), 1.)):
        raise ValueError("Invalid V77 blend")
    return rankdata(np.round(rankdata(anchor)/len(anchor) + ranks @ weights, 12)) / len(anchor)
