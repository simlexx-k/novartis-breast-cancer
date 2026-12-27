"""Source-only family-masked survival ranking (research, not deployment)."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from v20.search import pairs

import v40_audit as audit

CAT, NUM = audit.CLINICAL_CAT, audit.CLINICAL_NUM
FIELDS = (*CAT, *NUM)
FAMILIES = {
    "rec": tuple(f"RECSTATUS{k}" for k in range(1, 4)),
    "sites": ("META", "LOC", *(f"METALOC{k}" for k in range(1, 7))),
    "stagegrade": ("STAGEINIT", "STAGEBSL", "HISTGRAD"),
    "physiology": ("ECOG_first", "ECOG_last", *(k for k in NUM if k != "diagnosis_log_days")),
}
MODES = ("pooled", "masked", "robust")
TRAIN_VIEWS = ("full", *FAMILIES)
JOINT = "rec_sites"
VIEWS = (*TRAIN_VIEWS, JOINT)
MIN_LEVEL = 5
MIN_PAIRS = 100
RIDGE = .03
TAU = .05
ROBUST_WEIGHT = .5
CONFIG = dict(min_level=MIN_LEVEL, min_pairs=MIN_PAIRS, ridge=RIDGE, tau=TAU,
              robust_weight=ROBUST_WEIGHT, families=FAMILIES, train_views=TRAIN_VIEWS,
              joint_stress=JOINT)


class Design:
    """Nominal codes (no inferred clinical semantics); zero means neutral."""
    def __init__(self, source):
        self.check(source)
        self.spec = []
        self.names = []
        for k in FIELDS:
            x = source[k].to_numpy(float)
            observed = x[np.isfinite(x)]
            if k in CAT:
                levels, n = np.unique(observed, return_counts=True)
                levels, n = levels[n >= MIN_LEVEL], n[n >= MIN_LEVEL]
                if len(levels) < 2:
                    continue
                self.spec.append((k, levels, n / n.sum()))
                self.names.extend([k] * len(levels))
            elif len(observed) >= MIN_LEVEL:
                width = audit.scale(x)
                if width > 0:
                    self.spec.append((k, float(np.median(observed)), width))
                    self.names.append(k)
        if not self.names:
            raise ValueError("No usable training clinical features")
        self.masks = {"full": np.ones(len(self.names))}
        self.masks.update({k: np.asarray([n not in f for n in self.names], float)
                           for k, f in FAMILIES.items()})
        self.masks[JOINT] = self.masks["rec"] * self.masks["sites"]

    @staticmethod
    def check(x):
        if (tuple(x) != FIELDS or not x.index.is_unique or x.index.hasnans
                or not len(x) or np.isinf(x.to_numpy(float)).any()):
            raise ValueError("Unexpected clinical design")

    def transform(self, frame):
        self.check(frame)
        out = []
        for k, a, b in self.spec:
            x = frame[k].to_numpy(float)
            if k in CAT:
                hot = (x[:, None] == a[None, :])
                out.append(np.where(hot.any(axis=1)[:, None], hot - b, 0.))
            else:
                out.append(np.where(np.isfinite(x), np.clip((x-a)/b, -3, 3), 0.)[:, None])
        return np.column_stack(out)


def environments(flags, i, j):
    """All pairs plus within- and cross-environment pairs; no target data."""
    if flags.isna().any().any() or not flags.isin([0, 1, False, True]).all().all():
        raise ValueError("Invalid source environment flags")
    keep = [np.ones(len(i), bool)]
    names = ["all"]
    for k in flags:
        z = flags[k].to_numpy(bool)
        a, b = z[i], z[j]
        for tag, m in (("both0", ~a & ~b), ("both1", a & b), ("cross", a ^ b)):
            if m.sum() >= MIN_PAIRS and not any(np.array_equal(m, q) for q in keep):
                keep.append(m)
                names.append(k + ":" + tag)
    g = np.asarray(keep, float)
    return names, g / g.sum(axis=1, keepdims=True)


def objective(beta, x, i, j, groups, masks, robust):
    """Mean pooled view loss, optionally mixed with smooth worst group/view.

    Each pair set has unit mass, regardless of size. Masking is applied to
    features and gradient. No materialized pair-by-feature design is needed.
    """
    losses, grads = [], []
    for mask in masks:
        s = x @ (beta * mask)
        d = s[i] - s[j]
        losses.append(groups @ np.logaddexp(0, -d))
        deriv = -expit(-d)
        pgrad = np.stack([np.bincount(i, weights=w*deriv, minlength=len(x))
                          - np.bincount(j, weights=w*deriv, minlength=len(x))
                          for w in groups])
        grads.append((pgrad @ x) * mask)
    l, g = np.asarray(losses), np.asarray(grads)
    alpha = np.zeros_like(l)
    mix = ROBUST_WEIGHT if robust else 0.
    alpha[:, 0] = (1-mix)/len(masks)
    value = (1-mix)*l[:, 0].mean()
    if robust:
        z = l / TAU
        norm = logsumexp(z)
        value += mix*TAU*(norm - np.log(l.size))
        alpha += mix*np.exp(z-norm)
    grad = np.einsum("vg,vgd->d", alpha, g)
    return float(value + .5*RIDGE*(beta@beta)), grad + RIDGE*beta


def fit_predict(source, labels, flags, query):
    if (not source.index.equals(labels.index) or not source.index.equals(flags.index)
            or len(source.index.intersection(query.index))):
        raise ValueError("Invalid disjoint source/query patients")
    audit.model.validate_labels(labels)
    d = Design(source)
    x, q = d.transform(source), d.transform(query)
    i, j = pairs(labels)
    names, groups = environments(flags, i, j)
    out, diagnostics = {}, []
    for mode in MODES:
        mask = [d.masks[k] for k in (("full",) if mode == "pooled" else TRAIN_VIEWS)]
        g = groups if mode == "robust" else groups[:1]
        opt = minimize(objective, np.zeros(x.shape[1]), args=(x, i, j, g, mask, mode=="robust"),
                       method="L-BFGS-B", jac=True, options=dict(maxiter=200, ftol=1e-11, gtol=1e-7))
        if not opt.success or not np.isfinite(opt.x).all() or not np.isfinite(opt.fun):
            raise RuntimeError(f"{mode} optimizer failed: {opt.message}")
        for view, m in d.masks.items():
            out[mode + "_" + view] = q @ (opt.x*m)
        diagnostics.append(dict(head=mode, features=x.shape[1], source_pairs=len(i),
                                groups=len(g), group_names=";".join(names if mode=="robust" else names[:1]),
                                train_views=len(mask), objective=float(opt.fun), iterations=int(opt.nit),
                                coefficient_norm=float(np.linalg.norm(opt.x)),
                                gradient_max=float(np.max(np.abs(opt.jac)))))
    frame = pd.DataFrame(out, index=query.index)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Nonfinite head scores")
    return frame, diagnostics
