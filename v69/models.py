"""V19 base learners ported to the local stack.

XGBoost is replaced by CatBoost with the Cox loss on the same interface; the
linear, ExtraTrees, by-day classifier and pairwise heads are unchanged.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

ID = "USUBJID"


class PairEngine:
    """Harrell's C: patient i is comparable with j when i progressed and j was still at risk."""

    def __init__(self, T, E):
        T, E = np.asarray(T, float), np.asarray(E, bool)
        first = np.flatnonzero(E)
        later = T[first][:, None] < T
        same = (T[first][:, None] == T) & ~E
        row, self.j = np.nonzero(later | same)
        self.i = first[row]
        self.pairs = len(self.i)

    def __call__(self, risk):
        risk = np.asarray(risk, float)
        a, b = risk[self.i], risk[self.j]
        return (
            float((np.count_nonzero(a > b) + 0.5 * np.count_nonzero(a == b)) / len(a))
            if len(a)
            else 0.5
        )


def cindex(T, E, risk):
    return PairEngine(T, E)(risk)


def rank01(risk):
    return rankdata(np.asarray(risk, float)) / max(len(risk), 1)


class Ranker:
    cols = None

    def pick(self, X):
        return X[self.cols] if self.cols else X

    def fit(self, X, T, E):
        self.learn(self.pick(X), np.asarray(T, float), np.asarray(E, float))
        return self

    def predict(self, X):
        return self.risk(self.pick(X))


class Scaler:
    """Median fill, optional clip to the 1st and 99th percentile, missing flags, unit variance."""

    def __init__(self, X, clip=True):
        X = X.astype(float)
        blank = X.isna().mean()
        self.med, self.flags = X.median(), list(blank.index[blank > 0.05])
        self.band = (X.quantile(0.01), X.quantile(0.99)) if clip else None
        Z = self.fill(X)
        self.mu, self.sd = Z.mean(), Z.std().replace(0, 1)

    def fill(self, X):
        Z = X.fillna(self.med)
        Z = Z.clip(*self.band, axis=1) if self.band else Z
        return Z.join(X[self.flags].isna().astype(float).add_prefix("isna_"))

    def __call__(self, X):
        return ((self.fill(X.astype(float)) - self.mu) / self.sd).fillna(0).values


def scaling(centre="mean", ddof=1, floor=None, percentiles=True, limit=None):
    """Median fill without a missing flag, then z-scores."""

    def fitted(X):
        X = X.astype(float)
        X = X.loc[:, X.nunique() > 1] if limit else X
        cols, med, band = X.columns, X.median().fillna(0), (X.quantile(0.01), X.quantile(0.99))
        fill = lambda Z: (
            Z[cols].astype(float).clip(*band, axis=1) if percentiles else Z[cols].astype(float)
        ).fillna(med)
        Z = fill(X)
        mid = Z.mean() if centre == "mean" else med
        sd = Z.std(ddof=ddof)
        sd = sd.clip(lower=floor) if floor else sd.replace(0, 1)
        return (
            lambda Z: ((fill(Z) - mid) / sd)
            .clip(*((-limit, limit) if limit else (None, None)))
            .values
        )

    return fitted


class CoxRidge(Ranker):
    """Ridge Cox regression, Breslow ties, one cumulative sum per risk set."""

    def __init__(self, l2=0.05, cols=None):
        self.l2, self.cols = l2, cols

    def learn(self, X, T, E):
        self.scale = Scaler(X)
        o = np.argsort(-T, kind="stable")
        Z, t, e = self.scale(X)[o], T[o], E[o]
        n = len(t)
        end = np.searchsorted(-t, -t, "right") - 1

        def loss(beta):
            eta = Z @ beta
            eta -= eta.max()
            w = np.exp(eta)
            at_risk = np.cumsum(w)[end]
            pull = np.cumsum(np.bincount(end, e / at_risk, n)[::-1])[::-1]
            return (e @ (np.log(at_risk) - eta)) / n + 0.5 * self.l2 * beta @ beta, Z.T @ (
                w * pull - e
            ) / n + self.l2 * beta

        self.beta = minimize(
            loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 500}
        ).x

    def risk(self, X):
        return self.scale(X) @ self.beta


def martingale_target(T, E):
    """Events minus expected events at each patient's time (Nelson-Aalen)."""
    _, at, size = np.unique(np.asarray(T, float), return_inverse=True, return_counts=True)
    E = np.asarray(E, float)
    still = len(E) - np.cumsum(size) + size
    return E - np.cumsum(np.bincount(at, E) / still)[at]


class ETMart(Ranker):
    """Extra trees on the martingale residual."""

    def __init__(self, cols=None, n=500, leaf=20, mf=0.3, seed=0, n_jobs=1):
        self.cols, self.kw = cols, dict(
            n_estimators=n, min_samples_leaf=leaf, max_features=mf, random_state=seed, n_jobs=n_jobs
        )

    def learn(self, X, T, E):
        from sklearn.ensemble import ExtraTreesRegressor

        self.scale = Scaler(X, clip=False)
        self.m = ExtraTreesRegressor(**self.kw).fit(self.scale(X), martingale_target(T, E))

    def risk(self, X):
        return self.m.predict(self.scale(X))


class RankEnsemble:
    """Committee that votes with ranks."""

    def __init__(self, members, weights=None):
        self.members, self.w = members, (
            np.ones(len(members)) if weights is None else np.asarray(weights, float)
        )

    def fit(self, X, T, E):
        self.fitted = [make().fit(X, T, E) for make in self.members]
        return self

    def predict_members(self, X):
        return np.column_stack([rank01(m.predict(X)) for m in self.fitted])

    def predict(self, X):
        return self.predict_members(X) @ (self.w / self.w.sum())


class LineCox(Ranker):
    """Ridge Cox with a free choice of scaling; loss is a mean over events."""

    def __init__(self, l2, cols=None, scale=Scaler, by_opponents=False):
        self.l2, self.cols, self.make, self.opp = l2, cols, scale, by_opponents

    def learn(self, X, T, E):
        self.scale = self.make(X)
        o = np.argsort(-T, kind="stable")
        Z, t, e = self.scale(X)[o], T[o], E[o]
        n = len(t)
        end = np.searchsorted(-t, -t, "right") - 1
        if self.opp:
            later = np.searchsorted(-t, -t, "left")
            same = pd.Series(1 - e).groupby(t).transform("sum").values
            e = e * (later + same)
        e = e / e.sum()

        def loss(beta):
            eta = Z @ beta
            eta = eta - eta.max()
            w = np.exp(eta)
            at_risk = np.cumsum(w)[end]
            pull = np.cumsum(np.bincount(end, e / at_risk, n)[::-1])[::-1]
            return (
                e @ (np.log(at_risk) - eta) + 0.5 * self.l2 * beta @ beta,
                Z.T @ (w * pull - e) + self.l2 * beta,
            )

        self.beta = minimize(
            loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 1000}
        ).x

    def risk(self, X):
        return self.scale(X) @ self.beta


class LinePairs(Ranker):
    """A straight line fitted on pairs: who should come before whom."""

    def __init__(self, l2, cols=None, balance=False, most=None):
        self.l2, self.cols, self.balance, self.most = l2, cols, balance, most

    def learn(self, X, T, E):
        self.scale = Scaler(X)
        Z, pairs, n = self.scale(X), PairEngine(T, E), len(T)
        i, j = pairs.i, pairs.j
        if self.most and len(i) > self.most:
            some = np.random.default_rng(0).choice(len(i), self.most, replace=False)
            i, j = i[some], j[some]
        size = np.bincount(np.r_[i, j], minlength=n)
        w = 1 / np.sqrt(size[i] * size[j]) if self.balance else np.ones(len(i))
        w = w / w.sum()

        def loss(beta):
            s = Z @ beta
            d = s[j] - s[i]
            g = w * expit(d)
            return (
                w @ np.logaddexp(0, d) + 0.5 * self.l2 * beta @ beta,
                Z.T @ (np.bincount(j, g, n) - np.bincount(i, g, n)) + self.l2 * beta,
            )

        self.beta = minimize(loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x

    def risk(self, X):
        return self.scale(X) @ self.beta


def still_watched(T, E, day):
    """Chance that a patient has not dropped out before `day`."""
    days, at, size = np.unique(T, return_inverse=True, return_counts=True)
    left = size[::-1].cumsum()[::-1]
    return np.r_[1, np.cumprod(1 - np.bincount(at, 1 - E) / left)][
        np.searchsorted(days, day, side="left")
    ]


def cat_yes_no(seed=0, trees=250, depth=4, rate=0.035, l2=12, threads=1):
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        iterations=trees,
        depth=depth,
        learning_rate=rate,
        l2_leaf_reg=l2,
        random_seed=seed,
        thread_count=threads,
        verbose=False,
        allow_writing_files=False,
    )


def hist_yes_no():
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_iter=125, max_leaf_nodes=5, learning_rate=0.045, l2_regularization=6
    )


class ByDay(Ranker):
    """Has the disease progressed before day h? for several h, averaged."""

    def __init__(self, days, make=cat_yes_no, cols=None):
        self.days, self.make, self.cols = days, make, cols

    def learn(self, X, T, E):
        X, self.models = X.values.astype(float), []
        for h in self.days:
            early = (E == 1) & (T < h)
            known = early | (T >= h)
            w = 1 / still_watched(T, E, np.minimum(T[known], h)).clip(min=0.2)
            self.models.append(self.make().fit(X[known], early[known], sample_weight=w))

    def risk(self, X):
        X = X.values.astype(float)
        return np.mean([m.predict_proba(X)[:, 1] for m in self.models], axis=0)


class Filled(Ranker):
    """Fills blanks with the training medians before the model sees them."""

    def __init__(self, inner, cols=None):
        self.inner, self.cols = inner, cols

    def learn(self, X, T, E):
        self.med = X.median().fillna(0)
        self.inner.fit(X.fillna(self.med), T, E)

    def risk(self, X):
        return self.inner.predict(X.fillna(self.med))


class CatCox(Ranker):
    """CatBoost with the Cox loss (Roman M)."""

    def __init__(self, seed, cols=None, iterations=420, depth=4, rate=0.035, l2=12,
                 threads=1, subsample=None, rsm=None):
        self.seed, self.cols = seed, cols
        self.kw = dict(iterations=iterations, depth=depth, learning_rate=rate, l2_leaf_reg=l2,
                       random_seed=seed, thread_count=threads)
        if subsample is not None:
            self.kw["bootstrap_type"] = "Bernoulli"
            self.kw["subsample"] = subsample
        if rsm is not None:
            self.kw["rsm"] = rsm

    def learn(self, X, T, E):
        from catboost import CatBoostRegressor

        self.m = CatBoostRegressor(
            loss_function="Cox", verbose=False, allow_writing_files=False, **self.kw
        ).fit(X.values, np.where(E == 1, T, -T))

    def risk(self, X):
        return self.m.predict(X.values)


class ForkClinical:
    """V19 clinical panel: rank ensemble + boosted Cox bag + extra trees, then clinical-only boost."""

    def __init__(self, core, nosched, threads=1):
        self.core, self.nosched, self.threads = core, nosched, threads
        self.clinical = [c for c in core if c.startswith(("p_", "m_", "r_", "s_", "e_", "q_"))]

    def fit(self, X, T, E):
        core, nos, nt = self.core, self.nosched, self.threads
        self.base = RankEnsemble(
            [
                lambda: CoxRidge(l2=1.0, cols=core),
                lambda: CatCox(seed=0, cols=nos, threads=nt),
                lambda: ETMart(cols=core, n_jobs=nt),
            ]
        ).fit(X, T, E)
        self.boost = [
            CatCox(
                seed=sd, cols=c, depth=d, iterations=r, l2=8.0, threads=nt, subsample=0.8, rsm=0.5
            ).fit(X, T, E)
            for c, sd, d, r in [
                (core, 31, 2, 340),
                (nos, 47, 2, 400),
                (nos, 89, 3, 245),
                (core, 97, 1, 540),
            ]
        ]
        self.trees = ETMart(cols=core, n=450, leaf=12, mf=0.18, seed=73, n_jobs=nt).fit(X, T, E)
        self.small = CatCox(seed=57, cols=self.clinical, iterations=300, depth=2, threads=nt).fit(
            X, T, E
        )
        return self

    def old(self, X):
        ridge, boost0, et0 = self.base.predict_members(X).T
        bag = np.mean([rank01(m.predict(X)) for m in self.boost], axis=0)
        dom = (
            0.23 * ridge
            + 0.47 * (0.25 * boost0 + 0.75 * bag)
            + 0.30 * (0.55 * et0 + 0.45 * rank01(self.trees.predict(X)))
        )
        return 0.65 * self.base.predict(X) + 0.35 * dom

    def predict(self, X):
        return 0.78 * self.old(X) + 0.22 * rank01(self.small.predict(X))
