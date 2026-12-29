"""Exact Day 99 V19 scoring source, packaged for local use.

Extracted verbatim (cell 40) from
artifacts/research/novartis-what-survives-distribution-shift-0-74.ipynb.
Only the top-level data load and submission writer were moved out; feature
builders, models, blends and trial adjustments are unchanged.
"""
import glob
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import RepeatedStratifiedKFold
from threadpoolctl import threadpool_limits

ID = "USUBJID"
TARGETS = ["PROGRESSDAY", "PROGRESS"]
SLUG = "novartis-breastcancer"
THREADS = 4

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
YEAR = 365.25
VISIT_TABLES = {
    "VS": ("v_", "VSTESTDAY", "HRTRATE DIABP SYSBP WEIGHT BMI"),
    "ECOG": ("e_", "ECOGDAY", "ECOG"),
    "ECG": ("g_", "ECGDAY", "QTCFTIME QTINTERV RRINTERV EGHEARTRAT QTINTERCAT"),
    "QS1": ("q_", "QSDAY", "SCORE1 SCORE2 SCORE3"),
    "QS2": ("q_", "QSDAY", "SCORE4 SCORE5"),
}  # prefix, day column, values
PRIOR_TABLES = ("PriorMED", "PriorRAD", "PriorSUR")


def find_root():
    """The folder that holds train.csv and test.csv: NBC_DATA if it is set, else wherever Kaggle mounted the competition."""
    places = [
        os.environ.get("NBC_DATA", ""),
        *map(os.path.dirname, sorted(glob.glob("/kaggle/input/**/train.csv", recursive=True))),
    ]
    good = [
        p for p in places if p and all(os.path.isfile(f"{p}/{s}.csv") for s in ("train", "test"))
    ]
    if not good:
        raise FileNotFoundError("no folder with both train.csv and test.csv")
    return os.path.abspath(good[0])


def load_split(root, split):
    """(patient table, {table name: long table}) for "train" or "test". Eight files are read by eight threads; an absent one is an empty frame."""

    def read(name):
        path = f"{root}/{split}/{name}.csv"
        return name, pd.read_csv(path) if os.path.isfile(path) else pd.DataFrame({ID: []})

    with ThreadPoolExecutor(8) as pool:
        return pd.read_csv(f"{root}/{split}.csv"), dict(
            pool.map(read, (*VISIT_TABLES, *PRIOR_TABLES))
        )


class PairEngine:
    """Harrell's C for many risk vectors on one set of patients.

    Finding the comparable pairs is the slow part and does not depend on the risk, so it happens once, here: patient i is
    comparable with j when i progressed and j was still at risk afterwards (later time, or the same day and censored).
    A score is then two comparisons over flat index arrays. Higher risk means earlier progression; ties count one half.
    """

    def __init__(self, T, E):
        T, E = np.asarray(T, float), np.asarray(E, bool)
        first = np.flatnonzero(E)
        later = T[first][:, None] < T
        same = (T[first][:, None] == T) & ~E
        row, self.j = np.nonzero(later | same)
        self.i = first[row]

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


def patient_subset(patients, visits, rows):
    """Select patients and keep only their own measurements.

    Parameters:
        patients: One row per patient.
        visits: Tables of visits and prior treatments.
        rows: Patient positions in this fold or study.
    Return:
        Patient records and matching visit tables in their original order.
    """
    selected = patients.iloc[rows].reset_index(drop=True)
    tables = {}
    for name, table in visits.items():
        keep = table[ID].isin(selected[ID])
        tables[name] = table.loc[keep].reset_index(drop=True)
    return selected, tables


# Patient, visit and prior-therapy features
TOTALS = [
    "SAECOUNT",
    "CTCCOUNT",
    "MHCOUNT",
    "CMCOUNT",
]  # adverse events, history entries and medications per patient
SPARSE = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")
yes = lambda condition: condition.astype(float)
tally = lambda table, condition: condition.groupby(
    table[ID]
).sum()  # how many of a patient's rows meet the condition


def patient_block(b):
    """One row per patient already: rename, recode, count sites."""
    site = {k: b[f"METALOC{k}"] for k in range(1, 7)}
    known_day = b.STAGEINITDAY
    cols = dict(
        p_age=b.AGEGROUP,
        p_meno=b.MENOSTAT,
        p_eth_cauc=yes(b.ETHNIC == 1),
        p_stageinit=b.STAGEINIT,
        p_denovo=yes(b.STAGEINIT == 8).where(b.STAGEINIT.notna()),
        p_stagebsl=b.STAGEBSL,
        p_dx_days=-known_day,
        p_logdx=np.log1p((-known_day).clip(lower=0)),
        p_meta=b.META,
        p_loc=b.LOC,
    )
    cols.update({f"p_metaloc{k}": v for k, v in site.items()})
    cols["p_nmeta"] = pd.DataFrame(site).sum(axis=1, min_count=1)
    cols.update({f"p_rec{k}": b[f"RECSTATUS{k}"] for k in (1, 2, 3)})
    cols["p_grade"] = b.HISTGRAD.mask(b.HISTGRAD == 99)
    cols.update({f"p_ae_rib{k}": yes(b.AEACNRIB == k) for k in (1, 2)})
    cols.update({f"p_ther{k}": b[f"THERAPY{k}"] for k in range(1, 6)})
    return pd.concat(
        [pd.DataFrame(cols), b[TOTALS], b[[c for c in b if c.startswith(SPARSE)]].fillna(0)],
        axis=1,
    )


def trajectory(table, day, value, name):
    """Nine numbers for one measurement: first, last, min, max, mean, slope per 30 days, baseline (the reading nearest to day 0,
    up to day 14), late (the last reading from day 56 on) and late minus baseline. Slopes are closed-form sums, so no patient loop.
    """
    d = table[[ID, day, value]].dropna().sort_values([ID, day])
    if d.empty:
        return None
    x, y = d[day].astype(float), d[value].astype(float)
    by = d.groupby(ID)[value]
    n, sx, sy, sxx, sxy = (z.groupby(d[ID]).sum() for z in (x * 0 + 1, x, y, x * x, x * y))
    spread = n * sxx - sx**2
    out = by.agg(["first", "last", "min", "max", "mean"])
    out["slope"] = (n * sxy - sx * sy) / spread.where(spread > 1e-9) * 30.0
    distance = d[day].abs() + 1000 * (
        d[day] > 0
    )  # a reading before day 0 always beats one after it
    near = d.assign(distance=distance)[d[day] <= 14].sort_values([ID, "distance"], kind="stable")
    out["base"] = near.groupby(ID)[value].first()
    out["late"] = d[d[day] >= 56].groupby(ID)[value].last()
    out["dlate"] = out.late - out.base
    return out.add_prefix(name)


def visit_block(tabs, ids):
    """Trajectories of vitals, ECOG, ECG and quality of life, plus how many rows and how many distinct days each table has."""
    F = pd.DataFrame(index=ids)
    tabs = dict(tabs)
    vs = tabs["VS"]
    if len(vs):
        tabs["VS"] = vs.assign(
            BMI=vs.WEIGHT / (vs[ID].map(vs.groupby(ID).HEIGHT.median()) / 100.0) ** 2,
            WEIGHT=vs.WEIGHT.astype(float),
        )
    if len(tabs["ECG"]):
        tabs["ECG"] = tabs["ECG"].assign(QTCFTIME=tabs["ECG"].QTCFTIME.clip(300, 650))
    for name, (prefix, day, values) in VISIT_TABLES.items():
        t = tabs[name]
        if not len(t):
            continue
        parts = [trajectory(t, day, v, f"{prefix}{v}_") for v in values.split() if v in t]
        by = t.groupby(ID)[day]
        F = F.join([p for p in parts if p is not None])
        F[f"n_{name}"] = t.groupby(ID).size()
        F[f"n_{name}_days"] = by.nunique()
        F[[f"n_{name}", f"n_{name}_days"]] = F[[f"n_{name}", f"n_{name}_days"]].fillna(0)
    for name in VISIT_TABLES:
        F[f"n_{name}"] = F.get(f"n_{name}", 0.0)
    if "v_WEIGHT_base" in F:
        F["v_wpct"] = 100 * (F.v_WEIGHT_late - F.v_WEIGHT_base) / F.v_WEIGHT_base
        F["v_wpct_last"] = 100 * (F.v_WEIGHT_last - F.v_WEIGHT_first) / F.v_WEIGHT_first
    if "e_ECOG_max" in F:
        F["e_worse"] = yes(F.e_ECOG_last > F.e_ECOG_first).where(F.e_ECOG_last.notna())
    return F


def prior_block(med, rad, sur, ids):
    """Therapy before the study: drug classes, settings, responses, and how long ago things started and ended (in days, positive)."""
    c = {}  # counts: a patient without rows has zero of them
    d = {}  # dates and bests: a patient without rows has none
    order = []

    def count(name, s):
        c[name] = s
        order.append(name)

    def value(name, s):
        d[name] = s
        order.append(name)

    if len(med):
        g, start, end = med.groupby(ID), med.PTMEDSTARTDAY, med.PTMEDENDDAY
        count("m_n", g.size())
        value("m_nclass", g.PTMEDNAM.nunique())
        for k in range(1, 7):
            count(f"m_cls{k}", tally(med, med.PTMEDNAM == k))
        for k in (1, 2, 3):
            count(f"m_set{k}", tally(med, med.PTMEDSET == k))
        count("m_reas_prog", tally(med, med.PTMEDREAS == 1))
        count("m_resp_pd", tally(med, med.PTMEDBRESP == 4))
        value("m_resp_best", g.PTMEDBRESP.min())
        value("m_last_end", -g.PTMEDENDDAY.max())
        value("m_first_start", -g.PTMEDSTARTDAY.min())
        value("m_last_start", -g.PTMEDSTARTDAY.max())
        count("m_ongoing", tally(med, end.isna() | (end > 0)))
        count("m_recent_met", tally(med, (med.PTMEDSET == 3) & (start > -730)))
    if len(rad):
        g = rad.groupby(ID)
        count("r_n", g.size())
        value("r_last_end", -g.RADIOENDDAY.max())
        value("r_first_start", -g.RADIOSTARTDAY.min())
        for k in range(1, 7):
            count(f"r_loc{k}", tally(rad, rad.RADIOLOC == k))
        for k in (1, 2, 3):
            count(f"r_set{k}", tally(rad, rad.RADIOSET == k))
    if len(sur):
        g = sur.groupby(ID)
        count("s_n", g.size())
        value("s_last", -g.SURGERYDAY.max())
        value("s_first", -g.SURGERYDAY.min())
        count("s_resid", tally(sur, sur.SURGERYRESIDIS == 1))
        count("s_resid_unk", tally(sur, sur.SURGERYRESIDIS == 99))
    both = {k: (c[k].reindex(ids).fillna(0) if k in c else d[k].reindex(ids)) for k in order}
    return pd.DataFrame(both, index=ids)


def build_features(base, tabs):
    """Patient table and long tables in, one float row per patient out.
    Prefixes name the source: p_ patient, v_ e_ g_ q_ visits, m_ r_ s_ prior therapy, n_ visit counts.
    """
    b = base.set_index(ID)
    med, rad, sur = (tabs[t] for t in PRIOR_TABLES)
    F = pd.concat(
        [patient_block(b), visit_block(tabs, b.index), prior_block(med, rad, sur, b.index)], axis=1
    )
    F["n_prior_any"] = sum(F.get(c, 0) for c in ("m_n", "r_n", "s_n"))
    F["p_hist_days"] = F[
        [c for c in ("p_dx_days", "m_first_start", "r_first_start", "s_first") if c in F]
    ].max(axis=1)
    return F.astype(float)


def usable_columns(F, least=10):
    """Columns in which at least `least` patients differ from the most common value (blank counts as zero)."""
    return [
        c
        for c in F
        if F[c].nunique() > 1 and len(F) - F[c].fillna(0).value_counts().iloc[0] >= least
    ]


GROUPS = {
    "schedule": ("n_",),
    "sparse": SPARSE,
    "long": ("v_", "e_", "g_", "q_"),
    "prior": ("m_", "r_", "s_"),
    "patient": ("p_",),
}


def feature_groups(cols):
    return {g: [c for c in cols if c.startswith(prefixes)] for g, prefixes in GROUPS.items()}


SLIM = [
    "e_ECOG_base",
    "e_ECOG_max",
    "e_ECOG_late",
    "e_worse",
    "v_wpct",
    *[f"v_{x}_base" for x in ("BMI", "WEIGHT", "HRTRATE", "SYSBP")],
    *[f"g_QTCFTIME_{x}" for x in ("base", "max", "dlate")],
    *[f"q_SCORE{k}_base" for k in range(1, 6)],
    *[f"q_SCORE{k}_dlate" for k in (1, 2, 3)],
]


def feature_sets(cols):
    """Column menus. CORE drops visit counts and sparse blocks, NOSCHED only the counts. PP is patient + prior therapy; PPR adds the four
    totals, PPRS a slim set of visit values. TRIAL is PP + slim without maxima, because more visits give larger maxima.
    """
    G = feature_groups(cols)
    drop = set(G["schedule"])
    slim = [c for c in SLIM if c in cols]
    pp = G["patient"] + G["prior"]
    ppr = pp + [c for c in TOTALS if c in cols]
    return dict(
        CORE=[c for c in cols if c not in drop | set(G["sparse"])],
        NOSCHED=[c for c in cols if c not in drop],
        PP=pp,
        PPR=ppr,
        PPRS=ppr + slim,
        TRIAL=pp + [c for c in slim if not c.endswith("_max")],
    )


def make_folds(T, E, k=5, repeats=5, seed=0):
    """[(repeat, train rows, validation rows)]: k folds, stratified on event and follow-up quartile, reshuffled per repeat."""
    T, E = np.asarray(T), np.asarray(E)
    layer = 4 * E + np.digitize(T, np.quantile(T, [0.25, 0.5, 0.75]))
    plan = []
    for r in range(repeats):
        rng, part = np.random.default_rng(seed + r), np.zeros(len(T), int)
        for s in np.unique(layer):
            rows = rng.permutation(np.flatnonzero(layer == s))
            part[rows] = (np.arange(len(rows)) + rng.integers(k)) % k
        plan += [(r, np.flatnonzero(part != f), np.flatnonzero(part == f)) for f in range(k)]
    return plan


# Ridge Cox, boosted Cox, extra trees and the clinical panel
class Ranker:
    """Every model here: fit(X, T, E), then predict(X) gives a risk (higher = earlier progression). Subclasses write learn and risk."""

    cols = None

    def pick(self, X):
        return X[self.cols] if self.cols else X

    def fit(self, X, T, E):
        self.learn(self.pick(X), np.asarray(T, float), np.asarray(E, float))
        return self

    def predict(self, X):
        return self.risk(self.pick(X))


class Scaler:
    """Median fill, optional clip to the 1st and 99th percentile, a flag for each column with over 5% blanks, unit variance."""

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


class CoxRidge(Ranker):
    """Ridge Cox regression, Breslow ties. With rows sorted by falling time a risk set is a prefix, so one cumulative sum gives every
    denominator, and a second one, run backwards, gives the gradient without ever building the n x p matrix of risk-set means.
    """

    def __init__(self, l2=0.05, cols=None):
        self.l2, self.cols = l2, cols

    def learn(self, X, T, E):
        from scipy.optimize import minimize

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
            pull = np.cumsum(np.bincount(end, e / at_risk, n)[::-1])[
                ::-1
            ]  # for each patient: the sum of 1 / at_risk over the events it was at risk for
            return (e @ (np.log(at_risk) - eta)) / n + 0.5 * self.l2 * beta @ beta, Z.T @ (
                w * pull - e
            ) / n + self.l2 * beta

        self.beta = minimize(
            loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 500}
        ).x

    def risk(self, X):
        return self.scale(X) @ self.beta


def martingale_target(T, E):
    """Events minus expected events at each patient's time (Nelson-Aalen). Large = progressed early. Turns any regressor into a survival ranker."""
    _, at, size = np.unique(np.asarray(T, float), return_inverse=True, return_counts=True)
    E = np.asarray(E, float)
    still = len(E) - np.cumsum(size) + size
    return E - np.cumsum(np.bincount(at, E) / still)[at]


class Boosted(Ranker):
    """XGBoost with a survival loss; blanks are handled by the trees. Subclasses say how time and event become a label."""

    base = dict(
        eta=0.02,
        max_depth=2,
        subsample=0.8,
        colsample_bynode=0.5,
        min_child_weight=5,
        reg_lambda=5.0,
        nthread=THREADS,
        verbosity=0,
    )
    sign = 1

    def __init__(self, cols=None, rounds=400, **params):
        self.cols, self.rounds, self.params = cols, rounds, self.base | params

    def learn(self, X, T, E):
        import xgboost as xgb

        self.m = xgb.train(self.params, self.label(xgb.DMatrix(X.values), T, E), self.rounds)

    def risk(self, X):
        import xgboost as xgb

        return self.sign * self.m.predict(xgb.DMatrix(X.values), output_margin=True)


class XGBCox(Boosted):
    base = dict(objective="survival:cox") | Boosted.base

    def label(self, d, T, E):
        d.set_label(np.where(E == 1, T, -T))
        return d  # a negative time marks a censored patient


class ETMart(Ranker):
    """Extra trees on the martingale residual."""

    def __init__(self, cols=None, n=500, leaf=20, mf=0.3, seed=0):
        self.cols, self.kw = cols, dict(
            n_estimators=n, min_samples_leaf=leaf, max_features=mf, random_state=seed, n_jobs=THREADS
        )

    def learn(self, X, T, E):
        from sklearn.ensemble import ExtraTreesRegressor

        self.scale = Scaler(X, clip=False)
        self.m = ExtraTreesRegressor(**self.kw).fit(self.scale(X), martingale_target(T, E))

    def risk(self, X):
        return self.m.predict(self.scale(X))


from scipy.stats import rankdata


def rank01(risk):
    return rankdata(np.asarray(risk, float)) / max(
        len(risk), 1
    )  # average ranks in (0, 1]; the metric sees nothing else


class RankEnsemble:
    """A committee that votes with ranks, so log hazards, residuals and times need no common scale. members: list of factories."""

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


class ForkClinical:
    """v1 ensemble + a bag of four boosted Cox models + extra trees (the domain blend), then 22% weight on a
    depth-2 boosted Cox model that sees only clinical columns (patient, prior therapy, ECOG, quality of life).
    """

    def __init__(self, core, nosched, nthread=THREADS):
        self.core, self.nosched, self.nt = core, nosched, nthread
        self.clinical = [c for c in core if c.startswith(("p_", "m_", "r_", "s_", "e_", "q_"))]

    def fit(self, X, T, E):
        core, nos, nt = self.core, self.nosched, self.nt
        self.base = RankEnsemble(
            [
                lambda: CoxRidge(l2=1.0, cols=core),
                lambda: XGBCox(cols=nos, nthread=nt),
                lambda: ETMart(cols=core),
            ]
        ).fit(X, T, E)
        self.boost = [
            XGBCox(
                cols=c,
                seed=sd,
                max_depth=d,
                rounds=r,
                min_child_weight=8,
                reg_lambda=8.0,
                nthread=nt,
            ).fit(X, T, E)
            for c, sd, d, r in [
                (core, 31, 2, 340),
                (nos, 47, 2, 400),
                (nos, 89, 3, 245),
                (core, 97, 1, 540),
            ]
        ]
        self.trees = ETMart(cols=core, n=450, leaf=12, mf=0.18, seed=73).fit(X, T, E)
        self.small = XGBCox(cols=self.clinical, seed=57, rounds=300, max_depth=2, nthread=nt).fit(
            X, T, E
        )
        return self

    def old(self, X):
        ridge, xgb0, et0 = self.base.predict_members(X).T
        bag = np.mean([rank01(m.predict(X)) for m in self.boost], axis=0)
        dom = (
            0.23 * ridge
            + 0.47 * (0.25 * xgb0 + 0.75 * bag)
            + 0.30 * (0.55 * et0 + 0.45 * rank01(self.trees.predict(X)))
        )
        return 0.65 * self.base.predict(X) + 0.35 * dom

    def predict(self, X):
        return 0.78 * self.old(X) + 0.22 * rank01(self.small.predict(X))


# Table for the probit ensemble
PROBIT_COLUMNS = """
p_age p_age_young p_age_elderly p_age_1 p_age_2 p_age_3 p_age_4 p_age_5 p_meno p_age_x_meno p_stageinit p_st_1_2 p_st_3 p_denovo p_stagebsl p_logdx p_log_hist_days p_recurrent p_recurrent_logdx p_recency_rec_dx_1095
p_recency_rec_dx_365 p_rec_short_dfi_5y p_meta p_non_meta p_loc p_metaloc1 p_metaloc2 p_metaloc3 p_metaloc4 p_metaloc5 p_metaloc6 p_nmeta     
    p_rec1 p_rec2 p_rec3   p_grade p_high_grade p_grade1  p_high_grade_x_pm_rec p_ther1 p_ther2 p_ther3 p_ae_rib1
p_ae_rib2 m_n m_has m_reas_prog m_resp_pd m_early_res m_early_primary_res m_ongoing m_recency_start_365 m_recency_start_730 m_recency_start_1825 m_recency_end_365 m_recency_end_1095 m_last_start_over_dx m_last_end_over_dx
m_total_dur m_log_last_start m_log_last_end r_log_last_start r_log_last_end s_log_last m_cls5_recency m_cls2_recency m_cls2 m_set1_recency m_set2_recency m_set2 m_set3_recency m_set3 r_n r_recency_start_730 r_set1_recency
s_n s_recency_730 p_prior_max_recency p_prior_mean_recency p_prior_any_x_rec    v_PULSE_PRESSURE_mean v_PULSE_PRESSURE_last v_PULSE_PRESSURE_max v_MEAN_AP_mean v_PP_RATIO_mean
v_SHOCK_INDEX_mean v_SHOCK_INDEX_max v_FUSED_SHOCK_mean v_FUSED_SHOCK_last v_SYSBP_mean v_SYSBP_last v_DIABP_mean v_HRTRATE_mean v_FUSED_HR_mean v_FUSED_HR_max v_FUSED_HR_slope v_WEIGHT_last v_BMI_mean v_BSA_mean
v_wpct_last v_wpct_late v_wloss_ge3 p_ecog_x_shock p_pp_over_age g_QTCF_R_mean g_QTCF_R_last g_QTCF_R_delta g_QTINTERV_delta g_RR_R_mean g_EGHEARTRAT_delta g_qtcf_ge450 e_ECOG_first e_ECOG_last e_ECOG_mean e_ECOG_max
e_ECOG_slope e_ECOG_delta e_ECOG_dlate e_worse e_ever_ge1 e_ever_ge2 q_SCORE1_first q_SCORE1_mean q_SCORE2_first q_SCORE2_mean q_SCORE2_last q_SCORE3_mean q_SCORE4_mean q_SCORE5_first q_SCORE5_mean q_QS1_NET_first
q_QS1_NET_mean q_QS2_NET_first q_QS2_NET_mean q_GLOBAL_RESERVE_mean q_GLOBAL_RESERVE_first q_GLOBAL_RESERVE_last q_GLOBAL_RESERVE_delta q_ecog_x_symp q_ecog_x_res""".split()


def probit_table(base, tabs):
    """One row per patient: therapy fades with time, and each visit table adds a few physiological ratios."""
    b, A = base.set_index(ID), build_features(base, tabs).copy()
    blank = pd.Series(np.nan, index=A.index)
    a = lambda c: A[c] if c in A else blank
    n = lambda c: a(c).fillna(0)  # counts: nothing recorded means zero
    known = lambda flag, source: yes(flag).where(source.notna())
    fade = lambda days, tau: (1 / (1 + days.clip(lower=0) / tau)).fillna(0)
    log = lambda days: np.log1p(days.clip(lower=0))
    for c in (
        "m_n",
        "m_reas_prog",
        "m_resp_pd",
        "m_ongoing",
        "m_cls2",
        "m_set2",
        "m_set3",
        "r_n",
        "s_n",
    ):
        A[c] = n(c)
    med, rad, sur = (tabs[t] for t in PRIOR_TABLES)
    vs, ecg, qs1, qs2 = (tabs[t] for t in ("VS", "ECG", "QS1", "QS2"))
    since = lambda t, day, rows=None: (
        (-(t if rows is None else t[rows]).groupby(ID)[day].max()).reindex(A.index)
        if len(t)
        else blank
    )
    # patient
    age, stage, dx, grade = (
        b.AGEGROUP,
        b.STAGEINIT,
        a("p_dx_days"),
        a("p_grade"),
    )
    back, young, high = stage < 8, age <= 2, grade >= 3
    A["p_age_young"], A["p_age_elderly"], A["p_age_x_meno"] = (
        yes(young),
        yes(age >= 4),
        age * b.MENOSTAT,
    )
    for k in range(1, 6):
        A[f"p_age_{k}"] = yes(age == k)
    A["p_st_1_2"], A["p_st_3"], A["p_log_hist_days"] = (
        known(stage.between(1, 4), stage),
        known(stage.between(5, 7), stage),
        log(a("p_hist_days")),
    )
    A["p_recurrent"], A["p_recurrent_logdx"], A["p_rec_short_dfi_5y"] = (
        yes(back),
        log(dx.where(back)),
        yes(back & (dx < 1825)),
    )
    for tau in (1095, 365):
        A[f"p_recency_rec_dx_{tau}"] = fade(dx.fillna(1e6), tau).where(back, 0)
    A["p_non_meta"] = yes(b.META == 0)
    A["p_high_grade"], A["p_grade1"] = known(high, grade), known(grade == 1, grade)
    # prior therapy
    start, end, first = a("m_last_start"), a("m_last_end"), a("m_first_start")
    rad_start = since(rad, "RADIOSTARTDAY")
    A["m_has"], A["m_early_res"] = yes(n("m_n") > 0), yes(
        (n("m_reas_prog") > 0) | ((n("m_n") > 0) & (end <= 365))
    )
    A["m_early_primary_res"], A["m_total_dur"] = yes((n("m_set1") > 0) & (first <= 730)), (
        (med.PTMEDENDDAY - med.PTMEDSTARTDAY)
        .clip(lower=0)
        .groupby(med[ID])
        .sum()
        .reindex(A.index)
        .fillna(0)
        if len(med)
        else 0.0
    )
    for tau in (365, 730, 1825):
        A[f"m_recency_start_{tau}"] = fade(start, tau)
    for tau in (365, 1095):
        A[f"m_recency_end_{tau}"] = fade(end, tau)
    for name, days in dict(
        m_log_last_start=start,
        m_log_last_end=end,
        r_log_last_start=rad_start,
        r_log_last_end=a("r_last_end"),
        s_log_last=a("s_last"),
    ).items():
        A[name] = log(days)
    for name, value in (("last_start", start), ("last_end", end)):
        A[f"m_{name}_over_dx"] = value / dx.clip(lower=30)
    for k in (2, 5):
        A[f"m_cls{k}_recency"] = fade(
            since(med, "PTMEDSTARTDAY", med.PTMEDNAM == k) if len(med) else blank, 730
        )
    for k in (1, 2, 3):
        A[f"m_set{k}_recency"] = fade(
            since(med, "PTMEDSTARTDAY", med.PTMEDSET == k) if len(med) else blank, 730
        )
    A["r_recency_start_730"], A["s_recency_730"] = fade(rad_start, 730), fade(a("s_last"), 730)
    A["r_set1_recency"] = fade(
        since(rad, "RADIOSTARTDAY", rad.RADIOSET == 1) if len(rad) else blank, 730
    )
    latest = A[
        ["m_recency_start_730", "m_recency_end_365", "r_recency_start_730", "s_recency_730"]
    ]
    A["p_prior_max_recency"], A["p_prior_mean_recency"] = latest.max(axis=1), pd.concat(
        [latest, A.p_recency_rec_dx_1095], axis=1
    ).mean(axis=1)
    A["p_prior_any_x_rec"] = np.log1p(n("m_n") + n("r_n") + n("s_n")) * A.p_prior_max_recency
    A["p_high_grade_x_pm_rec"] = yes(high) * A.m_recency_start_730

    # visits: ratios are formed visit by visit, then summarised. Heart rates from vitals and ECG are pooled
    def add(table, day, value, name):
        if len(table) and (t := trajectory(table, day, value, name + "_")) is not None:
            t[name + "_delta"] = (t[name + "_last"] - t[name + "_first"]).where(
                table.dropna(subset=[day, value]).groupby(ID).size() >= 2
            )
            for c in t:
                A[c] = t[c]

    if len(vs):
        height, sys_, gap = (
            vs[ID].map(vs.groupby(ID).HEIGHT.median()),
            vs.SYSBP.replace(0, np.nan),
            vs.SYSBP - vs.DIABP,
        )
        vs = vs.assign(
            BSA=np.sqrt((height * vs.WEIGHT.astype(float)).clip(lower=0) / 3600.0),
            PULSE_PRESSURE=gap,
            MEAN_AP=vs.DIABP + gap / 3.0,
            SHOCK_INDEX=vs.HRTRATE / sys_,
            PP_RATIO=gap / sys_,
        )
        for v in ("BSA", "PULSE_PRESSURE", "MEAN_AP", "SHOCK_INDEX", "PP_RATIO"):
            add(vs, "VSTESTDAY", v, "v_" + v)
    if len(ecg):
        rr, rate = ecg.RRINTERV, ecg.EGHEARTRAT.where(ecg.EGHEARTRAT > 0)
        cube = lambda sec: ecg.QTINTERV / np.power(sec, 1.0 / 3.0)
        ecg = ecg.assign(
            QTCF_R=ecg.QTCFTIME.fillna(cube((rr / 1000.0).where(rr > 0)))
            .fillna(cube(60.0 / rate))
            .clip(300, 650),
            RR_R=rr.fillna(60000.0 / rate).clip(300, 1800),
        )
        for v in ("QTCF_R", "QTINTERV", "RR_R", "EGHEARTRAT"):
            add(ecg, "ECGDAY", v, "g_" + v)
    pulse = [
        t[[ID, day, v]].set_axis([ID, "DAY", "HR"], axis=1).dropna()
        for t, day, v in ((vs, "VSTESTDAY", "HRTRATE"), (ecg, "ECGDAY", "EGHEARTRAT"))
        if len(t)
    ]
    if pulse:
        add(pd.concat(pulse, ignore_index=True), "DAY", "HR", "v_FUSED_HR")
    if len(tabs["ECOG"]):
        add(tabs["ECOG"], "ECOGDAY", "ECOG", "e_ECOG")
    if len(qs1):
        add(qs1.assign(NET=qs1.SCORE2 - qs1.SCORE3), "QSDAY", "NET", "q_QS1_NET")
    if len(qs2):
        add(qs2.assign(NET=qs2.SCORE5 - qs2.SCORE4), "QSDAY", "NET", "q_QS2_NET")
    for s in ("mean", "last"):
        A[f"v_FUSED_SHOCK_{s}"] = a(f"v_FUSED_HR_{s}") / a(f"v_SYSBP_{s}").replace(0, np.nan)
    A["v_wpct_late"], A["v_wloss_ge3"], A["p_pp_over_age"] = (
        a("v_wpct"),
        known(a("v_wpct_last") <= -3.0, a("v_wpct_last")),
        a("v_PULSE_PRESSURE_mean") / age.clip(lower=1.0),
    )
    A["g_qtcf_ge450"], A["e_ever_ge1"], A["e_ever_ge2"] = (
        known(a("g_QTCF_R_max") >= 450.0, a("g_QTCF_R_max")),
        known(a("e_ECOG_max") >= 1, a("e_ECOG_max")),
        known(a("e_ECOG_max") >= 2, a("e_ECOG_max")),
    )
    score = lambda s: [a(f"q_SCORE{k}_{s}") for k in range(1, 6)]
    for s in ("mean", "first", "last"):
        q1, q2, q3, q4, q5 = score(s)
        A[f"q_GLOBAL_RESERVE_{s}"] = (q1 + q2 + q5 - q3 - q4) / 5.0
    q1, q2, q3, q4, q5 = score("mean")
    frail = a("e_ECOG_last").fillna(0.5) + 0.5 if "e_ECOG_last" in A else blank
    A["q_GLOBAL_RESERVE_delta"] = A.q_GLOBAL_RESERVE_last - A.q_GLOBAL_RESERVE_first
    A["q_ecog_x_symp"], A["q_ecog_x_res"], A["p_ecog_x_shock"] = (
        frail * (0.5 * (q3 + q4) / 100.0),
        frail * (1.0 - (q1 + q2 + q5) / 3.0 / 100.0),
        frail * A.v_FUSED_SHOCK_mean,
    )
    return A.reindex(columns=PROBIT_COLUMNS).astype(float)


# Probit ensemble
import torch
from scipy.stats import norm
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.preprocessing import SplineTransformer


class ProbitScale:
    """Median fill, clip to the 1st and 99th percentile, normal scores for columns with more than ten levels, standardise."""

    def __init__(self, X):
        self.median, self.low, self.high, self.levels = (
            X.median(),
            X.quantile(0.01),
            X.quantile(0.99),
            {},
        )
        Z = X.fillna(self.median).clip(self.low, self.high, axis=1)
        self.levels = {c: np.sort(Z[c].values) for c in Z if Z[c].nunique() > 10}
        Z = self.gauss(Z)
        self.mean, self.sd = Z.mean(), Z.std().replace(0, 1.0).fillna(1.0)

    def gauss(self, Z):
        for c, v in self.levels.items():
            Z[c] = norm.ppf(
                np.clip(
                    (
                        (
                            np.searchsorted(v, Z[c].values, side="left")
                            + np.searchsorted(v, Z[c].values, side="right")
                        )
                        * 0.5
                        + 0.5
                    )
                    / (len(v) + 1.0),
                    1e-4,
                    1 - 1e-4,
                )
            )
        return Z

    def __call__(self, X):
        return np.ascontiguousarray(
            (
                (
                    self.gauss(
                        X[self.median.index].fillna(self.median).clip(self.low, self.high, axis=1)
                    )
                    - self.mean
                )
                / self.sd
            )
            .fillna(0.0)
            .values
        )


class PairLoss:
    """Shared part of the rankers: who should come before whom. A model is whatever maps scaled rows to a risk."""

    def fit(self, X, T, E):
        self.scale = ProbitScale(X)
        before = (T[:, None] < T[None]) | ((T[:, None] == T[None]) & (E[None] == 0))
        self.learn(self.scale(X), T, E, *np.where(before & (E[:, None] == 1)))
        return self

    def predict(self, X):
        return self.risk(self.scale(X))


class PolyPairs(PairLoss):
    """Kernel with squares and pairwise products, logistic pair loss. `gap` weighs a pair by how far apart the two times are."""

    def __init__(self, gap=0.0, l2=0.015):
        self.gap, self.l2 = gap, l2

    def gram(self, A, B):
        line = (A @ B.T) / A.shape[1]
        return line + 0.30 * (line * line)

    def learn(self, Z, T, E, i, j):
        weight = (
            np.maximum(np.log(np.maximum(T[j], 1.0) / np.maximum(T[i], 1.0)), 1e-3) ** self.gap
            if self.gap > 0
            else np.ones(len(i))
        )
        weight = torch.from_numpy(weight / weight.sum())
        self.Z = torch.from_numpy(Z)
        K = self.gram(self.Z, self.Z)
        i, j = torch.from_numpy(i), torch.from_numpy(j)
        a = torch.zeros(len(Z), dtype=torch.float64, requires_grad=True)
        search = torch.optim.LBFGS([a], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")

        def loss():
            search.zero_grad()
            s = torch.clamp(K @ a, -30.0, 30.0)
            value = torch.sum(
                weight * torch.nn.functional.softplus(s[j] - s[i])
            ) + 0.5 * self.l2 * torch.dot(a, s)
            value.backward()
            return value

        search.step(loss)
        self.a = a.detach()

    def risk(self, Z):
        return (self.gram(torch.from_numpy(Z), self.Z) @ self.a).numpy()


class SplinePairs(PairLoss):
    """A ridge on every column plus smooth curves for sixteen of them."""

    CURVES = {
        "p_logdx",
        "m_recency_start_730",
        "m_recency_end_365",
        "m_last_start_over_dx",
        "v_PULSE_PRESSURE_mean",
        "v_SHOCK_INDEX_mean",
        "v_SYSBP_mean",
        "v_BMI_mean",
        "v_wpct_last",
        "g_QTINTERV_delta",
        "g_QTCF_R_mean",
        "g_EGHEARTRAT_delta",
        "q_GLOBAL_RESERVE_mean",
        "q_SCORE2_mean",
        "q_SCORE5_mean",
        "e_ECOG_mean",
    }

    def widen(self, Z):
        return np.ascontiguousarray(
            np.hstack([Z, 0.5 * ((self.curve.transform(Z[:, self.at]) - self.mean) / self.sd)])
        )

    def learn(self, Z, T, E, i, j):
        self.at = [k for k, c in enumerate(self.scale.median.index) if c in self.CURVES]
        self.curve = SplineTransformer(n_knots=4, degree=2, include_bias=False).fit(Z[:, self.at])
        B = self.curve.transform(Z[:, self.at])
        self.mean, self.sd = B.mean(axis=0), np.where(B.std(axis=0) > 1e-6, B.std(axis=0), 1.0)
        Z, n, m = self.widen(Z), len(T), len(i)

        def loss(w):
            s = np.clip(Z @ w, -30.0, 30.0)
            d = s[j] - s[i]
            g = expit(d) / m
            return (
                float(np.logaddexp(0.0, d).mean() + 0.5 * 2.0 * (w @ w)),
                Z.T @ (np.bincount(j, g, minlength=n) - np.bincount(i, g, minlength=n)) + 2.0 * w,
            )

        self.w = minimize(
            loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 400}
        ).x

    def risk(self, Z):
        return self.widen(Z) @ self.w


class SparsePairs(PairLoss):
    """Elastic net on the pair loss: 200 accelerated proximal steps."""

    def learn(self, Z, T, E, i, j, l1=0.002, l2=3.0):
        n, p = Z.shape
        w, y, k = np.zeros(p), np.zeros(p), 1.0
        step = 1.0 / (l2 + 0.5 * (Z * Z).sum(axis=1).mean() + 1e-6)
        for _ in range(200):
            s = np.clip(Z @ y, -30.0, 30.0)
            g = expit(s[j] - s[i]) / len(i)
            z = y - step * (
                Z.T @ (np.bincount(j, g, minlength=n) - np.bincount(i, g, minlength=n)) + l2 * y
            )
            new = np.sign(z) * np.maximum(np.abs(z) - step * l1, 0.0)
            k_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * k * k))
            y = new + ((k - 1.0) / k_new) * (new - w)
            w, k = new, k_new
        self.w = w

    def risk(self, Z):
        return Z @ self.w


class ProbitCox(PairLoss):
    """Ridge Cox regression on the same scaled columns."""

    def learn(self, Z, T, E, i, j, l2=1.5):
        o = np.argsort(-T, kind="stable")
        Z, t, e, n = Z[o], T[o], E[o].astype(float), len(T)
        last = np.searchsorted(-t, -t, side="right") - 1
        hit = e == 1

        def loss(beta):
            eta = np.clip(Z @ beta, -30.0, 30.0)
            eta -= eta.max()
            w = np.exp(eta)
            S0 = np.cumsum(w)[last]
            S1 = np.cumsum(w[:, None] * Z, axis=0)[last]
            return (
                float(-np.sum(e * (eta - np.log(S0))) / n + 0.5 * l2 * (beta @ beta)),
                -(Z[hit].sum(0) - (S1[hit] / S0[hit, None]).sum(0)) / n + l2 * beta,
            )

        self.w = minimize(
            loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 400}
        ).x

    def risk(self, Z):
        return Z @ self.w


class ScaledTimes:
    """CatBoost failure-time models with four noise scales, one per seed."""

    def __init__(self, seeds):
        self.seeds = seeds

    def fit(self, X, T, E):
        from catboost import CatBoostRegressor

        label = np.column_stack([T, np.where(E == 1, T, -1.0)])
        menu = [(0.60, 30.0, 600), (0.75, 35.0, 580), (0.55, 35.0, 620), (0.85, 30.0, 550)]
        self.models = [
            CatBoostRegressor(
                loss_function=f"SurvivalAft:dist=Normal;scale={sc}",
                iterations=it,
                depth=2,
                learning_rate=0.02,
                l2_leaf_reg=l2,
                rsm=0.35,
                subsample=0.75,
                random_seed=seed,
                thread_count=THREADS,
                verbose=False,
                allow_writing_files=False,
            ).fit(X.values, label)
            for seed, (sc, l2, it) in zip(self.seeds, menu * 3)
        ]
        return self

    def predict(self, X):
        return np.mean([-m.predict(X.values) for m in self.models], axis=0)


def probit(risk):
    """Ranks turned into normal scores; with four patients or fewer, centred ranks."""
    r = pd.Series(np.asarray(risk, float)).rank().values
    return (
        r / max(len(r), 1) - 0.5
        if len(r) <= 4
        else norm.ppf(np.clip((r - 0.5) / len(r), 1e-4, 1 - 1e-4))
    )


class ProbitEnsemble:
    """caoyupeng's recipe: six rankers, each fitted on repeated folds and once on everybody, averaged as normal scores. repeats=0 skips the folds."""

    def __init__(self, repeats=5):
        self.repeats = repeats

    def members(self):
        return {
            "kernel": (0.26, lambda s: PolyPairs()),
            "kernel, far pairs first": (0.16, lambda s: PolyPairs(gap=0.35)),
            "splines": (0.10, lambda s: SplinePairs()),
            "elastic net": (0.08, lambda s: SparsePairs()),
            "ridge Cox": (0.10, lambda s: ProbitCox()),
            "CatBoost, failure time": (
                0.30,
                lambda s: ScaledTimes(
                    [11 + s, 29 + s, 47 + s, 73 + s]
                    if s is not None
                    else [101 + 37 * k for k in range(12)]
                ),
            ),
        }

    def fit(self, X, T, E):
        T, E, X = (
            np.asarray(T, float),
            np.asarray(E, int),
            X[[c for c in PROBIT_COLUMNS if c in X]],
        )
        self.columns = [
            c
            for c in X
            if X[c].nunique() > 1 and (X[c].fillna(0) != X[c].fillna(0).mode().iloc[0]).sum() >= 10
        ]
        X = X[self.columns]
        folds = make_folds(T, E, 5, self.repeats, 2026)
        self.bags, self.full, self.oof = {}, {}, {}
        for name, (_, make) in self.members().items():
            self.bags[name], self.full[name], seen = (
                [],
                make(None).fit(X, T, E),
                np.zeros((self.repeats, len(T))),
            )
            for k, (r, a, b) in enumerate(folds):
                m = make(7 * k).fit(X.iloc[a], T[a], E[a])
                self.bags[name].append(m)
                seen[r, b] = probit(m.predict(X.iloc[b]))
            self.oof[name] = [cindex(T, E, s) for s in seen]
        return self

    def predict(self, X):
        X, total = X[self.columns], 0.0
        for name, (weight, _) in self.members().items():
            one = probit(self.full[name].predict(X))
            bag = self.bags[name]
            if bag:
                one = 0.5 * probit(sum(probit(m.predict(X)) / len(bag) for m in bag)) + 0.5 * one
            total = total + weight * probit(one)
        return rank01(total)


# Tables of the other recipes
def by_day(table, day, value, old="drop"):
    """One measurement after taking the median of each day. Days before -365 are dropped, or counted as day -365 with old="clip".
    base: the reading nearest to day 0, up to day 14. recent: the last one after day 14. change: recent minus base.
    """
    t = table[[ID, day, value]].dropna(subset=[day])
    t = t.assign(**{day: t[day].clip(lower=-365)}) if old == "clip" else t[t[day] >= -365]
    d = t.groupby([ID, day])[value].median().dropna().reset_index()
    g = d.groupby(ID)[value]
    out = g.agg(["last", "median", "mean", "max"])
    near = d[d[day] <= 14].assign(far=lambda z: z[day].abs()).sort_values([ID, "far", day])
    out["base"] = near.groupby(ID)[value].first()
    out["recent"] = d[d[day] > 14].groupby(ID)[value].last()
    out["change"] = out.recent - out.base
    return out


SITES, RECEPTORS = [f"METALOC{k}" for k in range(1, 7)], [f"RECSTATUS{k}" for k in (1, 2, 3)]


def grade_known(b):
    return b.HISTGRAD.where(b.HISTGRAD.between(1, 4))


def trio_tables(base, tabs):
    """Roman M's views of a patient. core: disease, prior care, ECOG, vitals and quality of life. full: core plus everything that was recorded.
    compact: full without vitals, ECG, adverse events, history and medications. tree: compact plus six raw columns. raw: the patient table alone.
    """
    b = base.set_index(ID)
    ids = b.index
    plain = [
        "AGEGROUP",
        "MENOSTAT",
        "STAGEINIT",
        "STAGEBSL",
        "HISTGRAD",
        "META",
        "LOC",
        *SITES,
        *RECEPTORS,
        *[f"THERAPY{k}" for k in range(1, 5)],
    ]
    core = (
        b[plain]
        .astype(float)
        .assign(
            HISTGRAD=grade_known(b),
            sites=b[SITES].sum(axis=1, min_count=1),
            history=np.log1p((-b.STAGEINITDAY).clip(0, 365 * 40)),
            stage_change=b.STAGEBSL - b.STAGEINIT,
        )
    )
    rest = (
        b[["AEACNRIB", *TOTALS]]
        .assign(AEACNRIB=b.AEACNRIB.fillna(0))
        .assign(**{f"ETHNIC_{k}": yes(b.ETHNIC == k) for k in (1, 2, 3, 97, 98)})
    )
    logs = []
    for block in SPARSE:
        c = b[[x for x in b if x.startswith(block)]].fillna(0)
        rest[block + "distinct"], rest[block + "total"] = (c > 0).sum(axis=1), c.sum(axis=1)
        logs.append(np.log1p(c))
    codes = {}
    for name, days, kinds in (
        (
            "PriorMED",
            ["PTMEDSTARTDAY", "PTMEDENDDAY"],
            ["PTMEDNAM", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"],
        ),
        ("PriorRAD", ["RADIOSTARTDAY", "RADIOENDDAY"], ["RADIOSET", "RADIOLOC"]),
        ("PriorSUR", ["SURGERYDAY"], ["SURGERYRESIDIS"]),
    ):
        t = tabs[name]
        core[name + "_count"] = t.groupby(ID).size().reindex(ids, fill_value=0)
        for day in days:
            latest = t.groupby(ID)[day].max()
            core[f"{name}_{day}_last"] = np.sign(latest) * np.log1p(latest.abs())
        codes |= {
            f"{kind}_{v}": tally(t, t[kind] == v).reindex(ids, fill_value=0)
            for kind in kinds
            for v in (0, 1, 2, 3, 4, 5, 6, 98, 99)
        }
    rest = pd.concat([rest, pd.DataFrame(codes, index=ids)], axis=1)
    vs = tabs["VS"]
    vs = vs.assign(
        BMI=vs.WEIGHT / (vs.HEIGHT.where(vs.HEIGHT.between(100, 230)) / 100) ** 2,
        PULSE=vs.SYSBP - vs.DIABP,
    )
    for name, day, values in (
        ("ECOG", "ECOGDAY", "ECOG"),
        ("VS", "VSTESTDAY", "HRTRATE DIABP SYSBP WEIGHT HEIGHT BMI PULSE"),
        ("ECG", "ECGDAY", "QTCFTIME QTINTERV QRSINTERV PRINTERV RRINTERV EGHEARTRAT"),
        ("QS1", "QSDAY", "SCORE1 SCORE2 SCORE3"),
        ("QS2", "QSDAY", "SCORE4 SCORE5"),
    ):
        t = vs if name == "VS" else tabs[name]
        days = (
            t[[ID, day]]
            .dropna()
            .assign(d=lambda z: z[day].clip(lower=-365))
            .drop_duplicates([ID, "d"])
        )
        g = days.groupby(ID).d
        rest[
            [f"{name}_{x}" for x in ("visits", "first_day", "last_day", "span", "after_day_14")]
        ] = pd.DataFrame(
            dict(
                n=g.size().reindex(ids, fill_value=0),
                a=g.min().reindex(ids),
                z=g.max().reindex(ids),
                span=(g.max() - g.min()).reindex(ids),
                late=days[days.d > 14].groupby(ID).size().reindex(ids, fill_value=0),
            )
        )
        for v in values.split():
            s = by_day(t, day, v, "clip").reindex(ids)
            home, away = (rest, ()) if name == "ECG" else (core, ("recent", "median"))
            order = ("base", "recent", "last", "change", "median")
            for x in order:
                (rest if x in away else home)[f"{name}_{v}_{x}"] = s[x]
    core, full = (
        core.replace([np.inf, -np.inf], np.nan),
        pd.concat([core, rest, *logs], axis=1).replace([np.inf, -np.inf], np.nan).copy(),
    )
    compact = full[
        [
            c
            for c in full
            if not c.startswith(("VS_", "ECG_", "CM", "MH", "SAE", "CTC", "AEACNRIB", "THERAPY"))
        ]
    ]
    six = ["STAGEINITDAY", *[f"THERAPY{k}" for k in range(1, 6)]]
    raw = (
        b[
            [
                "AGEGROUP",
                "MENOSTAT",
                "STAGEINIT",
                "STAGEBSL",
                "STAGEINITDAY",
                "META",
                "LOC",
                "HISTGRAD",
                *SITES,
                *RECEPTORS,
                *six[1:],
            ]
        ]
        .astype(float)
        .replace({"HISTGRAD": {99: np.nan}})
    )
    return {
        k: v.astype(float)
        for k, v in dict(
            core=core,
            full=full,
            compact=compact,
            tree=compact.join(raw[six].add_prefix("raw_")),
            raw=raw,
        ).items()
    }


def domain_pair_table(base, tabs):
    """Malyshev Danil's 43 clinical columns. Here a baseline is the last reading up to day 7, and the three totals are percentiles inside the group
    that is being ranked, because a trial writes down more events than a clinic does."""
    b = base.set_index(ID)
    med, rad, sur = (tabs[t] for t in PRIOR_TABLES)
    n = lambda s: s.reindex(b.index).fillna(0).astype(float)

    def raw(table, day, value):
        d = table[[ID, day, value]].dropna().sort_values([ID, day])
        g = d.groupby(ID)[value]
        out = g.agg(["first", "last", "max", "mean"])
        out["base"] = d[d[day] <= 7].groupby(ID)[value].last()
        out["base"] = out.base.fillna(out["first"])
        return out.assign(change=out["last"] - out.base).reindex(b.index)

    vs = tabs["VS"].assign(BMI=lambda t: t.WEIGHT / (t.HEIGHT / 100) ** 2)
    ecog, s1, s2, s3 = raw(tabs["ECOG"], "ECOGDAY", "ECOG"), *(
        raw(tabs["QS1"], "QSDAY", f"SCORE{k}") for k in (1, 2, 3)
    )
    kg = raw(vs, "VSTESTDAY", "WEIGHT")
    A = pd.DataFrame(
        dict(
            age=b.AGEGROUP,
            meno=yes(b.MENOSTAT == 2),
            denovo=yes(b.STAGEINIT == 8),
            since=np.log1p((-b.STAGEINITDAY).clip(lower=0)),
            sites=b[SITES].sum(axis=1, min_count=1),
        )
    )
    A[SITES + RECEPTORS] = b[SITES + RECEPTORS]
    A["grade"] = b.HISTGRAD.where(b.HISTGRAD < 90)
    A[[f"THERAPY{k}" for k in range(1, 5)]] = b[[f"THERAPY{k}" for k in range(1, 5)]]
    A["ecog"], A["ecog_max"], A["lines"], A["stopped_pd"] = (
        ecog.base,
        ecog["max"],
        n(med.groupby(ID).size()),
        yes(n(tally(med, med.PTMEDREAS == 1)) > 0),
    )
    A["first_start"], A["last_end"], A["rad"], A["sur"] = (
        med.groupby(ID).PTMEDSTARTDAY.min(),
        med.groupby(ID).PTMEDENDDAY.max(),
        n(rad.groupby(ID).size()),
        n(sur.groupby(ID).size()),
    )
    A["q1"], A["q2"], A["q5"], A["sysbp"] = (
        s1.base,
        s2.base,
        raw(tabs["QS2"], "QSDAY", "SCORE5").base,
        raw(vs, "VSTESTDAY", "SYSBP")["mean"],
    )
    A[["CTCCOUNT", "SAECOUNT", "MHCOUNT"]], A["dose_action"], A["bmi"] = (
        b[["CTCCOUNT", "SAECOUNT", "MHCOUNT"]].rank(pct=True),
        yes(b.AEACNRIB.notna()),
        raw(vs, "VSTESTDAY", "BMI").base,
    )
    A["q1_change"], A["q3_change"], A["ecog_change"], A["weight_change"] = (
        s1.change,
        s3.change,
        ecog.change,
        kg["last"] / kg["first"] - 1,
    )
    A["advanced_lines"], A["advanced"], A["META"] = (
        n(tally(med, med.PTMEDSET == 3)),
        yes(n(tally(med, med.PTMEDSET == 3)) > 0),
        b.META,
    )
    return A.astype(float)


def recency_table(base, tabs):
    """goodpjw2008's columns: 43 on disease and prior therapy, which fades as exp(-years), then 14 averages of the visit tables."""
    b = base.set_index(ID)
    med, rad, sur = (tabs[t] for t in PRIOR_TABLES)
    n = lambda s: s.reindex(b.index).fillna(0).astype(float)
    fade = lambda day: np.exp(-(-day).clip(lower=0) / YEAR).reindex(b.index).fillna(0)
    newest = lambda t, day, rows=slice(None): t[rows].groupby(ID)[day].max()
    end, began = med.PTMEDENDDAY, med.PTMEDSTARTDAY
    has = lambda rows: yes(n(tally(med, rows)) > 0)
    A = pd.DataFrame(
        dict(
            age=b.AGEGROUP,
            premeno=yes(b.MENOSTAT == 1),
            denovo=yes(b.STAGEINIT == 8),
            since=np.log1p((-b.STAGEINITDAY).clip(lower=0)),
            meta=b.META,
            loc=b.LOC,
        )
    )
    A[SITES] = b[SITES]
    A["sites"] = b[SITES].sum(axis=1, min_count=1)
    A[RECEPTORS] = b[RECEPTORS]
    A["grade"], A["THERAPY1"], A["THERAPY3"] = grade_known(b), b.THERAPY1, b.THERAPY3
    A["lines"], A["stopped_pd"], A["best_pd"], A["advanced"] = (
        n(med.groupby(ID).size()),
        n(tally(med, med.PTMEDREAS == 1)),
        n(tally(med, med.PTMEDBRESP == 4)),
        n(tally(med, med.PTMEDSET == 3)),
    )
    A["f_end"], A["f_start"], A["f_first"] = (
        fade(newest(med, "PTMEDENDDAY").fillna(newest(med, "PTMEDSTARTDAY"))),
        fade(newest(med, "PTMEDSTARTDAY")),
        fade(med.groupby(ID).PTMEDSTARTDAY.min()),
    )
    A["f_rad"], A["f_sur"], A["f_relapse"] = (
        fade(newest(rad, "RADIOENDDAY")),
        fade(newest(sur, "SURGERYDAY")),
        fade(b.STAGEINITDAY.where(b.STAGEINIT != 8)),
    )
    for name, rows in (
        ("f_pd", med.PTMEDREAS == 1),
        ("f_adjuvant", med.PTMEDSET == 1),
        ("f_class5", med.PTMEDNAM == 5),
    ):
        A[name] = fade(newest(med, "PTMEDENDDAY", rows))
    ecog = by_day(tabs["ECOG"], "ECOGDAY", "ECOG").reindex(b.index)
    A[["ecog", "ecog_last", "ecog_max"]] = ecog[["base", "last", "max"]]
    A["within_1y"], A["within_6m"], A["pd_1y"], A["adv"] = (
        has((end > -365) | end.isna()),
        has((end > -183) | end.isna()),
        has((med.PTMEDREAS == 1) & (end > -365)),
        has(med.PTMEDSET == 3),
    )
    A["adv_or_pd"] = A[["adv", "pd_1y"]].max(axis=1)
    self_reported = [("QS1", 1), ("QS1", 2), ("QS1", 3), ("QS2", 4), ("QS2", 5)]
    vs, ecg = tabs["VS"], tabs["ECG"]
    height = vs.HEIGHT.where(vs.HEIGHT.between(130, 210)).groupby(vs[ID]).median()
    vs = vs.assign(PULSE=vs.SYSBP - vs.DIABP, BMI=vs.WEIGHT / (vs[ID].map(height) / 100) ** 2)
    ecg = ecg.assign(QTCFTIME=ecg.QTCFTIME.clip(300, 650), RRINTERV=ecg.RRINTERV.clip(300, 1600))
    kg = by_day(vs, "VSTESTDAY", "WEIGHT")
    for v in ("PULSE", "SYSBP", "HRTRATE", "BMI"):
        A["mean_" + v] = by_day(vs, "VSTESTDAY", v)["mean"]
    A["weight_change"] = 100 * kg.change / kg.base
    A["mean_RR"], A["mean_QTCF"], A["change_QT"] = (
        by_day(ecg, "ECGDAY", "RRINTERV")["mean"],
        by_day(ecg, "ECGDAY", "QTCFTIME")["mean"],
        by_day(ecg, "ECGDAY", "QTINTERV").change,
    )
    for t, k in self_reported:
        A[f"mean_SCORE{k}"] = by_day(tabs[t], "QSDAY", f"SCORE{k}")["mean"]
    A["mean_ecog"] = ecog["mean"]
    return A.astype(float)


MEASURED = 14  # the last 14 columns of recency_table


def landmark_table(base, tabs):
    """AlekseiProvorov's columns for SurvivalPFN. Visits count in two windows only, day -45 to 14 and day 56 to 99, so that patients with many visits and with few mean the same thing."""
    b = base.set_index(ID)
    med = tabs["PriorMED"].sort_values([ID, "PTMEDSTARTDAY"])
    med = med[med.PTMEDSTARTDAY <= 0]
    g = med.groupby(ID)
    known = lambda flag, col: yes(flag).where(b[col].notna())
    among = lambda ids: pd.Series(b.index.isin(ids).astype(float), index=b.index)
    n = lambda s: s.reindex(b.index).fillna(0)
    grade = grade_known(b)
    A = b[
        [
            "AGEGROUP",
            "MENOSTAT",
            "META",
            "LOC",
            "STAGEINIT",
            "STAGEBSL",
            *SITES,
            *RECEPTORS,
            *[f"THERAPY{k}" for k in range(1, 5)],
        ]
    ].astype(float)
    A["grade_high"], A["old"], A["denovo"], A["late_stage"] = (
        yes(grade >= 3).where(grade.notna()),
        known(b.AGEGROUP >= 4, "AGEGROUP"),
        known(b.STAGEINIT == 8, "STAGEINIT"),
        known(b.STAGEINIT >= 5, "STAGEINIT"),
    )
    A["sites"], A["since"], A["new"] = (
        b[SITES].sum(axis=1, min_count=1),
        np.log1p((-b.STAGEINITDAY).clip(lower=0) / YEAR),
        known(b.STAGEINITDAY >= -365, "STAGEINITDAY"),
    )
    A["prior"], A["classes"], A["lines"] = (
        among(med[ID]),
        n(g.PTMEDNAM.nunique()),
        np.log1p(n(g.size())),
    )
    for k in (1, 2, 3):
        A[f"setting{k}"] = among(med[ID][med.PTMEDSET == k])
    for c in ("PTMEDBRESP", "PTMEDREAS"):
        A["last_" + c] = g[c].last()  # .last() skips blanks
    end = med[med.PTMEDENDDAY <= 0].groupby(ID).PTMEDENDDAY.max()
    A["pd"] = among(med[ID][(med.PTMEDREAS == 1) | (med.PTMEDBRESP == 4)])
    A["free"], A["ended_lately"] = np.log1p(-end / YEAR), yes(end >= -365)
    A["radiation"], A["surgery"] = among(tabs["PriorRAD"][ID]), among(tabs["PriorSUR"][ID])

    def windows(t, day, value, name):
        d = t.assign(value=value)[[ID, day, "value"]].dropna()
        A[name + "_base"], A[name + "_last"] = (
            d[d[day].between(*w)].groupby(ID).value.median() for w in ((-45, 14), (56, 99))
        )
        return A[name + "_last"] - A[name + "_base"]

    names = []
    for t, day, c, scale, zero in (
        ("ECOG", "ECOGDAY", "ECOG", 1 / 4, 0),
        ("QS1", "QSDAY", "SCORE1", -0.01, 1),
        ("QS1", "QSDAY", "SCORE2", -0.01, 1),
        ("QS1", "QSDAY", "SCORE3", 0.01, 0),
        ("QS2", "QSDAY", "SCORE4", 0.01, 0),
        ("QS2", "QSDAY", "SCORE5", -0.01, 1),
    ):
        A[c + "_change"] = windows(tabs[t], day, (tabs[t][c] * scale + zero).clip(0, 1), c)
        names.append(c)  # every score from 0 (well) to 1 (ill)
    for w in ("base", "last", "change"):
        A["burden_" + w] = A[[f"{c}_{w}" for c in names[1:]]].mean(axis=1)
    for w in ("base", "last"):
        A["unwell_" + w] = yes(A["ECOG_" + w] > 0).where(A["ECOG_" + w].notna())
    vs = tabs["VS"]
    pulse = vs.SYSBP - vs.DIABP
    for c, v in (
        ("WEIGHT", vs.WEIGHT),
        ("HRTRATE", vs.HRTRATE),
        ("SYSBP", vs.SYSBP),
        ("pulse", pulse),
        ("rate_to_pressure", vs.HRTRATE / vs.SYSBP.replace(0, np.nan)),
    ):
        windows(vs, "VSTESTDAY", v, c)
    A["weight_change"] = (A.WEIGHT_last - A.WEIGHT_base) / A.WEIGHT_base.replace(0, np.nan)
    return A.astype(float).replace([np.inf, -np.inf], np.nan)


# Learners of the other recipes
from sklearn.model_selection import RepeatedStratifiedKFold


def scaling(centre="mean", ddof=1, floor=None, percentiles=True, limit=None):
    """Median fill without a flag for missing values, then z-scores. floor: smallest spread to divide by. limit: cut the z-scores there."""

    def fitted(X):
        X = X.astype(float)
        X = X.loc[:, X.nunique() > 1] if limit else X
        cols, med, band = X.columns, X.median().fillna(0), (X.quantile(0.01), X.quantile(0.99))
        fill = lambda X: (
            X[cols].astype(float).clip(*band, axis=1) if percentiles else X[cols].astype(float)
        ).fillna(med)
        Z = fill(X)
        mid = Z.mean() if centre == "mean" else med
        sd = Z.std(ddof=ddof)
        sd = sd.clip(lower=floor) if floor else sd.replace(0, 1)
        return (
            lambda X: ((fill(X) - mid) / sd)
            .clip(*((-limit, limit) if limit else (None, None)))
            .values
        )

    return fitted


class LineCox(Ranker):
    """Ridge Cox with a free choice of scaling; the loss is a mean over events. by_opponents (caoyupeng): an event counts as often as there are patients it should be ranked before."""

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
    """A straight line fitted on pairs: who should come before whom. balance (caoyupeng): a pair counts less when its patients are in many pairs. most (goodpjw2008): use a random part of the pairs."""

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
    """Chance that a patient has not dropped out before `day` (Kaplan-Meier with progression and dropout swapped)."""
    days, at, size = np.unique(T, return_inverse=True, return_counts=True)
    left = size[::-1].cumsum()[::-1]
    return np.r_[1, np.cumprod(1 - np.bincount(at, 1 - E) / left)][
        np.searchsorted(days, day, side="left")
    ]


def cat_yes_no(seed=0, trees=250, depth=4, rate=0.035, l2=12):
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        iterations=trees,
        depth=depth,
        learning_rate=rate,
        l2_leaf_reg=l2,
        random_seed=seed,
        thread_count=THREADS,
        verbose=False,
        allow_writing_files=False,
    )


def hist_yes_no():
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_iter=125, max_leaf_nodes=5, learning_rate=0.045, l2_regularization=6
    )


class ByDay(Ranker):
    """ "Has the disease progressed before day h?" for several h, averaged. Who dropped out before h is left out, and the others weigh more in return."""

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
        return np.mean(
            [m.predict_proba(X.values.astype(float))[:, 1] for m in self.models], axis=0
        )


class Filled(Ranker):
    """Fills blanks with the training medians before the model sees them, so that a missing value cannot act as a signal (Malyshev Danil, goodpjw2008)."""

    def __init__(self, inner, cols=None):
        self.inner, self.cols = inner, cols

    def learn(self, X, T, E):
        self.med = X.median().fillna(0)
        self.inner.fit(X.fillna(self.med), T, E)

    def risk(self, X):
        return self.inner.predict(X.fillna(self.med))


class CatCox(Ranker):
    """CatBoost with the Cox loss (Roman M)."""

    def __init__(self, seed, cols=None):
        self.seed, self.cols = seed, cols

    def learn(self, X, T, E):
        from catboost import CatBoostRegressor

        self.m = CatBoostRegressor(
            loss_function="Cox",
            iterations=420,
            depth=4,
            learning_rate=0.035,
            l2_leaf_reg=12,
            random_seed=self.seed,
            thread_count=THREADS,
            verbose=False,
            allow_writing_files=False,
        ).fit(X.values, np.where(E == 1, T, -T))

    def risk(self, X):
        return self.m.predict(X.values)


class SurvivalPFN(Ranker):
    """SurvivalPFN v0.1 (Shi-ang Qi, Vahid Balazadeh and collaborators): a transformer trained on synthetic survival tables that reads our training patients as context. Runs on the CPU. Ranks by median and by mean time without progression, one half each."""

    SHA = "a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb"

    def learn(self, X, T, E):
        import hashlib, pathlib, sys, torch

        folder = pathlib.Path(os.environ.get("NOVARTIS_PFN_PATH", "/kaggle/input"))
        weights = next(folder.rglob("survivalpfn_v0.1.pt"))
        assert hashlib.sha256(weights.read_bytes()).hexdigest() == self.SHA
        sys.path.insert(0, str(next(folder.rglob("survival_estimator.py")).parent.parent))
        os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
        from survivalpfn import SurvivalEstimator

        torch.manual_seed(19)
        self.use = X.columns[X.nunique() > 1]
        self.m = SurvivalEstimator(device="cpu", model_path=str(weights)).fit(
            X=X[self.use].values.astype(np.float32),
            T=(T - 99).astype(np.float32),
            delta=E.astype(np.float32),
        )

    def risk(self, X):
        curve = self.m.predict_event_distribution(X[self.use].values.astype(np.float32))
        return 0.5 * rank01(-curve.median().detach().numpy()) + 0.5 * rank01(
            -curve.rmst().detach().numpy()
        )


# Interval hazard
class IntervalHazard(Ranker):
    """caoyupeng's discrete hazard: one row per patient and interval survived so far, and CatBoost says whether the disease progresses in it. Early intervals count more."""

    edges, share = np.array([0, 90, 180, 365, 540, 730, 1095, 1825, np.inf]), np.array(
        [1.2, 1.2, 1.1, 1.0, 0.9, 0.8, 0.7, 0.5]
    )

    def __init__(self, settings):
        self.settings = settings  # (seed, depth, l2) of each model

    def learn(self, X, T, E):
        t = T - 99
        who, k = np.nonzero(t[:, None] > self.edges[:-1])
        now = (t[who] <= self.edges[k + 1]) & (E[who] == 1)
        rows = np.column_stack([X.values[who], k])
        self.models = [
            cat_yes_no(seed, 320, depth, 0.035, l2).fit(rows, now.astype(int))
            for seed, depth, l2 in self.settings
        ]

    def risk(self, X):
        n, K = len(X), len(self.share)
        rows = np.column_stack([np.tile(X.values, (K, 1)), np.repeat(np.arange(K), n)])
        total = 0
        for m in self.models:
            free = np.cumprod(
                1 - m.predict_proba(rows)[:, 1].reshape(K, n).clip(1e-6, 1 - 1e-6), axis=0
            )
            total = total + rank01(-self.share @ free) / len(self.models)
        return total


class BaggedHazard(Ranker):
    """IntervalHazard on repeated folds and the full training data, one half each."""

    def __init__(self, cols=None, repeats=5):
        self.cols = cols
        self.repeats = repeats

    def learn(self, X, T, E):
        layer = 4 * E.astype(int) + pd.qcut(T, 4, labels=False)
        folds = RepeatedStratifiedKFold(
            n_splits=5, n_repeats=self.repeats, random_state=2026
        ).split(X, layer)
        self.bag = [
            IntervalHazard([(11 + k // 5, 4, 15.0), (47 + k // 5, 3, 18.0)]).fit(
                X.iloc[a], T[a], E[a]
            )
            for k, (a, _) in enumerate(folds)
        ]
        self.all = IntervalHazard(
            [
                (11, 4, 15.0),
                (29, 3, 18.0),
                (47, 4, 16.0),
                (73, 3, 16.0),
                (101, 4, 14.0),
                (131, 3, 15.0),
            ]
        ).fit(X, T, E)

    def risk(self, X):
        return rank01(np.mean([rank01(m.predict(X)) for m in self.bag], axis=0)) + rank01(
            self.all.predict(X)
        )


# Cox trio
class ClinicalTrio:
    """Roman M's recipe: CatBoost Cox, "progressed by day h?" and ridge Cox on three views of the patient, then a boosted and a plain Cox model. caoyupeng fits it with five seeds instead of three."""

    seeds, days = (512, 539, 584, 617, 701), (249, 399, 639)
    mix = {
        "registry": {
            ("full", "cat"): 0.325,
            ("core", "cat"): 0.10,
            ("full", "line"): 0.075,
            ("core", "days"): 0.20,
            ("full", "days"): 0.30,
        },
        "trial": {
            ("core", "cat"): 0.36,
            ("full", "cat"): 0.12,
            ("core", "line"): 0.12,
            ("core", "days"): 0.40,
        },
    }

    def fit(self, V, T, E):
        def filled_enough(X):
            return list(
                X.columns[
                    (X.nunique(dropna=False) > 1)
                    & (X.notna().sum() >= 12)
                    & (X.fillna(0) != 0).sum().ge(8)
                ]
            )

        self.models = {}
        for view in ("core", "full", "compact"):
            X = V[view]
            cols = filled_enough(X)
            steady = scaling("median", floor=0.25)
            self.models[view, "line"] = [
                LineCox(0.30 if view == "core" else 0.60, cols, steady).fit(X, T, E)
            ]
            self.models[view, "cat"] = [CatCox(s, cols).fit(X, T, E) for s in self.seeds]
            self.models[view, "days"] = [
                ByDay(self.days, lambda s=s: cat_yes_no(s), cols).fit(X, T, E) for s in self.seeds
            ]
        self.tree = XGBCox(seed=57, rounds=300).fit(V["tree"], T, E)
        self.plain = LineCox(0.1, None, scaling(ddof=0, percentiles=False, limit=5)).fit(
            V["raw"], T, E
        )
        return self

    def predict(self, V, study):
        rank = lambda view, kind: rank01(
            np.mean([m.predict(V[view]) for m in self.models[view, kind]], axis=0)
        )
        panel = 0.65 * sum(w * rank(*k) for k, w in self.mix[study].items()) + 0.35 / 3 * sum(
            rank("compact", kind) for kind in ("cat", "days", "line")
        )
        return (
            0.63 * panel
            + 0.22 * rank01(self.tree.predict(V["tree"]))
            + 0.15 * rank01(self.plain.predict(V["raw"]))
        )


# caoyupeng's published shares
SHARES = pd.DataFrame(
    {
        "registry": [0.39, 0.20, 0.19, 0.10, 0.05, 0.03, 0.04],
        "trial": [0.42, 0.21, 0.21, 0.08, 0.04, 0.02, 0.02],
    },
    index=[
        "Clinical panel",
        "Cox trio",
        "Day 100",
        "Probit",
        "Interval hazard",
        "Clinical pairs",
        "Study model",
    ],
)
WEEKS = (180, 250, 350, 450, 600, 800, 1100)
YEARS = (182, 365, 548, 730)


# The seven rankers, fitted on one set of patients
class StudyEnsemble:
    """Fit the seven ranking components with one shared set of training patients."""

    def tables(self, base, tabs):
        """Prepare the same measurements for training and prediction.

        Parameters:
            base: One row per patient.
            tabs: Visit and treatment tables for these patients.
        Return:
            Feature tables in patient order.
        """
        aligned = {}
        for name, columns in self.layout.items():
            table = tabs[name].reindex(columns=columns)
            for column in columns:
                if column != ID:
                    table[column] = table[column].astype(float)
            aligned[name] = table

        wide = build_features(base, aligned).reset_index(drop=True)
        return {
            "wide": wide,
            "probit": probit_table(base, aligned),
            "trio": trio_tables(base, aligned),
            "pair": domain_pair_table(base, aligned),
            "recent": recency_table(base, aligned),
            "landmark": landmark_table(base, aligned),
        }

    def fit(self, base, tabs, days, events, quick=False):
        """Train on registry patients only.

        Parameters:
            base: Patient records in the training split.
            tabs: Related visits and prior treatments.
            days: Last follow-up or progression day.
            events: One for observed progression and zero for censoring.
            quick: Use one repeat per bagged model for the fold comparison.
        Return:
            Fitted ensemble.
        """
        self.layout = {}
        for name, table in tabs.items():
            self.layout[name] = list(table.columns)

        features = self.tables(base, tabs)
        self.wide = usable_columns(features["wide"])
        wide = features["wide"][self.wide]
        menu = feature_sets(self.wide)
        core = menu["CORE"]
        clinical = []
        for column in core:
            if column.startswith(("p_", "m_", "r_", "s_", "e_", "q_")):
                clinical.append(column)

        probit_repeats = 10
        hazard_repeats = 5
        if quick:
            probit_repeats = 1
            hazard_repeats = 1

        self.panel = ForkClinical(core, menu["NOSCHED"]).fit(wide, days, events)
        self.trio = ClinicalTrio().fit(features["trio"], days, events)
        self.cox = CoxRidge(0.15, clinical).fit(wide, days, events)
        self.opponents = LineCox(0.25, clinical, by_opponents=True).fit(wide, days, events)
        self.pairs = LinePairs(0.30, clinical, balance=True).fit(wide, days, events)
        self.annual = ByDay(YEARS, hist_yes_no, clinical).fit(wide, days, events)
        try:
            self.pfn = SurvivalPFN().fit(features["landmark"], days, events)
        except Exception as error:
            print("SurvivalPFN left out:", type(error).__name__, str(error)[:200], flush=True)
            self.pfn = None

        probit_features = features["probit"]
        self.probit = ProbitEnsemble(probit_repeats).fit(probit_features, days, events)
        columns = usable_columns(probit_features)
        self.hazard = BaggedHazard(columns, hazard_repeats).fit(probit_features, days, events)
        self.pair_cox = Filled(CoxRidge(0.3)).fit(features["pair"], days, events)
        self.pair_trees = Filled(ETMart()).fit(features["pair"], days, events)
        self.horizons = Filled(ByDay(WEEKS), clinical).fit(wide, days, events)

        recent = features["recent"]
        compact = list(recent)[:-MEASURED]
        self.compact_models = []
        self.recent_models = []
        for seed in range(3):
            model = ByDay(WEEKS, lambda seed=seed: cat_yes_no(seed))
            self.compact_models.append(Filled(model, compact).fit(recent, days, events))
        for seed in range(3):
            model = ByDay(WEEKS, lambda seed=seed: cat_yes_no(seed))
            self.recent_models.append(Filled(model).fit(recent, days, events))

        linear_pairs = LinePairs(0.5, most=400_000)
        self.recent_pairs = Filled(linear_pairs, compact).fit(recent, days, events)
        return self

    def predict(self, base, tabs, study):
        """Rank patients against others from the same study.

        Parameters:
            base: Patients in one study.
            tabs: Visits and treatments for these patients.
            study: Either registry or trial.
        Return:
            Final ranks and the seven individual ranks for each patient.
        """
        features = self.tables(base, tabs)
        wide = features["wide"].reindex(columns=self.wide)
        panel = rank01(self.panel.predict(wide))
        if study == "trial":
            cox = rank01(self.cox.predict(wide))
            opponents = rank01(self.opponents.predict(wide))
            cox_mix = rank01(0.65 * cox + 0.35 * opponents)
            if self.pfn is None:
                landmark = 0.65 * panel + 0.35 * cox_mix
            else:
                pfn = rank01(self.pfn.predict(features["landmark"]))
                landmark = 0.65 * (0.65 * panel + 0.35 * cox_mix) + 0.35 * pfn
            pairs = rank01(self.pairs.predict(wide))
            horizons = rank01(self.horizons.predict(wide))
            extra = 0.40 * opponents + 0.30 * pairs + 0.30 * horizons
        else:
            annual = rank01(self.annual.predict(wide))
            landmark = 0.65 * panel + 0.35 * annual
            recent = features["recent"]
            compact_ranks = []
            recent_ranks = []
            for model in self.compact_models:
                compact_ranks.append(rank01(model.predict(recent)))
            for model in self.recent_models:
                recent_ranks.append(rank01(model.predict(recent)))
            compact = rank01(np.mean(compact_ranks, axis=0))
            full = rank01(np.mean(recent_ranks, axis=0))
            extra = compact + full + rank01(self.recent_pairs.predict(recent))

        pair_cox = rank01(self.pair_cox.predict(features["pair"]))
        pair_trees = rank01(self.pair_trees.predict(features["pair"]))
        components = pd.DataFrame(
            {
                "Clinical panel": panel,
                "Cox trio": rank01(self.trio.predict(features["trio"], study)),
                "Day 100": rank01(landmark),
                "Probit": rank01(self.probit.predict(features["probit"])),
                "Interval hazard": rank01(self.hazard.predict(features["probit"])),
                "Clinical pairs": rank01(pair_cox + pair_trees),
                "Study model": rank01(extra),
            }
        )
        weights = SHARES.loc[components.columns, study].to_numpy()
        matrix = np.ascontiguousarray(components.to_numpy())
        prediction = rank01(matrix @ weights)
        return prediction, components


# Domain table, without the products built on guessed codes
import glob
import re
import subprocess
import sys
import time

from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.stats import norm, rankdata


def domain_features(F):
    g = lambda c: F[c] if c in F else pd.Series(np.nan, index=F.index)
    rec = lambda d, tau: (1 / (1 + d.clip(lower=0) / tau)).fillna(0)
    flag = lambda m, known=None: m.astype(float) if known is None else m.astype(float).where(known.notna())
    Z = pd.DataFrame(index=F.index)
    for c in ("p_age", "p_meno", "p_eth_cauc", "p_stageinit", "p_denovo", "p_stagebsl", "p_logdx", "p_meta", "p_loc", "p_nmeta", "p_grade", "p_ae_rib1",
              "p_ae_rib2", *[f"p_metaloc{k}" for k in range(1, 7)], *[f"p_rec{k}" for k in (1, 2, 3)], *[f"p_ther{k}" for k in (1, 2, 3, 4)],
              "m_n", "m_nclass", "m_reas_prog", "m_resp_pd", "m_resp_best", "m_ongoing", "m_recent_met", *[f"m_cls{k}" for k in range(1, 7)],
              *[f"m_set{k}" for k in (1, 2, 3)], "r_n", *[f"r_set{k}" for k in (1, 2, 3)], "s_n", "s_resid"): 
        if c in F: Z[c] = F[c]
    recurrent = flag(g("p_denovo") == 0)
    young, high = flag(g("p_age") <= 2), flag(g("p_grade") >= 3, g("p_grade"))
    met_dx = g("p_dx_days").where(recurrent == 1)
    # recency
    for c in ("m_last_start", "m_last_end", "r_last_end", "s_last", "m_first_start"):
        Z["p_log_" + c] = np.log1p(g(c).clip(lower=0))
    for tau in (365, 1095):
        Z[f"p_rc_start_{tau}"], Z[f"p_rc_end_{tau}"], Z[f"p_rc_dx_{tau}"] = rec(g("m_last_start"), tau), rec(g("m_last_end"), tau), rec(met_dx, tau)
    Z["p_rc_rad"], Z["p_rc_sur"] = rec(g("r_last_end"), 730), rec(g("s_last"), 730)
    Z["p_rc_max"] = Z[["p_rc_start_365", "p_rc_end_365", "p_rc_rad", "p_rc_sur"]].max(axis=1)
    Z["p_endo_res"] = flag((g("m_reas_prog") > 0) | ((g("m_n") > 0) & (g("m_last_end") <= 365)))
    Z["p_early_relapse"] = flag((recurrent == 1) & (g("p_dx_days") < 1825))
    Z["p_high"], Z["p_young"], Z["p_young_pre"] = high, young, young * (g("p_meno") == 1)
    for c in ("e_ECOG_first", "e_ECOG_last", "e_ECOG_max", "e_ECOG_mean", "e_worse"): Z[c] = g(c)
    Z["e_ge1"] = flag(g("e_ECOG_max") >= 1, g("e_ECOG_max"))
    # small composites of the visit tables: function minus symptoms, pulse pressure, shock index, weight change; the four recording totals
    fun, sym = ["q_SCORE1", "q_SCORE2", "q_SCORE5"], ["q_SCORE3", "q_SCORE4"]
    mean = lambda cs, sfx: pd.concat([g(c + sfx) for c in cs], axis=1).mean(axis=1)
    Z["q_function"], Z["q_symptoms"], Z["q_reserve0"] = mean(fun, "_mean"), mean(sym, "_mean"), mean(fun, "_first") - mean(sym, "_first")
    Z["v_pulse_pressure"], Z["v_shock"] = g("v_SYSBP_mean") - g("v_DIABP_mean"), g("v_HRTRATE_mean") / g("v_SYSBP_mean")
    Z["v_weight_pct"], Z["v_heart_rate"] = g("v_wpct_last"), g("v_HRTRATE_mean")
    for c in ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"): Z[c] = g(c)
    return Z.astype(float)


def night_tables(F_v2, F_v1):
    """F_v2: full feature table; F_v1: the first version's table. Adds the domain table and the wide table (v1 + domain)."""
    dom = domain_features(F_v2).reset_index(drop=True); v1 = F_v1.reset_index(drop=True)
    return {"DOM": dom, "V1": v1, "WIDE": pd.concat([v1, dom[[c for c in dom if c not in v1]]], axis=1)}


# Kernel models and a CatBoost survival model
class Prep:
    """median fill, rank-Gauss for columns with more than 10 levels, standardise; optional missing flags"""
    def __init__(s, flags=False, sdmin=0.0): s.flags, s.sdmin = flags, sdmin
    def fit(s, X):
        X = X.astype(float); s.cols = list(X.columns); s.med = X.median().fillna(0); s.v = {}
        s.fl = [c for c in s.cols if s.flags and 0.02 < X[c].isna().mean() < 0.98]
        for c in s.cols:
            a = np.sort(X[c].fillna(s.med[c]).values)
            if len(np.unique(a)) > 10: s.v[c] = a
        Z = s._r(X); s.mu, s.sd = Z.mean(0), np.maximum(Z.std(0), 1e-9); s.sd = np.where(s.sd < max(s.sdmin, 1e-6), np.inf if s.sdmin == 0 else s.sdmin, s.sd); return s
    def _r(s, X):
        Z = X[s.cols].astype(float).fillna(s.med); o = np.empty((len(X), len(s.cols) + len(s.fl)))
        for j, c in enumerate(s.cols):
            x = Z[c].values
            if c in s.v:
                a = s.v[c]; r = .5 * (np.searchsorted(a, x, "left") + np.searchsorted(a, x, "right"))
                x = norm.ppf(np.clip((r + .5) / (len(a) + 1), 1e-3, 1 - 1e-3))
            o[:, j] = x
        for j, c in enumerate(s.fl): o[:, len(s.cols) + j] = X[c].isna().values
        return o
    def __call__(s, X): return np.clip((s._r(X) - s.mu) / s.sd, -4, 4)
def kern(A, B, kind, g):
    p = A.shape[1]
    if kind == "poly2": l = A @ B.T / p; return l + g * l * l
    if kind == "poly3": l = A @ B.T / p; return l + g * l * l + g * g * l ** 3
    if kind == "rbf": return np.exp(-g * cdist(A, B, "sqeuclidean") / p)
    if kind == "lap": return np.exp(-g * cdist(A, B, "cityblock") / p)
    if kind == "add":                       # one smooth curve per column, plus the linear part
        K = np.zeros((len(A), len(B)))
        for j in range(p): K += np.exp(-g * (A[:, j, None] - B[None, :, j]) ** 2)
        return (K + A @ B.T) / p
    if kind == "lin+rbf": return A @ B.T / p + g * np.exp(-cdist(A, B, "sqeuclidean") / p)
class KR:
    def __init__(s, kind="poly2", g=.3, l2=.015, loss="cox", flags=False, cols=None, sdmin=0.): s.kind, s.g, s.l2, s.loss, s.p, s.cols = kind, g, l2, loss, Prep(flags, sdmin), cols
    def fit(s, X, T, E):
        if s.cols: X = X[s.cols]
        T, E = np.asarray(T, float), np.asarray(E, float); s.Z = s.p.fit(X)(X); K = kern(s.Z, s.Z, s.kind, s.g); s.m = K.mean(0); s.mm = K.mean()
        K = K - s.m - s.m[:, None] + s.mm; n = len(T); w, V = np.linalg.eigh(K); k = w > w[-1] * 1e-7; Phi = V[:, k] * np.sqrt(w[k]); s.B = V[:, k] / np.sqrt(w[k])
        if s.loss == "cox":
            o = np.argsort(-T, kind="stable"); P, t, e = Phi[o], T[o], E[o]; last = np.searchsorted(-t, -t, side="right") - 1; ne = e.sum()
            def f(b):
                h = P @ b; h = h - h.max(); x = np.exp(h); S0 = np.cumsum(x)[last]; ll = (e * (h - np.log(S0))).sum()
                a = np.zeros(n); np.add.at(a, last, e / S0); H = np.cumsum(a[::-1])[::-1]
                return -ll / ne + .5 * s.l2 * b @ b, -(P.T @ (e - x * H)) / ne + s.l2 * b
        else:
            M = ((T[:, None] < T[None]) | ((T[:, None] == T[None]) & (E[None] == 0))) & (E[:, None] == 1); N = M.sum(); P = Phi
            def f(b):
                h = P @ b; D = h[None] - h[:, None]; G = np.where(M, 1 / (1 + np.exp(-np.clip(D, -30, 30))), 0)
                return np.logaddexp(0, D)[M].sum() / N + .5 * s.l2 * b @ b, P.T @ (G.sum(0) - G.sum(1)) / N + s.l2 * b
        s.a = s.B @ minimize(f, np.zeros(Phi.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 300}).x; return s
    def predict(s, X):
        if s.cols: X = X[s.cols]
        K = kern(s.p(X), s.Z, s.kind, s.g); return (K - K.mean(1, keepdims=True) - s.m + s.mm) @ s.a

class CatAFT:
    """CatBoost accelerated failure time model, normal errors, depth 2, strong column sampling, a few seeds and scales."""
    def __init__(s, cols=None, seeds=(0, 1, 2, 3), threads=1): s.cols, s.seeds, s.th = cols, seeds, threads
    def fit(s, X, T, E):
        from catboost import CatBoostRegressor
        X = X[s.cols] if s.cols else X; T, E = np.asarray(T, float), np.asarray(E, int); y = np.column_stack([T, np.where(E == 1, T, -1.0)])
        s.ms = [CatBoostRegressor(loss_function=f"SurvivalAft:dist=Normal;scale={(.6, .75, .55, .85)[k % 4]}", iterations=600, depth=2, learning_rate=.02, l2_leaf_reg=30, rsm=.35, subsample=.75,
                random_seed=100 + sd, thread_count=s.th, verbose=False, allow_writing_files=False).fit(X.values.astype(float), y) for k, sd in enumerate(s.seeds)]; return s
    def predict(s, X): X = X[s.cols] if s.cols else X; return -np.mean([m.predict(X.values.astype(float)) for m in s.ms], axis=0)


# TabPFN v2, offline: wheels from a dataset, weights from Kaggle Models
if os.path.isdir("/kaggle/input"):
    wheels = sorted(glob.glob("/kaggle/input/**/*.whl", recursive=True))
    wheels = [w for w in wheels if 'tabpfn-offline-wheels' in w]
    if wheels:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", *wheels], check=False)


def find_tabpfn_ckpt(kind="regressor"):
    """TabPFN v2 weights from Kaggle Models (prior-labsai/tabpfn-v2-models) or a local weights folder."""
    pats = [f"/kaggle/input/**/tabpfn-v2-{kind}.ckpt", os.path.join(os.environ.get("TABPFN_WEIGHTS", "weights"), f"tabpfn-v2-{kind}.ckpt")]
    for p in pats:
        hits = glob.glob(p, recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(f"TabPFN weights not attached: tabpfn-v2-{kind}.ckpt")
def km(T, E):
    ut = np.unique(T); d = np.array([E[T == t].sum() for t in ut]); n = np.array([(T >= t).sum() for t in ut])
    return ut, np.cumprod(1 - d / n)
def tgt_mart(T, E): return martingale_target(T, E)
def tgt_rank(T, E):
    """Expected percentile of the event time: 1 - S(T) for events; the mean of what is left for censored. Sign: larger = earlier."""
    ut, S = km(T, E); s = S[np.searchsorted(ut, T)]; return np.where(E == 1, s, s / 2)
def tgt_rmst(T, E, tau=1095.):
    """Jackknife pseudo-observations of the restricted mean survival time, negated."""
    def rm(T, E):
        ut, S = km(T, E); k = ut < tau; g = np.r_[0, ut[k], tau]; return np.sum(np.r_[1, S[k]] * np.diff(g))
    n = len(T); a = rm(T, E); idx = np.arange(n)
    return -np.array([n * a - (n - 1) * rm(T[idx != i], E[idx != i]) for i in range(n)])
def tgt_logt(T, E):
    """log time, censored ones replaced by the KM conditional mean of log time beyond the censoring day; negated."""
    ut, S = km(T, E); pm = -np.diff(np.r_[1, S]); lt = np.log(ut); y = np.log(T).copy()
    tail, lmax = S[-1], np.log(ut[-1] * 1.5)
    for i in np.where(E == 0)[0]:
        k = ut > T[i]; w = pm[k].sum() + tail
        y[i] = ((pm[k] * lt[k]).sum() + tail * lmax) / w if w > 0 else lmax
    return -y
TG = {"mart": tgt_mart, "rank": tgt_rank, "rmst": tgt_rmst, "logt": tgt_logt}
class PFN:
    def __init__(s, cols=None, target="mart", n_est=2, seed=0, device=os.environ.get("PFN_DEVICE", "cpu")): s.c, s.t, s.n, s.s, s.d = cols, target, n_est, seed, device
    def _x(s, X): return (X[s.c] if s.c else X).astype(float).values.astype(np.float32)
    def fit(s, X, T, E):
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion
        s.m = TabPFNRegressor.create_default_for_version(ModelVersion.V2, model_path=find_tabpfn_ckpt("regressor"), device=s.d,
              n_estimators=s.n, random_state=s.s, ignore_pretraining_limits=True)
        s.m.fit(s._x(X), TG[s.t](np.asarray(T, float), np.asarray(E, int))); return s
    def predict(s, X): return s.m.predict(s._x(X))
class PFNC:
    """TabPFN v2 classifiers: progressed before day h (patients censored earlier are left out), several h, mean of the ranks."""
    def __init__(s, cols=None, hs=(250, 400, 600, 900), n_est=2, seed=0, device=os.environ.get("PFN_DEVICE", "cpu")): s.c, s.h, s.n, s.s, s.d = cols, hs, n_est, seed, device
    def _x(s, X): return (X[s.c] if s.c else X).astype(float).values.astype(np.float32)
    def fit(s, X, T, E):
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        Z, T, E = s._x(X), np.asarray(T, float), np.asarray(E, int); s.ms = []
        for h in s.h:
            k = (T >= h) | (E == 1)
            m = TabPFNClassifier.create_default_for_version(ModelVersion.V2, model_path=find_tabpfn_ckpt("classifier"), device=s.d, n_estimators=s.n, random_state=s.s, ignore_pretraining_limits=True)
            s.ms.append(m.fit(Z[k], ((T < h) & (E == 1))[k].astype(int)))
        return s
    def predict(s, X): return np.mean([rank01(m.predict_proba(s._x(X))[:, 1]) for m in s.ms], axis=0)


# Rankings K, W and P
class Blend:
    """Weighted average of within-batch ranks. spec: list of (weight, factory, table name); tables: dict of frames with matching rows."""
    def __init__(s, spec): s.spec = spec
    def fit(s, tabs, T, E): s.m = [(w, mk().fit(tabs[t], T, E), t) for w, mk, t in s.spec]; return s
    def predict(s, tabs): return rank01(sum(w * rank01(m.predict(tabs[t])) for w, m, t in s.m))
def blocks(v1_cols, dom_cols, pfn_n=4, pfn_seeds=(0, 1), threads=4, cat_seeds=(0, 1, 2, 3)):
    """K: kernel rankers and a CatBoost AFT on the domain table. W: the same ideas on every column. P: TabPFN v2 on compact tables."""
    G = feature_groups(v1_cols); new = [c for c in dom_cols if c not in v1_cols]
    core = [c for c in v1_cols if c not in G["schedule"] and c not in G["sparse"]]; nos = [c for c in v1_cols if c not in G["schedule"]]
    clin = [c for c in core if c.startswith(("p_", "m_", "r_", "s_", "e_", "q_"))]; pat = [c for c in clin if c.startswith(("p_", "m_", "r_", "s_"))]
    K = [(.20, lambda: KR("poly2", .3, .015), "DOM"), (.20, lambda: KR("poly2", .3, .015, loss="pair"), "DOM"), (.10, lambda: KR("poly3", .5, .02), "DOM"), (.15, lambda: KR("rbf", .2, .004), "DOM"),
         (.15, lambda: KR("add", .5, .015, loss="pair"), "DOM"), (.20, lambda: CatAFT(seeds=cat_seeds, threads=threads), "DOM")]
    W = [(.20, lambda: CoxRidge(l2=1.0, cols=core + new), "WIDE"), (.20, lambda: XGBCox(cols=nos + new, seed=47, rounds=600, min_child_weight=8, reg_lambda=8.0, colsample_bynode=.2, nthread=threads), "WIDE"),
         (.15, lambda: ETMart(cols=core + new), "WIDE"), (.20, lambda: KR(l2=.03, cols=nos + new), "WIDE"), (.25, lambda: CatAFT(cols=nos + new, seeds=cat_seeds, threads=threads), "WIDE")]
    P = []
    for sd in pfn_seeds:
        w = 1 / len(pfn_seeds)
        P += [(.25 * w, lambda sd=sd: PFN(clin, "mart", pfn_n, sd), "V1"), (.25 * w, lambda sd=sd: PFN(pat, "mart", pfn_n, sd), "V1"), (.17 * w, lambda sd=sd: PFN(None, "rank", pfn_n, sd), "DOM"),
              (.165 * w, lambda sd=sd: PFN(None, "logt", pfn_n, sd), "DOM")]
    P += [(.165, lambda: PFNC(n_est=pfn_n), "DOM")]
    return {"K": K, "W": W, "P": P}
def fit_blocks(B, tabs, T, E, verbose=True):
    """Fit each block; if TabPFN is missing the P block is dropped and the others carry its weight."""
    out = {}
    for k, spec in B.items():
        t0 = time.time()
        try: out[k] = Blend(spec).fit(tabs, T, E)
        except Exception as ex:
            if k != "P": raise
            print("TabPFN block dropped:", type(ex).__name__, str(ex)[:200], flush=True); continue
        if verbose: print(f"block {k}: {len(spec)} members, {time.time() - t0:.0f} s", flush=True)
    return out


# Progression-free time by AlekseiProvorov, rewritten on the tables above
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR

TIME_COLUMNS = ["AGEGROUP", "MENOSTAT", "META", "LOC", "grade_high", "denovo", "sites", *SITES, *RECEPTORS,
                *[f"THERAPY{k}" for k in range(1, 5)], "since", "prior", "classes", "pd", "free",
                "ECOG_base", "ECOG_last", "burden_base", "burden_last", "burden_change", "weight_change"]


def physiology_table(base, tabs):
    """AlekseiProvorov's early (day -45 to 14) and late (day 56 to 99) medians of vitals and ECG, plus their change."""
    vs, ecg = tabs["VS"], tabs["ECG"]
    ok = vs.SYSBP > vs.DIABP
    vs = vs.assign(
        pulse=(vs.SYSBP - vs.DIABP).where(ok),
        arterial=((vs.SYSBP + 2 * vs.DIABP) / 3).where(ok),
        shock=(vs.HRTRATE / vs.SYSBP).where(ok),
        bmi=vs.WEIGHT / (vs.HEIGHT.where(vs.HEIGHT.between(125, 215)) / 100) ** 2,
        rate=vs.HRTRATE.where(vs.HRTRATE.between(35, 180)),
    )
    rate = ecg.EGHEARTRAT.where(ecg.EGHEARTRAT.between(35, 180))
    rr = ecg.RRINTERV.where(ecg.RRINTERV.between(330, 1800))
    rr = rr.where((60000 / rr - rate).abs().le(15) | rate.isna(), 60000 / rate).fillna(60000 / rate)
    qtc = ecg.QTINTERV.where(ecg.QTINTERV.between(250, 600)) / (rr / 1000.0) ** (1 / 3)
    qtc = qtc.where(qtc.between(280, 650)).fillna(ecg.QTCFTIME.where(ecg.QTCFTIME.between(280, 650)))
    ecg = ecg.assign(qtc=qtc, rate=rate)
    pooled = pd.concat([vs[[ID, "VSTESTDAY", "rate"]].set_axis([ID, "day", "rate"], axis=1),
                        ecg[[ID, "ECGDAY", "rate"]].set_axis([ID, "day", "rate"], axis=1)])
    out = pd.DataFrame(index=base[ID])
    for table, day, fields in ((vs, "VSTESTDAY", ("pulse", "arterial", "shock", "bmi")), (ecg, "ECGDAY", ("qtc",)), (pooled, "day", ("rate",))):
        for field in fields:
            early, late = (table[table[day].between(*w)].groupby(ID)[field].median() for w in ((-45, 14), (56, 99)))
            out[f"{field}_early"], out[f"{field}_late"], out[f"{field}_change"] = early, late, late - early
    return out.replace([np.inf, -np.inf], np.nan)


def rmst_targets(T, E, horizons=(365.0, 730.0, 1095.0)):
    """Jackknife pseudo-observations of progression-free time up to each horizon, counted from day 99."""
    t, e, n = np.maximum(np.asarray(T, float) - 99.0, 0), np.asarray(E, bool), len(T)
    when = np.unique(t[e])
    at_risk, fails = t[:, None] >= when, (t[:, None] == when) & e[:, None]
    risk, events = at_risk.sum(0), fails.sum(0)
    left = risk - at_risk
    hazard = np.divide(events - fails, left, out=np.zeros(left.shape), where=left > 0)
    targets = []
    for h in horizons:
        k = np.searchsorted(when, h)
        width = np.diff(np.r_[0.0, when[:k], h])
        everyone = np.r_[1.0, np.cumprod(1 - events[:k] / risk[:k])] @ width
        without = np.column_stack([np.ones(n), np.cumprod(1 - hazard[:, :k], axis=1)]) @ width
        targets.append((n * everyone - (n - 1) * without) / h)
    return targets


class ProgressionFreeTime(Ranker):
    """AlekseiProvorov's RMST head: four regressors on three horizons, averaged as ranks."""

    def scaled(self, X):
        Z = X[self.use].astype(float).clip(self.low, self.high, axis=1).fillna(self.med)
        return ((Z - self.mu) / self.sd).fillna(0).values

    def learn(self, X, T, E):
        self.use = X.columns[(X.nunique() > 1) & (X.notna().mean() >= 0.15)]
        A = X[self.use].astype(float)
        self.low, self.high, self.med = A.quantile(0.01), A.quantile(0.99), A.median()
        A = A.clip(self.low, self.high, axis=1).fillna(self.med)
        self.mu, self.sd = A.mean(), A.std().replace(0, 1)
        Z, self.models = self.scaled(X), []
        for j, target in enumerate(rmst_targets(T, E)):
            self.models += [
                Ridge(alpha=25.0).fit(Z, target),
                ExtraTreesRegressor(160, min_samples_leaf=10, max_features=0.7, random_state=19 + j, n_jobs=THREADS).fit(Z, target),
                HistGradientBoostingRegressor(max_iter=130, max_leaf_nodes=7, min_samples_leaf=25, learning_rate=0.04, l2_regularization=7.0, random_state=19 + j).fit(Z, target),
                SVR(C=0.35, epsilon=0.12).fit(Z, target),
            ]

    def risk(self, X):
        Z = self.scaled(X)
        return np.mean([rank01(-m.predict(Z)) for m in self.models], axis=0)


def time_tables(base, tabs):
    compact = landmark_table(base, tabs)[TIME_COLUMNS]
    return {"trial": compact, "registry": compact.join(physiology_table(base, tabs))}


BLOCKS = ("K", "W", "P")
# prvsiyan's weights from "Rank 1 Breasts and Hope Ensemble", on normal scores. Two small changes: ranking M (weights
# 0.053 and -0.006) goes to Y and C, and the variant V1+ to V1, because both are built on what a numbered drug code means
WEIGHTS = {
    "registry": {"blend": 1.817, "F": 0.068, "V1": -0.535, "Y": 0.315, "K": -0.463, "P": -0.202},
    "trial": {"blend": 1.676, "C": 0.518, "V1": -0.418, "K": -0.367, "W": -0.103, "P": -0.307},
}
FREE_TIME = 0.30  # AlekseiProvorov's own share for this model


def scores_of(rank):
    """Ranks to normal scores, so that a mix of rankings is an ordinary weighted sum."""
    return norm.ppf((rankdata(rank) - 0.5) / len(rank))


def raw_votes(model, X):
    """The separate outputs of one member: one vector, or one per horizon for the TabPFN classifiers."""
    if hasattr(model, "ms") and isinstance(model, PFNC):
        return [m.predict_proba(model._x(X))[:, 1] for m in model.ms]
    return [np.asarray(model.predict(X), float)]


def reduced_table(wide):
    """Additional K model from prvsiyan, dropping undated counts, therapy and dose-action columns."""
    exclude = ("SAE", "CTC", "MH", "CMCOUNT", "CMATC", "p_ae_rib", "p_ther", "AEACNRIB")
    take = lambda x: x[[c for c in x if not c.startswith(exclude)]]
    return take(domain_features(take(wide))).reset_index(drop=True)


def history_rank(v1, base, med):
    """Day 99 adaptation of V1LP. Use all prior classes alike, irrespective of masked names."""
    prior = med[med.PTMEDSET.isin([1, 2])]
    last = prior.PTMEDENDDAY.fillna(1.0).groupby(prior[ID]).max()
    recent = (-base[ID].map(last)).between(0, 365)
    other = base[ID].isin(med.loc[med.PTMEDSET == 3, ID])
    subset = (base.THERAPY1 == 1) & (recent | other)
    previous = base[ID].isin(med.loc[(med.PTMEDREAS == 1) | (med.PTMEDBRESP == 4), ID])
    return rank01(v1) + 0.14 * subset.to_numpy(float) + 0.04 * previous.to_numpy(float)


class StackedBlend:
    """The seven-ranker blend, prvsiyan's rankings around it, and the progression-free time model."""

    def features(self, patients, visits):
        wide = build_features(patients, self.align(visits)).reset_index(drop=True)
        return wide.reindex(columns=self.columns) if hasattr(self, "columns") else wide

    def align(self, visits):
        return {k: t.reindex(columns=self.layout[k]).astype({c: float for c in self.layout[k] if c != ID}) for k, t in visits.items()}

    def fit(self, patients, visits, days, events, quick=False):
        start = time.time()
        self.layout = {k: list(t.columns) for k, t in visits.items()}
        self.seven = StudyEnsemble().fit(patients, visits, days, events, quick)
        print(f"seven rankers fitted, {time.time() - start:.0f} s", flush=True)
        times = time_tables(patients, visits)
        self.time = {s: ProgressionFreeTime().fit(times[s], days, events) for s in ("registry", "trial")}
        wide = self.features(patients, visits)
        reduced = reduced_table(wide)
        self.reduced_names = list(reduced)
        spec = blocks([], self.reduced_names, threads=THREADS)["K"]
        self.reduced = Blend(spec).fit({"DOM": reduced}, days, events)
        self.columns = usable_columns(wide)
        tables = night_tables(wide[self.columns], wide[self.columns])
        self.names = {k: list(t.columns) for k, t in tables.items()}
        menu = blocks(self.columns, self.names["DOM"], threads=THREADS)
        self.blocks = fit_blocks({k: menu[k] for k in BLOCKS}, tables, days, events)
        print(f"all models fitted, {time.time() - start:.0f} s", flush=True)
        return self

    def prepare(self, patients, visits):
        """Kernel, wide and TabPFN outputs for all patients at once; ranks are taken later, inside one study."""
        wide = self.features(patients, visits)
        tables = {k: t.reindex(columns=self.names[k]) for k, t in night_tables(wide, wide).items()}
        self.raw = {}
        for name, block in list(self.blocks.items()):
            try:
                self.raw[name] = [(w, raw_votes(m, tables[t])) for w, m, t in block.m]
            except Exception as error:
                if name != "P":
                    raise
                print("TabPFN left out:", type(error).__name__, str(error)[:200], flush=True)

    def rankings(self, patients, visits, rows, study):
        """Every ranking for the patients of one study."""
        base, tables = patient_subset(patients, visits, rows)
        blend, parts = self.seven.predict(base, tables, study)
        wide = self.seven.tables(base, tables)["wide"].reindex(columns=self.seven.wide)
        aligned = self.align(tables)
        ask = lambda t: rank01(self.seven.probit.predict(probit_table(base, t)))
        full = ask(aligned)
        hidden = {k: ask({**aligned, k: aligned[k].iloc[:0]}) for k in ("VS", "ECG", "QS1", "QS2")}
        out = {
            "blend": blend,
            "F": parts["Clinical panel"].to_numpy(),
            "V1": rank01(self.seven.panel.base.predict(wide)),
            "C": full,
            "Y": rank01(5 * full + 2 * hidden["VS"] + hidden["ECG"] + hidden["QS1"] + hidden["QS2"]),
        }
        for name, members in self.raw.items():
            out[name] = rank01(sum(w * rank01(np.mean([rank01(v[rows]) for v in votes], axis=0)) for w, votes in members))
        out["Free time"] = rank01(self.time[study].predict(time_tables(base, tables)[study]))
        # M combines the masked-view probit ranking with a reduced model in therapy group 2.
        reduced = reduced_table(build_features(base, aligned)).reindex(columns=self.reduced_names)
        kernel = self.reduced.predict({"DOM": reduced})
        switch = (base.THERAPY2 == 1).to_numpy(float)
        out["M"] = rank01(2 * out["Y"] + switch * (kernel - out["Y"]))
        out["V1LP"] = history_rank(out["V1"], base, aligned["PriorMED"])
        out.update({name: parts[name].to_numpy() for name in parts})
        out["Equal shares"] = rank01(parts.mean(axis=1).to_numpy())
        return out


def stack(votes, study, share=FREE_TIME):
    """prvsiyan's mix, then the progression-free time model on top. Without TabPFN, the kernel ranking takes its weight."""
    weights = dict(WEIGHTS[study])
    if "P" not in votes:
        weights["K"] += weights.pop("P")
    mixed = rank01(sum(w * scores_of(votes[k]) for k, w in weights.items()))
    return rank01((1 - share) * mixed + share * votes["Free time"])


# Weights solved again from 22 public scores, with the progression-free time model as one of the rankings (normal scores)
RESOLVED = {
    "registry": {"blend": 1.535, "F": 0.223, "V1": -0.600, "Y": 0.181, "K": -0.383, "P": -0.157, "Free time": 0.202},
    "trial": {"blend": 1.144, "C": 0.732, "V1": -0.137, "K": -0.523, "W": -0.230, "P": -0.310, "Free time": 0.323},
}
NEW_WEIGHTS_FOR = ("registry", "trial")  # studies that use them; the others keep the stack above


def solved(votes, study):
    """One weighted sum of all rankings. Without TabPFN, the kernel ranking takes its weight."""
    if study not in NEW_WEIGHTS_FOR:
        return stack(votes, study)
    weights = dict(RESOLVED[study])
    if "P" not in votes:
        weights["K"] += weights.pop("P")
    return rank01(sum(w * scores_of(votes[k]) for k, w in weights.items()))


# Published coefficients from prvsiyan v5 and Siem Mebrahtu (G), Apache 2.0.
CORE_WEIGHTS = {'registry': {'blend': 1.665, 'F': 0.106, 'V1': -0.588, 'M': 1.008, 'Y': -0.304, 'K': -0.631, 'P': -0.256},
 'trial': {'blend': 2.297,
           'C': 1.622,
           'F': -0.605,
           'V1': 0.849,
           'Y': -0.177,
           'M': -1.805,
           'K': 0.232,
           'W': -0.222,
           'P': -0.134,
           'V1LP': -1.056}}

G_STEP = {'registry': {'blend': -0.031,
              'F': 0.086,
              'Y': -0.148,
              'K': 0.084,
              'P': -0.037,
              'Free time': 0.101,
              'Cox trio': -0.165,
              'Day 100': -0.18,
              'Interval hazard': -0.171,
              'Study model': 0.173},
 'trial': {'blend': -0.065,
           'V1': 0.172,
           'M': 0.065,
           'K': 0.019,
           'W': -0.115,
           'Free time': 0.231,
           'Equal shares': -0.297,
           'Cox trio': -0.069,
           'Day 100': -0.097,
           'Clinical pairs': 0.022}}


# Trial weight solver adapted from prvsiyan v5 (Apache 2.0). No test statistics are exported.
import numpy as np
from scipy.optimize import minimize as l26_minimize
from scipy.special import ndtr as l26_ndtr, ndtri as l26_ndtri
from scipy.stats import rankdata as l26_rank

L26_HR = ["BR", "F", "V1", "M", "Y", "K", "P", "S", "M75F", "M75Y"]
L26_HT = ["BT", "C", "F", "V1", "Y", "M", "K", "W", "P", "V1LP", "A"]
L26_R = [[1.0, 0.98214, 0.96719, 0.9516, 0.9515, 0.93909, 0.91741, 0.94578, 0.97617, 0.95199], [0.98214, 1.0, 0.99119, 0.90281, 0.90157, 0.89682, 0.87565, 0.90303, 0.94173, 0.90288], [0.96719, 0.99119, 1.0, 0.88711, 0.88798, 0.88141, 0.85219, 0.88467, 0.92755, 0.88751], [0.9516, 0.90281, 0.88711, 1.0, 0.99369, 0.97958, 0.92764, 0.97796, 0.99346, 0.99958], [0.9515, 0.90157, 0.88798, 0.99369, 1.0, 0.96402, 0.91413, 0.963, 0.98847, 0.99587], [0.93909, 0.89682, 0.88141, 0.97958, 0.96402, 1.0, 0.93081, 0.99307, 0.97553, 0.97674], [0.91741, 0.87565, 0.85219, 0.92764, 0.91413, 0.93081, 1.0, 0.96461, 0.92994, 0.92541], [0.94578, 0.90303, 0.88467, 0.97796, 0.963, 0.99307, 0.96461, 1.0, 0.97586, 0.97531], [0.97617, 0.94173, 0.92755, 0.99346, 0.98847, 0.97553, 0.92994, 0.97586, 1.0, 0.99321], [0.95199, 0.90288, 0.88751, 0.99958, 0.99587, 0.97674, 0.92541, 0.97531, 0.99321, 1.0]]   # rank correlations of the registry rankings on registry folds
L26_T = [[1.0, 0.94342, 0.97987, 0.96484, 0.94604, 0.94676, 0.93379, 0.96871, 0.90045, 0.9611, 0.96426], [0.94342, 1.0, 0.89143, 0.87744, 0.998, 0.98768, 0.95742, 0.93161, 0.88893, 0.87192, 0.93873], [0.97987, 0.89143, 1.0, 0.99088, 0.89248, 0.89325, 0.88596, 0.96761, 0.86056, 0.98501, 0.94355], [0.96484, 0.87744, 0.99088, 1.0, 0.87651, 0.87358, 0.86535, 0.96238, 0.83656, 0.99237, 0.92834], [0.94604, 0.998, 0.89248, 0.87651, 1.0, 0.99076, 0.96115, 0.93017, 0.90136, 0.87162, 0.94426], [0.94676, 0.98768, 0.89325, 0.87358, 0.99076, 1.0, 0.98311, 0.93192, 0.92035, 0.86881, 0.95413], [0.93379, 0.95742, 0.88596, 0.86535, 0.96115, 0.98311, 1.0, 0.92686, 0.92444, 0.861, 0.95362], [0.96871, 0.93161, 0.96761, 0.96238, 0.93017, 0.93192, 0.92686, 1.0, 0.87563, 0.9579, 0.96826], [0.90045, 0.88893, 0.86056, 0.83656, 0.90136, 0.92035, 0.92444, 0.87563, 1.0, 0.83191, 0.96493], [0.9611, 0.87192, 0.98501, 0.99237, 0.87162, 0.86881, 0.861, 0.9579, 0.83191, 1.0, 0.92448], [0.96426, 0.93873, 0.94355, 0.92834, 0.94426, 0.95413, 0.95362, 0.96826, 0.96493, 0.92448, 1.0]]   # the same for the trial rankings on trial-like registry patients: the hidden trial patients replace them
L26_SCORES = [('V1', 'V1', 0.7), (None, 'V1', 0.63), ('F', 'F', 0.71), ('S', 'F', 0.7), ('F', 'C', 0.71), ('F', 'A', 0.7), ('F', 'K', 0.7), ('-F', 'C', 0.55), ('F', 'Y', 0.71), ('M', 'C', 0.71), ('M', 'M', 0.7), ('M75F', 'C', 0.71), ('M75Y', 'C', 0.71), ('BR', 'BT', 0.72), (None, 'V1LP', 0.62)]   # prvsiyan public results: registry ranking, trial ranking, print (None = constant, -F = F reversed)
L26_ORDER = [(4, 2), (9, 4), (9, 11), (9, 12), (4, 8)]   # (higher, lower) among them, read from the board's order
L26_SENT = [[{"BR": 1.817, "F": 0.068, "V1": -0.535, "M": 0.053, "Y": 0.262, "K": -0.463, "P": -0.202}, {"BT": 1.676, "C": 0.524, "M": -0.006, "K": -0.367, "W": -0.103, "P": -0.307, "V1LP": -0.418}], [{"BR": 1.61, "V1": -0.471, "M": 0.59, "K": -0.511, "P": -0.218}, {"BT": 1.478, "C": 0.722, "M": -0.523, "K": -0.08, "W": -0.059, "P": -0.199, "V1LP": -0.338}]]   # two earlier published mixes: the mix of 23 December (five later variants of it printed 0.72 too) and a second solve; all printed 0.72, the first one above the blend
L26_MIX = ["BT", "C", "F", "V1", "Y", "M", "K", "W", "P", "V1LP"]          # the rankings a trial mix may use; A (= W and P, half and half) is only needed to read one old score
L26_PRIOR = dict(sR=.0327, sT=.0414, tR=.012, tT=.02, lev=.03, s0R=.155, s0T=.25, nug=.001, small=.002)   # the belief of section 2

def l26_unit(w, R): return w / np.sqrt(w @ R @ w)

def l26_levels(RT, n=4000, burn=800, seed=0):
    """Posterior mean of every ranking's level (C - 0.5 on the public patients) given the published scores as intervals and the known order, with RT as the overlaps of the trial half."""
    p = L26_PRIOR; HR, HT = L26_HR, L26_HT; a, b = len(HR), len(HT); RR = np.asarray(L26_R, float); RT = np.asarray(RT, float)
    vr = lambda d: np.array([d.get(h, 0.) for h in HR]); vt = lambda d: np.array([d.get(h, 0.) for h in HT]); rows, y = [], []
    for r, t, s in L26_SCORES:
        x = np.zeros(a + b)
        if r: x[HR.index(r.lstrip("-"))] = -.5 if r[0] == "-" else .5
        x[a + HT.index(t)] = .5; rows.append(x); y.append(s)
    mixes = [np.r_[.5 * l26_unit(vr(r), RR), .5 * l26_unit(vt(t), RT)] for r, t in L26_SENT]
    rows += mixes + [mixes[0]] * 5; y += [.72] * 7; A = np.array(rows); y = np.array(y); J = len(y); noise = np.r_[[p["nug"]] * (J - 5), [p["small"]] * 5]
    links = list(L26_ORDER) + [(len(L26_SCORES), [k for k, s in enumerate(L26_SCORES) if s[:2] == ("BR", "BT")][0])]
    cR = RR @ vr(dict(M=.5, BR=.5)); cR = cR / np.sqrt(vr(dict(M=.5, BR=.5)) @ cR); cT = RT[:, HT.index("BT")].copy()
    K = np.zeros((a + b, a + b)); K[:a, :a] = (p["sR"] ** 2 + p["tR"] ** 2) * RR + p["lev"] ** 2 * np.outer(cR, cR); K[a:, a:] = (p["sT"] ** 2 + p["tT"] ** 2) * RT + p["lev"] ** 2 * np.outer(cT, cT)
    mu = np.r_[p["s0R"] * cR, p["s0T"] * cT]; m = .5 + A @ mu; Q = np.linalg.inv(A @ K @ A.T + np.diag(noise ** 2)); lo, hi = y - .005, y + .005; g = np.random.default_rng(seed)
    x = np.clip((lo + hi) / 2, lo + 1e-5, hi - 1e-5)
    for _ in range(400):                                                                # a start that respects the order
        for i, j in links:
            if x[i] <= x[j]: d = (x[i] + x[j]) / 2; x[i], x[j] = min(d + 2e-4, hi[i] - 1e-5), max(d - 2e-4, lo[j] + 1e-5)
    up = [[i for i, j in links if j == k] for k in range(J)]; dn = [[j for i, j in links if i == k] for k in range(J)]; total = np.zeros(J)
    for it in range(n + burn):                                                          # Gibbs: one printed score at a time inside its rounding step
        for k in range(J):
            v = 1 / Q[k, k]; mk = m[k] - v * (Q[k] @ (x - m) - Q[k, k] * (x[k] - m[k])); s = np.sqrt(v); l = max([lo[k]] + [x[j] for j in dn[k]]); h = min([hi[k]] + [x[i] for i in up[k]])
            if h <= l: continue
            u, w = l26_ndtr((l - mk) / s), l26_ndtr((h - mk) / s); x[k] = np.clip(mk + s * l26_ndtri(np.clip(u + g.random() * (w - u), 1e-12, 1 - 1e-12)), l, h) if w - u > 1e-12 else (l if mk < l else h)
        if it >= burn: total += x
    return (mu + K @ A.T @ Q @ (total / n - m))[a:]

def l26_weights(RT, starts, cap=2., neg=4.):
    """Trial weights (sum 1, each at least -cap, negatives at most neg in all) with the highest expected print, given the overlaps RT of the trial rankings (order L26_HT)."""
    level = l26_levels(RT); j = [L26_HT.index(h) for h in L26_MIX]; R = np.asarray(RT, float)[np.ix_(j, j)]; c = level[j]; f = lambda w: -(w @ c) / np.sqrt(max(w @ R @ w, 1e-12)); best = None
    for x0 in starts:
        r = l26_minimize(f, np.asarray(x0, float), bounds=[(-cap, 3.)] * len(j), constraints=[dict(type="eq", fun=lambda w: w.sum() - 1), dict(type="ineq", fun=lambda w: neg - np.clip(-w, 0, None).sum())], method="SLSQP", options=dict(maxiter=400, ftol=1e-10))
        if np.isfinite(r.x).all() and abs(r.x.sum() - 1) < 1e-6 and (best is None or f(r.x) < f(best)): best = r.x
    if best is None: raise RuntimeError("no solution")
    return dict(zip(L26_MIX, best)), float(-f(best)), float(-f(np.asarray(starts[0], float)))

def l26_apply(pred, rows, votes, offline, min_rows=100, min_corr=.90):
    """pred: every prediction; rows: positions of the trial rows; votes: their rankings as normal scores (name -> array); offline: the trial weights of the WEIGHTS line (the fallback and the first start)."""
    out = np.array(pred, float); n = len(rows); used, note, far, c_old, c_blend, gain = 0, "too few patients", 0., 0., 0., 0.
    if "P" not in votes or "W" not in votes:
        return out
    try:
        if n >= min_rows:
            z = {("BT" if k == "blend" else k): np.asarray(v, float) for k, v in votes.items()}; scores = lambda v: l26_ndtri((l26_rank(v) - .5) / n)
            z["A"] = scores(.5 * l26_rank(z["W"]) + .5 * l26_rank(z["P"])); X = np.column_stack([z[h] for h in L26_HT])
            if not np.isfinite(X).all() or X.std(0).min() < 1e-9: raise ValueError("ranking")
            RT = np.corrcoef(X.T); far = float(np.abs(RT - np.asarray(L26_T)).max()); w0 = [offline.get("blend" if h == "BT" else h, 0.) for h in L26_MIX]
            w, new, old = l26_weights(RT, [w0, [.6, .1, .05, .05, .05, .03, .03, .05, .03, .01]]); mix = lambda d: sum(b * z[h] for h, b in d.items()); s, s0 = mix(w), mix(dict(zip(L26_MIX, w0)))
            corr = lambda p, q: float(np.corrcoef(l26_rank(p), l26_rank(q))[0, 1]); c_old, c_blend, gain = corr(s, s0), corr(s, z["BT"]), new - old
            if np.isfinite(s).all() and s.std() > 1e-9 and c_blend >= min_corr and gain >= 0: out[np.asarray(rows)] = l26_rank(s) / n; used, note = 1, "live"
            else:                                                                           # overlaps unlike those of the original folds and no trustworthy answer: the trial weights that were on the board (23 December)
                s = mix(L26_SENT[0][1]); note = "answer refused"
                if np.isfinite(s).all() and s.std() > 1e-9: out[np.asarray(rows)] = l26_rank(s) / n; used, note = 2, "answer refused, weights of slot 1"
    except Exception as error: note = "error " + type(error).__name__                      # the type only: a message could quote a value
    return out


# Cross-fitted auxiliary prediction from prvsiyan v5 (Apache 2.0).
H081_SPARSE = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")
H081_REASONS = ("too few rows", "bad teacher", "empty view", "no signal", "not finite", "constant input", "too few distinct rows")


def h081_z(x):
    """Normal scores of a vector; ties receive the same score."""
    from scipy.stats import rankdata, norm
    x = np.asarray(x, float)
    return norm.ppf((rankdata(x) - .5) / len(x))


def h081_view_blind(base, train, least=8):
    """Numerical code columns constant in training and present in at least `least` rows."""
    out = {}
    for c in base.columns:
        if c.startswith(H081_SPARSE) and c in train.columns and train[c].nunique(dropna=True) <= 1:
            v = pd.to_numeric(base[c], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0).clip(lower=0)
            out[c] = np.log1p(v.to_numpy())
    X = pd.DataFrame(out, index=base.index)
    return X.loc[:, (X != 0).sum() >= least]


def h081_residual(A, B):
    """A with B and an intercept regressed out."""
    B1 = np.column_stack([np.ones(len(B)), B])
    coef, *_ = np.linalg.lstsq(B1, A, rcond=None)
    return A - B1 @ coef


def h081_nuisance(base):
    """Condition on the same broad age and menopausal groups as the original S1."""
    number = lambda c: pd.to_numeric(base[c], errors="coerce") if c in base else pd.Series(np.nan, index=base.index)
    age, meno = number("AGEGROUP"), number("MENOSTAT")
    cols = [(age == k).to_numpy(float) for k in (1, 2, 3, 4)] + [(meno == 1).to_numpy(float), meno.isna().to_numpy(float)]
    B = np.column_stack(cols)
    return B[:, B.std(0) > 0]


def h081_student(X, y, nuisance=None, folds=5, repeats=4, alphas=(.3, 1., 3., 10., 30.), perms=200, seed=81, beside=None):
    """Cross-fitted ridge and its shuffled-reference test, independent of input row order.

    Sort by the numeric inputs rather than identifiers. Identical rows stay in
    the same fold, so a change of input order cannot change their held-out fits.
    """
    rng = np.random.default_rng(seed)
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, _ = X.shape
    B = np.asarray(nuisance, float) if nuisance is not None and np.size(nuisance) else np.empty((n, 0))
    D = np.asarray(beside, float) if beside is not None else np.empty((n, 0))   # columns taken out of X only
    keys = np.column_stack((X, y, B, D))
    if not np.isfinite(keys).all(): raise ValueError("not finite")
    order = np.lexsort(tuple(keys[:, j] for j in range(keys.shape[1] - 1, -1, -1)))
    inverse = np.argsort(order)
    keys, X, y, B, D = keys[order], X[order], y[order], B[order], D[order]
    boundaries = np.flatnonzero(np.any(keys[1:] != keys[:-1], axis=1)) + 1
    groups = np.split(np.arange(n), boundaries)
    if len(groups) < folds: raise ValueError("too few distinct rows")
    X = np.column_stack([h081_z(c) if len(np.unique(c)) > 10 else c for c in X.T])
    if D.shape[1]: X = h081_residual(X, D)
    if B.shape[1]: X, y = h081_residual(X, B), h081_residual(y[:, None], B)[:, 0]
    X = X[:, X.std(0) > 1e-9]
    if not X.shape[1] or y.std() <= 1e-9: raise ValueError("constant input")
    X = (X - X.mean(0)) / X.std(0)
    y = (y - y.mean()) / y.std()
    splits = []
    for _ in range(repeats):
        held = [[] for _ in range(folds)]
        sizes = np.zeros(folds, int)
        for g in rng.permutation(len(groups)):
            k = int(np.argmin(sizes))
            held[k].extend(groups[g])
            sizes[k] += len(groups[g])
        splits.append([np.asarray(h, int) for h in held])
    hats = []
    for parts in splits:
        for held in parts:
            fit = np.setdiff1d(np.arange(n), held)
            if not len(held) or not len(fit): raise ValueError("too few distinct rows")
            U, s, Vt = np.linalg.svd(X[fit], full_matrices=False)
            hats.append((held, fit, [X[held] @ (Vt.T * (s / (s ** 2 + a * len(fit) / 10.))) @ U.T for a in alphas]))

    def run(target):
        best = (-2., None, None)
        for j, a in enumerate(alphas):
            p = np.zeros(n)
            for held, fit, maps in hats: p[held] += maps[j] @ (target[fit] - target[fit].mean())
            p /= repeats
            r = np.corrcoef(p, target)[0, 1] if p.std() > 0 else 0.
            if r > best[0]: best = (r, p, a)
        return best

    r, p, alpha = run(y)
    if not perms: return p[inverse], float(r), 0., alpha
    null = np.array([run(rng.permutation(y))[0] for _ in range(perms)])
    z = (r - null.mean()) / max(null.std(), 1e-9)
    return p[inverse], float(r), float(z), alpha


def h081_dose(r, teacher_strength=.60, base_strength=.70, cap=3.):
    """S1's capped weight for a student with cross-fitted correlation r."""
    rho = float(np.clip(r / teacher_strength, 0., .95))
    w = lambda q: q / (1 - q * q)
    return float(min(cap, w(rho) / w(base_strength)))


def h081_apply(pred, rows, test, train, teacher, least_rows=100, gate=2., perms=200):
    """Apply S1 to trial positions; leave every other position and every refused input unchanged."""
    out = np.asarray(pred, float).copy()
    note = dict(fired=0, r=0., z=0., dose=0., cols=0)
    try:
        rows = np.asarray(rows)
        base = test.iloc[rows].reset_index(drop=True)
        n = len(base)
        if n < least_rows: raise ValueError("too few rows")
        y = np.asarray(teacher, float)
        if len(y) != n or not np.isfinite(y).all(): raise ValueError("bad teacher")
        X = h081_view_blind(base, train)
        note["cols"] = X.shape[1]
        if not X.shape[1]: raise ValueError("empty view")
        p, r, z, _ = h081_student(X.to_numpy(float), y, h081_nuisance(base), perms=perms)
        note.update(r=r, z=z)
        if not np.isfinite([r, z]).all() or z < gate or r <= 0: raise ValueError("no signal")
        if p.std() <= 1e-9: raise ValueError("constant input")
        g = h081_dose(r)
        s = h081_z(out[rows]) + g * (p - p.mean()) / p.std()
        if not np.isfinite(s).all(): raise ValueError("not finite")
        from scipy.stats import rankdata
        out[rows] = rankdata(s) / n
        note.update(fired=1, dose=g)
    except Exception as error:
        why = str(error)
        note["why"] = why if why in H081_REASONS else type(error).__name__
    return out


# Trial adjustments adapted from prvsiyan v5 (Apache 2.0).
class NoSupport(Exception):
    """These patients cannot support the check."""


def numbers(table, name):
    """One column as numbers; text becomes missing."""
    return pd.to_numeric(table[name], errors="coerce")


def unit_scores(rank):
    """Normal scores of a ranking, with mean 0 and SD 1."""
    z = scores_of(rank)
    return (z - z.mean()) / max(z.std(), 1e-9)


def late_visits(base, tables, rank, teacher):
    """Seen in three of four kinds of visit on days 77 to 99: still in follow-up, so less risk."""
    ids, seen = base.USUBJID.astype(str), np.zeros(len(base))
    for name, day in (("VS", "VSTESTDAY"), ("ECOG", "ECOGDAY"), ("ECG", "ECGDAY"), ("QS1", "QSDAY")):
        t = tables[name]
        seen += ids.isin(t.loc[numbers(t, day).between(77, 99), "USUBJID"].astype(str)).to_numpy()
    return unit_scores(rank) - .35 * (seen >= 3)


def old_therapy(base, tables, rank, teacher):
    """The data dictionary blanks an end day after day 99: flag a start before -365 with an unknown end date."""
    med = tables["PriorMED"]
    running = numbers(med, "PTMEDENDDAY").isna() & (numbers(med, "PTMEDSTARTDAY") < -365)
    flag = base.USUBJID.isin(med.loc[running, "USUBJID"]).to_numpy(float)
    if not flag.any(): raise NoSupport("nobody has one")
    if flag.mean() > .15: raise NoSupport("too many have one")
    return unit_scores(rank) + .8 * flag


def early_state(base, tables, rank, teacher):
    """Age group, serious adverse events, first ECOG and first quality-of-life score. Two records on one day: the worse one counts."""
    def first(name, value, day, worse_is_high):
        t = tables[name]
        t = pd.DataFrame({"who": t.USUBJID, "day": numbers(t, day), "value": numbers(t, value)}).dropna(subset=["value"])
        return t.sort_values(["who", "day", "value"], ascending=[True, True, not worse_is_high]).groupby("who").value.first().reindex(base.USUBJID).to_numpy(float)
    ecog, quality = first("ECOG", "ECOG", "ECOGDAY", True), first("QS1", "SCORE2", "QSDAY", False)
    load = .25 * (numbers(base, "AGEGROUP").to_numpy(float) >= 4) + .4 * (numbers(base, "SAECOUNT").to_numpy(float) > 0) + .2 * (ecog >= 1) + .2 * (quality < 60)
    return unit_scores(rank) + .8 * (load - load.mean())


def prior_records(base, tables, rank, teacher):
    """Do counts of open, late or undated prior treatments follow ranking C beyond what C already reads? The student and its test are those of the cell above."""
    ids, X, known = base.USUBJID, {}, []
    count = lambda t, mask: ids.map(t[mask.to_numpy()].groupby("USUBJID").size()).fillna(0).to_numpy(float)
    med = tables["PriorMED"]
    if len(med):
        start, end, response, reason, setting = (numbers(med, c) for c in ("PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDBRESP", "PTMEDREAS", "PTMEDSET"))
        still = start.notna() & end.isna(); blank = response.isna() & reason.isna(); last = ids.map(start.groupby(med.USUBJID).max())
        X = {"open_blank": count(med, still & blank), "open_kept": count(med, still & ~blank), "open_progressed": count(med, still & (response == 4)),
             "open_responded": count(med, still & response.isin([1, 2, 3])), "start_late": count(med, start > 0), "end_late_progressed": count(med, (end > 0) & (reason == 1)),
             "end_late_other": count(med, (end > 0) & (reason != 1)), "no_start": count(med, start.isna()), "last_start": (last.fillna(-30.) + 30.).clip(lower=0.).to_numpy(float)}
        n, n_open = count(med, start.isna() | start.notna()), count(med, still)
        known = [n > 0, np.log1p(n), n_open, n_open > 0, np.nan_to_num(1. / (1. + (-last).clip(lower=0).to_numpy(float) / 730.)), ids.isin(med.loc[setting == 3, "USUBJID"])]
    rad, sur = tables.get("PriorRAD"), tables.get("PriorSUR")
    if rad is not None and len(rad):
        start, end = numbers(rad, "RADIOSTARTDAY"), numbers(rad, "RADIOENDDAY")
        X.update(radiation_late=count(rad, start > 0), radiation_open=count(rad, start.notna() & end.isna()), radiation_end_late=count(rad, end > 0))
    if sur is not None and len(sur): X["surgery_late"] = count(sur, numbers(sur, "SURGERYDAY") > 0)
    X = [x for x in X.values() if (x != 0).sum() >= 8]
    if not X: raise NoSupport("too few such records")
    X = np.column_stack(X); known = np.column_stack([np.zeros(len(base)), *known]).astype(float); known = known[:, known.std(0) > 0]
    try: p, r, z, _ = h081_student(X, np.asarray(teacher, float), h081_nuisance(base), beside=known if known.shape[1] else None)
    except ValueError as error: raise NoSupport(str(error))
    if z < 3 or r <= .15: raise NoSupport("no signal")
    return scores_of(rank) + h081_dose(r) * (p - p.mean()) / p.std()


def last_regimen(base, tables, rank, teacher):
    """The last finished regimen with setting 3: short, ended by progression or one of several means more risk."""
    med = tables["PriorMED"]
    t = pd.DataFrame({"who": med.USUBJID, **{k: numbers(med, c) for k, c in (("end", "PTMEDENDDAY"), ("start", "PTMEDSTARTDAY"), ("response", "PTMEDBRESP"), ("reason", "PTMEDREAS"), ("setting", "PTMEDSET"))}})
    t = t[(t.setting == 3) & (t.end <= 0) & t.start.notna()].sort_values(["end", "start", "response", "reason"], kind="mergesort")
    member = base.USUBJID.isin(t.who).to_numpy()
    if member.sum() < 15: raise NoSupport("too few such regimens")
    last, lines = t.groupby("who").tail(1).set_index("who").reindex(base.USUBJID), base.USUBJID.map(t.groupby("who").size()).fillna(0).to_numpy()
    length, response, reason = (last.end - last.start).to_numpy(), last.response.to_numpy(), last.reason.to_numpy()
    raw = (.4 * (length < 183) - .3 * (length >= 365) + .4 * (response == 4) - .3 * np.isin(response, (1, 2)) - .3 * (reason == 2) + .3 * (lines >= 2))[member]
    if raw.std() < 1e-9: raise NoSupport("all alike")
    shift = np.zeros(len(base)); shift[member] = raw - raw.mean()
    return scores_of(rank) + shift


def fold_missing(weights, votes):
    """If the TabPFN ranking P is absent, give its share to the kernel ranking K.

    ``stack`` and ``solved`` already use this convention. Without TabPFN there is
    no equivalent documented fallback for the trial solver in ``l26_apply``.
    """
    out = dict(weights)
    if "P" not in votes and "P" in out:
        out["K"] = out.get("K", 0.0) + out.pop("P")
    return out


def public_stages(votes, study, fit, patients, visits):
    """Return local rankings at each step. No event labels are read here."""
    rows = np.arange(len(patients))
    weights = fold_missing(CORE_WEIGHTS[study], votes)
    z = {k: scores_of(v) for k, v in votes.items()}
    stages = {"seven": rank01(votes["blend"]), "v15": solved(votes, study)}
    s, b = scores_of(stages["v15"]), z["blend"]
    stages["v17"] = stages["v15"] if study == "registry" else rank01(s + 0.55 * np.clip(s - b, -0.40, 0.40))
    current = rank01(sum(w * z[k] for k, w in weights.items()))
    stages["fixed"] = current
    if study == "trial":
        current = l26_apply(current, rows, z, weights)
        stages["live"] = current
        current = h081_apply(current, rows, patients, fit, z["C"])
        stages["student"] = current
        if len(rows) >= 100:
            for check in (late_visits, old_therapy, early_state, prior_records, last_regimen):
                try:
                    change = check(patients, visits, current, z["C"])
                except NoSupport:
                    change = current
                assert change.shape == (len(rows),) and np.isfinite(change).all()
                current = rank01(change)
                stages[check.__name__] = current
    stages["core"] = current
    start = scores_of(current)
    step = sum(w * z[k] for k, w in fold_missing(G_STEP[study], votes).items())
    stages["G"] = rank01(start + step)
    return stages, z, start, step


def day99_final(stages, z, study):
    """Use a capped correction in the registry and ask for agreement in the trial."""
    g = scores_of(stages["G"])
    time_rank = z["Free time"]
    if study == "registry":
        shift = 0.12 * np.clip(time_rank - g, -0.75, 0.75)
    else:
        previous = scores_of(stages["v17"])
        middle = np.median(np.stack([g, previous, time_rank]), axis=0)
        shift = 0.22 * np.clip(middle - g, -0.50, 0.50)
    return rank01(g + shift)


def fit_model(train, tabs, quick=False):
    """Fit the exact V19 stack on registry training rows.

    ``train`` is the patient table, ``tabs`` the visit/prior-therapy dict.
    ``quick`` reduces the repeated-fold components (Probit, hazard) for local
    screening; the published inference path uses ``quick=False``.
    """
    import torch

    torch.set_num_threads(max(1, int(THREADS)))
    days = train.PROGRESSDAY.to_numpy(float)
    events = train.PROGRESS.to_numpy(int)
    return StackedBlend().fit(train, tabs, days, events, quick=quick)


def score_test(model, train, test, test_tabs):
    """Score a test frame exactly as the notebook's final cell does.

    TabPFN (P block) and SurvivalPFN are optional here: when they are absent the
    P weight moves to K (as ``stack``/``solved`` already do), the trial weight
    solver is skipped, and the trial landmark drops the SurvivalPFN term.
    """
    model.prepare(test, test_tabs)
    prediction = np.full(len(test), np.nan)
    moved = {}
    for study_id, rows in test.groupby("STUDYTYPE").indices.items():
        study = {1: "trial", 2: "registry"}[study_id]
        votes = model.rankings(test, test_tabs, rows, study)
        assert all(np.isfinite(v).all() and len(v) == len(rows) for v in votes.values())
        patients, visits = patient_subset(test, test_tabs, rows)
        stages, z, _, _ = public_stages(votes, study, train.drop(columns=TARGETS), patients, visits)
        prediction[rows] = day99_final(stages, z, study)
        assert np.isfinite(prediction[rows]).all()
        assert len(rows) == 1 or np.unique(prediction[rows]).size > 1
        moved[study] = float(np.abs(prediction[rows] - rank01(votes["blend"])).mean())
    return prediction, moved
