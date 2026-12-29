"""V19-style feature panel, ported from Roman M's Day 99 V19 source.

The builder reproduces the notebook's ``build_features`` (patient block,
visit trajectories and prior-therapy block) without changing any formula.
All population estimates stay fold-local in the modelling code; this module
only assembles the patient-level table from the raw day-99 inputs.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ID = "USUBJID"
LABELS = ["PROGRESSDAY", "PROGRESS"]
VISIT_TABLES = {
    "VS": ("v_", "VSTESTDAY", "HRTRATE DIABP SYSBP WEIGHT BMI"),
    "ECOG": ("e_", "ECOGDAY", "ECOG"),
    "ECG": ("g_", "ECGDAY", "QTCFTIME QTINTERV RRINTERV EGHEARTRAT QTINTERCAT"),
    "QS1": ("q_", "QSDAY", "SCORE1 SCORE2 SCORE3"),
    "QS2": ("q_", "QSDAY", "SCORE4 SCORE5"),
}
PRIOR_TABLES = ("PriorMED", "PriorRAD", "PriorSUR")
TOTALS = ["SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"]
SPARSE = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")
GROUPS = {
    "schedule": ("n_",),
    "sparse": SPARSE,
    "long": ("v_", "e_", "g_", "q_"),
    "prior": ("m_", "r_", "s_"),
    "patient": ("p_",),
}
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

yes = lambda condition: condition.astype(float)
tally = lambda table, condition: condition.groupby(table[ID]).sum()


def read_split(root, split):
    root = Path(root)
    base = pd.read_csv(root / f"{split}.csv", dtype={ID: str})
    tabs = {}
    for name in (*VISIT_TABLES, *PRIOR_TABLES):
        path = root / split / f"{name}.csv"
        tabs[name] = pd.read_csv(path, dtype={ID: str}) if path.is_file() else pd.DataFrame({ID: []})
    return base, tabs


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
    """First, last, min, max, mean, slope per 30 days, baseline, late and late-minus-baseline."""
    d = table[[ID, day, value]].dropna().sort_values([ID, day])
    if d.empty:
        return None
    x, y = d[day].astype(float), d[value].astype(float)
    by = d.groupby(ID)[value]
    n, sx, sy, sxx, sxy = (z.groupby(d[ID]).sum() for z in (x * 0 + 1, x, y, x * x, x * y))
    spread = n * sxx - sx**2
    out = by.agg(["first", "last", "min", "max", "mean"])
    out["slope"] = (n * sxy - sx * sy) / spread.where(spread > 1e-9) * 30.0
    distance = d[day].abs() + 1000 * (d[day] > 0)
    near = d.assign(distance=distance)[d[day] <= 14].sort_values([ID, "distance"], kind="stable")
    out["base"] = near.groupby(ID)[value].first()
    out["late"] = d[d[day] >= 56].groupby(ID)[value].last()
    out["dlate"] = out.late - out.base
    return out.add_prefix(name)


def visit_block(tabs, ids):
    """Trajectories of vitals, ECOG, ECG and quality of life, plus row and day counts."""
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
    """Therapy before the study: classes, settings, responses and recency."""
    c = {}
    d = {}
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
    """Patient table and long tables in, one float row per patient out."""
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
    """Columns in which at least `least` patients differ from the most common value."""
    return [
        c
        for c in F
        if F[c].nunique() > 1 and len(F) - F[c].fillna(0).value_counts().iloc[0] >= least
    ]


def feature_groups(cols):
    return {g: [c for c in cols if c.startswith(prefixes)] for g, prefixes in GROUPS.items()}


def feature_sets(cols):
    """Column menus: CORE drops visit counts and sparse blocks; NOSCHED only counts."""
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


def load_panel(root="data/raw", split="train"):
    """Return (meta, wide feature frame, visits dict) for one split."""
    base, tabs = read_split(root, split)
    meta = base.set_index(ID)
    wide = build_features(base, tabs)
    return meta, wide, tabs
