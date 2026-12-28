"""Clean, leak-free day-99 clinical feature panel for V63.

Extracts domain-invariant oncology baseline, prior-treatment recency/resistance,
and longitudinal vital/ECOG/ECG/QoL features without importing legacy code,
using anonymous MedDRA/ATC code blocks, QRS/PR ECG intervals, or raw visit
counts that shift sharply between registry (STUDYTYPE=2) and trial (STUDYTYPE=1).
All population estimates (imputation, clipping, scaling) are fit-fold only.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ID = "USUBJID"
LABELS = ["PROGRESSDAY", "PROGRESS"]
LANDMARK = 99
TABLES = ("VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR")

CORE_CLIN = [
    # Demographics & baseline disease biology
    "p_age",
    "p_premeno",
    "p_denovo",
    "p_logdx",
    "p_recur_dx",
    "p_stagebsl",
    "p_meta",
    "p_loc",
    "p_metaloc1",
    "p_metaloc2",
    "p_metaloc3",
    "p_metaloc4",
    "p_metaloc5",
    "p_metaloc6",
    "p_nmeta",
    "p_rec1",
    "p_rec2",
    "p_rec3",
    "p_grade",
    "p_ther1",
    "p_ther3",
    # Prior systemic therapy biology & resistance flags
    "m_n",
    "m_reas_prog",
    "m_resp4",
    "m_set3",
    "m_set1",
    "m_dur_max",
    "m_has_med",
    "m_has_rad",
    "m_has_sur",
    "r_set3",
    "s_residis",
    # Multi-scale exponential recency kernels (0 = never/ancient, 1 = baseline)
    "x_med_end_r1",
    "x_med_start_r1",
    "x_med_first_r1",
    "x_rad_end_r1",
    "x_sur_r1",
    "x_dx_recur_r1",
    "x_prog_end_r1",
    "x_adj_end_r1",
    "x_cls5_end_r1",
    # Explicit clinical resistance / recency indicators
    "b_recent_or_ongoing",
    "b_recent_6m",
    "b_prog_1y",
    "b_adv",
    "b_adv_or_prog",
    # Baseline & day-99 performance status
    "e_ECOG_base",
    "e_ECOG_last",
    "e_ECOG_max",
]

MEAS_CLIN = [
    # Vitals (collapsed by patient-day median, no schedule counts)
    "v_PP_mean",
    "v_SYSBP_mean",
    "v_DIABP_mean",
    "v_HRTRATE_mean",
    "v_BMI_mean",
    "v_wpct",
    # ECG (excluding QRSINTERV & PRINTERV, absent in trial)
    "g_RRINTERV_mean",
    "g_QTCFTIME_mean",
    "g_QTINTERV_chg",
    # Questionnaires
    "q_SCORE1_mean",
    "q_SCORE2_mean",
    "q_SCORE3_mean",
    "q_SCORE4_mean",
    "q_SCORE5_mean",
    # Longitudinal ECOG summary
    "e_ECOG_mean",
    "e_ECOG_chg",
]

MEAS_NO_QS = [c for c in MEAS_CLIN if not c.startswith("q_")]

# Optional extended biological interactions (disease burden x prior progression)
EXTENDED_CLIN = [
    "x_med_end_r2",
    "x_prog_end_r2",
    "i_nmeta_prog",
    "i_nmeta_ecog",
    "i_rec2_ther1",
    "i_denovo_nmeta",
    "v_pulse_sbp",
    "v_weight_loss",
    "g_hr_combo",
    "q_global_mean",
    "q_global_chg",
]

# Context columns evaluated separately (never forced into shared core)
CONTEXT_COLS = [
    "ctx_ther2",
    "ctx_ae_rib1",
    "ctx_ae_rib2",
    "ctx_sae_log",
    "ctx_ctc_log",
    "ctx_mh_log",
    "ctx_cm_log",
]

# Compact feature subset specifically for the mixture gating network pi(x)
# Keep gating low-dimensional to prevent overfitting latent subgroup membership.
GATE_COLS = [
    "p_age",
    "p_denovo",
    "p_logdx",
    "p_recur_dx",
    "p_nmeta",
    "p_metaloc1",
    "p_metaloc2",
    "p_metaloc3",
    "p_rec1",
    "p_rec2",
    "p_rec3",
    "p_grade",
    "m_n",
    "m_reas_prog",
    "m_set3",
    "x_med_end_r1",
    "x_prog_end_r1",
    "b_recent_or_ongoing",
    "b_prog_1y",
    "b_adv_or_prog",
    "e_ECOG_base",
    "e_ECOG_last",
    "e_ECOG_max",
    "v_PP_mean",
    "v_HRTRATE_mean",
    "v_BMI_mean",
    "v_wpct",
    "g_RRINTERV_mean",
    "q_SCORE1_mean",
    "q_SCORE2_mean",
    "q_SCORE5_mean",
]

GATE_NO_QS = [c for c in GATE_COLS if not c.startswith("q_")]


def _read_csv(path, required=(), optional=()):
    cols = list(pd.read_csv(path, nrows=0).columns)
    missing = {ID, *required} - set(cols)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    if set(LABELS).intersection(cols) - set(required):
        raise ValueError(f"Outcome columns leaked into non-target file: {path}")
    use = [ID, *required, *(c for c in optional if c in cols)]
    df = pd.read_csv(path, usecols=use, dtype={ID: str})
    if df[ID].isna().any():
        raise ValueError(f"Null patient ID in {path}")
    for c in use[1:]:
        vals = pd.to_numeric(df[c], errors="raise").astype(float)
        if np.isinf(vals).any():
            raise ValueError(f"Infinite value in {path}: {c}")
        if c.endswith("DAY") and c not in LABELS and vals.gt(LANDMARK).any():
            raise ValueError(f"Post-landmark date (> {LANDMARK}) in {path}: {c}")
        df[c] = vals
    return df


def _recency(series, ids, scale=1.0):
    """Smooth exponential recency kernel: never/missing -> 0, day 0 -> 1."""
    if series is None or series.empty:
        return pd.Series(0.0, index=ids, dtype=float)
    s = series.reindex(ids).clip(upper=0.0)
    # 365 * scale days gives smooth half-life aligned with clinical follow-up
    out = np.exp(s / (365.0 * scale))
    return out.fillna(0.0).astype(float)


def _daily_summary(df, day_col, val_cols, ids, prefix, positive_only=False):
    out = pd.DataFrame(index=ids)
    if df is None or df.empty:
        return out
    sub = df.dropna(subset=[day_col]).copy()
    sub = sub[sub[day_col] >= -365.0]
    if sub.empty:
        return out
    present = [v for v in val_cols if v in sub.columns]
    if positive_only:
        for v in present:
            sub[v] = sub[v].where(sub[v] > 0)
    if prefix == "e_" and "ECOG" in present:
        sub["ECOG"] = sub["ECOG"].where(sub["ECOG"].ge(0) & sub["ECOG"].le(4))
    daily = sub.groupby([ID, day_col], sort=True)[present].median().reset_index()
    daily = daily.sort_values([ID, day_col], kind="stable")
    for v in present:
        d = daily[[ID, day_col, v]].dropna()
        if d.empty:
            continue
        g = d.groupby(ID, sort=False)
        first = g[v].first()
        bl = d[d[day_col] <= 14.0].groupby(ID, sort=False)[v].last()
        base = bl.reindex(first.index).fillna(first)
        last = g[v].last()
        mean = g[v].mean()
        vmax = g[v].max()
        cnt = g[v].size()
        out[f"{prefix}{v}_base"] = base.reindex(ids)
        out[f"{prefix}{v}_last"] = last.reindex(ids)
        out[f"{prefix}{v}_mean"] = mean.reindex(ids)
        out[f"{prefix}{v}_max"] = vmax.reindex(ids)
        out[f"{prefix}{v}_chg"] = (last - base).where(cnt >= 2).reindex(ids)
    return out


def build_features(base, tables):
    """Build patient-local day-99 feature DataFrame indexed by USUBJID."""
    ids = pd.Index(base[ID], name=ID)
    if not ids.is_unique:
        raise ValueError("Duplicate patient IDs")
    b = base.set_index(ID).reindex(ids)
    f = pd.DataFrame(index=ids, dtype=float)

    # 1. Baseline demographics & disease burden
    f["p_age"] = b["AGEGROUP"]
    f["p_premeno"] = np.where(b["MENOSTAT"].isna(), np.nan, (b["MENOSTAT"] == 1).astype(float))
    f["p_denovo"] = np.where(b["STAGEINIT"].isna(), np.nan, (b["STAGEINIT"] == 8).astype(float))
    dx_days = (-b["STAGEINITDAY"]).clip(lower=0.0)
    f["p_logdx"] = np.log1p(dx_days)
    f["p_recur_dx"] = np.where(b["STAGEINIT"] == 8, 0.0, np.log1p(dx_days))
    f["p_stagebsl"] = b["STAGEBSL"]
    f["p_meta"] = b["META"]
    f["p_loc"] = b["LOC"]
    site_cols = [f"METALOC{k}" for k in range(1, 7)]
    for k, c in enumerate(site_cols, 1):
        f[f"p_metaloc{k}"] = b[c]
    f["p_nmeta"] = b[site_cols].sum(axis=1, min_count=1)
    for k in (1, 2, 3):
        f[f"p_rec{k}"] = b[f"RECSTATUS{k}"]
    f["p_grade"] = b["HISTGRAD"].replace(99.0, np.nan)
    f["p_ther1"] = b["THERAPY1"] if "THERAPY1" in b.columns else np.nan
    f["p_ther3"] = b["THERAPY3"] if "THERAPY3" in b.columns else np.nan

    # Registry/trial context columns (isolated from shared clinical core)
    f["ctx_ther2"] = b["THERAPY2"] if "THERAPY2" in b.columns else np.nan
    ae = b["AEACNRIB"] if "AEACNRIB" in b.columns else pd.Series(np.nan, index=ids)
    f["ctx_ae_rib1"] = (ae == 1).astype(float)
    f["ctx_ae_rib2"] = (ae == 2).astype(float)
    for src, dst in [("SAECOUNT", "ctx_sae_log"), ("CTCCOUNT", "ctx_ctc_log"),
                     ("MHCOUNT", "ctx_mh_log"), ("CMCOUNT", "ctx_cm_log")]:
        f[dst] = np.log1p(b[src].clip(lower=0.0)) if src in b.columns else np.nan

    # 2. Prior systemic therapy (PriorMED)
    med = tables["PriorMED"]
    if med is not None and not med.empty:
        gm = med.groupby(ID, sort=False)
        f["m_n"] = gm.size().reindex(ids, fill_value=0).astype(float)
        f["m_has_med"] = (f["m_n"] > 0).astype(float)
        f["m_reas_prog"] = (med["PTMEDREAS"] == 1).groupby(med[ID]).sum().reindex(ids, fill_value=0).astype(float)
        f["m_resp4"] = (med["PTMEDBRESP"] == 4).groupby(med[ID]).sum().reindex(ids, fill_value=0).astype(float)
        f["m_set3"] = (med["PTMEDSET"] == 3).groupby(med[ID]).sum().reindex(ids, fill_value=0).astype(float)
        f["m_set1"] = (med["PTMEDSET"] == 1).groupby(med[ID]).sum().reindex(ids, fill_value=0).astype(float)
        dur = (med["PTMEDENDDAY"] - med["PTMEDSTARTDAY"]).clip(lower=0.0)
        f["m_dur_max"] = np.log1p(dur.groupby(med[ID]).max().clip(lower=0.0)).reindex(ids, fill_value=0.0)

        med_end = gm["PTMEDENDDAY"].max().fillna(gm["PTMEDSTARTDAY"].max())
        med_start = gm["PTMEDSTARTDAY"].max()
        med_first = gm["PTMEDSTARTDAY"].min()
        pg = med[med["PTMEDREAS"] == 1]
        pg_end = pg.groupby(ID)["PTMEDENDDAY"].max() if not pg.empty else pd.Series(dtype=float)
        adj = med[med["PTMEDSET"] == 1]
        adj_end = adj.groupby(ID)["PTMEDENDDAY"].max() if not adj.empty else pd.Series(dtype=float)
        c5 = med[med["PTMEDNAM"] == 5]
        c5_end = c5.groupby(ID)["PTMEDENDDAY"].max() if not c5.empty else pd.Series(dtype=float)

        f["x_med_end_r1"] = _recency(med_end, ids, 1.0)
        f["x_med_end_r2"] = _recency(med_end, ids, 2.0)
        f["x_med_start_r1"] = _recency(med_start, ids, 1.0)
        f["x_med_first_r1"] = _recency(med_first, ids, 1.0)
        f["x_prog_end_r1"] = _recency(pg_end, ids, 1.0)
        f["x_prog_end_r2"] = _recency(pg_end, ids, 2.0)
        f["x_adj_end_r1"] = _recency(adj_end, ids, 1.0)
        f["x_cls5_end_r1"] = _recency(c5_end, ids, 1.0)

        def _flag(cond):
            return cond.astype(int).groupby(med[ID]).max().reindex(ids, fill_value=0).astype(float)

        f["b_recent_or_ongoing"] = _flag((med["PTMEDENDDAY"] > -365.0) | med["PTMEDENDDAY"].isna())
        f["b_recent_6m"] = _flag((med["PTMEDENDDAY"] > -183.0) | med["PTMEDENDDAY"].isna())
        f["b_prog_1y"] = _flag((med["PTMEDREAS"] == 1) & (med["PTMEDENDDAY"] > -365.0))
        f["b_adv"] = _flag(med["PTMEDSET"] == 3)
        f["b_adv_or_prog"] = np.maximum(f["b_adv"], f["b_prog_1y"])
    else:
        for c in ["m_n", "m_has_med", "m_reas_prog", "m_resp4", "m_set3", "m_set1",
                  "m_dur_max", "x_med_end_r1", "x_med_end_r2", "x_med_start_r1",
                  "x_med_first_r1", "x_prog_end_r1", "x_prog_end_r2", "x_adj_end_r1",
                  "x_cls5_end_r1", "b_recent_or_ongoing", "b_recent_6m", "b_prog_1y",
                  "b_adv", "b_adv_or_prog"]:
            f[c] = 0.0

    # 3. Prior radiotherapy (PriorRAD) & surgery (PriorSUR)
    rad = tables["PriorRAD"]
    if rad is not None and not rad.empty:
        gr = rad.groupby(ID, sort=False)
        f["m_has_rad"] = gr.size().reindex(ids, fill_value=0).gt(0).astype(float)
        f["r_set3"] = (rad["RADIOSET"] == 3).groupby(rad[ID]).sum().reindex(ids, fill_value=0).astype(float)
        f["x_rad_end_r1"] = _recency(gr["RADIOENDDAY"].max().fillna(gr["RADIOSTARTDAY"].max()), ids, 1.0)
    else:
        f["m_has_rad"] = 0.0
        f["r_set3"] = 0.0
        f["x_rad_end_r1"] = 0.0

    sur = tables["PriorSUR"]
    if sur is not None and not sur.empty:
        gs = sur.groupby(ID, sort=False)
        f["m_has_sur"] = gs.size().reindex(ids, fill_value=0).gt(0).astype(float)
        f["s_residis"] = (sur["SURGERYRESIDIS"] == 1).groupby(sur[ID]).sum().reindex(ids, fill_value=0).astype(float)
        f["x_sur_r1"] = _recency(gs["SURGERYDAY"].max(), ids, 1.0)
    else:
        f["m_has_sur"] = 0.0
        f["s_residis"] = 0.0
        f["x_sur_r1"] = 0.0

    dxr = b["STAGEINITDAY"].where(b["STAGEINIT"] != 8)
    f["x_dx_recur_r1"] = _recency(dxr, ids, 1.0)

    # 4. Longitudinal day-99 tables (daily median collapse, no visit counts)
    vs_raw = tables["VS"]
    if vs_raw is not None and not vs_raw.empty:
        vs = vs_raw.copy()
        for col in ("WEIGHT", "HEIGHT", "HRTRATE", "SYSBP", "DIABP"):
            if col in vs.columns:
                vs[col] = vs[col].where(vs[col] > 0)
        vs["BMI"] = vs["WEIGHT"] / (vs["HEIGHT"] / 100.0) ** 2
        vs["PP"] = vs["SYSBP"] - vs["DIABP"]
        vs_sum = _daily_summary(vs, "VSTESTDAY",
                                ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "BMI", "PP"],
                                ids, "v_")
    else:
        vs_sum = pd.DataFrame(index=ids)

    ecog_sum = _daily_summary(tables["ECOG"], "ECOGDAY", ["ECOG"], ids, "e_")
    ecg_sum = _daily_summary(tables["ECG"], "ECGDAY",
                             ["QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT"],
                             ids, "g_", positive_only=True)
    qs1_sum = _daily_summary(tables["QS1"], "QSDAY", ["SCORE1", "SCORE2", "SCORE3"], ids, "q_")
    qs2_sum = _daily_summary(tables["QS2"], "QSDAY", ["SCORE4", "SCORE5"], ids, "q_")

    for blk in (vs_sum, ecog_sum, ecg_sum, qs1_sum, qs2_sum):
        if not blk.empty:
            f = pd.concat([f, blk], axis=1)
    f = f.copy()

    # Ensure expected columns exist even on empty-visit domain holdouts
    for c in (*CORE_CLIN, *MEAS_CLIN):
        if c not in f.columns:
            f[c] = np.nan

    # Derived physiological summaries
    w_base = f["v_WEIGHT_base"] if "v_WEIGHT_base" in f.columns else pd.Series(np.nan, index=ids)
    w_chg = f["v_WEIGHT_chg"] if "v_WEIGHT_chg" in f.columns else pd.Series(np.nan, index=ids)
    f["v_wpct"] = 100.0 * w_chg / w_base.replace(0.0, np.nan)
    f["v_weight_loss"] = (-f["v_wpct"]).clip(lower=0.0)
    hr_vs = f["v_HRTRATE_mean"] if "v_HRTRATE_mean" in f.columns else pd.Series(np.nan, index=ids)
    hr_ecg = f["g_EGHEARTRAT_mean"] if "g_EGHEARTRAT_mean" in f.columns else pd.Series(np.nan, index=ids)
    f["g_hr_combo"] = pd.concat([hr_vs, hr_ecg], axis=1).mean(axis=1)
    f["v_pulse_sbp"] = f["g_hr_combo"] / f["v_SYSBP_mean"].replace(0.0, np.nan)

    q_means = [f[f"q_SCORE{k}_mean"] for k in range(1, 6)]
    q_chgs = [f[f"q_SCORE{k}_chg"] for k in range(1, 6) if f"q_SCORE{k}_chg" in f.columns]
    f["q_global_mean"] = pd.concat(q_means, axis=1).mean(axis=1)
    f["q_global_chg"] = pd.concat(q_chgs, axis=1).mean(axis=1) if q_chgs else np.nan

    # Domain-motivated clinical interactions
    f["i_nmeta_prog"] = f["p_nmeta"] * f["b_adv_or_prog"]
    f["i_nmeta_ecog"] = f["p_nmeta"] * f["e_ECOG_base"]
    f["i_rec2_ther1"] = f["p_rec2"] * f["p_ther1"]
    f["i_denovo_nmeta"] = f["p_denovo"] * f["p_nmeta"]

    # Keep only declared canonical columns (clean, fixed schema)
    ordered = []
    for c in (*CORE_CLIN, *MEAS_CLIN, *EXTENDED_CLIN, *CONTEXT_COLS):
        if c not in ordered:
            ordered.append(c)
    return f.reindex(columns=ordered).replace([np.inf, -np.inf], np.nan).astype(float)


def compute_domain_flags(base, tables):
    """Exact domain holdout flags matching V45/V46/V61/V62."""
    ids = pd.Index(base[ID], name=ID)
    b = base.set_index(ID).reindex(ids)

    def _n_days(name, dcol):
        df = tables[name]
        if df is None or df.empty:
            return pd.Series(0, index=ids)
        return df.groupby(ID)[dcol].nunique().reindex(ids, fill_value=0)

    n_vs = _n_days("VS", "VSTESTDAY")
    n_ecg = _n_days("ECG", "ECGDAY")
    n_ecog = _n_days("ECOG", "ECOGDAY")
    n_qs1 = _n_days("QS1", "QSDAY")
    n_qs2 = _n_days("QS2", "QSDAY")
    ther2 = b["THERAPY2"].eq(1) if "THERAPY2" in b.columns else pd.Series(False, index=ids)
    return pd.DataFrame({
        "monitored": (n_vs >= 3) & (n_ecg >= 2) & (n_ecog >= 2),
        "surveys": (n_qs1 > 0) | (n_qs2 > 0),
        "therapy2": ther2,
    }, index=ids)


def load_panel(root, split="train"):
    if split not in ("train", "test"):
        raise ValueError(f"Unknown split: {split}")
    root = Path(root)
    req = ["STUDYTYPE", "STAGEINITDAY", "MENOSTAT", "AGEGROUP", "STAGEINIT", "STAGEBSL",
           "META", "LOC", *(f"METALOC{k}" for k in range(1, 7)),
           "RECSTATUS1", "RECSTATUS2", "RECSTATUS3", "HISTGRAD"]
    if split == "train":
        req.extend(["THERAPY2", *LABELS])
    opt = ["THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4", "AEACNRIB",
           "SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"]
    base = _read_csv(root / f"{split}.csv", required=req, optional=[c for c in opt if c not in req])
    if base.empty or not base[ID].is_unique:
        raise ValueError(f"Empty or duplicate IDs in {split}.csv")
    if not base["STUDYTYPE"].isin([1, 2]).all():
        raise ValueError("Unexpected STUDYTYPE")
    if split == "train":
        if (not base["STUDYTYPE"].eq(2).all()
                or not base["PROGRESS"].isin([0, 1]).all()
                or not base["PROGRESSDAY"].gt(LANDMARK).all()):
            raise ValueError("Invalid day-99 registry labels")

    tab_cols = {
        "VS": ("VSTESTDAY", "HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"),
        "ECOG": ("ECOGDAY", "ECOG"),
        "ECG": ("ECGDAY", "QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT"),
        "QS1": ("QSDAY", "SCORE1", "SCORE2", "SCORE3"),
        "QS2": ("QSDAY", "SCORE4", "SCORE5"),
        "PriorMED": ("PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDNAM", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"),
        "PriorRAD": ("RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"),
        "PriorSUR": ("SURGERYDAY", "SURGERYRESIDIS"),
    }
    tables = {}
    id_set = set(base[ID])
    for name, cols in tab_cols.items():
        df = _read_csv(root / split / f"{name}.csv", required=cols)
        if not df[ID].isin(id_set).all():
            raise ValueError(f"Unmatched patient ID in {split}/{name}.csv")
        tables[name] = df

    features = build_features(base.drop(columns=LABELS, errors="ignore"), tables)
    flags = compute_domain_flags(base.drop(columns=LABELS, errors="ignore"), tables)
    meta = base.set_index(ID)
    return meta, features, flags


class FitFoldScaler:
    """Strictly fit-fold imputation, quantile clipping, missing indicators, and z-scoring."""

    def __init__(self, cols, miss_threshold=0.05, clip_q=(0.01, 0.99), add_miss_flags=True):
        self.cols = list(cols)
        self.miss_threshold = miss_threshold
        self.clip_q = clip_q
        self.add_miss_flags = add_miss_flags
        self.state_ = None

    def fit(self, x_df):
        sub = x_df.reindex(columns=self.cols).astype(float)
        # Drop completely absent columns on the fit fold
        active = [c for c in self.cols if sub[c].notna().any()]
        sub = sub[active]
        med = sub.median().fillna(0.0)
        lo = sub.quantile(self.clip_q[0]).fillna(med)
        hi = sub.quantile(self.clip_q[1]).fillna(med)
        miss_cols = (
            [c for c in active if 0.0 < sub[c].isna().mean() and sub[c].isna().mean() >= self.miss_threshold]
            if self.add_miss_flags else []
        )
        z = sub.fillna(med).clip(lo, hi, axis=1)
        if miss_cols:
            flags = sub[miss_cols].isna().astype(float).add_prefix("isna_")
            z = pd.concat([z, flags], axis=1)
        mu = z.mean()
        sd = z.std(ddof=0)
        keep = sd > 1e-8
        mu = mu[keep]
        sd = sd[keep]
        self.state_ = dict(active=active, med=med, lo=lo, hi=hi, miss_cols=miss_cols,
                           out_cols=list(mu.index), mu=mu, sd=sd)
        return self

    def transform(self, x_df):
        st = self.state_
        if st is None:
            raise RuntimeError("FitFoldScaler must be fitted first")
        sub = x_df.reindex(columns=st["active"]).astype(float)
        z = sub.fillna(st["med"]).clip(st["lo"], st["hi"], axis=1)
        if st["miss_cols"]:
            flags = sub[st["miss_cols"]].isna().astype(float).add_prefix("isna_")
            z = pd.concat([z, flags], axis=1)
        z = z.reindex(columns=st["out_cols"])
        out = ((z - st["mu"]) / st["sd"]).fillna(0.0).to_numpy(dtype=float)
        return np.clip(out, -6.0, 6.0)

    def fit_transform(self, x_df):
        return self.fit(x_df).transform(x_df)
