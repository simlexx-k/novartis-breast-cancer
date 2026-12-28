"""Standalone V63_noqs production inference and exact Kaggle submission verification."""
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from .mixture import LatentMixtureAFT, NewtonBoostedMixture
from .panel import FitFoldScaler, ID, LABELS, MEAS_NO_QS, load_panel

CLIN_BASE = [
    "p_age", "p_premeno", "p_denovo", "p_logdx", "p_meta", "p_loc",
    "p_metaloc1", "p_metaloc2", "p_metaloc3", "p_metaloc4", "p_metaloc5", "p_metaloc6",
    "p_nmeta", "p_rec1", "p_rec2", "p_rec3", "p_grade", "p_ther1", "p_ther3",
    "m_n", "m_reas_prog", "m_resp4", "m_set3",
    "x_med_end_r1", "x_med_start_r1", "x_med_first_r1", "x_rad_end_r1", "x_sur_r1",
    "x_dx_recur_r1", "x_prog_end_r1", "x_adj_end_r1", "x_cls5_end_r1",
    "e_ECOG_base", "e_ECOG_last", "e_ECOG_max",
    "b_recent_or_ongoing", "b_recent_6m", "b_prog_1y", "b_adv", "b_adv_or_prog",
]
GATE_NO_QS = [
    c for c in CLIN_BASE + [
        "v_PP_mean", "v_HRTRATE_mean", "v_BMI_mean", "v_wpct", "g_RRINTERV_mean",
    ]
]
FAMILIES = ("weibull", "lognormal", "loglogistic")
BOOST_SEEDS = (0, 1, 2, 3, 4)


def _rank01(x):
    x = np.asarray(x, float)
    if len(x) <= 1:
        return np.full(len(x), 0.5, float)
    return (rankdata(x, method="average") - 0.5) / len(x)


def find_root():
    for path in (
        Path("/kaggle/input/competitions/novartis-breastcancer"),
        Path("/kaggle/input/novartis-breastcancer"),
        Path("data/raw"),
        Path("."),
    ):
        if all((path / name).is_file() for name in ("train.csv", "test.csv", "sample_submission.csv")):
            return path
    raise FileNotFoundError("Attach the novartis-breastcancer competition data")


def fit_predict_v63_noqs(x_tr, y_tr, x_te, *, boost_seeds=BOOST_SEEDS):
    """Fit full-registry V63_noqs latent-subgroup mixture survival ensemble and return raw head scores."""
    t_tr = y_tr["PROGRESSDAY"].to_numpy(float) - 99.0
    e_tr = y_tr["PROGRESS"].to_numpy(float)

    sx = FitFoldScaler(CLIN_BASE + MEAS_NO_QS, add_miss_flags=False).fit(x_tr)
    sg = FitFoldScaler(GATE_NO_QS, add_miss_flags=False).fit(x_tr)
    X_tr, X_te = sx.transform(x_tr), sx.transform(x_te)
    G_tr, G_te = sg.transform(x_tr), sg.transform(x_te)

    head_scores = {}
    info = {}
    for fam in FAMILIES:
        lm = LatentMixtureAFT(
            fam, l2_beta=0.30, l2_delta=0.50, l2_gamma=0.30,
            delta_mode="shrink", use_gate_cov=True,
            em_iters=12, init_quantiles=(0.35, 0.65),
        ).fit(X_tr, G_tr, t_tr, e_tr)
        head_scores[f"lm_{fam}"] = lm.predict(X_te, G_te, "cdf")
        info[f"lm_{fam}_gap"] = round(lm.gap_, 3)
        info[f"lm_{fam}_pi"] = round(lm.mean_pi_fast_, 3)
        info[f"lm_{fam}_ll_gain"] = round(lm.raw_ll_gain_, 4)
        for sd in boost_seeds:
            bm = NewtonBoostedMixture(
                fam, is_mixture=True, n_rounds=120, lr=0.04, max_depth=2,
                min_leaf=22, subsample=0.75, colsample=0.55, l2_leaf=18.0,
                l2_gate_leaf=3.0, delta_scale=0.25, gate_scale=0.75,
                seed=sd * 101 + 7,
            )
            head_scores[f"bm_{fam}_{sd}"] = bm.fit_predict_components(X_tr, t_tr, e_tr, X_te)["cdf"]

    return pd.DataFrame(head_scores, index=x_te.index), info


def combine_within_study(head_scores, study, boost_seeds=BOOST_SEEDS):
    """Rank every head strictly within each STUDYTYPE cohort before combining 50/50."""
    if (not head_scores.index.equals(study.index) or not study.index.is_unique
            or study.index.hasnans or not study.isin([1, 2]).all()
            or not np.isfinite(head_scores.to_numpy(float)).all()):
        raise ValueError("Invalid study mapping or nonfinite V63 scores")

    out = pd.Series(np.nan, index=head_scores.index, name="prediction", dtype=float)
    for _, idx in study.groupby(study).groups.items():
        sub = head_scores.loc[idx]
        lm_rank = np.mean([_rank01(sub[f"lm_{fam}"].to_numpy()) for fam in FAMILIES], axis=0)
        bm_rank = np.mean(
            [_rank01(sub[f"bm_{fam}_{sd}"].to_numpy()) for fam in FAMILIES for sd in boost_seeds],
            axis=0,
        )
        out.loc[idx] = _rank01(0.5 * _rank01(lm_rank) + 0.5 * _rank01(bm_rank))
    if out.isna().any() or not out.between(0.0, 1.0).all():
        raise ValueError("Invalid final within-study V63 predictions")
    return out


def submit(root, output="submission.csv"):
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    with threadpool_limits(limits=1):
        p, x, _ = load_panel(root, "train")
        q, z, _ = load_panel(root, "test")
        sample = pd.read_csv(root / "sample_submission.csv", dtype={ID: str})
        if (list(sample.columns) != [ID, "prediction"] or sample[ID].isna().any()
                or not sample[ID].is_unique or set(sample[ID]) != set(q.index)):
            raise ValueError("Sample submission and test IDs disagree")
        heads, info = fit_predict_v63_noqs(x, p[LABELS], z)
        result = combine_within_study(heads, q["STUDYTYPE"]).loc[sample[ID]]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        tmp_path = Path(tmp) / "v63.csv"
        result.to_csv(tmp_path, index_label=ID)
        saved = pd.read_csv(tmp_path, dtype={ID: str}, converters={"prediction": float})
        if (list(saved.columns) != [ID, "prediction"] or not saved[ID].equals(sample[ID])
                or not saved["prediction"].between(0.0, 1.0).all()
                or not np.array_equal(saved["prediction"].to_numpy(), result.to_numpy())):
            raise ValueError("Invalid V63 CSV round trip")
        tmp_path.replace(output)
    print(f"V63_noqs verified {len(result)} rows; diagnostics={info}", flush=True)
    return result
