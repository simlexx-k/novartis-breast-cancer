"""Study-specific risk ranks with compact clinical models and two RMST targets."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

from features import ID, read_table
from probit import features_v3, predict_families, probit_ranks

CLINICAL = """p_age p_meno p_denovo p_logdx p_recurrent_logdx p_recency_rec_dx_1095
p_nmeta p_metaloc1 p_metaloc2 p_metaloc3 p_metaloc4 p_metaloc5 p_metaloc6
p_bone_only p_grade p_rec1 p_rec2 p_rec3 p_ther1 p_ther2 p_ther3
m_n m_reas_prog m_resp_pd m_endo_res m_recency_start_730 m_recency_end_365
m_total_dur m_set3_recency r_n r_recency_start_730 s_n s_recency_730
p_liver_x_pm_rec e_ECOG_first e_ECOG_last e_ECOG_max v_wpct_last v_BMI_mean
q_SCORE1_mean q_SCORE2_mean q_SCORE3_mean q_SCORE4_mean q_SCORE5_mean""".split()

# Fractions of trial score in order: ridge Cox, boosted Cox, year one, years two and three.
RECIPES = {
    "probit": (0., 0., 0., 0.),
    "clinical": (.10, .10, 0., 0.),
    "clocks": (0., 0., .10, .10),
    "combined": (.05, .05, .05, .05),
}


def rmst_targets(days, events):
    """Jackknife pseudo-observations for two areas under the Kaplan-Meier curve."""
    t, e = np.asarray(days, float), np.asarray(events)
    n = len(t)
    if (n < 3 or t.ndim != 1 or t.shape != e.shape or not np.isfinite(t).all()
            or np.any(t <= 0) or not np.isin(e, [0, 1]).all() or (t >= 1095).sum() < 2):
        raise ValueError("Need valid post-landmark observations supporting three years")
    # Row zero uses everyone. Each subsequent row omits one fitting patient.
    grid = np.unique(np.r_[0., 365., 1095., t[(e == 1) & (t < 1095)]])
    risk = t[:, None] >= grid[:-1]
    failures = (t[:, None] == grid[:-1]) & (e[:, None] == 1)
    def counts(mask):
        total = mask.sum(axis=0)
        return np.vstack((total, total - mask))
    survival = np.cumprod(1 - counts(failures) / counts(risk), axis=1)
    lengths = np.diff(grid)
    area = survival @ np.column_stack([lengths * (grid[:-1] < 365), lengths * (grid[:-1] >= 365)])
    return n * area[0] - (n - 1) * area[1:]


def trial_components(module, train, patients, query):
    if (not train.index.equals(patients.index) or not train.index.is_unique
            or not train.index.intersection(query.index).empty):
        raise ValueError("Invalid fitting or evaluation patients")
    t = patients.PROGRESSDAY.to_numpy(float) - 99
    e = patients.PROGRESS.to_numpy(int)
    cols = [c for c in CLINICAL if c in train and train[c].nunique() > 1]
    a, b = train[cols], query.reindex(columns=cols)
    state = module.prep_fit(a)
    x, z = module.prep_apply(state, a), module.prep_apply(state, b)
    cox = module.CoxRidge(l2=.45).fit(a, t, e).predict(b)
    boost = XGBRegressor(objective="survival:cox", n_estimators=140, max_depth=2,
                         min_child_weight=14, learning_rate=.035, reg_lambda=10,
                         colsample_bytree=.75, tree_method="hist", random_state=99, n_jobs=1)
    boost.fit(x, np.where(e == 1, t, -t))
    clocks = Ridge(alpha=len(x)*.65).fit(x, rmst_targets(t, e)).predict(z)
    return pd.DataFrame(dict(cox=cox, boost=boost.predict(z, output_margin=True),
                             early=-clocks[:, 0], late=-clocks[:, 1]), index=query.index)


def trial_scores(base, raw):
    if (not base.index.equals(raw.index) or not base.index.is_unique
            or not np.isfinite(base).all() or not np.isfinite(raw.to_numpy()).all()):
        raise ValueError("Invalid trial component ranks")
    ranks = raw[["cox", "boost", "early", "late"]].rank(pct=True)
    return pd.DataFrame({key: (1 - sum(w))*base + ranks @ np.array(w)
                         for key, w in RECIPES.items()})


def transfer_risk(module, raw, study, extra, recipe):
    if (not raw.index.equals(study.index) or not study.index.is_unique
            or not study.isin([1, 2]).all() or not extra.index.equals(study[study.eq(1)].index)):
        raise ValueError("Invalid study routing")
    risk = pd.Series(index=study.index, dtype=float)
    for code, block in raw.groupby(study):
        base = probit_ranks(module, block)
        risk.loc[block.index] = trial_scores(base, extra)[recipe] if code == 1 else base
    return risk


def transfer_submission(root, module, recipe, output):
    p = read_table(root / "train.csv").set_index(ID)
    study = read_table(root / "test.csv").set_index(ID).STUDYTYPE
    sample = read_table(root / "sample_submission.csv")
    train, query = (features_v3(module, root, s) for s in ("train", "test"))
    raw = predict_families(module, train, p, query)
    trial = query.loc[study.eq(1)]
    extra = trial_components(module, train, p, trial) if len(trial) else pd.DataFrame(index=trial.index)
    risk = transfer_risk(module, raw, study, extra, recipe)
    sample["prediction"] = sample[ID].map(risk)
    if (not sample[ID].is_unique or set(sample[ID]) != set(study.index)
            or not sample.prediction.between(0, 1).all()):
        raise ValueError("Invalid submission")
    sample.to_csv(output, index=False)
