"""Clinical trial ranker with training-only penalties for sensitivity to setting."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtri

from models import cox_loss
from features import ID, HISTORY, TARGETS, VISITS, read_table
from probit import predict_families, probit_ranks

BLOCKS = {
    "demographics": "p_age p_age_young p_age_elderly p_meno p_age_x_meno",
    "disease": """p_stageinit p_denovo p_logdx p_recurrent_logdx p_recency_rec_dx_1095
        p_meta p_loc p_nmeta p_metaloc1 p_metaloc2 p_metaloc3 p_metaloc4 p_metaloc5
        p_metaloc6 p_bone_only p_visceral_cnt p_liver_and_multi p_liver_non_denovo""",
    "pathology": """p_rec1 p_rec2 p_rec3 p_pr_neg p_grade p_high_grade
        p_high_grade_x_pr_neg p_liver_x_pr_neg p_liver_x_grade""",
    "history": """m_n m_has m_reas_prog m_resp_pd m_endo_res m_ongoing m_cls5_recency
        m_recency_start_365 m_recency_start_730 m_recency_start_1825 m_recency_end_365
        m_recency_end_1095 m_last_start_over_dx m_last_end_over_dx m_total_dur
        m_log_last_start m_log_last_end r_log_last_start r_log_last_end s_log_last
        m_set1_recency m_set2_recency m_set3_recency r_n s_n p_prior_max_recency
        p_prior_mean_recency p_prior_any_x_rec p_liver_x_pm_rec""",
    "therapy": "p_ther1 p_ther2 p_ther3 p_fulv_x_pm p_fulv_x_pm_rec",
    "performance": """e_ECOG_first e_ECOG_last e_ECOG_mean e_ECOG_max e_ECOG_dlate
        e_worse e_ever_ge1 e_ever_ge2 p_liver_x_ecog""",
    "vitals": """v_HRTRATE_mean v_SYSBP_mean v_DIABP_mean v_PULSE_PRESSURE_mean
        v_PULSE_PRESSURE_max v_BMI_mean v_BSA_mean v_WEIGHT_last v_SHOCK_INDEX_mean
        v_SHOCK_INDEX_max v_wpct_late v_wloss_ge3 v_HRTRATE_dlate v_SYSBP_dlate""",
    "surveys": """q_SCORE1_first q_SCORE1_mean q_SCORE2_mean q_SCORE3_mean q_SCORE4_mean
        q_SCORE5_mean q_QS1_NET_mean q_QS2_NET_mean q_GLOBAL_RESERVE_mean
        q_GLOBAL_RESERVE_delta q_SCORE2_dlate q_SCORE4_dlate""",
}
BLOCKS = {k: v.split() for k, v in BLOCKS.items()}
PANEL = [field for fields in BLOCKS.values() for field in fields]
DOMAINS = ["monitored", "therapy2", "surveys"]
VARIANTS = ["pooled", "stable", "core"]


def transform(train, query):
    """Clip and transform using the training distribution only."""
    a = train.reindex(columns=PANEL).to_numpy(float)
    b = query.reindex(columns=PANEL).to_numpy(float)
    valid = (np.isfinite(a).sum(axis=0) >= 20)
    if not valid.any():
        raise ValueError("No supported features")
    names = np.array(PANEL)[valid]
    x, z = a[:,valid], b[:,valid]
    lo, med, hi = np.nanquantile(x, [.01, .5, .99], axis=0)
    x = np.clip(np.where(np.isfinite(x),x,med),lo,hi)
    z = np.clip(np.where(np.isfinite(z),z,med),lo,hi)
    for c in range(x.shape[1]):
        ref = np.sort(x[:,c])
        if np.unique(ref).size > 10:
            for data in [x,z]:
                v = data[:,c]
                mid = np.searchsorted(ref,v) + np.searchsorted(ref,v,side="right")
                data[:,c] = ndtri((mid+1)/(2*len(ref)+2))
    mu, sd = x.mean(axis=0), x.std(axis=0)
    keep = sd > 1e-8
    if not keep.any():
        raise ValueError("Only constant features")
    return names[keep], (x[:,keep]-mu[keep])/sd[keep], (z[:,keep]-mu[keep])/sd[keep]


def stability(x, time, event, flags):
    """Penalize reversals of the Cox score and large shifts in input means."""
    count, flips, drift = (np.zeros(x.shape[1]) for _ in range(3))
    for mask in flags.to_numpy(bool).T:
        if min(event[mask].sum(),event[~mask].sum()) < 20:
            continue
        groups = [mask, ~mask]
        supported = (x[mask].std(0) > 1e-6) & (x[~mask].std(0) > 1e-6)
        gradients = [cox_loss(x[g],time[g],event[g],0.)(np.zeros(x.shape[1]))[1] for g in groups]
        count += supported
        flips += supported & (gradients[0]*gradients[1] < 0)
        drift = np.maximum(drift, np.abs(x[mask].mean(0)-x[~mask].mean(0)))
    reversal = np.divide(flips,count,out=np.zeros_like(flips),where=count>0)
    return 1 + 2*reversal + np.minimum(drift,2.)**2, reversal, drift, count


def fit_panel(train, labels, flags, query, ablate=False, experts=False):
    """Fit all study variants, keeping patient IDs and collection proxies out of X."""
    if (not train.index.equals(labels.index) or not train.index.equals(flags.index)
            or not train.index.is_unique or not query.index.is_unique
            or len(train.index.intersection(query.index)) or flags[DOMAINS].isna().any().any()):
        raise ValueError("Invalid study rows")
    time, event = labels.PROGRESSDAY.to_numpy(float), labels.PROGRESS.to_numpy(float)
    if np.any(time <= 99) or not np.isin(event,[0,1]).all() or event.sum()==0:
        raise ValueError("Invalid follow-up")
    names,x,z = transform(train,query)
    penalty, flips, drift, count = stability(x,time,event,flags[DOMAINS])
    objective = cox_loss(x,time,event,0.)
    scores = pd.DataFrame(index=query.index)
    def solve(skip, weights):
        active = ~np.isin(names,skip)
        if not active.any():
            raise ValueError("Empty model")
        def target(beta):
            full = np.zeros(len(names))
            full[active] = beta
            loss, grad = objective(full)
            reg = 1.5*weights[active]*beta
            return loss+.5*(reg@beta), grad[active]+reg
        result = minimize(target,np.zeros(active.sum()),jac=True,method="L-BFGS-B")
        if not result.success:
            raise ValueError(result.message)
        full = np.zeros(len(names))
        full[active] = result.x
        return full
    exclude = BLOCKS["surveys"] + BLOCKS["vitals"] + BLOCKS["therapy"]
    if experts:
        scores["core"] = z @ solve(exclude,penalty)
        scores["history"] = z @ solve(exclude + BLOCKS["performance"],penalty)
        scores["function"] = z @ solve(BLOCKS["history"] + BLOCKS["therapy"],penalty)
        if not np.isfinite(scores.to_numpy()).all():
            raise ValueError("Invalid expert predictions")
        return scores
    coef = solve([],penalty)
    scores["stable"] = z @ coef
    scores["pooled"] = z @ solve([],np.ones(len(names)))
    scores["core"] = z @ solve(exclude,penalty)
    if ablate:
        for key, fields in BLOCKS.items():
            scores["omit_"+key] = z @ solve(fields,penalty)
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Invalid panel predictions")
    stats = pd.DataFrame(dict(feature=names,penalty=penalty,reversals=flips,drift=drift,
                              supported=count,coefficient=coef))
    return scores,stats


def trial_blend(probit, panel):
    if (not probit.index.equals(panel.index) or not probit.index.is_unique
            or not probit.between(0,1).all() or not np.isfinite(panel.to_numpy()).all()):
        raise ValueError("Invalid within-study ranking inputs")
    return .25*panel.rank(pct=True).add(3*probit,axis=0)


def scheduled(table, day):
    """Keep a single observed visit per window, including any same-day readings."""
    rows = table.dropna(subset=[day]).copy()
    window = np.searchsorted([14, 56], rows[day].to_numpy(), side="left")
    rows["_window"] = window
    rows["_distance"] = abs(rows[day] - np.array([0, 28, 84])[window])
    best = (rows.sort_values(["_distance", day], kind="stable")
            .drop_duplicates([ID, "_window"])[[ID, day]])
    return table.merge(best, on=[ID, day], how="inner", validate="many_to_one")


def domain_views(module, root, split):
    p = read_table(root / f"{split}.csv").set_index(ID)
    tabs = {k: read_table(root/split/f"{k}.csv") for k in (*VISITS, *HISTORY)}
    sparse = tabs.copy()
    for key,(day,_) in VISITS.items():
        sparse[key] = scheduled(tabs[key],day)
    def build(tables):
        x = module.build_features_v3(p.drop(columns=TARGETS,errors="ignore").copy().reset_index(), tables)
        if not x.index.equals(p.index) or not x.index.is_unique:
            raise ValueError("Unexpected patient order")
        x.index.name = ID
        return x
    x = build(tabs)
    proxy = pd.DataFrame(index=p.index)
    for key,(day,_) in VISITS.items():
        proxy[key] = tabs[key].groupby(ID)[day].nunique().reindex(p.index,fill_value=0)
    proxy["monitored"] = (proxy.VS.ge(3) & proxy.ECG.ge(2) & proxy.ECOG.ge(2))
    proxy["surveys"] = proxy.QS1.gt(0) | proxy.QS2.gt(0)
    proxy["therapy2"] = p.THERAPY2.eq(1)
    return p, proxy, {"normal":x,"scheduled":build(sparse)}


def apply_domain_trial(base, study, panel, variant):
    if (variant not in VARIANTS or not base.index.equals(study.index) or not base.index.is_unique
            or not study.isin([1,2]).all() or not base.between(0,1).all()
            or not panel.index.equals(study[study.eq(1)].index)):
        raise ValueError("Invalid study routing")
    scores = base.copy()
    if len(panel):
        scores.loc[panel.index] = trial_blend(base.loc[panel.index],panel[[variant]])[variant]
    return scores


def domain_submission(root, module, variant, output, control=None, trial_predictor=None):
    p, proxy, train = domain_views(module,root,"train")
    test, _, query = domain_views(module,root,"test")
    study = test.STUDYTYPE
    if control is None:
        raw = predict_families(module,train["normal"],p,query["normal"])
        control = pd.concat([probit_ranks(module,part) for _,part in raw.groupby(study)])
    if not control.index.is_unique or set(control.index) != set(study.index):
        raise ValueError("Invalid Probit patient IDs")
    trial = query["scheduled"].loc[study.eq(1)]
    base = control.loc[study.index]
    if trial_predictor is None:
        panel = pd.DataFrame(index=trial.index)
        if len(trial):
            panel,_ = fit_panel(train["scheduled"],p,proxy,trial)
        risk = apply_domain_trial(base,study,panel,variant)
    else:
        if not study.isin([1,2]).all() or not study.index.is_unique:
            raise ValueError("Invalid study routing")
        risk = base.copy()
        if len(trial):
            pred = trial_predictor(train["scheduled"],p,proxy,trial,base.loc[trial.index])
            if not pred.index.equals(trial.index):
                raise ValueError("Trial predictions out of order")
            risk.loc[trial.index] = pred
    sample = read_table(root/"sample_submission.csv")
    sample["prediction"] = sample[ID].map(risk)
    if (not sample[ID].is_unique or set(sample[ID]) != set(risk.index)
            or not sample.prediction.between(0,1).all()):
        raise ValueError("Invalid submission")
    sample.to_csv(output,index=False)
