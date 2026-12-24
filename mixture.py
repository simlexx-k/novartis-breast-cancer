"""Nested, cross-fitted mixture of clinical experts for trial patients."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, softmax
from sklearn.model_selection import StratifiedKFold

from domain import fit_panel
from ranking import comparable_pairs

EXPERTS = ["core", "history", "function"]


def gate_features(x):
    """Only day-99 patient information, with no recorded outcome or patient ID."""
    fields = ["m_has", "p_ther1", "p_ther2", "p_denovo", "e_worse"]
    gate = x.reindex(columns=fields).fillna(0.).astype(float)
    gate["multiple_sites"] = x["p_nmeta"].ge(2).astype(float)
    gate["ecog"] = x.reindex(columns=["e_ECOG_first"]).notna().any(axis=1).astype(float)
    gate["questionnaire"] = x.reindex(columns=["q_SCORE2_mean","q_SCORE4_mean"]).notna().any(axis=1).astype(float)
    return gate


def inner_pairs(labels, fold):
    """Compare only patients scored by the same out-of-fold experts."""
    i, j = comparable_pairs(labels.PROGRESSDAY.to_numpy(), labels.PROGRESS.to_numpy())
    keep = fold[i] == fold[j]
    if not keep.any():
        raise ValueError("No comparable within-fold pairs")
    return i[keep], j[keep]


def gate_objective(beta, design, experts, pairs, penalty=.01):
    """Penalized pairwise logistic loss. Higher rank means earlier progression."""
    i,j = pairs
    w = softmax(design @ beta.reshape(design.shape[1],-1),axis=1)
    score = (w*experts).sum(1)
    margin = 4*(score[j]-score[i])
    value = np.logaddexp(0.,margin).mean() + .5*penalty*(beta @ beta)
    grad = 4*expit(margin)/len(i)
    d = np.bincount(j,grad,len(score))-np.bincount(i,grad,len(score))
    jac = design.T @ (d[:,None]*w*(experts-score[:,None]))
    return value, jac.ravel()+penalty*beta


def train_router(train, labels, flags):
    """All inner preprocessing, selection and fitting exclude validation patients."""
    if (not train.index.equals(labels.index) or not train.index.equals(flags.index)
            or not train.index.is_unique):
        raise ValueError("Router training patients are misaligned")
    cv = StratifiedKFold(n_splits=3,shuffle=True,random_state=4201)
    fold = np.full(len(train),-1)
    ranks = np.full((len(train),len(EXPERTS)),np.nan)
    for n,(i,j) in enumerate(cv.split(train,labels.PROGRESS)):
        pred = fit_panel(train.iloc[i],labels.iloc[i],flags.iloc[i],train.iloc[j],experts=True)
        ranks[j] = pred[EXPERTS].rank(pct=True).to_numpy()
        fold[j] = n
    if not np.isfinite(ranks).all() or (fold < 0).any():
        raise ValueError("Incomplete cross-fitting")
    pairs = inner_pairs(labels,fold)
    features = gate_features(train)
    center = features.mean()
    design = np.column_stack([np.ones(len(train)),features-center])
    router = {}
    for key, z in [("constant",design[:,:1]), ("adaptive",design)]:
        result = minimize(gate_objective,np.zeros(z.shape[1]*len(EXPERTS)),args=(z,ranks,pairs),
                          method="L-BFGS-B",jac=True,options={"gtol":1e-7})
        if not result.success:
            raise RuntimeError(result.message)
        router[key] = result.x.reshape(z.shape[1],len(EXPERTS))
    return center,router


def predict_mix(train, labels, flags, query, fitted):
    center,router = fitted
    raw = fit_panel(train,labels,flags,query,experts=True)
    ranks = raw[EXPERTS].rank(pct=True)
    features = gate_features(query)
    design = np.column_stack([np.ones(len(query)),features-center])
    risk = pd.DataFrame({"fixed_core":ranks.core, "equal":ranks.mean(axis=1)})
    for key in ["constant","adaptive"]:
        beta = router[key]
        weights = softmax(design[:,:len(beta)] @ beta,axis=1)
        # Rounding at an all-ones maximum can otherwise exceed 1 by one ulp.
        risk[key] = np.minimum(1., (weights*ranks.to_numpy()).sum(axis=1))
    return risk,pd.DataFrame(weights,index=query.index,columns=EXPERTS)


def blend_experts(base, expert_scores):
    if (not base.index.equals(expert_scores.index) or not base.index.is_unique
            or not base.between(0,1).all() or not expert_scores.apply(lambda a:a.between(0,1)).all().all()):
        raise ValueError("Invalid or mismatched trial scores")
    return (.25*expert_scores).add(.75*base,axis=0)


def mixture_trial(train, labels, flags, trial, probit):
    router = train_router(train,labels,flags)
    scores,_ = predict_mix(train,labels,flags,trial,router)
    return blend_experts(probit,scores).adaptive
