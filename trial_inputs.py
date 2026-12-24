"""Compute matched baseline shifts and clinical Cox scores on held-out patients."""
import numpy as np
import pandas as pd

from features import ID, load_split, without_questionnaires
from models import predict_models
from peak_reference import load_opponent_cox, load_trio
from predict import study_risk
from ranking import rank_candidates
from study_experiment import scenarios, subgroups
from trial_branch import opponent_risk
from trio_experiment import OUT, ROOT, SPLITS, folds


def run():
    patients, x = load_split(ROOT, "train")
    x = without_questionnaires(x)
    module = load_trio()
    module.setup(ROOT)
    core = module.X["core"].copy()
    if list(core.index) != list(patients.index):
        raise ValueError("Mismatched patient order")
    core.index = patients.index
    fitter = load_opponent_cox()
    pfn = pd.concat([pd.read_csv(OUT / f"peak_pfn_{s}_oof.csv", dtype={ID: str},
                                 converters={"baseline": float, "pfn": float}) for s in SPLITS])
    screen = pd.read_csv(OUT / "study_screen_oof.csv", dtype={ID: str}, converters={"v1": float})
    results = []
    for split, seed, fold, fit, val in folds(patients):
        held = patients.iloc[val]
        old = pfn[(pfn.seed == seed) & (pfn.fold == fold)].set_index(ID)
        if not old.index.is_unique or set(old.index) != set(held.index):
            raise ValueError("PFN patients do not match the validation fold")
        old = old.loc[held.index]
        score = old[["pfn"]].copy()
        score["opponent"] = opponent_risk(fitter, core.iloc[fit], patients.iloc[fit], core.iloc[val])
        variants = dict(scenarios(x.iloc[val]))
        if split == "original":
            rows = screen[(screen.seed == seed) & (screen.fold == fold)]
            for name in variants:
                score[name] = rows[rows.scenario == name].set_index(ID).v1
        else:
            args = x.iloc[fit], pd.concat(variants), patients.iloc[fit], seed + fold
            cox, panel = predict_models(*args), rank_candidates(*args)
            for name in variants:
                score[name] = study_risk(cox.loc[name], panel.loc[name], held.STUDYTYPE)
        np.testing.assert_allclose(score.registry, old.baseline, atol=1e-12, rtol=0)
        if not np.isfinite(score.to_numpy()).all():
            raise ValueError("Invalid component score")
        for name, mask in subgroups(x.iloc[val]).items():
            score[name] = mask
        results.append(score.assign(split=split, seed=seed, fold=fold))
        print(seed, fold, "baseline verified", flush=True)
    pd.concat(results).to_csv(OUT / "trial_inputs.csv")


if __name__ == "__main__":
    run()
