"""Report changes from both public controls and identify consistent feature blocks."""
import numpy as np
import pandas as pd

from compare import paired_bootstrap
from domain import BLOCKS, VARIANTS
from domain_experiment import METRICS, CHECKS
from features import ID, read_table
from trio_experiment import OUT, ROOT


def report():
    metrics = pd.read_csv(OUT/"domain_folds.csv")
    summary = metrics.groupby("split")[METRICS].mean()
    winner = summary.loc["original",VARIANTS].idxmax()
    print(summary.T.round(6).to_string(),winner,flush=True)
    print(metrics.groupby(["split","scenario"])[METRICS].mean().round(6).to_string(),flush=True)
    summary.T.assign(selected=summary.columns==winner).to_csv(OUT/"domain_summary.csv")
    ablation = pd.read_csv(OUT/"domain_ablation.csv")
    for key in BLOCKS:
        ablation[key] = ablation.stable-ablation["omit_"+key]
    effects = ablation.groupby(["split","scenario"])[list(BLOCKS)].mean().T
    effects.to_csv(OUT/"domain_effects.csv")
    print(effects.round(6).to_string(),flush=True)
    stats = pd.read_csv(OUT/"domain_coefficients.csv")
    audit = stats.groupby("feature").agg(folds=("feature","size"),drift=("drift","mean"),
               reversal=("reversals","mean"),support=("supported","mean"),coef=("coefficient","mean"),
               sign_consistency=("coefficient",lambda s: abs(np.sign(s).mean())))
    audit = audit.sort_values("coef",key=abs,ascending=False)
    audit.to_csv(OUT/"domain_features.csv")
    print(audit.head(15).round(4).to_string(),flush=True)
    p = read_table(ROOT/"train.csv").set_index(ID)
    masks = pd.read_csv(OUT/"trial_inputs.csv",dtype={ID:str})
    groups = {s: p.index if s not in ["dense","therapy"] else masks.loc[masks[s],ID].unique()
              for s in CHECKS}
    held = pd.read_csv(OUT/"domain_oof.csv",dtype={ID:str},converters=dict.fromkeys(METRICS,float)).set_index(ID)
    rows = []
    for split,g in held.groupby("split"):
        for base in ("probit","combined"):
            pair = g.assign(baseline=g[base],hybrid=g[winner])
            delta,(lo,hi) = paired_bootstrap(p,pair,cohorts=groups)
            np.testing.assert_allclose(delta,summary.loc[split,winner]-summary.loc[split,base],atol=1e-12)
            rows.append(dict(split=split,base=base,model=winner,delta=delta,low=lo,high=hi))
    pd.DataFrame(rows).to_csv(OUT/"domain_paired.csv",index=False)
    print(pd.DataFrame(rows).round(6).to_string(index=False))


if __name__ == "__main__":
    report()
