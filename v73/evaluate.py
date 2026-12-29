"""Trial-route proxy evaluation on labeled registry subjects."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from v64.model import pairs, concordance
from v70 import source as S
from v72.fit import partition
from v72.audit import read_votes
from .model import panel, predict, combine
from .reference import DEST

HISTORY = Path("artifacts/v39/recovered2-full")
VIEWS = ("observed", "no_surveys", "no_devices", "neither")


def grid(y, flags):
    for seed in (4001, 5011, 6007, 7001):
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        for k, (_, test) in enumerate(cv.split(y, y.PROGRESS), 1):
            yield "fold", f"{seed}_{k}", y.index[test]
    for name in flags:
        for val in (0, 1):
            yield "exclusion", f"{name}={val}", flags.index[flags[name] == val]


def fit_split(x, y, flags, held):
    fit = x.index[~x.index.isin(held)]
    args = x.loc[fit], y.loc[fit], flags.loc[fit], x.loc[held]
    return predict(*args), predict(*args, stratified=False), predict(*args, varying=False)


def history(y, flags, with_controls):
    if with_controls:
        paths = ["oof", "domain_oof", "folds", "domain_holdouts"]
        old, exc, folds, domains = [pd.read_csv(HISTORY / f"{name}.csv", dtype={S.ID: str})
                                    for name in paths]
    for kind, key, held in grid(y, flags):
        controls = {}
        if with_controls:
            if kind == "fold":
                seed, fold = map(int, key.split("_"))
                block = old[(old.seed == seed) & (old.fold == fold)]
                ref = folds[(folds.seed == seed) & (folds.fold == fold)]
            else:
                block, ref = exc[exc.domain == key], domains[domains.domain == key]
            if len(ref) != 1 or len(block) != len(held) or set(block[S.ID]) != set(held):
                raise ValueError("Historical membership mismatch")
            ij = pairs(*y.loc[held].to_numpy().T)
            for col in ("v27_primary", "kernel_control"):
                risk = block.set_index(S.ID).loc[held, col].to_numpy()
                if abs(concordance(ij, risk) - ref[col].item()) > 1e-10:
                    raise ValueError("Historical score mismatch")
                controls[col] = risk
        yield kind, key, held, controls


def benchmark(with_controls):
    base, tabs = S.load_split("data/raw", "train")
    x, flags = panel(base, tabs, S.recency_table, S.landmark_table)
    y = base.set_index(S.ID)[S.TARGETS]
    rows = []
    for kind, key, held, controls in history(y, flags, with_controls):
        net, pooled, constant = fit_split(x, y, flags, held)
        ij = pairs(*y.loc[held].to_numpy().T)
        scores = {col: concordance(ij, risk) for col, risk in controls.items()}
        for view, a, b, c in zip(VIEWS, net, pooled, constant):
            if controls:
                mixed = combine(controls["v27_primary"], a, "trial")
                scores["v27_mix"] = concordance(ij, mixed)
            rows.append(dict(kind=kind, key=key, view=view, n=len(held),
                             net=concordance(ij, a), pooled=concordance(ij, b),
                             constant=concordance(ij, c), **scores))
        print(kind, key, round(rows[-4]["net"], 5), flush=True)
    table = pd.DataFrame(rows)
    print(table.groupby(["kind", "view"]).mean(numeric_only=True).round(6).to_string())
    table.to_csv(DEST / "benchmark.csv", index=False)


def bootstrap(ij, a, b, draws=2000):
    """Paired subject bootstrap conditional on the two fixed risk vectors."""
    n = len(a)
    i, j = ij
    w = np.random.default_rng(73001).multinomial(n, np.full(n, 1/n), size=draws).astype(float)
    def total(credit):
        mat = np.zeros((n, n))
        mat[i, j] = credit
        return ((w @ mat) * w).sum(1)
    diff = .5 * (np.sign(b[i] - b[j]) - np.sign(a[i] - a[j]))
    den = total(1.)
    return np.quantile(total(diff)[den > 0] / den[den > 0], [.025, .975])


def subgroups(ij, y, flags, a, b):
    """Keep full holdout ranks and restrict which pairs enter the metric."""
    i, j = ij
    strata = {}
    for name in flags:
        for value in (0, 1):
            member = flags[name].eq(value).to_numpy()
            strata[f"{name}={value}"] = member[i] & member[j]
    period = np.searchsorted([365, 730], y.PROGRESSDAY.to_numpy()[i] - 99)
    for k in range(3):
        strata[f"period_{k + 1}"] = period == k
    rows = []
    for key, mask in strata.items():
        part = i[mask], j[mask]
        old, new = concordance(part, a), concordance(part, b)
        rows.append(dict(group=key, pairs=mask.sum(), v70=old, v73=new, delta=new-old))
    return pd.DataFrame(rows)


def holdout():
    train, tabs, query, visits, y = partition()
    x, flags = panel(train, tabs, S.recency_table, S.landmark_table)
    z, held_flags = panel(query.assign(STUDYTYPE=1), visits, S.recency_table, S.landmark_table)
    labels = train.set_index(S.ID)[S.TARGETS]
    net = predict(x, labels, flags, z)
    pooled = predict(x, labels, flags, z, stratified=False)
    constant = predict(x, labels, flags, z, varying=False)
    refs = read_votes(DEST / "reference.csv", z.index)
    a = refs["trial"]
    np.testing.assert_array_equal(combine(refs["registry"], None, "registry"), refs["registry"])
    ij = pairs(*y.to_numpy().T)
    groups = subgroups(ij, y, held_flags, a, combine(a, net[0], "trial"))
    groups.to_csv(DEST / "groups.csv", index=False)
    print(groups.round(6).to_string(index=False))
    rows = []
    for view, risk, base, fixed in zip(VIEWS, net, pooled, constant):
        b = combine(a, risk, "trial")
        lo, hi = bootstrap(ij, a, b)
        scores = dict(v70_trial=a, seven=refs["seven"], net=risk, pooled=base, constant=fixed,
                      v73=b, seven_mix=combine(a, refs["seven"], "trial"),
                      constant_mix=combine(a, fixed, "trial"),
                      pooled_mix=combine(a, base, "trial"))
        rows.append(dict(view=view, **{k: concordance(ij, r) for k, r in scores.items()},
                         delta=concordance(ij, b)-concordance(ij, a), low=lo, high=hi))
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(DEST / "holdout.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["benchmark", "holdout"])
    parser.add_argument("--controls", action="store_true", help="Add archived V39 comparisons")
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if args.task == "benchmark":
            benchmark(args.controls)
        else:
            holdout()
