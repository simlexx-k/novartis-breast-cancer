"""Matched student evaluation, including comparisons on frozen V63 near ties."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from v63.panel import load_panel, LABELS, ID
from v64.model import pairs
from .crossfit import selected, signature, targets
from .student import close_pairs, fit_students, score, RECIPES

REF = Path("artifacts/v63/full")


def credits(risk, ij):
    if not np.isfinite(risk).all():
        raise ValueError("Invalid validation scores")
    i, j = ij
    return (risk[i] > risk[j]) + .5*(risk[i] == risk[j])


def teacher_diagnostics(x, y, soft):
    """Describe the training signal using only within-inner-fold comparisons."""
    group = soft.group.to_numpy()
    u, v = close_pairs(x, y, group)
    nearby = np.zeros((len(y), len(y)), dtype=bool)
    nearby[u, v] = nearby[v, u] = True
    i, j = pairs(y.PROGRESSDAY.to_numpy(), y.PROGRESS.to_numpy())
    within = group[i] == group[j]
    local = within & nearby[i, j]
    credit = credits(soft.risk.to_numpy(), (i, j))
    return dict(inner_c=credit[within].mean(), inner_near_c=credit[local].mean(),
                inner_near_n=int(local.sum()))


def evaluate(p, x, job, soft, reference, expected):
    split, seed, fold, a, b = job
    train, test = p.iloc[a], p.iloc[b]
    models = fit_students(x.loc[train.index], train[LABELS], soft)
    out = pd.DataFrame({name: score(x.loc[test.index], m) for name, m in models.items()})
    ij = pairs(test.PROGRESSDAY.to_numpy(), test.PROGRESS.to_numpy())
    row = dict(split=split, seed=seed, fold=fold, fit_n=len(a), target_n=len(b), pairs=len(ij[0]))
    row.update(teacher_diagnostics(x.loc[train.index], train[LABELS], soft))
    row["rho_hard"] = out.v65.rank().corr(out.hard.rank())
    if tuple(expected[["fit_n","target_n","pairs"]]) != (len(a),len(b),len(ij[0])):
        raise ValueError("V63 reference partition mismatch")
    if seed:
        if not reference.index.is_unique or set(reference.index) != set(test.index):
            raise ValueError("V63 reference IDs mismatch")
        out["v63_noqs"] = reference.loc[test.index, "v63_noqs"]
        ranks = rankdata(out.v63_noqs)
        near = np.abs(ranks[ij[0]]-ranks[ij[1]]) < .10*len(test)
        row["close_n"] = int(near.sum())
        row["rho_v63"] = out.v65.rank().corr(out.v63_noqs.rank())
    for name in out:
        c = credits(out[name].to_numpy(), ij)
        row[name] = float(c.mean())
        if seed:
            row["close_"+name] = float(c[near].mean())
    if seed and not np.isclose(row["v63_noqs"], expected.v63_noqs, atol=1e-12, rtol=0):
        raise ValueError("V63 reference C-index mismatch")
    row["v63_noqs"] = float(expected.v63_noqs)
    return row, out.assign(split=split, seed=seed, fold=fold)


def bootstrap(p, oof, draws=2000):
    """Patient multiplicities are shared across repeats, including for the screen."""
    rng = np.random.default_rng(65019)
    weights = rng.multinomial(len(p), np.full(len(p), 1/len(p)), size=draws).astype(float)
    names = ["v63_noqs","hard","global_only","teacher_only"]
    results = []
    groups = list(oof.groupby(["seed","fold"]))
    for close in (False, True):
        differences, sampled = [], []
        for _, block in groups:
            held = p.loc[block.index]
            i, j = pairs(held.PROGRESSDAY.to_numpy(), held.PROGRESS.to_numpy())
            if close:
                ranks = rankdata(block.v63_noqs)
                keep = np.abs(ranks[i]-ranks[j]) < .10*len(held)
                i, j = i[keep], j[keep]
            primary = credits(block.v65.to_numpy(), (i,j))
            diff = np.array([primary-credits(block[c].to_numpy(), (i,j)) for c in names])
            differences.append(diff.mean(1))
            w = np.ascontiguousarray(weights[:, p.index.get_indexer(block.index)])
            mat = np.zeros((len(names)+1, len(block), len(block)))
            mat[0, i, j] = 1.
            mat[1:, i, j] = diff
            totals = np.array([((w @ m)*w).sum(1) for m in mat])
            sampled.append(totals[1:]/totals[0])
        bounds = np.quantile(np.mean(sampled, axis=0), [.025,.975], axis=1)
        for k, name in enumerate(names):
            gain = np.asarray(differences)[:, k]
            results.append(dict(pairs="near" if close else "all", reference=name, gain=gain.mean(),
                                wins=int((gain>0).sum()), total=len(gain),
                                lo=bounds[0,k], hi=bounds[1,k]))
    return pd.DataFrame(results)


def report(mode, p, rows, outputs):
    dest = Path("artifacts/v65")/mode
    dest.mkdir(parents=True, exist_ok=True)
    folds = pd.DataFrame([r for r in rows if r["seed"]])
    domains = pd.DataFrame([r for r in rows if not r["seed"]])
    oof = pd.concat([o for o in outputs if o.seed.iloc[0]])
    if len(domains) != 6 or len(folds) != (40 if mode=="full" else 8):
        raise ValueError("Incomplete benchmark")
    oof.to_csv(dest/"oof.csv")
    folds.to_csv(dest/"folds.csv", index=False)
    domains.to_csv(dest/"domain_holdouts.csv", index=False)
    comparisons = bootstrap(p, oof)
    comparisons.to_csv(dest/"paired.csv", index=False)
    summary = pd.DataFrame([dict(model=k, registry=folds[k].mean(), domains=domains[k].mean(),
                                 near=folds["close_"+k].mean()) for k in [*RECIPES, "v63_noqs"]])
    summary.to_csv(dest/"summary.csv", index=False)
    checks = dict(registry=bool(folds.v65.mean() >= .660), domains=bool(domains.v65.mean() >= .640),
                  near=bool(folds.close_v65.mean() >= .570),
                  wins=bool((folds.v65 > folds.v63_noqs).sum() >= 30) if mode=="full" else None)
    decision = dict(mode=mode, checks=checks, folds=len(folds), domains=len(domains),
                    qualifies=mode=="full" and all(checks.values()), submitted=False)
    (dest/"choice.json").write_text(json.dumps(decision, indent=2)+"\n")
    print(summary.round(6).to_string(index=False))
    print(comparisons.round(6).to_string(index=False))
    print(decision)


def run(mode):
    p, x, flags = load_panel("data/raw")
    sig = signature()
    folds = pd.read_csv(REF/"folds.csv").set_index(["split","seed","fold"])
    dom = pd.read_csv(REF/"domain_holdouts.csv").set_index("domain")
    old = pd.read_csv(REF/"oof.csv", dtype={ID:str}).set_index(ID).groupby(["split","seed","fold"])
    rows, outputs = [], []
    with threadpool_limits(limits=1):
        for job in selected(p, flags, mode):
            split, seed, fold, a, _ = job
            expected = folds.loc[job[:3]] if seed else dom.loc[split]
            ref = old.get_group(job[:3]) if seed else None
            soft = targets(p.iloc[a][LABELS], sig)
            row, pred = evaluate(p, x, job, soft, ref, expected)
            print(f"{split} {seed} {fold}: V65={row['v65']:.5f} hard={row['hard']:.5f} "
                  f"V63={row['v63_noqs']:.5f}", flush=True)
            rows.append(row)
            outputs.append(pred)
        report(mode, p, rows, outputs)
