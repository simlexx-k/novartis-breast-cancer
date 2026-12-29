"""Paired, patient-level V74 evaluation. All outcomes are from the registry."""
import argparse
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from v64.model import pairs, concordance
from v70 import source as S
from v72.audit import read_votes
from v72.fit import partition
from v73.evaluate import bootstrap, history
from v73.reference import DEST as FULL
from .model import combine, panel, predict
from .reference import DEST, splits


def features(base, tables):
    return panel(base, tables, S.recency_table, S.landmark_table)


def breakdown(ij, y, flags, a, b, key):
    """Restrict comparable pairs after assigning ranks to the complete query."""
    i, j = ij
    masks = {}
    for col in flags:
        f = flags[col].to_numpy(bool)
        masks[col+"=0"] = ~f[i] & ~f[j]
        masks[col+"=1"] = f[i] & f[j]
        masks[col+"_cross"] = f[i] != f[j]
    period = np.searchsorted([365, 730], y.PROGRESSDAY.to_numpy()[i] - 99)
    for k in range(3):
        masks[f"period_{k+1}"] = period == k
    masks["after_year_one"] = period > 0
    rows = []
    for group, keep in masks.items():
        if keep.any():
            part = i[keep], j[keep]
            old, new = concordance(part, a), concordance(part, b)
            rows.append(dict(key=key, group=group, pairs=keep.sum(), baseline=old,
                             v74=new, delta=new-old))
    return pd.DataFrame(rows)


def compare(y, flags, heads, choice, anchor, key):
    ij = pairs(*y[S.TARGETS].to_numpy().T)
    selected = heads[choice]
    risk = combine(anchor, selected[0], "trial")
    groups = breakdown(ij, y, flags, anchor, risk, key)
    row = dict(key=key, choice=choice, n=len(y), baseline=concordance(ij, anchor),
               v74=concordance(ij, risk))
    row["delta"] = row["v74"] - row["baseline"]
    for name, head in heads.items():
        row[name] = concordance(ij, head[0])
        row[name+"_mix"] = concordance(ij, combine(anchor, head[0], "trial"))
    for name, view in zip(("no_devices", "no_visits"), selected[1:]):
        row[name] = concordance(ij, combine(anchor, view, "trial"))
    return row, groups, (ij, anchor, risk)


def stress_mix(block, flags):
    """Vary THERAPY2 prevalence with patient weights, holding fitted ranks fixed."""
    (i, j), a, b = block
    f = flags.therapy2.to_numpy(bool)
    rows = []
    for share in (.25, .50, .75, .90, 1.):
        w = np.where(f, share/f.mean(), (1-share)/(1-f.mean()))
        weight = w[i]*w[j]
        def score(r):
            return np.average(.5 + .5*np.sign(r[i]-r[j]), weights=weight)
        old, new = score(a), score(b)
        rows.append(dict(therapy2_share=share, baseline=old, v74=new, delta=new-old))
    return pd.DataFrame(rows)


def full():
    train, tabs, query, visits, y = partition()
    x, flags = features(train, tabs)
    z, held_flags = features(query.assign(STUDYTYPE=1), visits)
    if not query.index.equals(y.index):
        raise ValueError("Unaligned holdout")
    labels = train.set_index(S.ID)[S.TARGETS]
    refs = read_votes(FULL / "reference.csv", z.index)
    np.testing.assert_array_equal(combine(refs["registry"], None, "registry"), refs["registry"])
    heads, choice = predict(x, labels, flags, z)
    row, groups, block = compare(y, held_flags, heads, choice, refs["trial"], "full")
    if abs(row["baseline"] - .6406947615570202) > 1e-10:
        raise ValueError("Full V70 replay mismatch")
    row["low"], row["high"] = bootstrap(*block)
    stress_mix(block, held_flags).to_csv(DEST / "mix.csv", index=False)
    save("full", [row], [groups])


def transfer():
    """Exclude each group from the new component only. Freeze the full V70 anchor."""
    train, tabs, query, visits, y = partition()
    x, flags = features(train, tabs)
    z, target_flags = features(query.assign(STUDYTYPE=1), visits)
    if not query.index.equals(y.index):
        raise ValueError("Unaligned holdout")
    labels = train.set_index(S.ID)[S.TARGETS]
    anchor = read_votes(FULL / "reference.csv", z.index)["trial"]
    rows = []
    for flag in flags:
        for value in (0, 1):
            fit = flags.index[flags[flag].ne(value)]
            held = target_flags[flag].eq(value).to_numpy()
            heads, choice = predict(x.loc[fit], labels.loc[fit], flags.loc[fit], z)
            # Rank the complete 574-person query before scoring the group.
            risk = combine(anchor, heads[choice][0], "trial")
            ij = pairs(*y.loc[held, S.TARGETS].to_numpy().T)
            old = concordance(ij, anchor[held])
            new = concordance(ij, risk[held])
            rows.append(dict(group=f"{flag}={value}", choice=choice, fit=len(fit), n=held.sum(),
                             pairs=len(ij[0]), baseline=old, v74=new, delta=new-old))
    frame = pd.DataFrame(rows)
    frame.to_csv(DEST / "transfer.csv", index=False)
    print(frame.round(6).to_string(index=False))


def save(name, rows, groups):
    frame = pd.DataFrame(rows)
    frame.to_csv(DEST / (name+".csv"), index=False)
    pd.concat(groups).to_csv(DEST / (name+"_groups.csv"), index=False)
    print(frame.round(6).to_string(index=False), flush=True)
    print(name, "wins", (frame.delta > 0).sum(), "means", frame.mean(numeric_only=True).round(6).to_dict())


def exclusions():
    base, tabs = S.load_split("data/raw", "train")
    x, flags = features(base, tabs)
    y = base.set_index(S.ID)[S.TARGETS]
    rows, groups = [], []
    for kind, key, held, controls in history(y, flags, True):
        if kind != "exclusion":
            continue
        fit = x.index[~x.index.isin(held)]
        heads, choice = predict(x.loc[fit], y.loc[fit], flags.loc[fit], x.loc[held])
        row, group, block = compare(y.loc[held], flags.loc[held], heads, choice,
                                    controls["v27_primary"], key)
        row["kernel"] = concordance(block[0], controls["kernel_control"])
        rows.append(row)
        groups.append(group)
    save("v27_exclusions", rows, groups)


def cv_interval(n, blocks, draws=2000):
    """Reuse one multiplicity per patient across both five-fold partitions."""
    weights = np.random.default_rng(7404).multinomial(n, np.full(n, 1/n), size=draws)
    deltas = []
    for ix, ((i, j), a, b) in blocks:
        w = np.ascontiguousarray(weights[:, ix], dtype=float)
        def total(values):
            matrix = np.zeros((len(ix), len(ix)))
            matrix[i, j] = values
            return ((w @ matrix) * w).sum(axis=1)
        diff = .5 * (np.sign(b[i]-b[j]) - np.sign(a[i]-a[j]))
        den = total(1.)
        deltas.append(np.divide(total(diff), den, out=np.full(draws, np.nan), where=den > 0))
    return np.nanquantile(np.mean(deltas, axis=0), [.025, .975])


def fit_folds():
    """Select and fit each challenger before loading any V70 ranking."""
    base, tabs = S.load_split("data/raw", "train")
    x, flags = features(base, tabs)
    y = base.set_index(S.ID)[S.TARGETS]
    fitted = {}
    for seed, k, fit, held in splits(base):
        key = f"{seed}_{k}"
        heads, choice = predict(x.iloc[fit], y.iloc[fit], flags.iloc[fit], x.iloc[held])
        fitted[key] = held, heads, choice
        print("Fitted", key, choice, flush=True)
    return y, flags, fitted


def score_folds(y, flags, fitted):
    rows, groups, blocks = [], [], []
    for key, (held, heads, choice) in fitted.items():
        anchor = read_votes(DEST / f"trial_{key}.csv", y.index[held])["trial"]
        row, group, block = compare(y.iloc[held], flags.iloc[held], heads, choice, anchor, key)
        rows.append(row)
        groups.append(group)
        blocks.append((held, block))
    save("folds", rows, groups)
    low, high = cv_interval(len(y), blocks)
    print("Paired interval", low, high)
    pd.DataFrame([dict(low=low, high=high)]).to_csv(DEST / "interval.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    tasks = {"full": full, "exclusions": exclusions, "folds": lambda: score_folds(*fit_folds()),
             "transfer": transfer}
    parser.add_argument("task", choices=tasks)
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        tasks[args.task]()
