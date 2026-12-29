"""V68 screening: conditional survival consensus between V20 and V63."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold

from v63.__main__ import (GRIDS, V46_FULL_DIR, _build_cache_index,
                          cindex_from_pairs, comparable, load_v46_cache_preds,
                          rank01)
from v63.panel import load_panel

DEST = Path("artifacts/v68")
WEIGHTS = (0.0, 0.05, 0.1, 0.2, 0.5)


def build_folds():
    """Reconstruct the 20 matched folds: V20 cache scores and V63 grid OOF."""
    meta, _, flags = load_panel("data/raw", "train")
    ref_index = _build_cache_index("reference")
    reg_index = _build_cache_index("registry")
    fold_ref = pd.read_csv(V46_FULL_DIR / "folds.csv")
    oof = pd.read_csv("artifacts/v63/full/oof.csv", dtype={"USUBJID": str})
    oof = oof[oof["grid"] == "v46"]
    frames = []
    for split, seeds in GRIDS["v46"].items():
        for seed in seeds:
            cv = StratifiedKFold(5, shuffle=True, random_state=seed)
            for fold, (_, test) in enumerate(cv.split(meta, meta["PROGRESS"]), 1):
                ids = meta.index[test]
                mask = (fold_ref.split == split) & (fold_ref.seed == seed) & (fold_ref.fold == fold)
                row = fold_ref[mask].iloc[0]
                base = load_v46_cache_preds(row, ids, ref_index, reg_index)
                v63 = oof[(oof.split == split) & (oof.seed == seed) & (oof.fold == fold)]
                v63 = v63.set_index("USUBJID").reindex(ids)
                head = meta.loc[ids]
                frame = pd.DataFrame({
                    "USUBJID": ids, "split": split, "seed": seed, "fold": fold,
                    "t": head["PROGRESSDAY"].to_numpy(float) - 99.0,
                    "e": head["PROGRESS"].to_numpy(float),
                    "v20": base["v20"].to_numpy(float),
                    "v63_noqs": v63["v63_noqs"].to_numpy(float),
                    "v63_primary": v63["v63_primary"].to_numpy(float),
                })
                for column in flags.columns:
                    frame[column] = flags.loc[ids, column].to_numpy().astype(int)
                frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def add_ranks(df):
    frames = []
    for _, group in df.groupby(["split", "seed", "fold"], sort=True):
        group = group.copy()
        group["r20"] = rank01(group["v20"].to_numpy())
        group["r63"] = rank01(group["v63_noqs"].to_numpy())
        group["absd"] = np.abs(group["r20"] - group["r63"])
        frames.append(group)
    return pd.concat(frames, ignore_index=True)


def fold_cindex(frame, column):
    i, j = comparable(frame["t"].to_numpy(), frame["e"].to_numpy())
    return cindex_from_pairs(i, j, frame[column].to_numpy())


def per_patient_credit(t, e, rank):
    i, j = comparable(t, e)
    good = (rank[i] > rank[j]) + 0.5 * (rank[i] == rank[j])
    num = np.zeros(len(t))
    den = np.zeros(len(t))
    np.add.at(num, i, good)
    np.add.at(den, i, 1.0)
    np.add.at(num, j, good)
    np.add.at(den, j, 1.0)
    return num / np.maximum(den, 1.0)


def evaluate(df, score):
    rows = []
    for keys, group in df.groupby(["split", "seed"], sort=True):
        for fold in range(1, 6):
            train = group[group.fold != fold]
            test = group[group.fold == fold]
            prediction = score(train, test)
            i, j = comparable(test["t"].to_numpy(), test["e"].to_numpy())
            rows.append({
                "split": keys[0], "seed": keys[1], "fold": fold,
                "v20": cindex_from_pairs(i, j, test["r20"].to_numpy()),
                "v63": cindex_from_pairs(i, j, test["r63"].to_numpy()),
                "score": cindex_from_pairs(i, j, prediction),
            })
    return pd.DataFrame(rows)


def report(name, folds):
    change = (folds["score"] - folds["v20"]).mean()
    wins = int((folds["score"] > folds["v20"]).sum())
    print("%-40s mean %.5f  vs V20 %+.5f  wins %2d/20"
          % (name, folds["score"].mean(), change, wins))
    return folds


def global_gate(train, test):
    i, j = comparable(train["t"].to_numpy(), train["e"].to_numpy())
    r20 = train["r20"].to_numpy()
    r63 = train["r63"].to_numpy()
    best_score, best_weight = cindex_from_pairs(i, j, r20), 0.0
    for weight in np.linspace(0.0, 0.5, 26):
        c = cindex_from_pairs(i, j, r20 + weight * (r63 - r20))
        if c > best_score:
            best_score, best_weight = c, weight
    return test["r20"].to_numpy() + best_weight * (test["r63"].to_numpy() - test["r20"].to_numpy())


def gate_scores(beta, r20, r63, absd):
    z = beta[0] + beta[1] * (r20 - 0.5) + beta[2] * (r63 - 0.5) + beta[3] * absd
    weight = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
    return r20 + weight * (r63 - r20), weight


def fit_logistic_gate(train):
    i, j = comparable(train["t"].to_numpy(), train["e"].to_numpy())
    r20 = train["r20"].to_numpy()
    r63 = train["r63"].to_numpy()
    absd = train["absd"].to_numpy()

    def loss(beta):
        score, _ = gate_scores(beta, r20, r63, absd)
        gap = score[i] - score[j]
        return np.logaddexp(0.0, -gap).mean() + 0.05 * np.dot(beta[1:], beta[1:])

    return minimize(loss, np.zeros(4), method="Nelder-Mead",
                    options=dict(maxiter=800, xatol=1e-4, fatol=1e-7)).x


def logistic_gate(train, test):
    beta = fit_logistic_gate(train)
    score, _ = gate_scores(beta, test["r20"].to_numpy(), test["r63"].to_numpy(),
                           test["absd"].to_numpy())
    return score


def ridge_gate(train, test):
    c20 = per_patient_credit(train["t"].to_numpy(), train["e"].to_numpy(), train["r20"].to_numpy())
    c63 = per_patient_credit(train["t"].to_numpy(), train["e"].to_numpy(), train["r63"].to_numpy())
    design = np.column_stack([np.ones(len(train)), train["r20"] - 0.5, train["r63"] - 0.5, train["absd"]])
    penalty = 0.05 * len(train) * np.diag([0.0, 1.0, 1.0, 1.0])
    beta = np.linalg.solve(design.T @ design + penalty, design.T @ (c20 - c63))
    test_design = np.column_stack([np.ones(len(test)), test["r20"] - 0.5, test["r63"] - 0.5, test["absd"]])
    weight = np.clip(0.5 + 6.0 * (test_design @ beta), 0.0, 1.0)
    return weight * test["r20"].to_numpy() + (1.0 - weight) * test["r63"].to_numpy()


def low_disagreement_gate(train, test):
    i, j = comparable(train["t"].to_numpy(), train["e"].to_numpy())
    r20 = train["r20"].to_numpy()
    r63 = train["r63"].to_numpy()
    absd = train["absd"].to_numpy()
    best = (cindex_from_pairs(i, j, r20), 0.1, 0.25)
    for quantile in (0.1, 0.2, 0.3, 0.4, 0.5, 0.7):
        threshold = np.quantile(absd, quantile)
        for weight in (0.25, 0.5, 0.75):
            score = r20 + np.where(absd <= threshold, weight * (r63 - r20), 0.0)
            c = cindex_from_pairs(i, j, score)
            if c > best[0]:
                best = (c, quantile, weight)
    _, quantile, weight = best
    threshold = np.quantile(absd, quantile)
    return test["r20"].to_numpy() + np.where(
        test["absd"].to_numpy() <= threshold,
        weight * (test["r63"].to_numpy() - test["r20"].to_numpy()), 0.0)


def domain_flag_gate(train, test):
    i, j = comparable(train["t"].to_numpy(), train["e"].to_numpy())
    r20 = train["r20"].to_numpy()
    r63 = train["r63"].to_numpy()
    score = test["r20"].to_numpy().copy()
    for key in ("monitored", "surveys", "therapy2"):
        for value in (0, 1):
            train_flag = train[key].to_numpy() == value
            test_flag = test[key].to_numpy() == value
            inside = (train[key].to_numpy()[i] == value) & (train[key].to_numpy()[j] == value)
            if inside.sum() == 0:
                continue
            best_score = cindex_from_pairs(i, j, r20)
            best_weight = 0.0
            for weight in WEIGHTS:
                c = cindex_from_pairs(i[inside], j[inside], r20 + weight * (r63 - r20))
                if c > best_score:
                    best_score, best_weight = c, weight
            score[test_flag] = (test["r20"].to_numpy()[test_flag]
                                + best_weight * (test["r63"].to_numpy()[test_flag]
                                                 - test["r20"].to_numpy()[test_flag]))
    return score


def pair_disagreements(df):
    pairs = disagreements = v20_right = 0
    for _, group in df.groupby(["split", "seed", "fold"], sort=True):
        i, j = comparable(group["t"].to_numpy(), group["e"].to_numpy())
        r20 = group["r20"].to_numpy()
        r63 = group["r63"].to_numpy()
        good20 = (r20[i] > r20[j]) + 0.5 * (r20[i] == r20[j])
        good63 = (r63[i] > r63[j]) + 0.5 * (r63[i] == r63[j])
        differs = good20 != good63
        pairs += len(i)
        disagreements += int(differs.sum())
        v20_right += int((good20[differs] > good63[differs]).sum())
    return pairs, disagreements, v20_right


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    raw = build_folds()
    folds = add_ranks(raw)

    base20 = np.array([fold_cindex(g, "v20") for _, g in folds.groupby(["split", "seed", "fold"])])
    base63 = np.array([fold_cindex(g, "v63_noqs") for _, g in folds.groupby(["split", "seed", "fold"])])
    primary = np.array([fold_cindex(g, "v63_primary") for _, g in folds.groupby(["split", "seed", "fold"])])
    print("V20 mean %.5f  V63 noqs mean %.5f  V63 primary mean %.5f"
          % (base20.mean(), base63.mean(), primary.mean()))
    print("V20 beats V63 noqs on %d/20 folds" % int((base20 > base63).sum()))

    for weight in (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50):
        scores = []
        for _, group in folds.groupby(["split", "seed", "fold"], sort=True):
            blend = group["r20"].to_numpy() + weight * (group["r63"].to_numpy() - group["r20"].to_numpy())
            i, j = comparable(group["t"].to_numpy(), group["e"].to_numpy())
            scores.append(cindex_from_pairs(i, j, blend))
        scores = np.array(scores)
        print("blend w=%.2f  mean %.5f  delta %+.5f  folds>V20 %d/20"
              % (weight, scores.mean(), (scores - base20).mean(), int((scores > base20).sum())))

    oracle = []
    for _, group in folds.groupby(["split", "seed", "fold"], sort=True):
        i, j = comparable(group["t"].to_numpy(), group["e"].to_numpy())
        r20 = group["r20"].to_numpy()
        r63 = group["r63"].to_numpy()
        good20 = (r20[i] > r20[j]) + 0.5 * (r20[i] == r20[j])
        good63 = (r63[i] > r63[j]) + 0.5 * (r63[i] == r63[j])
        oracle.append(np.maximum(good20, good63).mean())
    print("pair oracle %.5f (headroom %+.5f over V20)"
          % (np.mean(oracle), np.mean(oracle) - base20.mean()))

    pairs, disagreements, v20_right = pair_disagreements(folds)
    print("pairs %d  disagreements %d (%.1f%%)  V20 right among disagreements %.1f%%"
          % (pairs, disagreements, 100.0 * disagreements / pairs,
             100.0 * v20_right / max(disagreements, 1)))

    report("global blend (crossfit)", evaluate(folds, global_gate))
    report("linear logistic gate", evaluate(folds, logistic_gate))
    report("ridge advantage gate", evaluate(folds, ridge_gate))
    report("low-disagreement quantile blend", evaluate(folds, low_disagreement_gate))
    report("domain-flag conditional weights", evaluate(folds, domain_flag_gate))

    credits = []
    for keys, group in folds.groupby(["split", "seed", "fold"], sort=True):
        c20 = per_patient_credit(group["t"].to_numpy(), group["e"].to_numpy(), group["r20"].to_numpy())
        c63 = per_patient_credit(group["t"].to_numpy(), group["e"].to_numpy(), group["r63"].to_numpy())
        credits.append(pd.DataFrame({
            "id": group["USUBJID"].to_numpy(), "split": keys[0], "seed": keys[1], "fold": keys[2],
            "a": c20 - c63, "absd": group["absd"].to_numpy(),
            "r20": group["r20"].to_numpy(), "r63": group["r63"].to_numpy(),
        }))
    credit = pd.concat(credits, ignore_index=True)
    print("per-patient advantage mean %+.5f  sd %.5f  share>0 %.3f"
          % (credit["a"].mean(), credit["a"].std(), (credit["a"] > 0).mean()))
    for column in ("absd", "r20", "r63"):
        print("  spearman(a, %s) %+.4f" % (column, spearmanr(credit["a"], credit[column]).statistic))

    predictions = []
    truths = []
    for keys, group in credit.groupby(["split", "seed"], sort=True):
        for fold in range(1, 6):
            train = group[group.fold != fold]
            test = group[group.fold == fold]
            design = np.column_stack([np.ones(len(train)), train["absd"], train["r20"], train["r63"]])
            beta, *_ = np.linalg.lstsq(design, train["a"].to_numpy(), rcond=None)
            test_design = np.column_stack([np.ones(len(test)), test["absd"], test["r20"], test["r63"]])
            predictions.append(test_design @ beta)
            truths.append(test["a"].to_numpy())
    prediction = np.concatenate(predictions)
    truth = np.concatenate(truths)
    r2 = 1.0 - ((truth - prediction) ** 2).sum() / ((truth - truth.mean()) ** 2).sum()
    print("OOF advantage model: R2 %.4f  corr %.3f  sign accuracy %.3f (base %.3f)"
          % (r2, np.corrcoef(prediction, truth)[0, 1],
             np.mean(np.sign(prediction) == np.sign(truth)), np.mean(truth > 0)))

    summary = pd.DataFrame({
        "v20_mean": [base20.mean()], "v63_noqs_mean": [base63.mean()],
        "v20_wins": [int((base20 > base63).sum())], "pairs": [pairs],
        "disagreements": [disagreements],
    })
    summary.to_csv(DEST / "screen.csv", index=False)
    folds.to_csv(DEST / "folds.csv", index=False)


if __name__ == "__main__":
    main()
