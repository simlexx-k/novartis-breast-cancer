"""Regularization and fold averaging for the two V13 Probit kernel rankers."""
import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.special import expit

from probit import AFT_SEEDS, FAMILY_WEIGHTS, REFIT_SEEDS, predict_families, probit_submission


def polynomial_kernel(x, z):
    linear = (x @ z.T) / x.shape[1]
    return linear + .30 * linear ** 2


def kernel_path(module, train, patients, query, penalties):
    """Share preprocessing, comparable pairs and kernel factorization across fits."""
    if (not train.index.equals(patients.index) or not train.index.is_unique
            or not train.index.intersection(query.index).empty):
        raise ValueError("Misaligned or overlapping kernel patients")
    state = module.prep_fit(train)
    x = module.prep_apply(state, train)
    z = module.prep_apply(state, query)
    return fit_kernel_arrays(x, patients, z, query.index, penalties)


def fit_kernel_arrays(x, patients, z, index, penalties):
    """Solve the kernel objective on already standardized training and query arrays."""
    t = patients.PROGRESSDAY.to_numpy(float)
    e = patients.PROGRESS.to_numpy(int)
    i, j = np.nonzero((e[:, None] == 1) & (
        (t[:, None] < t) | ((t[:, None] == t) & (e == 0))))
    if not len(i):
        raise ValueError("No comparable pairs")
    gap = np.maximum(np.log(np.maximum(t[j], 1.) / np.maximum(t[i], 1.)), 1e-3)
    gram = polynomial_kernel(x, x)
    # K = LL' and b = L'a give scores Lb and penalty ||b||².
    # Tiny diagonal jitter allows duplicate feature vectors.
    gram.flat[::len(x) + 1] += 1e-10
    factor = cholesky(gram, lower=True)
    cross = polynomial_kernel(z, x)
    output = {l2: {} for l2 in penalties}
    for name, alpha in (("kernel", 0.), ("gap", .35)):
        weight = gap ** alpha
        weight /= weight.sum()
        b = np.zeros(len(x))
        for l2 in sorted(penalties, reverse=True):
            if l2 <= 0:
                raise ValueError("Expected positive kernel penalty")

            def objective(coef):
                score = factor @ coef
                d = score[j] - score[i]
                g = weight * expit(d)
                grad = np.bincount(j, g, len(x)) - np.bincount(i, g, len(x))
                loss = weight @ np.logaddexp(0., d) + .5 * l2 * (coef @ coef)
                return loss, factor.T @ grad + l2 * coef

            result = minimize(objective, b, jac=True, method="L-BFGS-B",
                              options={"ftol": 1e-11, "gtol": 1e-7})
            if not result.success:
                raise RuntimeError(result.message)
            b = result.x
            output[l2][name] = cross @ solve_triangular(factor.T, b)
    return {k: pd.DataFrame(v, index=index) for k, v in output.items()}


def bagged_kernels(module, train, patients, query, l2):
    """The caller selects columns on the outer training set before resampling."""
    partitions = module.make_folds(patients.PROGRESSDAY, patients.PROGRESS, repeats=1)
    return [kernel_path(module, train.iloc[i], patients.iloc[i], query, [l2])[l2]
            for _, i, _ in partitions]


def tuned_ranks(module, raw, aft_share, bags=()):
    """Blend a single study, normalizing each bag before averaging across fits."""
    if (not raw.index.is_unique or not np.isfinite(raw[list(FAMILY_WEIGHTS)]).all().all()
            or not 0 <= aft_share <= 1):
        raise ValueError("Invalid Probit inputs")
    for frame in bags:
        if not frame.index.equals(raw.index) or not np.isfinite(frame.to_numpy()).all():
            raise ValueError("Misaligned or invalid bag predictions")
    values = {k: module.probit_rank(raw[k]) for k in FAMILY_WEIGHTS}
    if bags:
        for key in ("kernel", "gap"):
            bag = np.mean([module.probit_rank(frame[key]) for frame in bags], axis=0)
            values[key] = module.probit_rank(.5 * values[key] + .5 * module.probit_rank(bag))
    other = sum(w * values[k] for k, w in FAMILY_WEIGHTS.items() if k != "aft")
    total = (1 - aft_share) / (1 - FAMILY_WEIGHTS["aft"]) * other + aft_share * values["aft"]
    return pd.Series(module.rank01(total), index=raw.index)


VARIANTS = {
    "reweighted": (.40, AFT_SEEDS),
    "bagged": (.40, AFT_SEEDS),
    "aft12": (.30, REFIT_SEEDS),
    "aft12_weighted": (.40, REFIT_SEEDS),
}


def tuned_submission(root, module, variant, output):
    share, seeds = VARIANTS[variant]

    def predict(m, train, patients, query, study):
        raw = predict_families(m, train, patients, query, aft_seeds=seeds)
        if not raw.index.equals(study.index):
            raise ValueError("Misaligned Probit study labels")
        bags = []
        if variant == "bagged":
            cols = m.select_usable_c3(train)
            bags = bagged_kernels(m, train[cols], patients, query.reindex(columns=cols), .015)
        return pd.concat([tuned_ranks(m, group, share, [b.loc[group.index] for b in bags])
                          for _, group in raw.groupby(study)])

    probit_submission(root, module, output, predictor=predict)


if __name__ == "__main__":
    import argparse
    from peak_reference import load_probit
    from trio_experiment import ROOT, OUT

    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=VARIANTS)
    args = parser.parse_args()
    module = load_probit()
    module.torch.set_num_threads(2)
    tuned_submission(ROOT, module, args.variant, OUT / "probit_tuned_submission.csv")
