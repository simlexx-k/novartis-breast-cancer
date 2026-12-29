"""Clinical pair ranking under changes in measurement availability."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from scipy.stats import rankdata

from v63.panel import FitFoldScaler, CORE_CLIN, MEAS_CLIN, EXTENDED_CLIN, load_panel
from v64.model import pairs, concordance

VIEWS = {
    "observed": (),
    "no_surveys": ("q_",),
    "no_devices": ("g_", "v_"),
    "clinical": ("g_", "v_", "q_"),
}
FEATURES = CORE_CLIN + MEAS_CLIN + [c for c in EXTENDED_CLIN if c.startswith(("i_", "x_"))]


def pair_loss(beta, designs, i, j, ridge=.22, temperature=.015):
    """Smooth maximum of per-view logistic losses. Reuse patient gradients."""
    losses, grads = [], []
    for x in designs:
        risk = x @ beta
        margin = risk[j] - risk[i]
        losses.append(np.logaddexp(0, margin).mean())
        w = expit(margin) / len(i)
        gradient = np.bincount(j, w, len(x)) - np.bincount(i, w, len(x))
        grads.append(x.T @ gradient)
    scaled = np.asarray(losses) / temperature
    return (temperature * (logsumexp(scaled) - np.log(len(losses))) + .5*ridge*(beta @ beta),
            softmax(scaled) @ np.stack(grads) + ridge*beta)


def polynomial(x):
    """Explicit feature map for L + .30 L² with L = XX' / p."""
    p = x.shape[1]
    i, j = np.triu_indices(p)
    scale = np.sqrt(.30 * np.where(i == j, 1., 2.)) / p
    return np.column_stack([x / np.sqrt(p), x[:, i]*x[:, j]*scale])


def fit_predict(train, labels, target, quadratic=False):
    if (not train.index.equals(labels.index) or not train.index.is_unique
            or not target.index.is_unique or len(train.index.intersection(target.index))
            or not labels.PROGRESSDAY.gt(99).all() or not labels.PROGRESS.isin([0, 1]).all()):
        raise ValueError("Invalid training or query partition")
    scale = FitFoldScaler(FEATURES, add_miss_flags=False).fit(train)
    names = scale.state_["out_cols"]

    def views(x):
        # Erase standardized channels at their source mean in each stress view.
        for blocks in VIEWS.values():
            z = x * np.array([not col.startswith(blocks) for col in names])
            yield polynomial(z) if quadratic else z

    fit = list(views(scale.transform(train)))
    query = list(views(scale.transform(target)))
    i, j = pairs(labels.PROGRESSDAY.to_numpy(), labels.PROGRESS.to_numpy())
    if len(i) > 50000:
        take = np.random.default_rng(7101).choice(len(i), 50000, replace=False)
        i, j = i[take], j[take]
    out = {}
    for name, design in (("ordinary", fit[:1]), ("robust", fit)):
        opt = minimize(pair_loss, np.zeros(fit[0].shape[1]),
                       args=(design, i, j, .015 if quadratic else .22),
                       jac=True, method="L-BFGS-B")
        if not opt.success or not np.isfinite(opt.x).all():
            raise RuntimeError(opt.message)
        for view, x in zip(VIEWS, query):
            out[name, view] = x @ opt.x
    return out


def run(dest, quadratic=False):
    """Reuse V39's exact trial-routed registry splits. No trial labels exist."""
    from pathlib import Path
    from sklearn.model_selection import StratifiedKFold
    from threadpoolctl import threadpool_limits

    path = Path("artifacts/v39/recovered2-full")
    p, x, flags = load_panel("data/raw")
    rows = []
    for domain in (False, True):
        keys = ["domain"] if domain else ["split", "seed", "fold"]
        old = pd.read_csv(path / ("domain_oof.csv" if domain else "oof.csv"),
                          dtype={"USUBJID": str}).set_index("USUBJID")
        refs = pd.read_csv(path / ("domain_holdouts.csv" if domain else "folds.csv")).set_index(keys)
        groups = old.groupby(keys[0] if domain else keys)
        if len(groups) != (6 if domain else 20):
            raise ValueError("Incomplete proxy grid")
        for key, block in groups:
            if domain:
                name, value = key.split("=")
                held = p.index[flags[name].eq(int(value))]
            else:
                split, seed, fold = key
                cv = StratifiedKFold(5, shuffle=True, random_state=seed)
                held = p.index[list(cv.split(p, p.PROGRESS))[fold-1][1]]
            if not block.index.is_unique or set(block.index) != set(held):
                raise ValueError("Proxy fold membership mismatch")
            fit = p.index[~p.index.isin(held)]
            with threadpool_limits(limits=1):
                pred = fit_predict(x.loc[fit], p.loc[fit], x.loc[held], quadratic=quadratic)
            y = p.loc[held]
            ij = pairs(y.PROGRESSDAY.to_numpy(), y.PROGRESS.to_numpy())
            anchor = block.loc[held, "v27_primary"].to_numpy()
            kernel = block.loc[held, "kernel_control"].to_numpy()
            for col, risk in (("v27_primary", anchor), ("kernel_control", kernel)):
                if abs(concordance(ij, risk) - refs.loc[key, col]) > 1e-10:
                    raise ValueError("Proxy control mismatch")
            for view in VIEWS:
                def score(name):
                    return concordance(ij, pred[name, view])
                overlay = .8*rankdata(anchor) + .2*rankdata(pred["robust", view])
                rows.append(dict(group="exclusion" if domain else "fold", key=str(key), view=view,
                                 v27=concordance(ij, anchor), kernel=concordance(ij, kernel),
                                 ordinary=score("ordinary"), robust=score("robust"),
                                 overlay=concordance(ij, overlay)))
    result = pd.DataFrame(rows)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    result.to_csv(dest / ("trial_quadratic.csv" if quadratic else "trial_proxy.csv"), index=False)
    print(result.groupby(["group","view"]).mean(numeric_only=True).round(6))
    for group, part in result[result.view.eq("observed")].groupby("group"):
        print(group, "overlay wins vs V27", (part.overlay > part.v27).sum(),
              "robust wins vs kernel", (part.robust > part.kernel).sum())


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--quadratic", action="store_true")
    run("artifacts/v71", parser.parse_args().quadratic)
