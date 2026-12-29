"""Replay matched route changes and separate sample size from cohort exclusion."""
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from v64.model import concordance, pairs
from v70 import source as S
from v72.fit import partition
from v74.evaluate import features
from .evaluate import DEST
from .model import predict78

# Displayed public scores recorded on 2026-12-29. Only matched comparisons below.
PUBLIC = {
    "V18B": (60430651, .72), "V27": (60509014, .72), "V38": (60545951, .72),
    "V39": (60570509, .71), "V46": (60594828, .72), "V70": (60634261, .74),
    "V71": (60654318, .73), "V73": (60667092, .73), "V77": (60677607, .73),
}


def audit():
    root = Path("artifacts")
    trial = pd.read_csv(root / "v39/recovered2-full/folds.csv")
    registry = pd.read_csv(root / "v46/full/folds.csv")
    factorial = pd.read_csv(root / "v72/factorial.csv")
    v71 = factorial.loc[factorial["mode"].eq("full") & factorial.tabpfn]
    v73 = pd.read_csv(root / "v73/holdout.csv")
    v77 = pd.read_csv(root / "v77/full.csv")
    rows = []

    def add(route, source, target, frame, a, b, expected):
        if len(frame) != expected or not np.isfinite(frame[[a, b]]).all().all():
            raise ValueError(f"Invalid {target} replay")
        delta = frame[b] - frame[a]
        ref, old = PUBLIC[source]
        run, new = PUBLIC[target]
        rows.append(dict(route=route, source=source, target=target, comparisons=len(frame),
                         wins=int((delta > 0).sum()), local_gain=delta.mean(),
                         source_ref=ref, target_ref=run, before=old, after=new))

    add("trial", "V18B", "V27", trial, "trial_reference", "v27_primary", 20)
    add("trial", "V27", "V38", trial, "v27_primary", "v38_control", 20)
    add("trial", "V27", "V39", trial, "v27_primary", "v39_primary", 20)
    add("registry", "V27", "V46", registry, "v27_registry", "v45_primary", 20)
    add("registry", "V70", "V71", v71, "v70", "v71", 1)
    add("trial", "V70", "V73", v73.loc[v73["view"].eq("observed")], "v70_trial", "v73", 1)
    add("trial", "V70", "V77", v77, "baseline", "v77", 1)
    return pd.DataFrame(rows)


def matched_size(draws=100):
    """Query each group separately, varying only which training patients are available."""
    train, tabs, query, visits, y = partition()
    if not query.index.equals(y.index):
        raise ValueError("Misaligned evaluation rows")
    x, flags = features(train, tabs)
    z, held = features(query.assign(STUDYTYPE=1), visits)
    labels = train.set_index(S.ID)[S.TARGETS]
    rng = np.random.default_rng(7801)
    rows = []
    for name in flags:
        for val in (0, 1):
            fit = flags.index[flags[name].ne(val)]
            target = held[name].eq(val).to_numpy()
            ij = pairs(*y.loc[target, S.TARGETS].to_numpy().T)
            def score(ids):
                return concordance(ij, predict78(x.loc[ids], labels.loc[ids], z.loc[target])[0])
            random = np.array([score(rng.choice(x.index, len(fit), replace=False)) for _ in range(draws)])
            excluded = score(fit)
            low, high = np.quantile(random, [.025, .975])
            rows.append(dict(key=f"{name}={val}", train_n=len(fit), excluded=excluded,
                             random_mean=random.mean(), low=low, high=high, full=score(x.index),
                             difference=excluded-random.mean(), draws=draws))
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    table = audit()
    print(table.to_string(index=False))
    table.to_csv(DEST / "history.csv", index=False)
    with threadpool_limits(limits=1):
        matched_size().to_csv(DEST / "size.csv", index=False)
