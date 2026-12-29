"""Training-only V20 components from the reviewed local reference."""
from functools import lru_cache
from types import ModuleType
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import features
import peak_reference
from probit import predict_families, probit_ranks
from v14 import trajectory
from v16 import candidates, interactions
from v20.inference import COMPACT, weighted_ranks
from v46.instrument import COMPACT_ORIGINAL, COMPACT_ADAPTED, COMPACT_LOOP


@lru_cache(maxsize=1)
def modules():
    """Load the pinned model definitions without running the Kaggle runner."""
    probit = peak_reference.load_probit()
    probit.torch.set_num_threads(1)
    estimator = probit.CatBoostRegressor
    probit.CatBoostRegressor = lambda **kw: estimator(**{**kw, "thread_count": 1})
    source, _ = peak_reference.parse_reference()
    compact = ModuleType("compact")
    # Execute in a private namespace to avoid shadowing the local features module.
    for filename in ("common.py", "features.py", "k1.py", "pub_models.py", "our_heads.py"):
        code = source[filename]
        if filename == "common.py":
            code = code[code.index("def rank01("):]
            compact.np, compact.pd = np, pd
        if filename == "our_heads.py":
            if code.count(COMPACT_ORIGINAL) != 1 or code.count(COMPACT_LOOP) != 1:
                raise ValueError("Unexpected compact source")
            code = code.replace(COMPACT_ORIGINAL, COMPACT_ADAPTED).replace(COMPACT_LOOP,
                          "    for n, m in our_members(keep).items():")
        code = code.replace("thread_count=4", "thread_count=1")
        code = "".join(line for line in code.splitlines(True)
                       if not line.startswith(("from common ", "from features ", "from k1 ",
                                               "from pub_models ", "import warnings;")))
        exec(compile(code, filename, "exec"), compact.__dict__)
    return probit, compact


def build_teacher_data(root=Path("data/raw")):
    """Compute patient-local inputs only. Selection and fitting occur per split."""
    mod, cm = modules()
    p = features.read_table(root/"train.csv").drop(columns=features.TARGETS)
    tabs = {k: features.read_table(root/"train"/f"{k}.csv") for k in (*features.VISITS, *features.HISTORY)}
    if any(set(features.TARGETS).intersection(df.columns) for df in tabs.values()):
        raise ValueError("Outcome in side table")
    x = mod.build_features_v3(p, tabs)
    c = cm.build_features(p, tabs)
    sites = p.set_index(features.ID).filter(regex=r"^METALOC\d+$").sum(axis=1, min_count=1)
    hist = interactions(trajectory(tabs["PriorMED"], sites), x)
    if not all(z.index.equals(sites.index) for z in (x, c, hist)):
        raise ValueError("Misaligned teacher data")
    return x, c, hist


def teacher(data, y, query, monitored, seed):
    ids = y.index
    if (not ids.is_unique or not query.is_unique or len(ids.intersection(query))
            or not monitored.index.equals(ids) or not y.PROGRESSDAY.gt(99).all()
            or not y.PROGRESS.isin([0, 1]).all()):
        raise ValueError("Invalid teacher partition")
    mod, cm = modules()
    x, c, hist = data
    def probit(a, b):
        if not a.isin(ids).all() or len(a.intersection(b)):
            raise ValueError("Invalid internal teacher split")
        return probit_ranks(mod, predict_families(mod, x.loc[a], y.loc[a], x.loc[b]))
    with threadpool_limits(limits=1):
        raw = candidates(y, query, hist, monitored.to_frame("monitored"), probit, seed)
        registry = (.5*raw.sequence + .5*raw.interaction).rank(pct=True)
        keep = cm.usable(c.loc[ids, cm.CLIN_MEAS])
        members = cm.our_members(keep)
        ranks = []
        for model in members.values():
            model.fit(c.loc[ids, keep], y.PROGRESSDAY.to_numpy(float), y.PROGRESS.to_numpy(float))
            ranks.append(cm.rank01(model.predict(c.loc[query, keep])))
        compact = cm.rank01(sum(ranks)/3)
    frame = pd.DataFrame({"registry": registry, COMPACT: compact}, index=query)
    frame["v20"] = weighted_ranks(frame, {"registry": .46, COMPACT: .54})
    return frame
