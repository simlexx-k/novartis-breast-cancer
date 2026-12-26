"""Deterministic, bounded search on matched V19 predictions (never refit models)."""
import ast
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .inference import ID, MEMBERS, COLUMNS, COMPACT, check_scores, checked_weights

SEEDS = {"original": (42, 137, 2026), "repeat": (713, 1597, 3109)}
KEYS = ["split", "seed", "fold"]
REFERENCE_SHA = "55f7080552a5456a5caa34f98965b12a639111120afe7265b9de464b0c41e5e1"
COMPLEXITY_PENALTY = .0002


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference_weights(path):
    # Read only the pinned original script as data. Do not execute embedded code.
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != REFERENCE_SHA:
        raise ValueError("Unexpected pinned V13 source SHA256")
    found = [ast.literal_eval(n.value) for n in ast.walk(ast.parse(data.decode("utf-8")))
             if isinstance(n, ast.Assign) and len(n.targets) == 1
             and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "W_T2"]
    if len(found) != 1 or set(found[0]) != set(MEMBERS):
        raise ValueError("Unexpected V13 registry weights")
    checked_weights({f"only_{k}": v for k, v in found[0].items()})
    return found[0]


def pairs(y):
    t, e = y.PROGRESSDAY.to_numpy(), y.PROGRESS.to_numpy()
    i, j = np.nonzero((e[:, None] == 1) & ((t[:, None] < t) |
                     ((t[:, None] == t) & (e == 0))))
    if not len(i):
        raise ValueError("No comparable survival pairs")
    return i, j


@dataclass
class Block:
    key: tuple
    frame: pd.DataFrame
    ranks: pd.DataFrame
    i: np.ndarray
    j: np.ndarray
    early: np.ndarray


def load_blocks(oof, train, *, seeds=SEEDS):
    p = pd.read_csv(train, dtype={ID: str}, usecols=[ID, "STUDYTYPE", "PROGRESSDAY", "PROGRESS"]).set_index(ID)
    if (p.empty or not p.index.is_unique or p.index.hasnans or not p.STUDYTYPE.eq(2).all()
            or not p.PROGRESS.isin([0, 1]).all() or not np.isfinite(p.PROGRESSDAY).all()
            or not p.PROGRESSDAY.gt(99).all()):
        raise ValueError("Invalid labeled registry cohort")
    f = pd.read_csv(oof, dtype={ID: str}, converters={c: float for c in (*COLUMNS, "blend_30")})
    required = [ID, *KEYS, *COLUMNS, "blend_30"]
    if not set(required).issubset(f.columns) or f[required].isna().any().any():
        raise ValueError("Missing required V19 OOF columns or values")
    if f.duplicated(["split", "seed", ID]).any():
        raise ValueError("Patient repeated within a seed")
    blocks = {k: b.set_index(ID) for k, b in f.groupby(KEYS, sort=False)}
    expected = {}
    for split, numbers in seeds.items():
        for seed in numbers:
            cv = StratifiedKFold(5, shuffle=True, random_state=seed)
            for fold, (_, val) in enumerate(cv.split(p, p.PROGRESS), 1):
                expected[split, seed, fold] = p.index[val]
    if set(blocks) != set(expected):
        raise ValueError("Incomplete or unexpected V19 fold grid")
    result = []
    for key, ids in expected.items():
        frame = blocks[key]
        if not frame.index.is_unique or set(frame.index) != set(ids):
            raise ValueError(f"Mismatched held-out patients: {key}")
        frame = frame.loc[ids, [*COLUMNS, "blend_30"]]
        check_scores(frame)
        y = p.loc[ids]
        i, j = pairs(y)
        result.append(Block(key, frame, frame[list(COLUMNS)].rank(pct=True), i, j,
                            y.PROGRESSDAY.to_numpy()[i] <= 365))
    return p, result


@dataclass(frozen=True)
class Candidate:
    name: str
    family: str
    weights: dict


def candidates(mode, original_weights=None):
    seen = set()
    out = []

    def add(name, family, weights):
        w = checked_weights(weights)
        key = tuple(round(w.get(c, 0), 12) for c in COLUMNS)
        if key not in seen:
            seen.add(key)
            out.append(Candidate(name, family, w))

    for k in COLUMNS:
        add(k, "standalone", {k: 1.})
    for n in range(0, 101):
        add(f"rc_{n:03d}", "registry_compact", {"registry": n/100, COMPACT: (100-n)/100})
    if mode == "quick":
        return out
    for n in range(0, 101, 5):
        add(f"ref_registry_{n:03d}", "reference_registry", {"reference": (100-n)/100, "registry": n/100})
    for extra in ("only_V1_Exact_C3", "only_Trio_ST2", "only_C3_DiscreteHaz", "only_DK_Exact"):
        for w in (5, 10, 15, 20):
            for r in range(20, 100-w-19, 5):
                add(f"rc_{extra}_{r}_{w}", "secondary", {"registry": r/100, COMPACT: (100-r-w)/100, extra: w/100})
    add("rc_trio_hazard_dk", "focused_fixed", {"registry": .4, COMPACT: .4, "only_Trio_ST2": .1,
                                              "only_C3_DiscreteHaz": .05, "only_DK_Exact": .05})
    # Bounded mixture: 80-90% of a core pair and 10-20% of a diffuse prior over all other members.
    extras = [c for c in COLUMNS if c.startswith("only_") and c != COMPACT]
    for w in (10, 20):
        for r in range(20, 100-w-19, 10):
            add(f"diffuse_{r}_{w}", "regularized_eight", {"registry": r/100, COMPACT: (100-r-w)/100,
                                                         **{c: w/100/len(extras) for c in extras}})
    if original_weights is not None:
        kept = {f"only_{k}": v for k, v in original_weights.items() if k not in {"Wide_Exact", "Day100_Reg"}}
        total = sum(kept.values())
        if not total:
            raise ValueError("Empty joint ablation")
        add("omit_wide_day100", "joint_ablation", {k: v/total for k, v in kept.items()})
    return out


def verify_reference(blocks, weights):
    for b in blocks:
        # Match V19 combine() exactly before allowing joint ablation.
        total = sum(w * b.ranks[f"only_{k}"].to_numpy() for k, w in weights.items())
        ref = pd.Series(total, index=b.frame.index).rank(pct=True)
        if not np.allclose(ref, b.frame.reference, atol=1e-12, rtol=0):
            raise ValueError(f"V13 reference reconstruction failed: {b.key}")


def scores_for(block, configs):
    # Same component ordering, summation and rounding as inference.weighted_ranks.
    return np.column_stack([sum(block.ranks[c].to_numpy() * w
                                for c, w in cfg.weights.items()).round(12) for cfg in configs])


def evaluate(blocks, configs, batch=32):
    # Equal fold means; score only comparable pairs within each outer fold.
    records = []
    for b in blocks:
        for start in range(0, len(configs), batch):
            group = configs[start:start+batch]
            x = scores_for(b, group)
            a, z = x[b.i], x[b.j]
            credit = (a > z).astype(float) + .5*(a == z)
            for cfg, c in zip(group, credit.mean(0)):
                records.append((*b.key, cfg.name, c))
    return pd.DataFrame(records, columns=[*KEYS, "candidate", "cindex"])


def select(scores, configs, *, penalty=COMPLEXITY_PENALTY):
    means = scores.groupby("candidate").cindex.mean()
    # Penalize each added member, favor fewer models in numerical ties.
    return max(configs, key=lambda c: (round(float(means[c.name])-penalty*(len(c.weights)-1), 12),
                                       -len(c.weights), c.name))


def search_table(scores, configs, chosen):
    rows = []
    for cfg in configs:
        s = scores.loc[scores.candidate.eq(cfg.name)]
        orig = s.loc[s.split.eq("original"), "cindex"]
        rep = s.loc[s.split.eq("repeat"), "cindex"]
        rows.append(dict(candidate=cfg.name, family=cfg.family, members=len(cfg.weights),
                         weights=json.dumps(cfg.weights), original=orig.mean(), repeat=rep.mean(),
                         overall=s.cindex.mean(), worst_fold=s.cindex.min(),
                         objective=orig.mean()-COMPLEXITY_PENALTY*(len(cfg.weights)-1),
                         selected=cfg.name==chosen.name))
    return pd.DataFrame(rows).sort_values(["objective", "members", "candidate"], ascending=[False,True,False])
