"""Tokenized day-99 patient branches for the V67 comparison transformer.

Each branch is a padded sequence of tokens.  A token carries a small number of
categorical slots and a vector of numeric features with an explicit observed
mask.  Everything population-level (category vocabulary, clipping limits,
standardisation) is fitted on the training patients of a fold only.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from v63.panel import ID, LANDMARK, _read_csv, load_panel

BRANCHES = ("clin", "hist", "phys", "qs", "code")
MAXLEN = {"clin": 28, "hist": 16, "phys": 32, "qs": 8, "code": 48}
CAT_SLOTS = {"clin": 1, "hist": 6, "phys": 1, "qs": 1, "code": 2}
NUM_DIM = {"clin": 1, "hist": 6, "phys": 14, "qs": 7, "code": 1}

CLIN_CAT = [
    "ETHNIC", "MENOSTAT", "AGEGROUP", "STAGEINIT", "STAGEBSL", "META", "LOC",
    *(f"METALOC{k}" for k in range(1, 7)),
    "RECSTATUS1", "RECSTATUS2", "RECSTATUS3", "HISTGRAD", "AEACNRIB",
    "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4",
]
CLIN_NUM = ["log_dx", "n_meta", "SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"]
CODE_PREFIX = ("CMATC_", "MHHLG_", "SAEHLG_", "CTCHLG_")

PHYS_MEAS = ["SYSBP", "DIABP", "HRTRATE", "WEIGHT", "HEIGHT", "pulse", "ECOG",
             "QTCFTIME", "QTINTERV", "QTINTERCAT", "RRINTERV", "EGHEARTRAT"]

TABLES = ("VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR")
TABLE_COLS = {
    "VS": ("VSTESTDAY", "HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"),
    "ECOG": ("ECOGDAY", "ECOG"),
    "ECG": ("ECGDAY", "QTCFTIME", "QTINTERV", "QTINTERCAT", "RRINTERV", "EGHEARTRAT"),
    "QS1": ("QSDAY", "SCORE1", "SCORE2", "SCORE3"),
    "QS2": ("QSDAY", "SCORE4", "SCORE5"),
    "PriorMED": ("PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDNAM", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"),
    "PriorRAD": ("RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"),
    "PriorSUR": ("SURGERYDAY", "SURGERYRESIDIS"),
}


def _blank(n, branch):
    length = MAXLEN[branch]
    return {
        "cat": np.full((n, length, CAT_SLOTS[branch]), np.nan, dtype=np.float32),
        "num": np.full((n, length, NUM_DIM[branch]), np.nan, dtype=np.float32),
        "mask": np.zeros((n, length), dtype=bool),
    }


def _clinical(base):
    n = len(base)
    out = _blank(n, "clin")
    for i, col in enumerate(CLIN_CAT):
        v = pd.to_numeric(base[col], errors="coerce").to_numpy(dtype=float)
        if col == "HISTGRAD":
            v = np.where(v == 99.0, np.nan, v)
        out["cat"][:, i, 0] = v
        out["mask"][:, i] = True

    off = len(CLIN_CAT)
    dx = pd.to_numeric(base["STAGEINITDAY"], errors="coerce").to_numpy(dtype=float)
    out["num"][:, off + 0, 0] = np.log1p(np.clip(-dx, 0.0, None))
    sites = base[[f"METALOC{k}" for k in range(1, 7)]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        nmeta = np.nansum(sites, axis=1)
        nmeta[np.isnan(sites).all(axis=1)] = np.nan
    out["num"][:, off + 1, 0] = nmeta
    for j, col in enumerate(["SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"], 2):
        v = pd.to_numeric(base[col], errors="coerce").to_numpy(dtype=float)
        out["num"][:, off + j, 0] = np.log1p(np.clip(v, 0.0, None))
    for i in range(off, off + len(CLIN_NUM)):
        out["mask"][:, i] = True
    return out


def _episodes(tables):
    parts = []

    med = tables["PriorMED"].copy()
    parts.append(pd.DataFrame({
        ID: med[ID], "src": 1.0,
        "start": med["PTMEDSTARTDAY"], "end": med["PTMEDENDDAY"],
        "setting": med["PTMEDSET"], "response": med["PTMEDBRESP"],
        "reason": med["PTMEDREAS"], "loc": np.nan, "residis": np.nan,
    }))

    rad = tables["PriorRAD"].copy()
    parts.append(pd.DataFrame({
        ID: rad[ID], "src": 2.0,
        "start": rad["RADIOSTARTDAY"], "end": rad["RADIOENDDAY"],
        "setting": rad["RADIOSET"], "response": np.nan, "reason": np.nan,
        "loc": rad["RADIOLOC"], "residis": np.nan,
    }))

    sur = tables["PriorSUR"].copy()
    residis = sur["SURGERYRESIDIS"].where(~sur["SURGERYRESIDIS"].isin([98.0, 99.0]))
    parts.append(pd.DataFrame({
        ID: sur[ID], "src": 3.0,
        "start": sur["SURGERYDAY"], "end": np.nan,
        "setting": np.nan, "response": np.nan, "reason": np.nan,
        "loc": np.nan, "residis": residis,
    }))

    ep = pd.concat(parts, ignore_index=True)
    ep = ep.sort_values([ID, "start", "src", "end"], na_position="last", kind="stable")
    ep = ep.reset_index(drop=True)
    previous_end = ep.groupby(ID, sort=False)["end"].shift(1)
    gap = ep["start"] - previous_end
    ep["gap"] = gap.clip(lower=0.0)
    ep["overlap"] = np.where(ep["start"].notna() & previous_end.notna(),
                             (ep["start"] < previous_end).astype(float), np.nan)
    return ep


def _hist(tables, ids):
    n = len(ids)
    out = _blank(n, "hist")
    ep = _episodes(tables)
    if ep.empty:
        return out
    slot = ep.groupby(ID, sort=False).cumcount().to_numpy()
    if len(slot) and slot.max() >= MAXLEN["hist"]:
        raise ValueError("Episode overflow")
    pos = pd.Index(ids).get_indexer(ep[ID].to_numpy())
    if (pos < 0).any():
        raise ValueError("Unmatched history patient")

    start = ep["start"].to_numpy(dtype=float)
    end = ep["end"].to_numpy(dtype=float)
    dur = np.where(np.isfinite(start) & np.isfinite(end), np.clip(end - start, 0.0, None), np.nan)
    since_end = np.where(np.isfinite(end), np.clip(LANDMARK - end, 0.0, None), np.nan)
    num = np.column_stack([
        np.clip(start, -20000.0, 0.0) / 365.25,
        np.clip(end, -20000.0, LANDMARK) / 365.25,
        dur / 365.25,
        since_end / 365.25,
        ep["gap"].to_numpy(dtype=float) / 365.25,
        ep["overlap"].to_numpy(dtype=float),
    ])
    out["num"][pos, slot] = num.astype(np.float32)
    for k, col in enumerate(["src", "setting", "response", "reason", "loc", "residis"]):
        out["cat"][pos, slot, k] = ep[col].to_numpy(dtype=float)
    out["mask"][pos, slot] = True
    return out


def _phys(tables, ids):
    n = len(ids)
    out = _blank(n, "phys")
    frames = []

    vs = tables["VS"][tables["VS"]["VSTESTDAY"] <= LANDMARK].copy()
    for col in ("HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"):
        vs[col] = vs[col].where(vs[col] > 0.0)
    vs["pulse"] = vs["SYSBP"] - vs["DIABP"]
    daily = vs.groupby([ID, "VSTESTDAY"], sort=True)[
        ["SYSBP", "DIABP", "HRTRATE", "WEIGHT", "HEIGHT", "pulse"]
    ].median().reset_index()
    daily["src"] = 1.0
    daily["day"] = daily["VSTESTDAY"]
    frames.append(daily)

    ecog = tables["ECOG"][tables["ECOG"]["ECOGDAY"] <= LANDMARK].copy()
    ecog["ECOG"] = ecog["ECOG"].where(ecog["ECOG"].between(0.0, 4.0))
    daily = ecog.groupby([ID, "ECOGDAY"], sort=True)[["ECOG"]].median().reset_index()
    daily["src"] = 2.0
    daily["day"] = daily["ECOGDAY"]
    frames.append(daily)

    ecg = tables["ECG"][tables["ECG"]["ECGDAY"] <= LANDMARK].copy()
    daily = ecg.groupby([ID, "ECGDAY"], sort=True)[
        ["QTCFTIME", "QTINTERV", "QTINTERCAT", "RRINTERV", "EGHEARTRAT"]
    ].median().reset_index()
    daily["src"] = 3.0
    daily["day"] = daily["ECGDAY"]
    frames.append(daily)

    tok = pd.concat(frames, ignore_index=True)
    tok = tok.sort_values([ID, "src", "day"], kind="stable").reset_index(drop=True)
    slot = tok.groupby(ID, sort=False).cumcount().to_numpy()
    if len(slot) and slot.max() >= MAXLEN["phys"]:
        raise ValueError("Physiology overflow")
    pos = pd.Index(ids).get_indexer(tok[ID].to_numpy())
    if (pos < 0).any():
        raise ValueError("Unmatched physiology patient")

    day = tok["day"].to_numpy(dtype=float)
    num = np.full((len(tok), NUM_DIM["phys"]), np.nan, dtype=float)
    num[:, 0] = day / 100.0
    num[:, 1] = (LANDMARK - day) / 100.0
    for j, col in enumerate(PHYS_MEAS):
        if col in tok.columns:
            num[:, 2 + j] = tok[col].to_numpy(dtype=float)
    out["num"][pos, slot] = num.astype(np.float32)
    out["cat"][pos, slot, 0] = tok["src"].to_numpy(dtype=float)
    out["mask"][pos, slot] = True
    return out


def _qs(tables, ids):
    n = len(ids)
    out = _blank(n, "qs")
    frames = []
    q1 = tables["QS1"][tables["QS1"]["QSDAY"] <= LANDMARK].copy()
    daily = q1.groupby([ID, "QSDAY"], sort=True)[
        ["SCORE1", "SCORE2", "SCORE3"]].median().reset_index()
    daily["src"] = 1.0
    frames.append(daily)
    q2 = tables["QS2"][tables["QS2"]["QSDAY"] <= LANDMARK].copy()
    daily = q2.groupby([ID, "QSDAY"], sort=True)[
        ["SCORE4", "SCORE5"]].median().reset_index()
    daily["src"] = 2.0
    frames.append(daily)
    tok = pd.concat(frames, ignore_index=True, sort=False)
    tok = tok.sort_values([ID, "src", "QSDAY"], kind="stable").reset_index(drop=True)
    slot = tok.groupby(ID, sort=False).cumcount().to_numpy()
    if len(slot) and slot.max() >= MAXLEN["qs"]:
        raise ValueError("Questionnaire overflow")
    pos = pd.Index(ids).get_indexer(tok[ID].to_numpy())
    if (pos < 0).any():
        raise ValueError("Unmatched questionnaire patient")

    day = tok["QSDAY"].to_numpy(dtype=float)
    num = np.full((len(tok), NUM_DIM["qs"]), np.nan, dtype=float)
    num[:, 0] = day / 100.0
    num[:, 1] = (LANDMARK - day) / 100.0
    for j, col in enumerate(["SCORE1", "SCORE2", "SCORE3", "SCORE4", "SCORE5"]):
        if col in tok.columns:
            num[:, 2 + j] = tok[col].to_numpy(dtype=float)
    out["num"][pos, slot] = num.astype(np.float32)
    out["cat"][pos, slot, 0] = tok["src"].to_numpy(dtype=float)
    out["mask"][pos, slot] = True
    return out


def _code_columns(base):
    return [c for c in base.columns if c.startswith(CODE_PREFIX)]


def _codes(base, ids):
    n = len(ids)
    out = _blank(n, "code")
    cols = _code_columns(base)
    if not cols:
        return out
    vals = base[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    active = vals > 0.0
    order = np.argsort(~active, axis=1, kind="stable")[:, :MAXLEN["code"]]
    has = active[np.arange(n)[:, None], order]
    rows, slot = np.nonzero(has)
    if not len(rows):
        return out
    cols_ix = order[rows, slot].astype(float)
    block = np.array([
        1 + next(i for i, p in enumerate(CODE_PREFIX) if cols[c].startswith(p))
        for c in cols_ix.astype(int)
    ], dtype=float)
    out["cat"][rows, slot, 0] = cols_ix
    out["cat"][rows, slot, 1] = block
    out["num"][rows, slot, 0] = np.log1p(vals[rows, cols_ix.astype(int)])
    out["mask"][rows, slot] = True
    return out


@dataclass
class RawPanel:
    ids: np.ndarray
    branches: dict
    meta: pd.DataFrame
    flags: pd.DataFrame
    code_names: list

    def subset(self, idx):
        idx = np.asarray(idx)
        return {name: {k: v[idx] for k, v in branch.items()}
                for name, branch in self.branches.items()}


def load_v67_panel(root="data/raw", split="train"):
    if split not in ("train", "test"):
        raise ValueError(f"Unknown split: {split}")
    root = Path(root)
    meta, _, flags = load_panel(root, split)
    base = pd.read_csv(root / f"{split}.csv", dtype={ID: str})
    if base[ID].tolist() != meta.index.tolist():
        raise ValueError("Base row order does not match the validated panel")
    ids = meta.index.to_numpy(dtype=str)

    tables = {}
    for name in TABLES:
        tables[name] = _read_csv(root / split / f"{name}.csv", required=TABLE_COLS[name])

    branches = {
        "clin": _clinical(base),
        "hist": _hist(tables, ids),
        "phys": _phys(tables, ids),
        "qs": _qs(tables, ids),
        "code": _codes(base, ids),
    }
    return RawPanel(ids=ids, branches=branches, meta=meta, flags=flags,
                    code_names=_code_columns(base))


def _cat_encode(values, vocab):
    """Map raw floats to ids: 0 missing, 1 unseen, 2.. seen."""
    out = np.zeros(values.shape, dtype=np.int64)
    present = ~np.isnan(values)
    if not present.any():
        return out
    flat = values[present]
    if len(vocab):
        pos = np.searchsorted(vocab, flat)
        hit = pos < len(vocab)
        posc = np.clip(pos, 0, len(vocab) - 1)
        hit &= vocab[posc] == flat
        out[present] = np.where(hit, posc + 2, 1)
    else:
        out[present] = 1
    return out


def fit_transform(raw, fit_idx, apply_idx=None):
    """Fit vocabularies and numeric statistics on fit patients, then encode."""
    fit_idx = np.asarray(fit_idx)
    state = {"branches": {}, "code_names": raw.code_names}
    for name in BRANCHES:
        br = raw.branches[name]
        cat = br["cat"][fit_idx]
        num = br["num"][fit_idx]
        mask = br["mask"][fit_idx]
        vocab = []
        for k in range(cat.shape[2]):
            vals = cat[..., k][mask]
            vals = vals[~np.isnan(vals)]
            vocab.append(np.unique(vals))
        fnum = num[mask]
        lo = np.zeros(num.shape[2])
        hi = np.zeros(num.shape[2])
        mu = np.zeros(num.shape[2])
        sd = np.ones(num.shape[2])
        for f in range(num.shape[2]):
            x = fnum[:, f]
            x = x[~np.isnan(x)]
            if len(x) == 0:
                continue
            q_lo, q_hi = np.quantile(x, [0.01, 0.99])
            lo[f], hi[f] = q_lo, q_hi
            xc = np.clip(x, q_lo, q_hi)
            mu[f] = xc.mean()
            s = xc.std()
            sd[f] = s if s > 1e-8 else 1.0
        state["branches"][name] = {
            "vocab": vocab, "lo": lo, "hi": hi, "mu": mu, "sd": sd,
        }
    if apply_idx is None:
        apply_idx = np.arange(len(raw.ids))
    return state, _apply(raw, apply_idx, state)


def _apply(raw, idx, state):
    idx = np.asarray(idx)
    out = {}
    for name in BRANCHES:
        br = raw.branches[name]
        st = state["branches"][name]
        cat = br["cat"][idx]
        num = br["num"][idx]
        mask = br["mask"][idx].copy()
        ids = np.zeros(cat.shape, dtype=np.int64)
        for k, vocab in enumerate(st["vocab"]):
            ids[..., k] = _cat_encode(cat[..., k], vocab)
        obs = ~np.isnan(num)
        clipped = np.clip(num, st["lo"], st["hi"])
        standardized = (clipped - st["mu"]) / st["sd"]
        x = np.where(obs, standardized, 0.0).astype(np.float32)
        out[name] = {
            "ids": ids,
            "num": x,
            "obs": obs.astype(np.float32),
            "mask": mask,
        }
    return out


def vocab_sizes(state):
    """Per-branch list of categorical embedding-table sizes (missing/unseen)."""
    return {name: [len(v) + 2 for v in st["vocab"]] for name, st in state["branches"].items()}
