"""A masked visit Transformer with a day-99 clinical risk path."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from v74.model import FEATURES, matrices, panel


VISIT_LAYOUT = (
    ("ECOG", "ECOGDAY", ("ECOG",)),
    ("VS", "VSTESTDAY", ("HRTRATE", "DIABP", "SYSBP", "WEIGHT")),
    ("ECG", "ECGDAY", ("QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT")),
    ("QS1", "QSDAY", ("SCORE1", "SCORE2", "SCORE3")),
    ("QS2", "QSDAY", ("SCORE4", "SCORE5")),
)
CHANNELS = tuple(c for _, _, cols in VISIT_LAYOUT for c in cols)
MAX_DAYS = 12
VISIT_COLUMNS = tuple(f"visit_{k}_{c}" for k in range(MAX_DAYS) for c in ("day", *CHANNELS))


def visit_frame(ids, tabs):
    """Coalesce same-day measurements without using any other patient's schedule."""
    if ids.hasnans or not ids.is_unique:
        raise ValueError("Invalid patient identifiers")
    frames = []
    for name, day, cols in VISIT_LAYOUT:
        frame = tabs[name].reindex(columns=["USUBJID", day, *cols])
        if frame[day].gt(99).any():
            raise ValueError("Post-landmark observation")
        frame = frame.loc[frame[day].between(-45, 99) & frame.USUBJID.isin(ids)]
        frame = frame.rename(columns={day: "day"}).dropna(subset=list(cols), how="all")
        frames.append(frame.groupby(["USUBJID", "day"]).median())
    visits = pd.concat(frames, axis=1).sort_index()
    array = np.full((len(ids), MAX_DAYS, 1+len(CHANNELS)), np.nan, dtype=np.float32)
    for key, group in visits.groupby(level=0, sort=False):
        if len(group) > MAX_DAYS:
            group = group.iloc[np.linspace(0, len(group)-1, MAX_DAYS).round().astype(int)]
        array[ids.get_loc(key), :len(group), 0] = group.index.get_level_values(1)
        array[ids.get_loc(key), :len(group), 1:] = group.to_numpy()
    return pd.DataFrame(array.reshape(len(ids), -1), index=ids, columns=VISIT_COLUMNS)


def visit_panel(base, tabs, recent, landmark):
    x, flags = panel(base, tabs, recent, landmark)
    return x.join(visit_frame(x.index, tabs)), flags


def prepare_visits(train, target):
    def unpack(frame):
        return frame.loc[:, list(VISIT_COLUMNS)].to_numpy(float).reshape(len(frame), MAX_DAYS, -1)
    a, b = unpack(train), unpack(target)
    values = pd.DataFrame(a[:, :, 1:].reshape(-1, len(CHANNELS)))
    lo, hi = values.quantile(.01), values.quantile(.99)
    clipped = values.clip(lo, hi, axis=1)
    sd = clipped.std()
    valid = ((sd > 1e-6) & (values.count() >= 15)).to_numpy()
    mean = clipped.mean().to_numpy()

    def transform(raw):
        x = raw[:, :, 1:]
        obs = np.isfinite(x) & valid
        z = (np.clip(x, lo.to_numpy(), hi.to_numpy()) - mean) / np.where(valid, sd, 1.)
        days = np.nan_to_num(raw[:, :, 0], nan=0.) / 100.
        return (torch.tensor(np.where(obs, np.clip(z, -3, 3), 0.), dtype=torch.float32),
                torch.tensor(obs), torch.tensor(days, dtype=torch.float32))
    return transform(a), transform(b)


class VisitEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        width = 16
        self.project = nn.Linear(2*len(CHANNELS)+2, width)
        self.encoder = nn.TransformerEncoderLayer(width, 2, 32, dropout=.1, batch_first=True)
        self.decode = nn.Linear(width, len(CHANNELS))

    def forward(self, values, visible, days, valid):
        # A masked cell is indistinguishable from a missing value at input.
        z = torch.cat([values * visible, visible.float(), days[..., None], days.square()[..., None]], -1)
        pad = ~valid
        pad[:, 0] &= valid.any(1)  # avoid all-padding attention for patients with no visits
        h = self.encoder(self.project(z), src_key_padding_mask=pad)
        return h.masked_fill(~valid[..., None], 0.)


def masked_loss(model, batch, hide):
    values, obs, days = batch
    hidden = hide & obs
    h = model(values, obs & ~hidden, days, obs.any(-1))
    error = F.smooth_l1_loss(model.decode(h), values, reduction="none")
    return (error * hidden).sum() / hidden.sum().clamp_min(1)


def pretrain(model, visits, steps):
    opt = torch.optim.AdamW(model.parameters(), lr=.004)
    for _ in range(steps):
        rows = torch.randint(len(visits[0]), (96,), device=visits[0].device)
        batch = tuple(v[rows] for v in visits)
        loss = masked_loss(model, batch, torch.rand_like(batch[0]) < .25)
        opt.zero_grad()
        loss.backward()
        opt.step()


def survival_indices(labels, device):
    time = labels.PROGRESSDAY.to_numpy(float)
    event = labels.PROGRESS.to_numpy()
    if (not np.isfinite(time).all() or (time <= 99).any() or not np.isin(event, [0, 1]).all()):
        raise ValueError("Invalid follow-up")
    cases = np.flatnonzero(event)
    order = np.argsort(-time, kind="stable")
    last = np.searchsorted(-time[order], -time[cases], side="right") - 1
    d = time[None, :] - time[cases, None]
    u, j = np.where((d > 0) | ((d == 0) & (event == 0)))
    if not len(j):
        raise ValueError("No comparable pairs")
    if len(j) > 32768:
        pick = np.random.default_rng(7600).choice(len(j), 32768, replace=False)
        u, j = u[pick], j[pick]
    return tuple(torch.as_tensor(v, device=device) for v in (order, cases, last, cases[u], j))


def survival_loss(risk, indices):
    order, cases, last, i, j = indices
    cox = (torch.logcumsumexp(risk[order], 0)[last] - risk[cases]).mean()
    return .5 * (cox + F.softplus(risk[j] - risk[i]).mean())


class VisitRanker(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.static = nn.Linear(len(FEATURES), 1, bias=False)
        nn.init.zeros_(self.static.weight)
        self.temporal = VisitEncoder() if kind in ("pretrained", "scratch") else None
        self.head = nn.Linear(16 if self.temporal else len(CHANNELS), 1, bias=False)
        nn.init.zeros_(self.head.weight)
        self.kind = kind

    def forward(self, x, visits):
        risk = self.static(x).squeeze(-1)
        if self.kind == "static":
            return risk
        values, obs, days = visits
        if self.temporal is None:
            h = values.sum(1) / obs.sum(1).clamp_min(1)
        else:
            valid = obs.any(-1)
            h = self.temporal(values, obs, days, valid).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        return risk + self.head(h).squeeze(-1)


def v76_predict(train, labels, target, *, controls=False, device="cpu",
                seeds=(7601, 7602), pre_steps=60, steps=32):
    if (not train.index.equals(labels.index) or not train.index.is_unique or not target.index.is_unique
            or len(train.index.intersection(target.index)) or not len(target)
            or tuple(train) != FEATURES + VISIT_COLUMNS or tuple(target) != tuple(train)):
        raise ValueError("Invalid V76 partition")
    device = torch.device(device)
    indices = survival_indices(labels, device)
    a, b = matrices(train[list(FEATURES)], target[list(FEATURES)])
    a, b = a.to(device), b.to(device)
    fit, query = [tuple(v.to(device) for v in view) for view in prepare_visits(train, target)]
    kinds = ("pretrained", "scratch", "means", "static") if controls else ("pretrained",)
    out = {}
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if device.type == "cuda" else []):
        for kind in kinds:
            predictions = []
            for seed in seeds if kind in ("pretrained", "scratch") else seeds[:1]:
                torch.random.default_generator.manual_seed(seed)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(seed)
                model = VisitRanker(kind).to(device)
                if kind == "pretrained":
                    pretrain(model.temporal, fit, pre_steps)
                # Match dropout between pretrained and scratch fine-tuning.
                torch.random.default_generator.manual_seed(seed + 100)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(seed + 100)
                groups = [dict(params=[model.static.weight, model.head.weight], lr=.025)]
                if model.temporal is not None:
                    groups.append(dict(params=model.temporal.parameters(), lr=.0007))
                opt = torch.optim.AdamW(groups)
                for _ in range(steps):
                    loss = survival_loss(model(a, fit), indices)
                    loss = loss + .22 * model.static.weight.square().sum() + .35 * model.head.weight.square().sum()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                model.eval()
                with torch.no_grad():
                    predictions.append(model(b, query).cpu().numpy())
            out[kind] = np.mean(predictions, axis=0)
    if not np.isfinite(np.stack(list(out.values()))).all():
        raise ValueError("Nonfinite V76 score")
    return out
