"""Time-varying neural Cox model with pooled and stratified risk sets."""
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from torch import nn

CUTS = (365, 730)
SEEDS = (7301, 7302, 7303)


def panel(base, tabs, recent, landmark):
    """Patient-local V70 features plus training strata kept outside the network."""
    ids = pd.Index(base.USUBJID)
    if not ids.is_unique or ids.hasnans or not len(ids):
        raise ValueError("Invalid patient identifiers")
    clean = base.drop(columns=["PROGRESSDAY", "PROGRESS"], errors="ignore")
    x = recent(clean, tabs).drop(columns="f_class5")
    extra = landmark(clean, tabs)[["STAGEBSL", "setting1", "setting2", "pd", "free",
                                    "radiation", "surgery", "ECOG_change", "burden_change",
                                    "burden_last", "rate_to_pressure_last"]]
    if not (ids.equals(x.index) and ids.equals(extra.index)):
        raise ValueError("Feature order changed")
    def days(name, col):
        return tabs[name].groupby("USUBJID")[col].nunique().reindex(ids, fill_value=0)
    flags = pd.DataFrame({
        "monitored": (days("VS", "VSTESTDAY") >= 3) & (days("ECG", "ECGDAY") >= 2)
                     & (days("ECOG", "ECOGDAY") >= 2),
        "surveys": (days("QS1", "QSDAY") + days("QS2", "QSDAY")) > 0,
        "therapy2": base.THERAPY2.to_numpy() == 1,
    }, index=ids)
    return x.join(extra).replace([np.inf, -np.inf], np.nan), flags


def prepare(train, target):
    use = train.columns[(train.count() >= 20) & (train.nunique() > 1)]
    if not len(use):
        raise ValueError("No supported columns")
    x = train[use]
    lo, hi = x.quantile(.01), x.quantile(.99)
    mean = x.clip(lo, hi, axis=1).mean()
    sd = x.clip(lo, hi, axis=1).std().replace(0, 1)
    def transform(frame):
        z = (frame[use].clip(lo, hi, axis=1) - mean) / sd
        return torch.tensor(z.fillna(0).clip(-3, 3).to_numpy(), dtype=torch.float32)
    group = np.select([use.str.startswith(("mean_SCORE", "burden_")),
                       use.str.startswith(("mean_", "weight_", "change_QT", "rate_to_"))
                       & (use != "mean_ecog")], [1, 2], default=0)
    return transform(train), transform(target), torch.tensor(group)


def risk_sets(t, e, flags):
    """Indices for Breslow denominators. The entire tied day stays at risk."""
    if (t.shape != e.shape or t.ndim != 1 or len(t) != len(flags) or
            not np.isfinite(t).all() or (t <= 0).any() or not np.isin(e, [0, 1]).all()
            or not e.any() or not np.isin(flags, [0, 1]).all()):
        raise ValueError("Invalid follow-up, event or stratum")
    first = np.flatnonzero(e)
    period = np.searchsorted(CUTS, t[first])
    # Number of comparable opponents per event, including tied censorings.
    count = np.searchsorted(np.sort(-t), -t[first], side="left")
    censored = np.sort(t[e == 0])
    count += (np.searchsorted(censored, t[first], side="right")
              - np.searchsorted(censored, t[first], side="left"))
    if count.sum() == 0:
        raise ValueError("No comparable pairs")
    share = np.bincount(period, weights=count, minlength=3) / count.sum()
    groups = [np.ones(len(t), dtype=bool)]
    for f in flags.T:
        if f.min() != f.max():
            groups.extend([f == 0, f == 1])
    sets = []
    for group in groups:
        idx = np.flatnonzero(group)
        order = idx[np.argsort(-t[idx], kind="stable")]
        events = order[e[order] == 1]
        if len(events):
            last = np.searchsorted(-t[order], -t[events], side="right") - 1
            sets.append(tuple(torch.as_tensor(v, dtype=torch.long) for v in
                              (order, events, last, np.searchsorted(CUTS, t[events]))))
    return sets, torch.tensor(share, dtype=torch.float32)


def cox_loss(logits, sets):
    total, n = 0., 0
    for order, events, last, k in sets:
        logden = torch.logcumsumexp(logits[order], dim=0)
        total = total + (logden[last, k] - logits[events, k]).sum()
        n += len(events)
    return total / n


class TimeNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.linear = nn.Linear(width, 1, bias=False)
        self.hidden = nn.Sequential(nn.Linear(width, 48), nn.Tanh(), nn.Dropout(.25),
                                    nn.Linear(48, 4, bias=False))
        nn.init.zeros_(self.linear.weight)

    def forward(self, x):
        heads = self.hidden(x)
        return self.linear(x) + heads[..., :1] + .5 * heads[..., 1:]


def predict(train, labels, flags, target, *, stratified=True, varying=True, seeds=SEEDS, steps=50):
    if (not train.index.equals(labels.index) or not train.index.equals(flags.index)
            or not train.index.is_unique or not target.index.is_unique
            or train.index.intersection(target.index).size or not train.columns.equals(target.columns)
            or {"USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY"}.intersection(train.columns)):
        raise ValueError("Invalid training or query alignment")
    x, z, group = prepare(train, target)
    sets, share = risk_sets(labels.PROGRESSDAY.to_numpy(float) - 99,
                            labels.PROGRESS.to_numpy(), flags.to_numpy())
    if not stratified:
        sets = sets[:1]
    # Remove entire measurement channels at their training means.
    query = torch.stack([z, z * (group != 1), z * (group != 2), z * (group == 0)])
    estimates = []
    with torch.random.fork_rng(devices=[]):
        for seed in seeds:
            torch.manual_seed(seed)
            model = TimeNet(x.shape[1])
            opt = torch.optim.Adam(model.parameters(), lr=.01)
            for _ in range(steps):
                keep = torch.rand(len(x), 2) >= .25
                masked = x * (((group != 1) | keep[:, :1]) & ((group != 2) | keep[:, 1:]))
                logits = model(masked)
                if not varying:
                    # Control with the same parameters and final readout at every event.
                    logits = (logits @ share)[:, None].expand_as(logits)
                loss = cox_loss(logits, sets)
                penalty = .15 * model.linear.weight.square().sum()
                penalty += .015 * sum(p.square().sum() for p in model.hidden.parameters())
                opt.zero_grad()
                (loss + penalty).backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                estimates.append((model(query) @ share).numpy())
    result = np.mean(estimates, axis=0)
    if not np.isfinite(result).all():
        raise ValueError("Invalid trial predictions")
    return result


def combine(anchor, risk, study):
    if study == "registry":
        return anchor.copy()
    if (study != "trial" or np.shape(anchor) != np.shape(risk) or np.ndim(anchor) != 1
            or not len(anchor) or not np.isfinite([anchor, risk]).all()):
        raise ValueError("Invalid trial scores")
    return rankdata(3 * rankdata(anchor) + rankdata(risk)) / len(anchor)
