"""Day-99 trial model. This module is also embedded in the offline scorer."""
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from torch import nn

DISEASE = ("AGEGROUP", "MENOSTAT", "META", "LOC", "STAGEINIT", "STAGEBSL",
           "grade_high", "denovo", "sites", "since", "new",
           *(f"METALOC{i}" for i in range(1, 7)), *(f"RECSTATUS{i}" for i in range(1, 4)))
HISTORY = ("THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4", "prior", "lines", "setting1",
           "setting2", "setting3", "pd", "free", "ended_lately", "radiation", "surgery",
           "stopped_pd", "best_pd", "f_pd", "f_start", "f_end", "duration", "pd_sites")
FUNCTION = ("ECOG_base", "ECOG_last", "ECOG_change")
DEVICE = ("weight_change", "HRTRATE_base", "HRTRATE_last", "SYSBP_last",
          "pulse_last", "rate_to_pressure_last", "heart_change", "pressure_change")
FEATURES = DISEASE + HISTORY + FUNCTION + DEVICE


def panel(base, tabs, recent, landmark):
    ids = pd.Index(base.USUBJID)
    if not len(ids) or not ids.is_unique or ids.hasnans:
        raise ValueError("Invalid patient identifiers")
    b = base.drop(columns=["PROGRESS", "PROGRESSDAY"], errors="ignore")
    for name, day in (("VS", "VSTESTDAY"), ("ECOG", "ECOGDAY"),
                      ("PriorMED", "PTMEDSTARTDAY"), ("PriorMED", "PTMEDENDDAY"),
                      ("PriorSUR", "SURGERYDAY"), ("PriorRAD", "RADIOENDDAY")):
        if tabs[name][day].gt(99).any():
            raise ValueError("Post-landmark record")
    x = landmark(b, tabs)
    r = recent(b, tabs)
    if not ids.equals(x.index) or not ids.equals(r.index):
        raise ValueError("Unaligned features")
    for col in ("stopped_pd", "best_pd", "f_pd", "f_start", "f_end"):
        x[col] = r[col]
    med = tabs["PriorMED"]
    days = med.PTMEDENDDAY - med.PTMEDSTARTDAY
    x["duration"] = np.log1p(days.where(days >= 0).groupby(med.USUBJID).median())
    x["pd_sites"] = x.pd * x.sites
    x["heart_change"] = x.HRTRATE_last - x.HRTRATE_base
    x["pressure_change"] = x.SYSBP_last - x.SYSBP_base

    def count(name, day):
        return tabs[name].groupby("USUBJID")[day].nunique().reindex(ids, fill_value=0)

    flags = pd.DataFrame({
        "monitored": (count("VS", "VSTESTDAY") >= 3) & (count("ECG", "ECGDAY") >= 2)
                     & (count("ECOG", "ECOGDAY") >= 2),
        "surveys": (count("QS1", "QSDAY") + count("QS2", "QSDAY")) > 0,
        "therapy2": b.THERAPY2.to_numpy() == 1,
    }, index=ids)
    return x[list(FEATURES)].replace([np.inf, -np.inf], np.nan), flags


def matrices(train, target):
    # Retain the fixed layout, zeroing features with insufficient training support.
    lo, hi = train.quantile(.01), train.quantile(.99)
    clipped = train.clip(lo, hi, axis=1)
    mean, sd = clipped.mean(), clipped.std()
    sd = sd.where((sd > 1e-8) & (train.count() >= 15))

    def transform(frame):
        z = (frame.clip(lo, hi, axis=1) - mean) / sd
        return torch.tensor(z.fillna(0).clip(-3, 3).to_numpy(), dtype=torch.float32)
    return transform(train), transform(target)


def risk_groups(y, flags):
    """Breslow risk sets. Subtract the uniform log denominator to compare groups."""
    t = y.PROGRESSDAY.to_numpy(float)
    event = y.PROGRESS.to_numpy()
    if (not np.isfinite(t).all() or np.any(t <= 99) or not np.isin(event, [0, 1]).all()
            or not event.any() or not np.isin(flags.to_numpy(), [0, 1]).all()):
        raise ValueError("Invalid outcomes or groups")
    groups = [np.ones(len(y), bool)]
    for f in flags.to_numpy(bool).T:
        if f.any() and not f.all():
            groups.extend([f, ~f])
    sets = []
    for g in groups:
        ix = np.flatnonzero(g)
        order = ix[np.argsort(-t[ix], kind="stable")]
        cases = order[event[order] == 1]
        if sets and len(cases) < 12:
            continue
        count = np.searchsorted(-t[order], -t[cases], side="right")
        sets.append(tuple(torch.as_tensor(a) for a in (order, cases, count)))
    return sets


def objective(risk, sets, robust):
    losses = []
    for order, cases, count in (sets if robust else sets[:1]):
        den = torch.logcumsumexp(risk[order], 0)[count - 1]
        losses.append((den - risk[cases] - count.to(risk.dtype).log()).mean())
    if len(losses) == 1:
        return losses[0]
    # Half pooled, half smooth worst within-group excess loss.
    temp = .04
    worst = temp * (torch.logsumexp(torch.stack(losses[1:]) / temp, 0) - np.log(len(losses)-1))
    return .5 * (losses[0] + worst)


class BranchCox(nn.Module):
    widths = (len(DISEASE), len(HISTORY), len(FUNCTION) + len(DEVICE))

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(sum(self.widths), 1, bias=False)
        nn.init.zeros_(self.linear.weight)
        self.branches = nn.ModuleList(nn.Linear(p, 12) for p in self.widths)
        self.output = nn.Linear(36, 1, bias=False)

    def forward(self, x):
        parts = [layer(z).tanh() for layer, z in zip(self.branches, x.split(self.widths, dim=-1))]
        return (self.linear(x) + self.output(torch.cat(parts, dim=-1))).squeeze(-1)


def fit_heads(x, y, flags, target, steps=45):
    """Fit the same training partition for every measurement stress view."""
    if (not x.index.equals(y.index) or not x.index.equals(flags.index)
            or not x.index.is_unique or not target.index.is_unique
            or len(x.index.intersection(target.index)) or tuple(x) != FEATURES
            or tuple(target) != FEATURES or not len(target)):
        raise ValueError("Invalid V74 split")
    train, z = matrices(x, target)
    sets = risk_groups(y, flags)
    query = z.repeat(3, 1, 1)
    query[1, :, -len(DEVICE):] = 0
    query[2, :, -len(DEVICE)-len(FUNCTION):] = 0
    preds = {}
    with torch.random.fork_rng(devices=[]):
        for name, seed in (("pooled", 7401), ("ridge", 7401), ("net", 7401), ("net", 7402)):
            torch.manual_seed(seed)
            model = BranchCox() if name == "net" else nn.Linear(len(FEATURES), 1, bias=False)
            if name != "net":
                nn.init.zeros_(model.weight)
            opt = torch.optim.Adam(model.parameters(), lr=.025)
            for _ in range(steps):
                batch = train.clone()
                drop = torch.rand(len(train))
                batch[drop < .4, -len(DEVICE):] = 0
                batch[drop < .15, -len(DEVICE)-len(FUNCTION):] = 0
                score = model(batch).reshape(-1)
                loss = objective(score, sets, name != "pooled")
                for key, param in model.named_parameters():
                    penalty = .25 if key in ("weight", "linear.weight") else .018
                    loss = loss + penalty * param.square().sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                preds.setdefault(name, []).append(model(query).reshape(3, -1).numpy())
    out = {k: np.mean(v, axis=0) for k, v in preds.items()}
    if not all(np.isfinite(p).all() for p in out.values()):
        raise ValueError("Invalid predictions")
    return out


def selection_scores(y, flags, preds):
    """Inner validation gives half credit to pooled C and half to subgroup C."""
    t, e = y.PROGRESSDAY.to_numpy(), y.PROGRESS.to_numpy()
    case = np.flatnonzero(e)
    u, j = np.where((t[case, None] < t) | ((t[case, None] == t) & (e == 0)))
    i = case[u]
    if not len(i):
        raise ValueError("No comparable pairs")
    masks = []
    for f in flags.to_numpy(bool).T:
        if f.any() and not f.all():
            for g in (f, ~f):
                m = g[i] & g[j]
                if m.sum() >= 50:
                    masks.append(m)
    result = []
    for key in ("ridge", "net"):
        # Evaluate the normal and device-absent views in the same inner fold.
        a = preds[key][:2]
        credit = .5 + .5 * np.sign(a[:, i] - a[:, j])
        group = np.mean([credit[:, m].mean() for m in masks]) if masks else credit.mean()
        result.append(.5 * (credit.mean() + group))
    return np.array(result)


def predict(x, y, flags, target):
    if not x.index.equals(y.index) or not x.index.equals(flags.index):
        raise ValueError("Unaligned labels or groups")
    scores = []
    cv = StratifiedKFold(3, shuffle=True, random_state=7403)
    for fit, held in cv.split(x, y.PROGRESS):
        heads = fit_heads(x.iloc[fit], y.iloc[fit], flags.iloc[fit], x.iloc[held])
        scores.append(selection_scores(y.iloc[held], flags.iloc[held], heads))
    choice = ("ridge", "net")[np.mean(scores, axis=0).argmax()]
    heads = fit_heads(x, y, flags, target)
    return heads, choice


def combine(original, risk, study):
    if study == "registry":
        return original.copy()
    if (study != "trial" or np.shape(original) != np.shape(risk) or np.ndim(risk) != 1
            or not len(original) or not np.isfinite([original, risk]).all()):
        raise ValueError("Invalid trial ranks")
    return rankdata(rankdata(original) + rankdata(risk)) / len(original)
