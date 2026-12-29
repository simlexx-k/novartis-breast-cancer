"""Matched fold training and held-out evaluation for the V67 comparator."""
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from v63.panel import LANDMARK
from v64.model import concordance, pairs

from .model import BRANCHES, build_model, pair_logits, reference_scores
from .panel import fit_transform, vocab_sizes


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 64
    patient_batch: int = 128
    pair_cap: int = 512
    lr: float = 1.0e-3
    weight_decay: float = 1.0e-4
    warmup_frac: float = 0.10
    grad_clip: float = 1.0
    qs_dropout: float = 0.20
    ablate: tuple = ()

    @property
    def label(self):
        return (f"t{self.steps}-p{self.patient_batch}-c{self.pair_cap}"
                f"-lr{self.lr:g}-wd{self.weight_decay:g}-qd{self.qs_dropout:g}")


def make_plan(n_fit, i_all, j_all, tc, seed):
    """Deterministic patient batches and comparable pairs shared by B and C."""
    rng = np.random.default_rng(int(seed) % (2 ** 32))
    i_all = np.asarray(i_all)
    j_all = np.asarray(j_all)
    plan = []
    for _ in range(tc.steps):
        patients = rng.choice(n_fit, size=min(tc.patient_batch, n_fit), replace=False)
        member = np.zeros(n_fit, dtype=bool)
        member[patients] = True
        cand = np.flatnonzero(member[i_all] & member[j_all])
        if not len(cand):
            continue
        if len(cand) > tc.pair_cap:
            cand = rng.choice(cand, size=tc.pair_cap, replace=False)
        pos = np.full(n_fit, -1, dtype=np.int64)
        pos[patients] = np.arange(len(patients), dtype=np.int64)
        plan.append({
            "patients": patients.astype(np.int64),
            "i": pos[i_all[cand]],
            "j": pos[j_all[cand]],
        })
    if not plan:
        raise ValueError("Empty training plan")
    return plan


def branch_dataset(transformed, idx, ablate=()):
    """Slice transformed branch arrays for the given patient positions."""
    idx = np.asarray(idx)
    out = {}
    for name in BRANCHES:
        src = transformed[name]
        mask = src["mask"][idx].copy()
        if name in ablate:
            mask[:] = False
        out[name] = (
            torch.as_tensor(src["ids"][idx], dtype=torch.long),
            torch.as_tensor(src["num"][idx], dtype=torch.float32),
            torch.as_tensor(src["obs"][idx], dtype=torch.float32),
            torch.as_tensor(mask, dtype=torch.bool),
        )
    return out


def take(dataset, pos):
    pos = torch.as_tensor(np.asarray(pos), dtype=torch.long)
    return {name: tuple(t[pos] for t in tensors)
            for name, tensors in dataset.items()}


def _trim(batch):
    """Drop trailing all-padding positions per branch within a batch."""
    out = {}
    for name, (ids, num, obs, mask) in batch.items():
        valid = mask.any(dim=0).nonzero()
        keep = int(valid[-1]) + 1 if len(valid) else 1
        out[name] = (ids[:, :keep], num[:, :keep], obs[:, :keep], mask[:, :keep])
    return out


@torch.no_grad()
def encode_dataset(model, dataset, chunk=256):
    was_training = model.training
    model.eval()
    try:
        n = dataset[BRANCHES[0]][0].shape[0]
        parts = []
        for u in range(0, n, chunk):
            v = min(u + chunk, n)
            sub = {name: tuple(t[u:v] for t in dataset[name]) for name in BRANCHES}
            parts.append(model.encode(_trim(sub)))
        return torch.cat(parts, dim=0)
    finally:
        model.train(was_training)


def _learning_rate(step, total, warmup, base_lr):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def train_model(model, fit_data, plan, tc, seed, checkpoints=None):
    """Train one step per plan entry; optional checkpoint callbacks for pilots."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr,
                            weight_decay=tc.weight_decay)
    total = len(plan)
    warmup = max(1, int(round(tc.warmup_frac * total)))
    gen = torch.Generator().manual_seed((int(seed) * 7919 + 67001) % (2 ** 63))
    losses = []
    for step, batch in enumerate(plan):
        lr = _learning_rate(step, total, warmup, tc.lr)
        for group in opt.param_groups:
            group["lr"] = lr
        sub = _trim(take(fit_data, batch["patients"]))
        drop_qs = None
        if tc.qs_dropout > 0.0 and "qs" not in tc.ablate:
            drop_qs = torch.rand(len(batch["patients"]), generator=gen) < tc.qs_dropout
        z = model.encode(sub, drop_qs=drop_qs)
        logits = pair_logits(model, z[torch.as_tensor(batch["i"])],
                             z[torch.as_tensor(batch["j"])])
        loss = F.softplus(-logits).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        opt.step()
        losses.append(float(loss.detach()))
        if checkpoints and (step + 1) in checkpoints:
            checkpoints[step + 1](model, step + 1)
            model.train()
    return losses


@torch.no_grad()
def evaluate_model(model, fit_data, val_data, t_val, e_val):
    """Return reference concordance, direct-comparison accuracy and scalar concordance."""
    model.eval()
    z_fit = encode_dataset(model, fit_data)
    z_val = encode_dataset(model, val_data)
    r = reference_scores(model, z_val, z_fit).numpy()
    s = model.scalar_head(z_val).numpy()
    ij = pairs(t_val, e_val)
    i, j = ij
    logits = pair_logits(model, z_val[torch.as_tensor(i)],
                         z_val[torch.as_tensor(j)]).numpy()
    metrics = {
        "r": float(concordance(ij, r)),
        "direct": float(np.mean((logits > 0) + 0.5 * (logits == 0))),
        "s": float(concordance(ij, s)),
    }
    return metrics, r, s


def run_fold(state, transformed, meta, fit, val, cfg, tc, seed,
             modes=("B", "C")):
    """Fit and score the requested modes on one matched split."""
    fit = np.asarray(fit)
    val = np.asarray(val)
    t = meta["PROGRESSDAY"].to_numpy(float) - LANDMARK
    e = meta["PROGRESS"].to_numpy(float)

    i_all, j_all = pairs(t[fit], e[fit])
    pair_seed = (int(seed) * 1_000_003 + 67_001) % (2 ** 32)
    plan = make_plan(len(fit), i_all, j_all, tc, pair_seed)

    fit_data = branch_dataset(transformed, fit, tc.ablate)
    val_data = branch_dataset(transformed, val, tc.ablate)
    vocab = vocab_sizes(state)
    out = {}
    for mode in modes:
        init_seed = (67_001 + 97 * int(seed) + 13 * len(fit)) % (2 ** 31)
        model = build_model(vocab, cfg, mode, init_seed)
        losses = train_model(model, fit_data, plan, tc, seed)
        metrics, r, s = evaluate_model(model, fit_data, val_data, t[val], e[val])
        metrics["loss"] = float(np.mean(losses[-min(len(losses), 20):]))
        out[mode] = {"metrics": metrics, "r": r, "s": s, "model": model}
    return out
