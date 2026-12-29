"""V67 patient comparison transformer.

A shared patient encoder processes five tokenised branches with per-branch
local attention and four learned pooling queries, then fuses the twenty pooled
tokens with a patient token.  Mode B turns the final patient embedding into a
scalar risk; mode C adds an antisymmetric two-layer interaction network whose
output layer is initialised to zero, so C starts from exactly B's logits.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn

from .panel import BRANCHES, MAXLEN, NUM_DIM

POOL_QUERIES = 4


@dataclass(frozen=True)
class Config:
    width: int = 64
    heads: int = 4
    branch_layers: int = 2
    fusion_layers: int = 3
    ff: int = 256
    dropout: float = 0.30

    @property
    def label(self):
        return (f"w{self.width}-h{self.heads}-b{self.branch_layers}"
                f"-f{self.fusion_layers}-x{self.ff}-d{self.dropout:g}")


def compact_config(width=64):
    return Config(width=width, heads=4, branch_layers=2, fusion_layers=3,
                  ff=4 * width, dropout=0.30)


def base_config():
    return Config(width=128, heads=8, branch_layers=2, fusion_layers=6,
                  ff=512, dropout=0.30)


class BranchEncoder(nn.Module):
    """Local attention over one branch and four learned pooling queries."""

    def __init__(self, name, cat_sizes, cfg):
        super().__init__()
        self.name = name
        self.cat_embs = nn.ModuleList(nn.Embedding(s, cfg.width) for s in cat_sizes)
        self.num_proj = nn.Linear(2 * NUM_DIM[name], cfg.width)
        self.kind = nn.Parameter(torch.zeros(cfg.width))
        self.field = nn.Embedding(MAXLEN[name], cfg.width) if name == "clin" else None
        self.missing = nn.Parameter(torch.zeros(cfg.width))
        layer = nn.TransformerEncoderLayer(
            cfg.width, cfg.heads, cfg.ff, cfg.dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.layers = nn.TransformerEncoder(
            layer, cfg.branch_layers, enable_nested_tensor=False)
        self.queries = nn.Parameter(torch.randn(POOL_QUERIES, cfg.width) * 0.02)
        self.pool = nn.MultiheadAttention(
            cfg.width, cfg.heads, dropout=cfg.dropout, batch_first=True)
        self.norm = nn.LayerNorm(cfg.width)

    def forward(self, ids, num, obs, mask):
        n, length, _ = ids.shape
        tok = self.num_proj(torch.cat([num, obs], dim=-1))
        for k, emb in enumerate(self.cat_embs):
            tok = tok + emb(ids[..., k])
        tok = tok + self.kind
        if self.field is not None:
            pos = torch.arange(length, device=ids.device)
            tok = tok + self.field(pos).unsqueeze(0)
        absent = ~mask.any(dim=1)
        first = torch.zeros_like(mask)
        first[:, 0] = True
        use_missing = absent[:, None] & first
        tok = torch.where(use_missing.unsqueeze(-1),
                          self.missing.view(1, 1, -1).expand(n, length, -1), tok)
        mask = mask | use_missing
        tok = self.layers(tok, src_key_padding_mask=~mask)
        queries = self.queries.unsqueeze(0).expand(n, -1, -1)
        pooled, _ = self.pool(queries, tok, tok, key_padding_mask=~mask,
                              need_weights=False)
        return self.norm(pooled)


class Comparator(nn.Module):
    def __init__(self, vocab_sizes, cfg, mode):
        super().__init__()
        if mode not in ("B", "C"):
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode
        self.cfg = cfg
        self.branches = nn.ModuleDict({
            name: BranchEncoder(name, vocab_sizes[name], cfg) for name in BRANCHES
        })
        self.patient_token = nn.Parameter(torch.zeros(cfg.width))
        self.branch_emb = nn.Parameter(torch.zeros(len(BRANCHES), cfg.width))
        layer = nn.TransformerEncoderLayer(
            cfg.width, cfg.heads, cfg.ff, cfg.dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.fusion = nn.TransformerEncoder(
            layer, cfg.fusion_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(cfg.width)
        self.scalar = nn.Sequential(
            nn.LayerNorm(cfg.width), nn.Linear(cfg.width, cfg.width), nn.GELU(),
            nn.Dropout(cfg.dropout), nn.Linear(cfg.width, 1),
        )
        if mode == "C":
            self.interaction = nn.Sequential(
                nn.Linear(5 * cfg.width, cfg.width), nn.GELU(),
                nn.Dropout(cfg.dropout), nn.Linear(cfg.width, 1),
            )
            nn.init.zeros_(self.interaction[-1].weight)
            nn.init.zeros_(self.interaction[-1].bias)
        else:
            self.interaction = None

    def encode(self, batch, drop_qs=None):
        """batch: branch name -> (ids, num, obs, mask) tensors."""
        tokens = []
        for k, name in enumerate(BRANCHES):
            ids, num, obs, mask = batch[name]
            if name == "qs" and drop_qs is not None:
                mask = mask & ~drop_qs[:, None]
            tokens.append(self.branches[name](ids, num, obs, mask)
                          + self.branch_emb[k])
        n = tokens[0].shape[0]
        patient = self.patient_token.view(1, 1, -1).expand(n, 1, -1)
        fused = self.fusion(torch.cat([patient, *tokens], dim=1))
        return self.norm(fused[:, 0])

    def scalar_head(self, z):
        return self.scalar(z).squeeze(-1)

    def g(self, zi, zj):
        diff = zi - zj
        feats = torch.cat([zi, zj, diff, diff.abs(), zi * zj], dim=-1)
        return self.interaction(feats).squeeze(-1)


def build_model(vocab_sizes, cfg, mode, seed):
    """Build B or C from the same seed so their shared weights coincide."""
    torch.manual_seed(int(seed))
    return Comparator(vocab_sizes, cfg, mode)


def pair_logits(model, zi, zj):
    """d_ij for aligned batches of patient embeddings."""
    base = model.scalar_head(zi) - model.scalar_head(zj)
    if model.interaction is None:
        return base
    return base + 0.5 * (model.g(zi, zj) - model.g(zj, zi))


def pair_logits_matrix(model, zq, zr, qchunk=64, rchunk=64):
    """(nq, nr) logits for every query/reference pair."""
    nq, nr = len(zq), len(zr)
    out = torch.empty(nq, nr)
    sq = model.scalar_head(zq)
    sr = model.scalar_head(zr)
    for u in range(0, nq, qchunk):
        a = min(u + qchunk, nq)
        base = sq[u:a, None] - sr[None, :]
        if model.interaction is None:
            out[u:a] = base
            continue
        for v in range(0, nr, rchunk):
            b = min(v + rchunk, nr)
            rows, cols = a - u, b - v
            za = zq[u:a, None, :].expand(rows, cols, -1).reshape(rows * cols, -1)
            zb = zr[None, v:b, :].expand(rows, cols, -1).reshape(rows * cols, -1)
            inter = 0.5 * (model.g(za, zb) - model.g(zb, za))
            out[u:a, v:b] = base[:, v:b] + inter.view(rows, cols)
    return out


@torch.no_grad()
def reference_scores(model, z_query, z_ref, qchunk=64, rchunk=64):
    """r_i = mean_a sigmoid(d_ia) over the fitting reference set."""
    if not len(z_ref):
        raise ValueError("Empty reference set")
    scores = torch.empty(len(z_query))
    for u in range(0, len(z_query), qchunk):
        a = min(u + qchunk, len(z_query))
        logits = pair_logits_matrix(model, z_query[u:a], z_ref,
                                    qchunk=qchunk, rchunk=rchunk)
        scores[u:a] = torch.sigmoid(logits).mean(dim=1)
    return scores
