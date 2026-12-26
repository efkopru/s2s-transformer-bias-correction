# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""PyTorch parity implementation of the Space-Time Transformer (production / GPU).

Mirrors :class:`s2s_bc.models.transformer_np.SpaceTimeTransformer` op-for-op so results
transfer between the dependency-free NumPy reference (used for the reproducible demo) and
this GPU-ready version (used for real ERA5 / S2S training).  PyTorch is imported lazily, so
importing :mod:`s2s_bc` never requires torch; this module is only imported on demand.

Train it exactly as the job describes -- a tail-weighted CRPS objective on
(N, M, T, H, W) ensemble tensors -- with autograd/Adam and (optionally) AMP on GPU.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError as exc:  # pragma: no cover - torch is an optional dependency
    raise ImportError("transformer_torch requires PyTorch: pip install torch") from exc


@dataclass
class TorchModelConfig:
    patch: int = 4
    d_model: int = 128
    n_heads: int = 4
    depth: int = 4
    mlp_ratio: float = 4.0
    dropout: float = 0.1


class _Block(nn.Module):
    def __init__(self, d, heads, mlp_ratio, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, int(d * mlp_ratio)), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(int(d * mlp_ratio), d))

    def forward(self, x):
        h = self.ln1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.mlp(self.ln2(x))
        return x


class SpaceTimeTransformerTorch(nn.Module):
    """Space-time attention bias-corrector. Inputs/outputs use the (N, M, T, H, W) layout."""

    def __init__(self, grid_shape, cfg: TorchModelConfig = None):
        super().__init__()
        self.cfg = cfg or TorchModelConfig()
        T, H, W = grid_shape
        P = self.cfg.patch
        assert H % P == 0 and W % P == 0
        self.T, self.H, self.W, self.P = T, H, W, P
        self.nPh, self.nPw = H // P, W // P
        self.n_patch = self.nPh * self.nPw
        self.S = T * self.n_patch
        self.Pp = P * P
        d = self.cfg.d_model
        self.in_proj = nn.Linear(2 * self.Pp, d)
        self.pos_embed = nn.Parameter(0.02 * torch.randn(self.n_patch, d))
        self.lead_embed = nn.Parameter(0.02 * torch.randn(T, d))
        self.blocks = nn.ModuleList([_Block(d, self.cfg.n_heads, self.cfg.mlp_ratio, self.cfg.dropout)
                                     for _ in range(self.cfg.depth)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, self.Pp + 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)   # identity at init
        self.register_buffer("feat_mu", torch.zeros(1))
        self.register_buffer("feat_sd", torch.ones(1))

    # -- patch <-> grid (B,T,H,W) <-> (B,S,P*P) ---------------------------- #
    def _grid_to_tokens(self, f):
        B = f.shape[0]
        f = f.reshape(B, self.T, self.nPh, self.P, self.nPw, self.P)
        f = f.permute(0, 1, 2, 4, 3, 5).reshape(B, self.S, self.Pp)
        return f

    def _tokens_to_grid(self, tok):
        B = tok.shape[0]
        t = tok.reshape(B, self.T, self.nPh, self.nPw, self.P, self.P)
        return t.permute(0, 1, 2, 4, 3, 5).reshape(B, self.T, self.H, self.W)

    def _scalar_tokens_to_grid(self, tok):
        B = tok.shape[0]
        blk = tok.reshape(B, self.T, self.n_patch, 1, 1).expand(B, self.T, self.n_patch, self.P, self.P)
        blk = blk.reshape(B, self.T, self.nPh, self.nPw, self.P, self.P)
        return blk.permute(0, 1, 2, 4, 3, 5).reshape(B, self.T, self.H, self.W)

    def set_feature_norm(self, mean_grid, std_grid):
        feat = torch.cat([self._grid_to_tokens(mean_grid), self._grid_to_tokens(std_grid)], dim=-1)
        self.feat_mu.fill_(float(feat.mean())); self.feat_sd.fill_(float(feat.std()) + 1e-6)

    def forward(self, mean_grid, std_grid):
        feat = torch.cat([self._grid_to_tokens(mean_grid), self._grid_to_tokens(std_grid)], dim=-1)
        feat = (feat - self.feat_mu) / self.feat_sd
        x = self.in_proj(feat)
        pos = (self.pos_embed[None].expand(self.T, -1, -1)
               + self.lead_embed[:, None]).reshape(self.S, -1)
        x = x + pos[None]
        for blk in self.blocks:
            x = blk(x)
        out = self.head(self.ln_f(x))
        delta = self._tokens_to_grid(out[..., :self.Pp])
        log_infl = self._scalar_tokens_to_grid(out[..., self.Pp])
        return delta, log_infl

    def correct_ensemble(self, fc):
        """fc: (N,M,T,H,W) tensor -> corrected ensemble tensor."""
        mean_grid = fc.mean(1)
        std_grid = fc.std(1, unbiased=True)
        delta, log_infl = self.forward(mean_grid, std_grid)
        infl = torch.exp(log_infl.clamp(-4, 4))
        dev = fc - mean_grid.unsqueeze(1)
        return (mean_grid + delta).unsqueeze(1) + infl.unsqueeze(1) * dev


def crps_loss(ensemble, truth, weights=None):
    """Differentiable fair ensemble CRPS (torch).  ensemble (B,M,...), truth (B,...)."""
    M = ensemble.shape[1]
    term1 = (ensemble - truth.unsqueeze(1)).abs().mean(1)
    xs, _ = torch.sort(ensemble, dim=1)
    m = torch.arange(1, M + 1, device=ensemble.device, dtype=ensemble.dtype)
    shape = [1, M] + [1] * (ensemble.dim() - 2)
    coeff = (2 * m - M - 1).reshape(shape)
    pair_sum = 2.0 * (coeff * xs).sum(1)
    crps = term1 - pair_sum / (2.0 * M * (M - 1))
    if weights is None:
        return crps.mean()
    return (weights * crps).sum() / weights.sum()


def tail_weights(truth, threshold, tail_weight):
    return 1.0 + tail_weight * (truth.abs() > threshold).to(truth.dtype)


def train_torch(model, fc_tr, truth_tr, fc_val=None, truth_val=None, *, epochs=40,
                batch_cases=32, lr=2e-3, weight_decay=1e-4, tail_w=4.0, tail_q=0.90,
                device="cpu", verbose=True):
    """Reference training loop mirroring the NumPy Trainer (Adam + tail-weighted CRPS)."""
    model = model.to(device)
    fc_tr = torch.as_tensor(np.asarray(fc_tr), dtype=torch.float32, device=device)
    truth_tr = torch.as_tensor(np.asarray(truth_tr), dtype=torch.float32, device=device)
    model.set_feature_norm(fc_tr.mean(1), fc_tr.std(1, unbiased=True))
    thr = torch.quantile(truth_tr.abs().flatten(), tail_q)
    w_tr = tail_weights(truth_tr, thr, tail_w)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    N = fc_tr.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        tot = 0.0
        for s in range(0, N, batch_cases):
            idx = perm[s:s + batch_cases]
            corr = model.correct_ensemble(fc_tr[idx])
            loss = crps_loss(corr, truth_tr[idx], w_tr[idx])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step(); tot += float(loss) * idx.numel()
        if verbose:
            print(f"epoch {ep:02d}  train_CRPS={tot / N:.4f}")
    return model
