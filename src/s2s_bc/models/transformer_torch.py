# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""The Space-Time Transformer in PyTorch: the same model and the same training as the NumPy version.

With the same weights it gives the same corrected ensemble as
:class:`s2s_bc.models.transformer_np.SpaceTimeTransformer` (to about 1e-6 in float64), and
:func:`train_torch` repeats the training of :class:`s2s_bc.eval.trainer.Trainer`: loss, optimizer,
learning rates, batches and choice of the best epoch.  ``tests/test_torch_version.py`` compares
the two versions.

This module needs PyTorch (``pip install torch``); the rest of :mod:`s2s_bc` does not.  To train
the model on arrays (N, M, T, H, W) and (N, T, H, W), and to apply it:

    model = SpaceTimeTransformerTorch((6, 16, 16), ModelConfig())
    history = train_torch(model, fc_tr, truth_tr, fc_val, truth_val, TrainConfig())
    with torch.no_grad():
        corrected = model.correct_ensemble(torch.as_tensor(fc_te))
"""
from __future__ import annotations

import time
from typing import Dict

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    from torch import nn
except ImportError as exc:  # pragma: no cover - torch is an optional dependency
    raise ImportError("transformer_torch requires PyTorch: pip install torch") from exc

from ..calibration import tail_weights
from ..config import ModelConfig, TrainConfig
from .transformer_np import SpaceTimeTransformer


class _Block(nn.Module):
    """One layer: attention, then MLP.  The weights stand in the order of the NumPy model; copy_weights relies on it."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d, hidden = cfg.d_model, int(cfg.d_model * cfg.mlp_ratio)
        self.n_heads = cfg.n_heads
        self.ln1 = nn.LayerNorm(d, eps=1e-5)
        self.Wq, self.Wk, self.Wv, self.Wo = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.ln2 = nn.LayerNorm(d, eps=1e-5)
        self.W1, self.W2 = nn.Linear(d, hidden), nn.Linear(hidden, d)

    def attention(self, h):
        B, S, d = h.shape
        q, k, v = (W(h).reshape(B, S, self.n_heads, -1).transpose(1, 2) for W in (self.Wq, self.Wk, self.Wv))
        ctx = F.scaled_dot_product_attention(q, k, v)
        return self.Wo(ctx.transpose(1, 2).reshape(B, S, d))

    def forward(self, h):
        h = h + self.attention(self.ln1(h))
        return h + self.W2(F.gelu(self.W1(self.ln2(h))))


class SpaceTimeTransformerTorch(nn.Module):
    """The NumPy model in PyTorch: same ModelConfig, same weights and, for the same seed, same start.

    As in the NumPy model, ``cfg.dropout`` is not used.
    """

    def __init__(self, grid_shape, cfg: ModelConfig = None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.grid_shape = T, H, W = tuple(grid_shape)
        P, d = self.cfg.patch, self.cfg.d_model
        self.in_proj = nn.Linear(2 * P * P, d)
        self.pos_embed = nn.Parameter(torch.empty(1, (H // P) * (W // P), d))
        self.lead_embed = nn.Parameter(torch.empty(T, 1, d))
        self.blocks = nn.ModuleList(_Block(self.cfg) for _ in range(self.cfg.depth))
        self.ln_f = nn.LayerNorm(d, eps=1e-5)
        self.head = nn.Linear(d, P * P + 1)
        self.register_buffer("feat_mu", torch.tensor(0.0))      # input scaling, set by the training
        self.register_buffer("feat_sd", torch.tensor(1.0))
        self.copy_weights(SpaceTimeTransformer(self.grid_shape, self.cfg))

    @torch.no_grad()
    def copy_weights(self, np_model: SpaceTimeTransformer) -> None:
        """Take the weights and the input scaling of a NumPy model with the same grid and ModelConfig."""
        if (tuple(np_model.grid_shape), np_model.cfg) != (self.grid_shape, self.cfg):
            raise ValueError("the two models need the same grid and the same ModelConfig")
        mine = [*self.in_proj.parameters(), self.pos_embed, self.lead_embed, *self.blocks.parameters(),
                *self.ln_f.parameters(), *self.head.parameters()]
        for p, theirs in zip(mine, np_model.parameters()):
            w = torch.as_tensor(theirs.data)
            p.copy_(w.T if p.dim() == 2 else w.reshape(p.shape))     # nn.Linear keeps its matrix transposed
        self.feat_mu.fill_(np_model.feat_mu)
        self.feat_sd.fill_(np_model.feat_sd)

    def set_feature_norm(self, mean, std) -> None:
        """Scale the inputs by the mean and the standard deviation of these fields."""
        feat = torch.stack([mean, std])
        self.feat_mu.copy_(feat.mean())
        self.feat_sd.copy_(feat.std(unbiased=False) + 1e-6)

    def _to_tokens(self, f):                          # (B,T,H,W) -> (B,S,P*P)
        T, H, W = self.grid_shape
        P = self.cfg.patch
        f = f.reshape(len(f), T, H // P, P, W // P, P).transpose(3, 4)
        return f.reshape(len(f), -1, P * P)

    def _to_grid(self, tok):                          # (B,S,P*P) -> (B,T,H,W)
        T, H, W = self.grid_shape
        P = self.cfg.patch
        return tok.reshape(-1, T, H // P, W // P, P, P).transpose(3, 4).reshape(-1, T, H, W)

    def forward(self, mean, std):
        """Ensemble mean and spread (B,T,H,W) -> correction of the mean, log of the spread factor."""
        feat = torch.cat([self._to_tokens(mean), self._to_tokens(std)], dim=-1)
        h = self.in_proj((feat - self.feat_mu) / self.feat_sd)
        h = h + (self.lead_embed + self.pos_embed).flatten(0, 1)
        for block in self.blocks:
            h = block(h)
        out = self.head(self.ln_f(h))
        log_infl = out[..., -1:].expand(-1, -1, self.cfg.patch ** 2)      # one value for a whole patch
        return self._to_grid(out[..., :-1]), self._to_grid(log_infl)

    def correct_ensemble(self, fc, chunk: int = 32):
        """Corrected ensemble for a tensor (N,M,T,H,W), `chunk` cases at a time."""
        out = []
        for sub in fc.to(self.feat_mu).split(chunk):      # in the precision and on the device of the model
            mean = sub.mean(1)
            delta, log_infl = self(mean, sub.std(1, unbiased=True))
            # the limit acts on the value and not on the gradient, as in the NumPy trainer
            infl = torch.exp(log_infl + (log_infl.clamp(-4.0, 4.0) - log_infl).detach())
            out.append((mean + delta)[:, None] + infl[:, None] * (sub - mean[:, None]))
        return torch.cat(out)


def crps(ensemble, truth):
    """Fair CRPS at every point, for an ensemble (B,M,...) and the truth (B,...)."""
    x = ensemble.movedim(1, -1)
    M = x.shape[-1]
    coeff = torch.arange(1 - M, M, 2).to(x)           # 2m - M - 1 for the sorted members m = 1..M
    pairs = x.sort(dim=-1).values @ coeff
    return (x - truth[..., None]).abs().mean(-1) - pairs / (M * (M - 1))


def training_loss(ensemble, truth, weights, mse_weight):
    """The loss of s2s_bc.calibration.losses: weighted mean of CRPS + mse_weight * (error of the mean)^2."""
    loss = crps(ensemble, truth) + mse_weight * (ensemble.mean(1) - truth) ** 2
    return (weights * loss).sum() / weights.sum()


def clip_gradients(params, limit: float) -> None:
    """Scale the gradients to a joint norm of at most `limit`, with the formula of models/optim.py."""
    grads = [p.grad for p in params]
    scale = limit / (torch.sqrt(sum((g ** 2).sum() for g in grads)) + 1e-12)
    if limit > 0 and scale < 1.0:
        for g in grads:
            g *= scale


def _step(model, opt, fc, truth, weights, cfg: TrainConfig) -> float:
    """One update with one batch; returns the loss."""
    corrected = model.correct_ensemble(fc, chunk=len(fc))
    loss = training_loss(corrected, truth, weights, cfg.mse_weight)
    opt.zero_grad()
    loss.backward()
    clip_gradients(model.parameters(), cfg.grad_clip)
    opt.step()
    return loss.item()


def train_torch(model, fc_tr, truth_tr, fc_val, truth_val, cfg: TrainConfig,
                device="cpu", verbose=True) -> Dict:
    """Train `model` in place on NumPy arrays and return the history, as the NumPy Trainer does.

    The model keeps its precision: float32, or float64 after ``model.double()``.  `device` is
    passed on to PyTorch; only the CPU has been tested.
    """
    model.to(device)
    rng = np.random.default_rng(cfg.seed)
    thr = float(np.quantile(np.abs(truth_tr), cfg.tail_quantile))
    w_tr = tail_weights(truth_tr, thr, cfg.tail_weight)
    arrays = (fc_tr, truth_tr, w_tr, fc_val, truth_val)
    fc_tr, truth_tr, w_tr, fc_val, truth_val = (
        torch.as_tensor(a, dtype=model.feat_mu.dtype, device=device) for a in arrays)
    model.set_feature_norm(fc_tr.mean(1), fc_tr.std(1, unbiased=True))
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, betas=(0.9, 0.999), eps=1e-8,
                           weight_decay=cfg.weight_decay)

    N = len(fc_tr)
    steps = max(1, N // cfg.batch_cases)
    hist = {"epoch": [], "train_loss": [], "val_crps": []}
    c_val_raw = float(crps(fc_val, truth_val).mean())
    best, best_state = np.inf, None

    for ep in range(cfg.epochs):
        t0 = time.time()
        opt.param_groups[0]["lr"] = cfg.lr * 0.5 * (1.0 + np.cos(np.pi * ep / cfg.epochs))      # cosine decay
        order = rng.permutation(N)
        running = 0.0
        for s in range(steps):
            idx = order[s * cfg.batch_cases:(s + 1) * cfg.batch_cases]
            running += _step(model, opt, fc_tr[idx], truth_tr[idx], w_tr[idx], cfg)
        with torch.no_grad():
            val_crps = float(crps(model.correct_ensemble(fc_val), truth_val).mean())
        if val_crps < best:
            best, best_state = val_crps, {k: v.clone() for k, v in model.state_dict().items()}
        hist["epoch"].append(ep)
        hist["train_loss"].append(running / steps)
        hist["val_crps"].append(val_crps)
        if verbose:
            print(f"epoch {ep + 1:2d}/{cfg.epochs} loss={running/steps:.4f}"
                  f"  val_CRPSS={1 - val_crps / c_val_raw:+.3f} ({time.time()-t0:.1f}s)")
    if best_state is not None:                        # restore best-validation weights
        model.load_state_dict(best_state)
    hist["crps_val_raw"] = c_val_raw
    hist["best_val_crps"] = float(best) if np.isfinite(best) else None
    return hist
