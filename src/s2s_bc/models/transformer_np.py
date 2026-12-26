# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Space-Time Transformer for S2S ensemble bias correction (pure-NumPy reference).

A forecast case -- ensemble-mean and ensemble-spread anomaly fields of shape (T, H, W) --
is split into P x P spatial patches.  Each (lead, patch) pair is a token, so the model
applies **full space-time self-attention**: a token may attend to any other location and
any other lead time, letting it infer the large-scale state (e.g. the ENSO phase that
modulates the model's conditional bias) that a purely local correction cannot see.

For every token the head emits
    * a per-gridpoint additive correction to the ensemble mean  (delta),
    * a per-token log spread-inflation factor                   (log_infl),
so the corrected ensemble is
    member_m = (ens_mean + delta) + exp(log_infl) * (member_m - ens_mean).

This jointly fixes systematic/conditional bias (delta) and under-dispersion (inflation),
trained against a tail-weighted CRPS (see s2s_bc.calibration.losses).  The output head is
zero-initialised, so an untrained model is exactly the identity (corrected == raw).
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from ..autograd import Tensor, linear, gelu, softmax, layernorm, free_graph
from ..config import ModelConfig


class _Patcher:
    def __init__(self, T, H, W, P):
        assert H % P == 0 and W % P == 0, "grid must divide the patch size"
        self.T, self.H, self.W, self.P = T, H, W, P
        self.nPh, self.nPw = H // P, W // P
        self.n_patch = self.nPh * self.nPw
        self.S = T * self.n_patch
        self.Pp = P * P

    def grid_to_tokens(self, f):                      # (B,T,H,W) -> (B,S,P*P)
        B = f.shape[0]
        f = f.reshape(B, self.T, self.nPh, self.P, self.nPw, self.P)
        f = f.transpose(0, 1, 2, 4, 3, 5)
        return f.reshape(B, self.S, self.Pp)

    def tokens_to_grid(self, tok):                    # (B,S,P*P) -> (B,T,H,W)
        B = tok.shape[0]
        t = tok.reshape(B, self.T, self.nPh, self.nPw, self.P, self.P)
        t = t.transpose(0, 1, 2, 4, 3, 5)
        return t.reshape(B, self.T, self.H, self.W)

    def scalar_tokens_to_grid(self, tok):             # (B,S) -> (B,T,H,W) block-broadcast
        B = tok.shape[0]
        blk = np.broadcast_to(tok.reshape(B, self.T, self.n_patch, 1, 1),
                              (B, self.T, self.n_patch, self.P, self.P))
        blk = blk.reshape(B, self.T, self.nPh, self.nPw, self.P, self.P)
        blk = blk.transpose(0, 1, 2, 4, 3, 5)
        return blk.reshape(B, self.T, self.H, self.W)

    def grid_to_scalar_tokens(self, g):               # (B,T,H,W) -> (B,S) block-sum (adjoint)
        B = g.shape[0]
        t = g.reshape(B, self.T, self.nPh, self.P, self.nPw, self.P)
        t = t.transpose(0, 1, 2, 4, 3, 5)
        t = t.reshape(B, self.T, self.n_patch, self.P, self.P).sum(axis=(3, 4))
        return t.reshape(B, self.S)


def _glorot(rng, shape):
    fan_in, fan_out = shape[-2], shape[-1]
    lim = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-lim, lim, size=shape)


class SpaceTimeTransformer:
    def __init__(self, grid_shape: Tuple[int, int, int], cfg: ModelConfig = None):
        self.cfg = cfg or ModelConfig()
        T, H, W = grid_shape
        self.grid_shape = grid_shape
        self.pat = _Patcher(T, H, W, self.cfg.patch)
        d = self.cfg.d_model
        self.d = d
        self.Hh = self.cfg.n_heads
        self.dh = d // self.Hh
        assert d % self.Hh == 0
        self.feat_mu = 0.0          # input feature normalisation (set by trainer)
        self.feat_sd = 1.0
        rng = np.random.default_rng(self.cfg.seed)
        self._params: List[Tensor] = []

        def P(arr):
            t = Tensor(arr)
            self._params.append(t)
            return t

        self.W_in = P(_glorot(rng, (2 * self.pat.Pp, d)))
        self.b_in = P(np.zeros(d))
        self.pos_embed = P(0.02 * rng.standard_normal((self.pat.n_patch, d)))
        self.lead_embed = P(0.02 * rng.standard_normal((T, d)))
        self.layers = []
        hidden = int(d * self.cfg.mlp_ratio)
        for _ in range(self.cfg.depth):
            self.layers.append(dict(
                ln1_g=P(np.ones(d)), ln1_b=P(np.zeros(d)),
                Wq=P(_glorot(rng, (d, d))), Wk=P(_glorot(rng, (d, d))),
                Wv=P(_glorot(rng, (d, d))), Wo=P(_glorot(rng, (d, d))),
                ln2_g=P(np.ones(d)), ln2_b=P(np.zeros(d)),
                W1=P(_glorot(rng, (d, hidden))), b1=P(np.zeros(hidden)),
                W2=P(_glorot(rng, (hidden, d))), b2=P(np.zeros(d)),
            ))
        self.ln_f_g = P(np.ones(d))
        self.ln_f_b = P(np.zeros(d))
        self.W_head = P(np.zeros((d, self.pat.Pp + 1)))   # zero-init => identity at start
        self.b_head = P(np.zeros(self.pat.Pp + 1))

    def parameters(self) -> List[Tensor]:
        return self._params

    def n_params(self) -> int:
        return int(sum(p.data.size for p in self._params))

    def set_feature_norm(self, mean_grid: np.ndarray, std_grid: np.ndarray) -> None:
        feat = np.concatenate(
            [self.pat.grid_to_tokens(mean_grid), self.pat.grid_to_tokens(std_grid)], axis=-1)
        self.feat_mu = float(feat.mean())
        self.feat_sd = float(feat.std() + 1e-6)

    def _position_embedding(self) -> Tensor:
        T = self.grid_shape[0]
        d, n_patch = self.d, self.pat.n_patch
        pos = self.pos_embed.reshape(1, n_patch, d) + Tensor(np.zeros((T, 1, d)), requires_grad=False)
        lead = self.lead_embed.reshape(T, 1, d) + Tensor(np.zeros((1, n_patch, d)), requires_grad=False)
        return (pos + lead).reshape(self.pat.S, d).reshape(1, self.pat.S, d)

    def _attention(self, h: Tensor, lyr) -> Tensor:
        B, S, d = h.shape
        q = linear(h, lyr["Wq"]).reshape(B, S, self.Hh, self.dh).transpose((0, 2, 1, 3))
        k = linear(h, lyr["Wk"]).reshape(B, S, self.Hh, self.dh).transpose((0, 2, 1, 3))
        v = linear(h, lyr["Wv"]).reshape(B, S, self.Hh, self.dh).transpose((0, 2, 1, 3))
        scores = (q @ k.transpose((0, 1, 3, 2))) * (1.0 / np.sqrt(self.dh))
        ctx = softmax(scores, axis=-1) @ v
        ctx = ctx.transpose((0, 2, 1, 3)).reshape(B, S, d)
        return linear(ctx, lyr["Wo"])

    def forward(self, mean_grid: np.ndarray, std_grid: np.ndarray) -> Tensor:
        feat = np.concatenate(
            [self.pat.grid_to_tokens(mean_grid), self.pat.grid_to_tokens(std_grid)], axis=-1)
        feat = (feat - self.feat_mu) / self.feat_sd
        h = linear(Tensor(feat, requires_grad=False), self.W_in, self.b_in)
        h = h + self._position_embedding()
        for lyr in self.layers:
            h = h + self._attention(layernorm(h, lyr["ln1_g"], lyr["ln1_b"]), lyr)
            m = layernorm(h, lyr["ln2_g"], lyr["ln2_b"])
            m = linear(gelu(linear(m, lyr["W1"], lyr["b1"])), lyr["W2"], lyr["b2"])
            h = h + m
        h = layernorm(h, self.ln_f_g, self.ln_f_b)
        return linear(h, self.W_head, self.b_head)

    def decode(self, head_data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        delta = self.pat.tokens_to_grid(head_data[..., :self.pat.Pp])
        log_infl = self.pat.scalar_tokens_to_grid(head_data[..., self.pat.Pp])
        return delta, log_infl

    def head_grad_from_fields(self, dL_ddelta: np.ndarray, dL_dloginfl_grid: np.ndarray) -> np.ndarray:
        g_delta = self.pat.grid_to_tokens(dL_ddelta)
        g_log = self.pat.grid_to_scalar_tokens(dL_dloginfl_grid)[..., None]
        return np.concatenate([g_delta, g_log], axis=-1)

    def correct_ensemble(self, fc: np.ndarray, chunk: int = 32) -> np.ndarray:
        """Apply the model to a forecast ensemble (N,M,T,H,W) -> corrected ensemble.

        Processed in chunks so inference memory stays bounded regardless of N.
        """
        out = np.empty_like(fc)
        for i in range(0, fc.shape[0], chunk):
            sl = slice(i, i + chunk)
            sub = fc[sl]
            mean_grid = sub.mean(axis=1)
            std_grid = sub.std(axis=1, ddof=1)
            head = self.forward(mean_grid, std_grid)
            delta, log_infl = self.decode(head.data)
            free_graph(head)
            infl = np.exp(np.clip(log_infl, -4.0, 4.0))
            dev = sub - mean_grid[:, None]
            out[sl] = (mean_grid + delta)[:, None] + infl[:, None] * dev
        return out
