# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Empirical quantile mapping (EQM), fit per gridpoint and lead time.

EQM learns a monotone transfer function that maps the forecast's marginal CDF onto the
observed marginal CDF: ``corrected = F_obs^{-1}(F_fc(x))``.  It corrects the mean, the
variance and the *shape* of the distribution (including tail compression), which makes it
a strong, widely-used operational baseline.  Its blind spots -- which the Space-Time
Transformer exploits -- are that it is purely marginal (no spatial or temporal context)
and state-independent (it cannot condition the correction on the large-scale flow).

Inside the training range the mapping is empirical; beyond it (genuinely unprecedented
values) a constant additive offset from the nearest edge quantile is applied, so the
magnitude of new extremes is preserved rather than clipped.
"""
from __future__ import annotations

import numpy as np


def _make_monotone(q: np.ndarray) -> np.ndarray:
    """Force a quantile vector to be strictly increasing (np.interp needs monotone x)."""
    q = np.maximum.accumulate(q)
    eps = 1e-6 * (abs(q[-1]) + 1.0)
    return q + eps * np.arange(q.size)


def _qmap_1d(x: np.ndarray, fc_q: np.ndarray, obs_q: np.ndarray, levels: np.ndarray) -> np.ndarray:
    p = np.interp(x, fc_q, levels)
    out = np.interp(p, levels, obs_q)
    lo = x < fc_q[0]
    hi = x > fc_q[-1]
    out[lo] = obs_q[0] + (x[lo] - fc_q[0])
    out[hi] = obs_q[-1] + (x[hi] - fc_q[-1])
    return out


class QuantileMapping:
    """Empirical quantile mapping per (T, H, W)."""

    def __init__(self, n_levels: int = 201) -> None:
        self.levels = np.linspace(0.0, 1.0, n_levels)
        self.fc_q = None      # (G, L) forecast quantiles per gridpoint-lead
        self.obs_q = None     # (G, L) observed quantiles per gridpoint-lead
        self._grid_shape = None

    def fit(self, fc_train: np.ndarray, truth_train: np.ndarray) -> "QuantileMapping":
        N, M, T, H, W = fc_train.shape
        G = T * H * W
        self._grid_shape = (T, H, W)
        fc_g = np.moveaxis(fc_train, 1, -1).reshape(N, G, M)        # (N, G, M)
        fc_g = np.moveaxis(fc_g, 0, 1).reshape(G, N * M)           # (G, N*M)
        obs_g = np.moveaxis(truth_train, 0, -1).reshape(G, N)       # (G, N)
        fcq = np.quantile(fc_g, self.levels, axis=1).T             # (G, L)
        obq = np.quantile(obs_g, self.levels, axis=1).T            # (G, L)
        self.fc_q = np.vstack([_make_monotone(r) for r in fcq])
        self.obs_q = np.vstack([_make_monotone(r) for r in obq])
        return self

    def transform(self, fc: np.ndarray) -> np.ndarray:
        N, M, T, H, W = fc.shape
        G = T * H * W
        x = np.moveaxis(fc, 1, -1).reshape(N, G, M)                # (N, G, M)
        x = np.moveaxis(x, 0, 1).reshape(G, N * M)                # (G, N*M)
        out = np.empty_like(x)
        for g in range(G):
            out[g] = _qmap_1d(x[g], self.fc_q[g], self.obs_q[g], self.levels)
        out = out.reshape(G, N, M)
        out = np.moveaxis(out, 0, 1)                              # (N, G, M)
        out = out.reshape(N, T, H, W, M)
        return np.moveaxis(out, -1, 1)                            # (N, M, T, H, W)

    def fit_transform(self, fc_train, truth_train, fc=None):
        self.fit(fc_train, truth_train)
        return self.transform(fc_train if fc is None else fc)
