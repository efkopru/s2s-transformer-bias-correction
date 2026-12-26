# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Mean / variance debiasing -- the simplest operational post-processor.

Per gridpoint and lead time it (1) removes the additive bias of the ensemble mean and
(2) inflates the member spread so the ensemble standard deviation matches the RMSE of
the debiased mean (a first-order cure for under-dispersion). It cannot fix
state-dependent (conditional) errors or distort the distribution shape -- that is what
quantile mapping and the transformer add.
"""
from __future__ import annotations

import numpy as np


class MeanVarDebias:
    """Additive bias correction + spread inflation, fit independently per (T, H, W)."""

    def __init__(self) -> None:
        self.bias = None        # (T, H, W) additive bias of the ensemble mean
        self.inflation = None   # (T, H, W) multiplicative spread-inflation factor

    def fit(self, fc_train: np.ndarray, truth_train: np.ndarray) -> "MeanVarDebias":
        # fc_train: (N, M, T, H, W) ; truth_train: (N, T, H, W)
        M = fc_train.shape[1]
        ens_mean = fc_train.mean(axis=1)                         # (N, T, H, W)
        self.bias = (ens_mean - truth_train).mean(axis=0)        # (T, H, W)
        err = ens_mean - self.bias[None] - truth_train           # debiased-mean error
        rmse_mean = np.sqrt((err ** 2).mean(axis=0))             # (T, H, W)
        var = fc_train.var(axis=1, ddof=1).mean(axis=0)          # (T, H, W) mean member variance
        spread_star = np.sqrt(var) * np.sqrt((M + 1) / M)        # calibrated-equivalent spread
        self.inflation = rmse_mean / (spread_star + 1e-9)
        return self

    def transform(self, fc: np.ndarray) -> np.ndarray:
        em = fc.mean(axis=1, keepdims=True)                      # (N, 1, T, H, W)
        dev = fc - em
        corrected_mean = em - self.bias[None, None]
        return corrected_mean + self.inflation[None, None] * dev

    def fit_transform(self, fc_train, truth_train, fc=None):
        self.fit(fc_train, truth_train)
        return self.transform(fc_train if fc is None else fc)
