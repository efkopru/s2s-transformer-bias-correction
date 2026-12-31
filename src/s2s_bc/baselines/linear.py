# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Linear regression per lead week -- the usual first baseline (model output statistics).

For each lead week, one straight line turns the ensemble mean into the corrected mean, and
one factor scales the member spread to the error that is left.  That is three numbers per
lead week, the same at every grid point.
"""
from __future__ import annotations

import numpy as np

_CASES_AND_GRID = (0, 2, 3)


class LinearRegression:
    """Straight-line correction of the ensemble mean + spread scaling, fit per lead week."""

    def __init__(self) -> None:
        self.intercept = None   # (T,)
        self.slope = None       # (T,)
        self.inflation = None   # (T,) factor on the member spread

    def _line(self, ens_mean: np.ndarray) -> np.ndarray:
        return self.intercept[:, None, None] + self.slope[:, None, None] * ens_mean

    def fit(self, fc_train: np.ndarray, truth_train: np.ndarray) -> "LinearRegression":
        # fc_train: (N, M, T, H, W) ; truth_train: (N, T, H, W)
        M = fc_train.shape[1]
        x = fc_train.mean(axis=1)                                          # (N, T, H, W)
        x_mean, y_mean = x.mean(axis=_CASES_AND_GRID), truth_train.mean(axis=_CASES_AND_GRID)
        dx = x - x_mean[:, None, None]
        dy = truth_train - y_mean[:, None, None]
        self.slope = (dx * dy).mean(axis=_CASES_AND_GRID) / (dx ** 2).mean(axis=_CASES_AND_GRID)
        self.intercept = y_mean - self.slope * x_mean
        rmse_mean = np.sqrt(((self._line(x) - truth_train) ** 2).mean(axis=_CASES_AND_GRID))
        spread = np.sqrt(fc_train.var(axis=1, ddof=1).mean(axis=_CASES_AND_GRID) * (M + 1) / M)
        self.inflation = rmse_mean / (spread + 1e-9)
        return self

    def transform(self, fc: np.ndarray) -> np.ndarray:
        ens_mean = fc.mean(axis=1, keepdims=True)                          # (N, 1, T, H, W)
        return self._line(ens_mean) + self.inflation[:, None, None] * (fc - ens_mean)
