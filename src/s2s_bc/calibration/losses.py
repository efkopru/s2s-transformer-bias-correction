# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Training loss (CRPS + MSE) with an analytic gradient.

The corrected ensemble member is an affine function of the model outputs,
    x_m = c + s * d_m,   c = ens_mean + delta,   s = exp(log_infl),  d_m = member deviation,
so the fair ensemble CRPS is differentiable in (c, s) in closed form -- no differentiable
sort needed.  With the pairwise constant K = (1/(2M(M-1))) * sum_i sum_j |d_i - d_j|,

    CRPS(c, s) = (1/M) sum_m |c + s d_m - y|  -  s * K
    dCRPS/dc   = (1/M) sum_m sign(c + s d_m - y)
    dCRPS/ds   = (1/M) sum_m d_m sign(c + s d_m - y)  -  K

The training objective is CRPS + mse_weight * MSE(c, y).  The CRPS term sets the ensemble
spread (probabilistic skill), a little too wide, because the members share one corrected mean
(see s2s_bc.metrics.scores); the MSE term is meant to anchor the corrected mean.
``tail_weights`` can give extremes (heat and cold) more weight.  The benchmark leaves this off,
because the extra weight made the corrected ensemble too wide.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def tail_weights(truth: np.ndarray, threshold: float, tail_weight: float) -> np.ndarray:
    """1 + tail_weight where |truth anomaly| exceeds `threshold`, else 1."""
    return 1.0 + tail_weight * (np.abs(truth) > threshold)


def _pairwise_const(dev: np.ndarray) -> np.ndarray:
    """K = (1/(2M(M-1))) * sum_i sum_j |d_i - d_j|, per grid point, via the sort identity."""
    M = dev.shape[1]
    ds = np.sort(dev, axis=1)
    m = np.arange(1, M + 1).reshape(1, M, 1, 1, 1)
    pair_sum = 2.0 * np.sum((2 * m - M - 1) * ds, axis=1)
    return pair_sum / (2.0 * M * (M - 1))


def crps_loss_and_grad(
    corr_mean: np.ndarray,        # (B,T,H,W)   c = ens_mean + delta
    infl: np.ndarray,             # (B,T,H,W)   s = exp(log_infl), > 0
    dev: np.ndarray,              # (B,M,T,H,W) member deviations about ens_mean (constants)
    truth: np.ndarray,            # (B,T,H,W)
    weights: Optional[np.ndarray] = None,
    mse_weight: float = 0.0,      # weight of the mean-anchoring MSE term
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Return (loss, dL/ddelta, dL/dlog_infl, CRPS per grid point)."""
    x = corr_mean[:, None] + infl[:, None] * dev
    resid = x - truth[:, None]
    sgn = np.sign(resid)
    term1 = np.abs(resid).mean(axis=1)
    K = _pairwise_const(dev)
    crps = term1 - infl * K
    if weights is None:
        weights = np.ones_like(crps)
    wsum = weights.sum()
    scale = weights / wsum
    loss = float((weights * crps).sum() / wsum)

    dcrps_dc = sgn.mean(axis=1)
    dcrps_ds = (dev * sgn).mean(axis=1) - K
    dL_ddelta = scale * dcrps_dc
    dL_dloginfl = scale * dcrps_ds * infl

    if mse_weight > 0.0:
        err = corr_mean - truth
        loss += mse_weight * float((weights * err ** 2).sum() / wsum)
        dL_ddelta = dL_ddelta + mse_weight * scale * 2.0 * err

    return loss, dL_ddelta, dL_dloginfl, crps
