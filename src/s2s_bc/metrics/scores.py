# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Deterministic and probabilistic forecast verification scores (pure NumPy).

All scores operate on anomalies and support optional area weights (e.g. cos(lat))
so the same code verifies the synthetic demo and real ERA5 grids.

Deterministic : RMSE, mean bias, anomaly correlation coefficient (ACC)
Probabilistic : ensemble CRPS (fair / Ferro 2008), CRPSS, Brier score / BSS,
                reliability curve, rank (Talagrand) histogram, spread-error ratio

The ensemble CRPS uses the sort-based identity for the pairwise term, which is
O(M log M) per grid point rather than the naive O(M^2):

    CRPS = (1/M) Σ_m |x_m - y|  -  (1/(2 M (M-1))) Σ_i Σ_j |x_i - x_j|
    Σ_i Σ_j |x_i - x_j| = 2 Σ_m (2m - M - 1) x_(m)         (x_(m) sorted ascending)

The 1/(M(M-1)) normalisation is the *fair* (unbiased for finite M) estimator.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

Array = np.ndarray


# --------------------------------------------------------------------------- #
# weighted reductions
# --------------------------------------------------------------------------- #
def _weighted_mean(x: Array, w: Optional[Array], axis) -> Array:
    if w is None:
        return np.mean(x, axis=axis)
    w = np.broadcast_to(w, x.shape)
    return np.sum(x * w, axis=axis) / np.sum(w, axis=axis)


# --------------------------------------------------------------------------- #
# deterministic
# --------------------------------------------------------------------------- #
def rmse(fc_mean: Array, obs: Array, weights: Optional[Array] = None, axis=None) -> Array:
    """Root-mean-square error of the (ensemble-mean) forecast."""
    return np.sqrt(_weighted_mean((fc_mean - obs) ** 2, weights, axis))


def mean_bias(fc_mean: Array, obs: Array, weights: Optional[Array] = None, axis=None) -> Array:
    """Mean error (forecast - observation)."""
    return _weighted_mean(fc_mean - obs, weights, axis)


def anomaly_correlation(fc_mean: Array, obs: Array,
                        weights: Optional[Array] = None, axis=None) -> Array:
    """Anomaly correlation coefficient (centred, optionally area-weighted).

    Pearson correlation between forecast and observed anomalies pooled over `axis`.
    Inputs are already anomalies; means over `axis` are removed (centred ACC).
    """
    fbar = _weighted_mean(fc_mean, weights, axis)
    obar = _weighted_mean(obs, weights, axis)
    fa = fc_mean - np.expand_dims(fbar, axis) if axis is not None else fc_mean - fbar
    oa = obs - np.expand_dims(obar, axis) if axis is not None else obs - obar
    cov = _weighted_mean(fa * oa, weights, axis)
    vf = _weighted_mean(fa * fa, weights, axis)
    vo = _weighted_mean(oa * oa, weights, axis)
    return cov / np.sqrt(vf * vo + 1e-12)


# --------------------------------------------------------------------------- #
# probabilistic — CRPS
# --------------------------------------------------------------------------- #
def crps_ensemble(ens: Array, obs: Array, member_axis: int = 0, fair: bool = True) -> Array:
    """Per-element ensemble CRPS.

    Parameters
    ----------
    ens : array with an ensemble-member axis at `member_axis`.
    obs : array equal to ens with the member axis removed.
    fair : if True use the unbiased 1/(M(M-1)) normalisation (Ferro 2008),
           else the biased 1/M^2 estimator.
    """
    ens = np.moveaxis(ens, member_axis, -1)            # (..., M)
    M = ens.shape[-1]
    obs_e = np.expand_dims(obs, -1)
    term1 = np.mean(np.abs(ens - obs_e), axis=-1)
    xs = np.sort(ens, axis=-1)
    m = np.arange(1, M + 1)
    coeff = (2 * m - M - 1).astype(ens.dtype)
    pair_sum = 2.0 * np.sum(coeff * xs, axis=-1)       # = ΣΣ|x_i - x_j|
    denom = (M * (M - 1)) if fair else (M * M)
    term2 = pair_sum / (2.0 * denom)
    return term1 - term2


def gaussian_crps(mu: Array, sigma: Array, y: Array) -> Array:
    """Closed-form CRPS of a Gaussian N(mu, sigma^2) against observation y.

    Used as an analytic reference to validate :func:`crps_ensemble`.
    CRPS = sigma * [ z (2Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi) ],  z = (y - mu)/sigma
    """
    from math import pi
    sigma = np.asarray(sigma, dtype=float)
    z = (np.asarray(y, dtype=float) - np.asarray(mu, dtype=float)) / sigma
    phi = np.exp(-0.5 * z ** 2) / np.sqrt(2 * pi)
    Phi = 0.5 * (1.0 + _erf(z / np.sqrt(2.0)))
    return sigma * (z * (2 * Phi - 1) + 2 * phi - 1.0 / np.sqrt(pi))


def _erf(x: Array) -> Array:
    """Vectorised error function (Abramowitz & Stegun 7.1.26), |err| < 1.5e-7."""
    x = np.asarray(x, dtype=float)
    sign = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496736) * t + 0.254829592) * t * np.exp(-ax * ax)
    return sign * y


def climatological_crps(obs: Array, sample_axis: int = 0, fair: bool = True) -> Array:
    """CRPS of the climatological forecast.

    The climatological ensemble at each location is the empirical distribution of
    observed anomalies across `sample_axis`. Returns the per-location climatological
    CRPS (the natural reference forecast for CRPSS).
    """
    clim_members = np.moveaxis(obs, sample_axis, 0)    # (S, ...)
    S = clim_members.shape[0]
    flat = clim_members.reshape(S, -1)
    out = np.empty(flat.shape[1], dtype=float)
    for k in range(flat.shape[1]):
        out[k] = _clim_crps_1d(flat[:, k], fair)
    return out.reshape(clim_members.shape[1:])


def _clim_crps_1d(samples: Array, fair: bool) -> float:
    """Mean CRPS of using `samples` as the forecast distribution, verified against
    those same samples (the climatological forecast applied to the climate record)."""
    s = np.sort(samples)
    S = s.size
    m = np.arange(1, S + 1)
    pair_sum = 2.0 * np.sum((2 * m - S - 1) * s)       # ΣΣ|x_i - x_j|
    term1 = pair_sum / (S * S)                          # mean_y mean_x |x - y|
    denom = (S * (S - 1)) if fair else (S * S)
    term2 = pair_sum / (2.0 * denom)
    return float(term1 - term2)


def crps_skill_score(crps_fc: Array, crps_ref: Array) -> float:
    """CRPSS = 1 - mean(CRPS_forecast) / mean(CRPS_reference). Positive => skill."""
    return float(1.0 - np.mean(crps_fc) / (np.mean(crps_ref) + 1e-12))


# --------------------------------------------------------------------------- #
# probabilistic — events / extremes
# --------------------------------------------------------------------------- #
def exceedance_probability(ens: Array, threshold, member_axis: int = 0) -> Array:
    """Forecast probability P(X > threshold) as the fraction of members exceeding it."""
    ens = np.moveaxis(ens, member_axis, -1)
    thr = threshold if np.isscalar(threshold) else np.expand_dims(threshold, -1)
    return np.mean(ens > thr, axis=-1)


def brier_score(prob: Array, obs_binary: Array, weights: Optional[Array] = None) -> float:
    """Brier score = mean (p - o)^2 for a binary event."""
    return float(_weighted_mean((prob - obs_binary) ** 2, weights, axis=None))


def brier_skill_score(prob: Array, obs_binary: Array,
                      prob_ref: Optional[Array] = None,
                      weights: Optional[Array] = None) -> float:
    """Brier skill score vs a reference (default: climatological base rate)."""
    bs = brier_score(prob, obs_binary, weights)
    if prob_ref is None:
        base = float(_weighted_mean(obs_binary, weights, axis=None))
        bs_ref = base * (1.0 - base)
    else:
        bs_ref = brier_score(prob_ref, obs_binary, weights)
    return float(1.0 - bs / (bs_ref + 1e-12))


def reliability_curve(prob: Array, obs_binary: Array, n_bins: int = 10
                      ) -> Tuple[Array, Array, Array]:
    """Reliability diagram data.

    Returns (bin_centre_forecast_prob, observed_frequency, count) per bin.
    A perfectly reliable forecast lies on the 1:1 diagonal.
    """
    prob = prob.ravel()
    obs_binary = obs_binary.ravel().astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(prob, edges[1:-1]), 0, n_bins - 1)
    fc_mean = np.full(n_bins, np.nan)
    obs_freq = np.full(n_bins, np.nan)
    count = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        sel = idx == b
        count[b] = sel.sum()
        if count[b] > 0:
            fc_mean[b] = prob[sel].mean()
            obs_freq[b] = obs_binary[sel].mean()
    return fc_mean, obs_freq, count


def rank_histogram(ens: Array, obs: Array, member_axis: int = 0) -> Array:
    """Talagrand rank histogram counts (length M+1).

    Flat => calibrated; U-shaped => under-dispersed; dome => over-dispersed.
    """
    ens = np.moveaxis(ens, member_axis, -1)
    M = ens.shape[-1]
    e = ens.reshape(-1, M)
    o = obs.reshape(-1)
    ranks = (e < o[:, None]).sum(axis=1)               # number of members below obs
    return np.bincount(ranks, minlength=M + 1)


def spread_error_ratio(ens: Array, obs: Array, member_axis: int = 0,
                       weights: Optional[Array] = None) -> Tuple[float, float, float]:
    """Return (mean spread, RMSE of ensemble mean, spread/RMSE).

    For a calibrated ensemble the ratio is ~1; <1 indicates under-dispersion.
    Uses the standard sqrt((M+1)/M) finite-ensemble correction on the spread.
    """
    M = ens.shape[member_axis]
    fc_mean = np.mean(ens, axis=member_axis)
    var = np.var(ens, axis=member_axis, ddof=1)
    spread = np.sqrt(_weighted_mean(var, weights, None)) * np.sqrt((M + 1) / M)
    err = rmse(fc_mean, obs, weights, None)
    return float(spread), float(err), float(spread / (err + 1e-12))
