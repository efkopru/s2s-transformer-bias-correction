# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Extreme-value modelling via the Generalised Pareto Distribution (GPD).

The raw dynamical ensemble compresses and under-disperses its tails, so its member-counted
probability of a high-threshold heatwave is biased low and noisy (often zero members exceed).
Extreme-value theory gives the right tool: above a high threshold the exceedances of a broad
class of processes converge to a GPD, so a peaks-over-threshold (POT) fit yields a smooth,
extrapolatable tail with calibrated exceedance probabilities and return levels.

This module provides validated GPD primitives plus :class:`GPDTailModel`, used in the
extremes analysis for tail fits, return levels and a climatological-tail exceedance
reference.  (Whole-distribution recalibration is handled by quantile mapping and the
Space-Time Transformer; EVT here is specifically a *tail* model.)

GPD CDF (excess y = x - u > 0):   F(y) = 1 - (1 + xi y / sigma)^(-1/xi),  xi != 0
                                  F(y) = 1 - exp(-y / sigma),             xi -> 0

PWM estimator (Hosking & Wallis 1987); with a_s = E[Y (1-F)^s]: a0 = sigma/(1-xi),
a1 = sigma/[2(2-xi)], so with r = a0/a1:  xi = (r-4)/(r-2),  sigma = a0 (1-xi).
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def gpd_cdf(y: np.ndarray, xi: float, sigma: float) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if abs(xi) < 1e-6:
        return 1.0 - np.exp(-y / sigma)
    z = np.maximum(1.0 + xi * y / sigma, 0.0)
    return 1.0 - z ** (-1.0 / xi)


def gpd_quantile(p: np.ndarray, xi: float, sigma: float) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0 - 1e-12)
    if abs(xi) < 1e-6:
        return -sigma * np.log(1.0 - p)
    return (sigma / xi) * ((1.0 - p) ** (-xi) - 1.0)


def gpd_rvs(n: int, xi: float, sigma: float, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    return gpd_quantile(rng.random(n), xi, sigma)


def gpd_fit_pwm(excess: np.ndarray, xi_bounds: Tuple[float, float] = (-0.45, 0.45)) -> Tuple[float, float]:
    """Fit GPD parameters (xi, sigma) to positive threshold excesses by PWM."""
    y = np.sort(np.asarray(excess, dtype=float))
    n = y.size
    if n < 10:
        return 0.0, max(float(y.mean()) if n else 1.0, 1e-6)
    j = np.arange(1, n + 1)
    p = (j - 0.35) / n
    a0 = y.mean()
    a1 = np.mean((1.0 - p) * y)                  # estimates E[Y (1-F(Y))]
    r = a0 / a1 if abs(a1) > 1e-9 else 4.0       # a0/a1 = 2(2-xi)/(1-xi)
    xi = (r - 4.0) / (r - 2.0) if abs(r - 2.0) > 1e-6 else 0.0
    xi = float(np.clip(xi, *xi_bounds))
    sigma = a0 * (1.0 - xi)                       # a0 = sigma/(1-xi)
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = max(float(a0), 1e-6)
    return xi, float(sigma)


class GPDTailModel:
    """Peaks-over-threshold GPD fit to a 1-D sample (upper tail).

    Attributes after :meth:`fit`: ``u`` (threshold), ``rate`` = P(X > u),
    ``xi``, ``sigma``.  The unconditional exceedance probability is
    ``P(X > z) = rate * (1 + xi (z-u)/sigma)^(-1/xi)`` for ``z > u``.
    """

    def __init__(self, q_tail: float = 0.90) -> None:
        self.q_tail = q_tail
        self.u = None
        self.rate = None
        self.xi = None
        self.sigma = None

    def fit(self, x: np.ndarray) -> "GPDTailModel":
        x = np.asarray(x, dtype=float).ravel()
        self.u = float(np.quantile(x, self.q_tail))
        self.rate = float(np.mean(x > self.u))
        self.xi, self.sigma = gpd_fit_pwm(x[x > self.u] - self.u)
        return self

    def exceedance_prob(self, z: np.ndarray) -> np.ndarray:
        """P(X > z) for z in the tail (z >= u); below u falls back to the rate."""
        z = np.asarray(z, dtype=float)
        tail = self.rate * (1.0 - gpd_cdf(np.maximum(z - self.u, 0.0), self.xi, self.sigma))
        return np.where(z > self.u, tail, self.rate)

    def return_level(self, exceed_prob: float) -> float:
        """Level z with unconditional exceedance probability ``exceed_prob`` (< rate)."""
        if exceed_prob >= self.rate:
            return self.u
        p_tail = 1.0 - exceed_prob / self.rate
        return float(self.u + gpd_quantile(p_tail, self.xi, self.sigma))
