# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Physically motivated synthetic S2S forecast generator (pure NumPy).

Why synthetic?  Real reanalysis (ERA5) and dynamical S2S output (NASA GEOS-S2S,
NCEP CFSv2, SubX) are downloads of many gigabytes, too large for a demo that anyone
can rerun in minutes.  This module makes a *controlled* stand-in with the kinds of
error that dynamical models typically show, so every run of the benchmark gives the
same numbers.  The loader for real data, :mod:`s2s_bc.data.real`, returns the **same
array layout**.

Generative model (all fields on a periodic H x W grid, weekly time step)
------------------------------------------------------------------------
truth(t)   = seasonal(woy, lat) + trend*t + enso(t)*P_enso + weather(t)
anomaly(t) = truth(t) - climatology(week-of-year)          # seasonal cycle removed

The climatology is the mean and two harmonics of the year, fitted at every grid point to the
weeks before the test period only.  So no test week shapes the anomalies.

For an initialization t0 and lead l (valid time tv = t0 + l) the *dynamical model*
ensemble is a corrupted view of the true anomaly a = anomaly(tv):

    g        = damp_base - damp_per_lead*l - damp_enso*|enso(tv)|     # amplitude/conditional bias
    a_damp   = clip(g, 0.05, 1) * a
    a_comp   = a_damp - tail_compress * sign * relu(|a_damp| - tau)   # extreme tail compression
    mu       = a_comp + bias(l, y, x) + common(l)                     # additive + common-mode error
    member   = mu + eps,  eps ~ N(0, spread(l)^2 . C_spatial)

`common(l)` is shared by all members and grows with lead: it decorrelates the
ensemble mean from truth (so ACC decays) and, being absent from the member spread,
makes the raw ensemble under-dispersed -- the classic S2S calibration problem.
The damping also depends on the strength of ENSO, which a model of the whole field could
infer but a correction of single grid points cannot.  With the default settings this effect
is too small to show in the scores.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from ..config import SyntheticConfig


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _spectral_gaussian_filter(shape: Tuple[int, int], length: float) -> np.ndarray:
    """Spectral weights for an isotropic Gaussian smoother on a periodic grid."""
    H, W = shape
    ky = np.fft.fftfreq(H)[:, None]
    kx = np.fft.fftfreq(W)[None, :]
    k2 = ky ** 2 + kx ** 2
    return np.exp(-0.5 * (2.0 * np.pi * length) ** 2 * k2)


def _smooth_white(white: np.ndarray, filt: np.ndarray) -> np.ndarray:
    """Apply a spectral filter over the trailing two (spatial) axes and scale to unit variance."""
    F = np.fft.fft2(white, axes=(-2, -1))
    out = np.fft.ifft2(F * filt, axes=(-2, -1)).real
    std = out.std(axis=(-2, -1), keepdims=True)
    return out / (std + 1e-9)


def _seasonal_cycle(field: np.ndarray, n_past: int) -> np.ndarray:
    """Mean and two harmonics of the year at every grid point, fitted to the first `n_past` weeks."""
    phase = 2.0 * np.pi * np.arange(field.shape[0]) / 52.0
    waves = np.stack([np.ones_like(phase), np.cos(phase), np.sin(phase),
                      np.cos(2.0 * phase), np.sin(2.0 * phase)], axis=1)
    coef = np.linalg.lstsq(waves[:n_past], field[:n_past].reshape(n_past, -1), rcond=None)[0]
    return (waves @ coef).reshape(field.shape)


@dataclass
class SyntheticDataset:
    """Container with the canonical (N, M, T, H, W) / (N, T, H, W) anomaly arrays."""
    fc: np.ndarray          # (N, M, T, H, W) forecast ensemble anomalies
    truth: np.ndarray       # (N, T, H, W)   verifying-truth anomalies
    leads: np.ndarray       # (T,) lead times in weeks
    enso_valid: np.ndarray  # (N, T) ENSO index at the valid time (diagnostic)
    init_week: np.ndarray   # (N,) initialization week index (for temporal splitting)
    clim_std: np.ndarray    # (H, W) standard deviation of the anomalies (for information)
    meta: Dict

    @property
    def shape(self) -> Dict[str, int]:
        N, M, T, H, W = self.fc.shape
        return {"N": N, "M": M, "T": T, "H": H, "W": W}

    def ens_mean(self) -> np.ndarray:
        """(N, T, H, W) ensemble-mean anomaly."""
        return self.fc.mean(axis=1)

    def ens_std(self) -> np.ndarray:
        """(N, T, H, W) ensemble standard deviation (spread)."""
        return self.fc.std(axis=1, ddof=1)


def generate_s2s_dataset(cfg: SyntheticConfig | None = None) -> SyntheticDataset:
    """Generate a full synthetic S2S hindcast dataset.

    Returns
    -------
    SyntheticDataset
        Forecast ensemble and verifying truth, both as seasonal anomalies.
    """
    cfg = cfg or SyntheticConfig()
    rng = np.random.default_rng(cfg.seed)
    H, W, nT = cfg.H, cfg.W, cfg.n_weeks
    leads = np.asarray(cfg.leads, dtype=int)
    T = leads.size
    filt = _spectral_gaussian_filter((H, W), cfg.spatial_length)

    # ---- latitude-weighted seasonal cycle + trend -------------------------- #
    lat = np.linspace(-1.0, 1.0, H)[:, None]                      # latitude, scaled to -1 ... 1
    woy = np.arange(nT) % 52
    season_phase = 2.0 * np.pi * woy / 52.0
    seasonal = cfg.seasonal_amp * np.abs(lat) * np.cos(season_phase)[None, None, :]
    seasonal = np.transpose(seasonal, (2, 0, 1))                  # -> (nT, H, 1) broadcast over W
    seasonal = np.broadcast_to(seasonal, (nT, H, W))
    trend = (cfg.trend_per_decade / 10.0 / 52.0) * np.arange(nT)  # K per week
    trend = trend[:, None, None]

    # ---- ENSO-like index (AR1) projected onto a smooth dipole pattern ------ #
    enso = np.zeros(nT)
    innov = rng.standard_normal(nT)
    for t in range(1, nT):
        enso[t] = cfg.enso_phi * enso[t - 1] + np.sqrt(1 - cfg.enso_phi ** 2) * innov[t]
    yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing="ij")
    p_enso = np.sin(1.5 * np.pi * xx) * np.exp(-(yy ** 2) / 0.6)  # zonal dipole, equator-focused
    p_enso /= np.abs(p_enso).max()
    enso_field = enso[:, None, None] * p_enso[None] * cfg.enso_amp

    # ---- synoptic "weather" : AR(1) in time, spatially correlated ---------- #
    weather = np.zeros((nT, H, W))
    w_innov = _smooth_white(rng.standard_normal((nT, H, W)), filt)
    for t in range(1, nT):
        weather[t] = cfg.weather_phi * weather[t - 1] + np.sqrt(1 - cfg.weather_phi ** 2) * w_innov[t]
    weather *= cfg.weather_amp

    truth_full = seasonal + trend + enso_field + weather          # (nT, H, W)

    # ---- initializations; the test period begins with the first week it verifies ---- #
    max_lead = int(leads.max())
    init_weeks = np.arange(cfg.warmup, nT - max_lead, cfg.init_stride)
    N = init_weeks.size
    first_test_week = init_weeks[int(round(cfg.train_frac * N))] + int(leads.min())

    # ---- climatology (mean + two harmonics, earlier weeks only) -> anomalies ---- #
    anom_full = truth_full - _seasonal_cycle(truth_full, first_test_week)
    clim_std = anom_full.std(axis=0)                              # (H, W)

    # ---- additive, lead-dependent systematic bias pattern ------------------ #
    bias_pattern = _smooth_white(rng.standard_normal((1, H, W)), filt)[0]
    bias_pattern = bias_pattern / (np.abs(bias_pattern).max() + 1e-9)
    # add a coherent large-scale (hemispheric) component
    bias_pattern = 0.6 * bias_pattern + 0.4 * np.tanh(2.0 * lat)

    # ---- forecasts for every initialization and lead ------------------------ #
    fc = np.empty((N, cfg.n_members, T, H, W), dtype=np.float32)
    truth = np.empty((N, T, H, W), dtype=np.float32)
    enso_valid = np.empty((N, T), dtype=np.float32)

    for j, l in enumerate(leads):
        tv = init_weeks + l                                       # (N,) valid-time indices
        a = anom_full[tv]                                         # (N, H, W) true anomaly
        e = enso[tv]                                              # (N,) ENSO at valid time
        # amplitude / conditional bias (state dependent)
        g = cfg.damp_base - cfg.damp_per_lead * l - cfg.damp_enso * np.abs(e)
        g = np.clip(g, 0.05, 1.0)[:, None, None]
        a_damp = g * a
        # extreme tail compression
        excess = np.maximum(np.abs(a_damp) - cfg.tail_threshold, 0.0)
        a_comp = a_damp - cfg.tail_compress * np.sign(a_damp) * excess
        # additive bias growing with lead
        mu = a_comp + (cfg.bias_amp * (l / max_lead)) * bias_pattern[None]
        # common-mode model error shared by all members: decorrelates the ensemble
        # mean from truth so ACC decays realistically, and (being unrepresented in
        # the member spread) is the dominant source of the ensemble's under-dispersion
        common = _smooth_white(rng.standard_normal((N, H, W)), filt) * (
            cfg.common0 + cfg.common_growth * l)
        mu = mu + common
        # under-dispersed, spatially correlated member spread
        spread_std = cfg.underdispersion * (cfg.spread0 + cfg.spread_growth * l)
        eps = _smooth_white(
            rng.standard_normal((cfg.n_members, N, H, W)), filt) * spread_std
        fc[:, :, j, :, :] = np.transpose(mu[None] + eps, (1, 0, 2, 3)).astype(np.float32)
        truth[:, j, :, :] = a.astype(np.float32)
        enso_valid[:, j] = e.astype(np.float32)

    meta = {
        "config": cfg.__dict__.copy(),
        "description": "Synthetic S2S ensemble (anomaly space); see s2s_bc.data.synthetic.",
        "units": "K (temperature anomaly)",
        "climatology_weeks": int(first_test_week),                # the climatology ends before this week
    }
    return SyntheticDataset(
        fc=fc, truth=truth, leads=leads, enso_valid=enso_valid,
        init_week=init_weeks.astype(int), clim_std=clim_std.astype(np.float32), meta=meta,
    )


def _split(ds: SyntheticDataset, idx: np.ndarray, frac: float) -> Tuple[np.ndarray, np.ndarray]:
    """Cut `idx` in time order.  Early cases that verify in a week of the late part are left out."""
    idx = idx[np.argsort(ds.init_week[idx])]
    late = idx[int(round(frac * idx.size)):]
    if not late.size:
        raise ValueError(f"{idx.size} cases are too few to split")
    last_verified = ds.init_week[idx] + int(np.max(ds.leads))
    first_verified = ds.init_week[late[0]] + int(np.min(ds.leads))
    return idx[last_verified < first_verified], late


def temporal_split(ds: SyntheticDataset, train_frac: float = 0.70
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """Chronological train/test split; no week is verified in both parts.

    Use the `train_frac` of the SyntheticConfig: the climatology of the synthetic data ends there too.
    """
    return _split(ds, np.arange(ds.fc.shape[0]), train_frac)


def validation_split(ds: SyntheticDataset, train_idx: np.ndarray, fit_frac: float = 0.85
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """Set the last training cases aside to choose the training epoch; returns (fit, validation)."""
    return _split(ds, train_idx, fit_frac)
