# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Central configuration dataclasses.

Array conventions used throughout the package (anomaly space, climatology removed):

    forecast ensemble : (N, M, T, H, W)   float32
    truth             : (N,    T, H, W)   float32

where
    N = number of forecast cases (initialization dates)
    M = ensemble members
    T = lead times (forecast weeks 1..T)
    H, W = latitude / longitude grid points

All verification is performed on anomalies (seasonal climatology removed), which is
standard practice in S2S skill assessment: RMSE and CRPS are shift-invariant, and ACC
is by definition an anomaly correlation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class SyntheticConfig:
    """Parameters of the physically motivated synthetic S2S generator.

    The generator injects four kinds of error that dynamical models typically show and
    that post-processing is meant to remove:

      1. additive, lead-dependent spatial bias              (`bias_amp`, grows with lead)
      2. conditional / amplitude bias  -- anomaly damping    (`damp_*`, state-dependent)
      3. extreme mis-calibration -- tail compression         (`tail_compress`)
      4. ensemble under-dispersion                           (`underdispersion`, `common_*`)

    The damping also depends on the strength of ENSO (El Nino), which a correction of
    single grid points cannot see and a model of the whole field could.  With the
    default settings this effect is too small to show in the scores.
    """
    H: int = 16
    W: int = 16
    n_weeks: int = 624            # ~12 years of weekly steps
    warmup: int = 104             # weeks discarded before sampling initializations
    leads: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 5, 6])
    n_members: int = 16
    init_stride: int = 1          # sample an initialization every `init_stride` weeks
    train_frac: float = 0.70      # first part of the cases; the climatology uses only the weeks before the rest

    # --- climate signal ---
    seasonal_amp: float = 6.0     # K, amplitude of seasonal cycle (latitude weighted)
    trend_per_decade: float = 0.5 # K/decade warming, retained in anomalies
    enso_phi: float = 0.92        # AR(1) coefficient of the ENSO-like index (weekly)
    enso_amp: float = 2.0         # K, projection amplitude of ENSO pattern
    weather_amp: float = 2.5      # K, synoptic noise amplitude (climatological anomaly scale)
    weather_phi: float = 0.4      # weekly persistence of synoptic noise
    spatial_length: float = 2.2   # spatial correlation length (grid points)

    # --- model error structure (what post-processing must correct) ---
    bias_amp: float = 1.4         # K, scale of the additive bias at the longest lead
    damp_base: float = 0.92       # share of the anomaly kept at lead 0, neutral ENSO
    damp_per_lead: float = 0.05   # extra damping per lead week
    damp_enso: float = 0.10       # extra damping per unit |ENSO| (state-dependent!)
    tail_compress: float = 0.45   # fraction of supra-threshold anomaly removed
    tail_threshold: float = 1.3   # K, anomaly magnitude above which compression starts
    common0: float = 0.45         # common-mode (model) error std at lead 0
    common_growth: float = 0.34   # growth/lead of common-mode error -> drives ACC decay
    spread0: float = 0.60         # ensemble member spread std at lead 0
    spread_growth: float = 0.17   # growth/lead of member spread
    underdispersion: float = 0.85 # global multiplier on member spread (<1 => extra under-dispersion)

    seed: int = 20260616


@dataclass
class ModelConfig:
    """Space-Time Transformer bias-corrector hyper-parameters."""
    patch: int = 4                # spatial patch size (H,W must be divisible by patch)
    d_model: int = 64
    n_heads: int = 4
    depth: int = 2
    mlp_ratio: float = 2.0
    dropout: float = 0.0          # not used: neither version of the model has dropout
    seed: int = 7


@dataclass
class TrainConfig:
    """Optimization / loss configuration."""
    epochs: int = 24
    batch_cases: int = 32         # forecast cases per minibatch
    lr: float = 2.0e-3
    weight_decay: float = 1.0e-4
    grad_clip: float = 2.0
    tail_weight: float = 0.0      # extra weight of extreme grid points in the loss (0 = off)
    mse_weight: float = 0.3       # weight of the MSE term (meant to protect the RMSE)
    tail_quantile: float = 0.90   # anomaly quantile defining "extreme" for the loss
    seed: int = 1234
