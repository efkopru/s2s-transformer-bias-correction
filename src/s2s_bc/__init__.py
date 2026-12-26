# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""s2s_bc — Transformer-based bias correction & extreme-event calibration for S2S forecasts.

Subpackages
-----------
data         : synthetic S2S ensemble generator + real reanalysis loaders (ERA5 / WeatherBench2 / SubX)
metrics      : deterministic & probabilistic verification (RMSE, ACC, CRPS, CRPSS, Brier, reliability)
baselines    : classical post-processing (mean/variance debias, empirical quantile mapping, EVT tails)
autograd     : minimal reverse-mode tensor autograd (pure NumPy) used by the reference model
models       : Space-Time Transformer bias-corrector (NumPy reference + PyTorch production parity)
calibration  : extreme-aware training losses & spread calibration
eval         : end-to-end benchmarking harness
"""

__version__ = "0.1.0"
