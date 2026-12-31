# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""s2s_bc — Transformer-based bias correction and calibration for S2S forecasts.

Subpackages
-----------
data         : synthetic S2S ensemble generator + a loader for real forecasts and ERA5 (weeks 1 and 2)
metrics      : deterministic & probabilistic verification (RMSE, ACC, CRPS, CRPSS, Brier, reliability)
baselines    : classical post-processing (mean/variance debias, quantile mapping, linear regression) and a
               Generalized Pareto fit of the tail
autograd     : minimal reverse-mode tensor autograd (pure NumPy) used by the reference model
models       : Space-Time Transformer bias-corrector (NumPy, and the same model in PyTorch)
calibration  : the training loss (CRPS + MSE)
eval         : end-to-end benchmarking harness
"""

__version__ = "0.1.0"
