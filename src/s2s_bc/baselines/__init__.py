# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Simple post-processing baselines + a tail model from extreme-value theory (EVT).

    MeanVarDebias    additive bias removal + ensemble spread inflation (per grid point, lead)
    QuantileMapping  empirical quantile mapping / EQM (per grid point, lead)
    LinearRegression one straight line and one spread factor per lead
    GPDTailModel     peaks-over-threshold Generalized Pareto fit; describes the tail of the truth,
                     corrects no forecast

The correctors expose ``fit(fc_train, truth_train)`` / ``transform(fc) -> corrected_ensemble``
with the canonical (N, M, T, H, W) / (N, T, H, W) array layout.
"""
from .debias import MeanVarDebias
from .quantile_mapping import QuantileMapping
from .linear import LinearRegression
from .evt import GPDTailModel, gpd_fit_pwm, gpd_cdf, gpd_quantile, gpd_rvs

__all__ = [
    "MeanVarDebias",
    "QuantileMapping",
    "LinearRegression",
    "GPDTailModel",
    "gpd_fit_pwm",
    "gpd_cdf",
    "gpd_quantile",
    "gpd_rvs",
]
