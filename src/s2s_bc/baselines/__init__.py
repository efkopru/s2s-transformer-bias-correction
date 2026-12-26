# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Classical (non-learned) post-processing baselines + EVT tail modelling.

    MeanVarDebias    additive bias removal + ensemble spread inflation (per gridpoint, lead)
    QuantileMapping  empirical quantile mapping / EQM (per gridpoint, lead)
    GPDTailModel     peaks-over-threshold Generalised-Pareto tail model (extremes diagnostics)

The correctors expose ``fit(fc_train, truth_train)`` / ``transform(fc) -> corrected_ensemble``
with the canonical (N, M, T, H, W) / (N, T, H, W) array layout.
"""
from .debias import MeanVarDebias
from .quantile_mapping import QuantileMapping
from .evt import GPDTailModel, gpd_fit_pwm, gpd_cdf, gpd_quantile, gpd_rvs

__all__ = [
    "MeanVarDebias",
    "QuantileMapping",
    "GPDTailModel",
    "gpd_fit_pwm",
    "gpd_cdf",
    "gpd_quantile",
    "gpd_rvs",
]
