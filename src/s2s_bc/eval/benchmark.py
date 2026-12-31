# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""End-to-end benchmarking harness: fit baselines, train the transformer, score everything.

Produces one nested results dict for the figures and the results page.  The entry `_arrays` holds
fields for the figures and is not saved.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from ..baselines import MeanVarDebias, QuantileMapping, LinearRegression, GPDTailModel
from ..config import ModelConfig, TrainConfig
from ..data import validation_split
from ..metrics import (crps_ensemble, crps_skill_score, climatological_crps, rmse,
                       anomaly_correlation, spread_error_ratio, exceedance_probability,
                       brier_skill_score, reliability_curve, rank_histogram)
from ..models import SpaceTimeTransformer
from .trainer import Trainer

WEEKS_PER_YEAR = 52

# the names that figures, tables and pages use
NAMES = {"RAW": "Raw forecast", "MeanVarDebias": "Mean/variance debiasing",
         "QuantileMapping": "Quantile mapping", "LinearRegression": "Linear regression per week",
         "Transformer": "Space-Time Transformer"}


def _agg_scores(fc, truth, c_raw, c_clim, thresholds):
    """Scores over all six lead weeks.  The ACC is the mean of the weekly values.

    Pooled over the weeks, the ACC would rise when a correction only shrinks the weak late weeks.
    """
    em = fc.mean(1)
    c = crps_ensemble(fc, truth, member_axis=1)
    _, _, ratio = spread_error_ratio(fc, truth, member_axis=1)
    out = dict(
        RMSE=float(rmse(em, truth)),
        ACC=float(anomaly_correlation(em, truth, axis=(0, 2, 3)).mean()),
        CRPS=float(c.mean()),
        CRPSS_raw=float(crps_skill_score(c, c_raw)),
        CRPSS_clim=float(crps_skill_score(c, c_clim)),
        spread_err=float(ratio),
    )
    for q, t in thresholds.items():
        ob = (truth > t[None]).astype(float)
        p = exceedance_probability(fc, t[None], member_axis=1)
        chance = np.full_like(ob, 1.0 - q / 100.0)                # share of such events in the training cases
        out[f"BSS_q{q}"] = float(brier_skill_score(p, ob, chance))
    return out


def _per_lead(fc, truth, leads, c_raw, c_clim):
    out = dict(RMSE=[], ACC=[], CRPS=[], CRPSS=[], CRPSS_clim=[], spread_err=[])
    for j in range(len(leads)):
        em = fc[:, :, j].mean(1)
        out["RMSE"].append(float(rmse(em, truth[:, j])))
        out["ACC"].append(float(anomaly_correlation(em, truth[:, j], axis=(0, 1, 2))))
        c = crps_ensemble(fc[:, :, j], truth[:, j], member_axis=1)
        out["CRPS"].append(float(c.mean()))
        out["CRPSS"].append(float(crps_skill_score(c, c_raw[:, j])))
        out["CRPSS_clim"].append(float(crps_skill_score(c, c_clim[:, j])))
        out["spread_err"].append(float(spread_error_ratio(fc[:, :, j], truth[:, j], member_axis=1)[2]))
    return out


def run_benchmark(ds, train_idx, test_idx, model_cfg: ModelConfig = None,
                  train_cfg: TrainConfig = None, verbose=True) -> Dict:
    """Score every method on the test cases, which no fit and no choice of epoch has seen.

    The baselines are fitted on all training cases.  The transformer is trained on the earlier
    part of them; the last part chooses the epoch.
    """
    fc_tr, ob_tr = ds.fc[train_idx], ds.truth[train_idx]
    fc_te, ob_te = ds.fc[test_idx], ds.truth[test_idx]
    leads = list(map(int, ds.leads))

    # references
    c_raw = crps_ensemble(fc_te, ob_te, member_axis=1)
    c_clim = climatological_crps(ob_tr, ob_te)                    # the training cases are the climatology
    thresholds = {q: np.quantile(ob_tr, q / 100.0, axis=0) for q in (90, 95, 98)}

    # baselines
    mv = MeanVarDebias().fit(fc_tr, ob_tr)
    qm = QuantileMapping().fit(fc_tr, ob_tr)
    lr = LinearRegression().fit(fc_tr, ob_tr)
    corr = {"RAW": fc_te, "MeanVarDebias": mv.transform(fc_te),
            "QuantileMapping": qm.transform(fc_te), "LinearRegression": lr.transform(fc_te)}

    # transformer
    fit_idx, val_idx = validation_split(ds, train_idx)
    model = SpaceTimeTransformer(ds.fc.shape[2:], model_cfg or ModelConfig())
    history = Trainer(model, train_cfg or TrainConfig()).fit(
        ds.fc[fit_idx], ds.truth[fit_idx], ds.fc[val_idx], ds.truth[val_idx], verbose=verbose)
    corr["Transformer"] = model.correct_ensemble(fc_te)

    methods = list(corr)
    aggregate = {m: _agg_scores(corr[m], ob_te, c_raw, c_clim, thresholds) for m in methods}
    per_lead = {m: _per_lead(corr[m], ob_te, leads, c_raw, c_clim) for m in methods}

    # reliability (anomaly above the 90th percentile) + rank histograms
    t90 = thresholds[90]
    ob90 = (ob_te > t90[None]).astype(float)
    reliability = {}
    for m in methods:
        p = exceedance_probability(corr[m], t90[None], member_axis=1)
        fcb, obf, cnt = reliability_curve(p, ob90, 10)
        reliability[m] = dict(fc=_nan_list(fcb), obs=_nan_list(obf), count=[int(x) for x in cnt])
    rank_hist = {m: [int(x) for x in rank_histogram(corr[m], ob_te, member_axis=1)] for m in methods}

    # return levels at one grid point, estimated from the training cases (GPD fit, one value per week)
    g = GPDTailModel(0.90).fit(ob_tr.ravel())
    periods = [2, 5, 10, 20, 50]
    gpd = dict(u=g.u, xi=g.xi, sigma=g.sigma, rate=g.rate,
               return_periods=periods,
               return_levels=[g.return_level(1.0 / (p * WEEKS_PER_YEAR)) for p in periods])

    return dict(
        methods=methods,
        names=NAMES,
        leads=leads,
        shapes={k: int(v) for k, v in ds.shape.items()},
        cases=dict(train=len(train_idx), fit=len(fit_idx), validation=len(val_idx), test=len(test_idx)),
        aggregate=aggregate,
        per_lead=per_lead,
        reliability=reliability,
        rank_hist=rank_hist,
        extreme_bss={"q": [90, 95, 98],
                     **{m: [aggregate[m][f"BSS_q{q}"] for q in (90, 95, 98)] for m in methods}},
        gpd=gpd,
        training=history,
        n_params=model.n_params(),
        _arrays=dict(corr=corr, truth=ob_te),
    )


def _nan_list(a):
    return [None if (x is None or np.isnan(x)) else float(x) for x in a]
