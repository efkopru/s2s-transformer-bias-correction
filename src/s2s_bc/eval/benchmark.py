# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""End-to-end benchmarking harness: fit baselines, train the transformer, score everything.

Produces a single nested results dict (JSON-serialisable) consumed by the notebook, the
figure generator and the GitHub Pages results page.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from ..baselines import MeanVarDebias, QuantileMapping, GPDTailModel
from ..config import ModelConfig, TrainConfig
from ..metrics import (crps_ensemble, crps_skill_score, climatological_crps, rmse,
                       anomaly_correlation, spread_error_ratio, exceedance_probability,
                       brier_skill_score, reliability_curve, rank_histogram)
from ..models import SpaceTimeTransformer
from .trainer import Trainer


def _agg_scores(fc, truth, c_raw, c_clim, thresholds, truth_train):
    em = fc.mean(1)
    c = crps_ensemble(fc, truth, member_axis=1)
    _, _, ratio = spread_error_ratio(fc, truth, member_axis=1)
    out = dict(
        RMSE=float(rmse(em, truth)),
        ACC=float(anomaly_correlation(em, truth, axis=(0, 1, 2, 3))),
        CRPS=float(c.mean()),
        CRPSS_raw=float(crps_skill_score(c, c_raw)),
        CRPSS_clim=float(crps_skill_score(c, c_clim)),
        spread_err=float(ratio),
    )
    for q, t in thresholds.items():
        ob = (truth > t[None]).astype(float)
        p = exceedance_probability(fc, t[None], member_axis=1)
        out[f"BSS_q{q}"] = float(brier_skill_score(p, ob))
    return out


def _per_lead(fc, truth, leads, c_raw_lead):
    out = dict(RMSE=[], ACC=[], CRPS=[], CRPSS=[], spread_err=[])
    for j in range(len(leads)):
        em = fc[:, :, j].mean(1)
        out["RMSE"].append(float(rmse(em, truth[:, j])))
        out["ACC"].append(float(anomaly_correlation(em, truth[:, j], axis=(0, 1, 2))))
        c = crps_ensemble(fc[:, :, j], truth[:, j], member_axis=1)
        out["CRPS"].append(float(c.mean()))
        out["CRPSS"].append(float(crps_skill_score(c, c_raw_lead[j])))
        out["spread_err"].append(float(spread_error_ratio(fc[:, :, j], truth[:, j], member_axis=1)[2]))
    return out


def run_benchmark(ds, train_idx, test_idx, model_cfg: ModelConfig = None,
                  train_cfg: TrainConfig = None, verbose=True,
                  model=None, history=None) -> Dict:
    fc_tr, ob_tr = ds.fc[train_idx], ds.truth[train_idx]
    fc_te, ob_te = ds.fc[test_idx], ds.truth[test_idx]
    leads = list(map(int, ds.leads))

    # references
    c_raw = crps_ensemble(fc_te, ob_te, member_axis=1)
    c_clim = climatological_crps(ob_te, sample_axis=0)[None]      # broadcast over cases
    c_clim = np.broadcast_to(c_clim, c_raw.shape)
    c_raw_lead = [crps_ensemble(fc_te[:, :, j], ob_te[:, j], member_axis=1) for j in range(len(leads))]
    thresholds = {q: np.quantile(ob_tr, q / 100.0, axis=0) for q in (90, 95, 98)}

    # baselines
    mv = MeanVarDebias().fit(fc_tr, ob_tr)
    qm = QuantileMapping().fit(fc_tr, ob_tr)
    corr = {"RAW": fc_te, "MeanVarDebias": mv.transform(fc_te), "QuantileMapping": qm.transform(fc_te)}

    # transformer (train here, or use a supplied pre-trained / checkpointed model)
    if model is None:
        model = SpaceTimeTransformer(ds.fc.shape[2:], model_cfg or ModelConfig())
        history = Trainer(model, train_cfg or TrainConfig()).fit(fc_tr, ob_tr, fc_te, ob_te, verbose=verbose)
    corr["Transformer"] = model.correct_ensemble(fc_te)

    methods = ["RAW", "MeanVarDebias", "QuantileMapping", "Transformer"]
    aggregate = {m: _agg_scores(corr[m], ob_te, c_raw, c_clim, thresholds, ob_tr) for m in methods}
    per_lead = {m: _per_lead(corr[m], ob_te, leads, c_raw_lead) for m in methods}

    # reliability (q90 heatwave event) + rank histograms
    t90 = thresholds[90]
    ob90 = (ob_te > t90[None]).astype(float)
    reliability = {}
    for m in methods:
        p = exceedance_probability(corr[m], t90[None], member_axis=1)
        fcb, obf, cnt = reliability_curve(p, ob90, 10)
        reliability[m] = dict(fc=_nan_list(fcb), obs=_nan_list(obf), count=[int(x) for x in cnt])
    rank_hist = {m: [int(x) for x in rank_histogram(corr[m], ob_te, member_axis=1)]
                 for m in ("RAW", "Transformer")}

    # GPD tail diagnostics (pooled observed tail)
    g = GPDTailModel(0.90).fit(ob_tr.ravel())
    periods = [2, 5, 10, 20, 50]
    gpd = dict(u=g.u, xi=g.xi, sigma=g.sigma, rate=g.rate,
               return_periods=periods,
               return_levels=[g.return_level(1.0 / (p * len(leads))) for p in periods])

    return dict(
        methods=methods,
        leads=leads,
        shapes={k: int(v) for k, v in ds.shape.items()},
        aggregate=aggregate,
        per_lead=per_lead,
        reliability=reliability,
        rank_hist=rank_hist,
        extreme_bss={"q": [90, 95, 98],
                     **{m: [aggregate[m][f"BSS_q{q}"] for q in (90, 95, 98)] for m in methods}},
        gpd=gpd,
        training=history,
        n_params=model.n_params(),
        _arrays=dict(corr=corr, truth=ob_te, train_truth=ob_tr, thresholds=thresholds, model=model),
    )


def _nan_list(a):
    return [None if (x is None or np.isnan(x)) else float(x) for x in a]
