# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Tests for classical post-processing baselines and the GPD tail model.

Runs under pytest or directly: ``python tests/test_baselines.py``.
"""
import numpy as np

from s2s_bc.data import generate_s2s_dataset, temporal_split
from s2s_bc.config import SyntheticConfig
from s2s_bc.baselines import MeanVarDebias, QuantileMapping, GPDTailModel, gpd_fit_pwm, gpd_rvs
from s2s_bc.baselines.quantile_mapping import _qmap_1d
from s2s_bc.metrics import crps_ensemble, crps_skill_score, rmse, spread_error_ratio


def _small():
    cfg = SyntheticConfig(n_weeks=312, warmup=52)   # smaller + faster for CI
    ds = generate_s2s_dataset(cfg)
    tr, te = temporal_split(ds, 0.7)
    return ds.fc[tr], ds.truth[tr], ds.fc[te], ds.truth[te]


def test_gpd_pwm_recovery():
    rng = np.random.default_rng(0)
    for xi_t, sg_t in [(0.0, 1.0), (0.2, 1.5), (-0.2, 2.0)]:
        xi, sg = gpd_fit_pwm(gpd_rvs(60000, xi_t, sg_t, rng))
        assert abs(xi - xi_t) < 0.05 and abs(sg - sg_t) < 0.1


def test_gpd_tail_model():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 2, 40000)
    g = GPDTailModel(0.90).fit(x)
    assert abs(float(g.exceedance_prob(np.array([g.u]))[0]) - g.rate) < 1e-6
    q90 = np.quantile(x, 0.90)
    assert abs(float(g.exceedance_prob(np.array([q90]))[0]) - 0.10) < 0.02
    rl = [g.return_level(p) for p in (0.1, 0.05, 0.02, 0.01)]
    assert all(rl[i] < rl[i + 1] for i in range(3))         # rarer => higher level


def test_quantile_mapping_monotone_and_extrapolates():
    fc_tr, ob_tr, fc_te, ob_te = _small()
    qm = QuantileMapping().fit(fc_tr, ob_tr)
    g = 50
    x = np.linspace(-8, 8, 40)
    y = _qmap_1d(x, qm.fc_q[g], qm.obs_q[g], qm.levels)
    assert np.all(np.diff(y) >= -1e-9)                       # monotone
    assert y[-1] > qm.obs_q[g][-1] - 1e-6                    # extrapolates past train max
    assert qm.transform(fc_te).shape == fc_te.shape


def test_meanvar_debias_reduces_spatial_bias_and_calibrates_spread():
    fc_tr, ob_tr, fc_te, ob_te = _small()
    mv = MeanVarDebias().fit(fc_tr, ob_tr)
    corr = mv.transform(fc_te)
    raw_b = (fc_te.mean(1) - ob_te).mean(axis=0)             # per-gridpoint bias field
    cor_b = (corr.mean(1) - ob_te).mean(axis=0)
    assert np.sqrt((cor_b ** 2).mean()) < np.sqrt((raw_b ** 2).mean())   # spatial bias reduced
    r_raw = spread_error_ratio(fc_te, ob_te, member_axis=1)[2]
    r_cor = spread_error_ratio(corr, ob_te, member_axis=1)[2]
    assert abs(r_cor - 1.0) < abs(r_raw - 1.0)               # spread better calibrated


def test_baselines_improve_crps():
    fc_tr, ob_tr, fc_te, ob_te = _small()
    c_raw = crps_ensemble(fc_te, ob_te, member_axis=1)
    mv = MeanVarDebias().fit(fc_tr, ob_tr).transform(fc_te)
    assert crps_skill_score(crps_ensemble(mv, ob_te, member_axis=1), c_raw) > 0.03
    qm = QuantileMapping().fit(fc_tr, ob_tr).transform(fc_te)
    assert rmse(qm.mean(1), ob_te) < rmse(fc_te.mean(1), ob_te)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn(); print("PASS", fn.__name__)
    print(f"\n{len(fns)} baseline tests passed.")
