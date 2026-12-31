# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Known-answer tests for the verification metrics.

Runs under pytest (CI) or directly: ``python tests/test_metrics.py``.
"""
import numpy as np

from s2s_bc.metrics import (
    rmse, anomaly_correlation, crps_ensemble, gaussian_crps, crps_skill_score,
    climatological_crps, exceedance_probability, brier_score, brier_skill_score, reliability_curve,
    rank_histogram, spread_error_ratio,
)
from s2s_bc.metrics.scores import _erf


def test_erf_known_values():
    assert abs(float(_erf(np.array(0.0)))) < 1e-7
    assert abs(float(_erf(np.array(1.0))) - 0.8427008) < 2e-5
    assert abs(float(_erf(np.array(10.0))) - 1.0) < 1e-7


def test_gaussian_crps_closed_form():
    # CRPS(N(0,1), 0) = 2*phi(0) - 1/sqrt(pi) = 0.2336950
    assert abs(float(gaussian_crps(0.0, 1.0, 0.0)) - 0.2336950) < 1e-6


def test_pairwise_sort_identity():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(13)
    brute = np.abs(x[:, None] - x[None, :]).sum()
    s = np.sort(x); M = x.size; m = np.arange(1, M + 1)
    assert abs(brute - 2 * np.sum((2 * m - M - 1) * s)) < 1e-10


def test_fair_crps_matches_analytic_gaussian():
    rng = np.random.default_rng(2)
    mu, sig, y, M, K = 0.4, 1.3, 0.9, 25, 40000
    ens = rng.normal(mu, sig, size=(K, M))
    cf = crps_ensemble(ens, np.full(K, y), member_axis=1, fair=True).mean()
    cb = crps_ensemble(ens, np.full(K, y), member_axis=1, fair=False).mean()
    assert abs(cf - float(gaussian_crps(mu, sig, y))) < 0.01
    assert cb > cf                       # biased estimator over-estimates CRPS


def test_rmse_acc_trivial():
    rng = np.random.default_rng(3)
    o = rng.standard_normal((40, 30))
    assert rmse(o, o) < 1e-12
    assert abs(anomaly_correlation(o, o, axis=(0, 1)) - 1) < 1e-9
    assert abs(anomaly_correlation(-o, o, axis=(0, 1)) + 1) < 1e-9


def _exchangeable(rng, T, M, s, spread_factor=1.0):
    """Truth and members as exchangeable draws around a shared signal mu."""
    mu = rng.normal(0, 2.5, T)
    truth = mu + rng.normal(0, s, T)
    members = mu[:, None] + rng.normal(0, s * spread_factor, (T, M))
    return members, truth


def test_spread_error_calibration():
    rng = np.random.default_rng(4)
    m, t = _exchangeable(rng, 20000, 20, 1.7, 1.0)
    _, _, ratio = spread_error_ratio(m, t, member_axis=1)
    assert abs(ratio - 1.0) < 0.04
    mu, tu = _exchangeable(rng, 20000, 20, 1.7, 0.5)
    assert spread_error_ratio(mu, tu, member_axis=1)[2] < 0.7      # under-dispersed
    mo, to = _exchangeable(rng, 20000, 20, 1.7, 1.8)
    assert spread_error_ratio(mo, to, member_axis=1)[2] > 1.3      # over-dispersed


def test_rank_histogram_shapes():
    rng = np.random.default_rng(5)
    m, t = _exchangeable(rng, 20000, 20, 1.7, 1.0)
    rh = rank_histogram(m, t, member_axis=1)
    assert rh.std() / rh.mean() < 0.06                            # flat => calibrated
    mu, tu = _exchangeable(rng, 20000, 20, 1.7, 0.5)
    rhu = rank_histogram(mu, tu, member_axis=1)
    assert rhu[0] + rhu[-1] > 3 * rhu[len(rhu) // 2]              # U => under-dispersed


def test_reliability_diagonal():
    rng = np.random.default_rng(6)
    m, t = _exchangeable(rng, 20000, 20, 1.7, 1.0)
    prob = exceedance_probability(m, 1.0, member_axis=1)
    obs_b = (t > 1.0).astype(float)
    fc_m, of, cnt = reliability_curve(prob, obs_b, 10)
    mask = cnt > 200
    assert np.nanmean(np.abs(fc_m[mask] - of[mask])) < 0.03
    assert brier_score(prob, obs_b) < obs_b.mean() * (1 - obs_b.mean())


def test_crpss_self_zero():
    rng = np.random.default_rng(7)
    ens = rng.normal(0, 1, (5000, 20))
    c = crps_ensemble(ens, np.zeros(5000), member_axis=1)
    assert abs(crps_skill_score(c, c)) < 1e-9


def test_climatological_crps_known_answers():
    # the forecast is the past: 0 and 2 at the first point, always 1 at the second
    past = np.array([[0.0, 1.0], [2.0, 1.0]])
    obs = np.array([[1.0, 1.0], [5.0, 4.0]])
    # |x - y| on average, minus half the mean distance of two different members (1 and 0)
    assert np.allclose(climatological_crps(past, obs), [[0.0, 0.0], [3.0, 3.0]])
    # a long normal record gives the CRPS of the normal distribution
    rng = np.random.default_rng(8)
    c = climatological_crps(rng.normal(0, 2, (20000, 1)), np.array([[0.0], [3.0]]))
    assert np.allclose(c[:, 0], gaussian_crps(0.0, 2.0, np.array([0.0, 3.0])), atol=0.03)


def test_brier_skill_known_answers():
    obs = np.array([1.0, 0.0, 0.0, 0.0])
    assert abs(brier_skill_score(obs, obs) - 1) < 1e-9                              # perfect
    assert abs(brier_skill_score(np.full(4, 0.25), obs)) < 1e-9                     # the share of events
    assert abs(brier_skill_score(np.array([0.5, 0, 0, 0]), obs) - 2 / 3) < 1e-9
    # against another reference: (0.5^2 / 4) / ((0.9^2 + 3 x 0.1^2) / 4)
    assert abs(brier_skill_score(np.array([0.5, 0, 0, 0]), obs, np.full(4, 0.1)) - (1 - 0.25 / 0.84)) < 1e-9


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn(); print("PASS", fn.__name__)
    print(f"\n{len(fns)} metric tests passed.")
