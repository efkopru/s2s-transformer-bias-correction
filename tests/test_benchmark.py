# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Tests for the case split and the benchmark: what may see which cases, and what the figures show.

Runs under pytest or directly: ``python tests/test_benchmark.py``.
"""
import numpy as np

from s2s_bc.baselines import GPDTailModel, LinearRegression
from s2s_bc.config import ModelConfig, SyntheticConfig, TrainConfig
from s2s_bc.data import generate_s2s_dataset, synthetic, temporal_split, validation_split
from s2s_bc.eval import benchmark
from s2s_bc.eval.figures import extreme_case
from s2s_bc.metrics import crps_ensemble, spread_error_ratio


def _small():
    return generate_s2s_dataset(SyntheticConfig(n_weeks=312, warmup=52))


def _verified_weeks(ds, idx):
    return set((ds.init_week[idx][:, None] + ds.leads[None]).ravel())


def test_no_week_is_verified_in_two_parts():
    ds = _small()
    train, test = temporal_split(ds, 0.7)
    fit, val = validation_split(ds, train)
    for early, late in ((train, test), (fit, val)):
        assert early.size and late.size
        assert not _verified_weeks(ds, early) & _verified_weeks(ds, late)
        assert ds.init_week[early].max() < ds.init_week[late].min()
    assert set(fit) | set(val) <= set(train)


def test_the_climatology_uses_no_test_week():
    cfg = SyntheticConfig(n_weeks=312, warmup=52)
    ds = _small()
    _, test = temporal_split(ds, cfg.train_frac)
    first_test_week = min(_verified_weeks(ds, test))
    phase = 2 * np.pi * np.arange(cfg.n_weeks) / 52
    field = (3 + 2 * np.cos(phase) - np.sin(2 * phase))[:, None, None] * np.ones((1, 2, 2))
    changed = field.copy()
    changed[first_test_week:] += 50.0                            # nothing in the test weeks may matter
    for f in (field, changed):
        assert np.allclose(synthetic._seasonal_cycle(f, first_test_week), field)
    # and the generator fits its climatology to exactly these weeks
    used, fit_cycle = [], synthetic._seasonal_cycle
    synthetic._seasonal_cycle = lambda f, n_past: used.append(n_past) or fit_cycle(f, n_past)
    try:
        _small()
    finally:
        synthetic._seasonal_cycle = fit_cycle
    assert used == [first_test_week] == [ds.meta["climatology_weeks"]]


def test_linear_regression_recovers_a_known_line():
    rng = np.random.default_rng(0)
    N, M, T, H, W = 400, 20, 2, 4, 4
    mean = 3.0 * rng.standard_normal((N, T, H, W))
    fc = mean[:, None] + 0.5 * rng.standard_normal((N, M, T, H, W))
    slope, offset = np.array([0.8, 0.4]), np.array([1.0, -2.0])
    signal = offset[:, None, None] + slope[:, None, None] * fc.mean(axis=1)
    truth = signal + 1.5 * rng.standard_normal(signal.shape)
    lin = LinearRegression().fit(fc, truth)
    assert np.allclose(lin.slope, slope, atol=0.02) and np.allclose(lin.intercept, offset, atol=0.05)
    assert abs(spread_error_ratio(lin.transform(fc), truth, member_axis=1)[2] - 1.0) < 0.02


def test_transformer_never_sees_the_test_cases():
    ds = _small()
    train, test = temporal_split(ds, 0.7)
    seen = []
    original = benchmark.Trainer.fit

    def fit(self, fc_tr, truth_tr, fc_val=None, truth_val=None, verbose=True):
        seen.extend([truth_tr, truth_val])
        return original(self, fc_tr, truth_tr, fc_val, truth_val, verbose=verbose)

    benchmark.Trainer.fit = fit
    try:
        r = benchmark.run_benchmark(ds, train, test, ModelConfig(d_model=16, depth=1, n_heads=2),
                                    TrainConfig(epochs=2, batch_cases=24), verbose=False)
    finally:
        benchmark.Trainer.fit = original
    fit_idx, val_idx = validation_split(ds, train)
    assert np.array_equal(seen[0], ds.truth[fit_idx]) and np.array_equal(seen[1], ds.truth[val_idx])
    assert r["cases"] == dict(train=len(train), fit=len(fit_idx), validation=len(val_idx), test=len(test))
    assert r["methods"] == ["RAW", "MeanVarDebias", "QuantileMapping", "LinearRegression", "Transformer"]

    # the regression is the bar that the transformer is measured against, so it must beat the raw forecast
    raw, lin = r["aggregate"]["RAW"], r["aggregate"]["LinearRegression"]
    assert lin["CRPS"] < raw["CRPS"] and lin["RMSE"] < raw["RMSE"]

    # a 10-year level is exceeded once in 10 x 52 weeks at one grid point
    g = GPDTailModel(0.90).fit(ds.truth[train].ravel())
    level = r["gpd"]["return_levels"][r["gpd"]["return_periods"].index(10)]
    assert abs(float(g.exceedance_prob(np.array([level]))[0]) - 1.0 / 520) < 1e-6


def test_extreme_case_shows_the_ensemble_mean_of_one_week():
    rng = np.random.default_rng(1)
    truth = rng.standard_normal((5, 6, 4, 4))
    truth[3, 3, 2, 1] = 20.0                                  # the extreme: case 3, week 4
    fc = rng.standard_normal((5, 8, 6, 4, 4))
    field, means = extreme_case(truth, {"RAW": fc}, lead_j=3)
    assert np.array_equal(field, truth[3, 3])
    assert np.allclose(means["RAW"], fc[3, :, 3].mean(axis=0))


def test_a_straight_line_per_week_does_not_change_the_acc():
    ds = _small()
    train, test = temporal_split(ds, 0.7)
    r = benchmark.run_benchmark(ds, train, test, ModelConfig(d_model=16, depth=1, n_heads=2),
                                TrainConfig(epochs=1, batch_cases=24), verbose=False)
    acc = {m: r["aggregate"][m]["ACC"] for m in r["methods"]}
    assert abs(acc["RAW"] - acc["LinearRegression"]) < 1e-6
    assert abs(acc["RAW"] - np.mean(r["per_lead"]["RAW"]["ACC"])) < 1e-6


def test_scores_are_averages_over_the_test_cases():
    ds = _small()
    _, test = temporal_split(ds, 0.7)
    fc, ob = ds.fc[test], ds.truth[test]
    c = crps_ensemble(fc, ob, member_axis=1)
    lead = [benchmark._per_lead(fc, ob, ds.leads, c, c)["CRPS"][j] for j in range(len(ds.leads))]
    assert abs(np.mean(lead) - c.mean()) < 1e-6


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn(); print("PASS", fn.__name__)
    print(f"\n{len(fns)} benchmark tests passed.")
