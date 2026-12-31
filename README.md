# S2S Bias Correction — a Space-Time Transformer for subseasonal forecast calibration

By [Esad Kopru](https://www.ekopru.com/). If you copy or use any part of this project, [credit it](#credit-and-reuse).

Transformer-based **bias correction and calibration** of a simulated subseasonal-to-seasonal (S2S)
ensemble forecast. A space-time attention model corrects the mean and the spread of the ensemble
and is compared with three simpler corrections, using **ACC, RMSE, CRPS, CRPSS, and Brier skill**.
All results come from a synthetic dataset, so anyone can rerun the experiment. Full write-up: [DETAILS.md](DETAILS.md).

<p align="center"><img src="docs/figures/crpss_by_lead.png" width="48%" alt="Line chart of the skill gain over the raw forecast, weeks 1 to 6"/></p>

*Figure: Esad Kopru, CC BY 4.0.*

## Headline result

154 synthetic test cases, weeks 1 to 6 together. Bold: the best value and those within 0.01 of it (the ACC does not differ).

| method | RMSE (K) | ACC | CRPS (K) | CRPSS vs raw | CRPSS vs climatology | spread/err | BSS q98 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw forecast | 2.565 | 0.627 | 1.507 | +0.000 | +0.120 | 0.49 | −0.127 |
| Mean/variance debiasing | 2.557 | 0.626 | 1.356 | +0.100 | +0.208 | **1.00** | −0.177 |
| Quantile mapping | 2.499 | 0.625 | 1.469 | +0.025 | +0.142 | 0.52 | −0.047 |
| Linear regression per week | **2.311** | 0.627 | **1.234** | **+0.181** | **+0.279** | **1.00** | **+0.076** |
| Space-Time Transformer | **2.316** | 0.626 | **1.232** | **+0.183** | **+0.280** | 1.08 | **+0.070** |

The transformer lowers the RMSE of the raw forecast from 2.57 to 2.32 K and its CRPS by 18%. A linear regression with
three numbers per lead week does equally well, so on this dataset the more complex model brings no advantage. No method
raises the ACC: they correct the size of the anomalies and the spread of the ensemble, not the pattern.

How to read the scores: an anomaly is the difference from the seasonal average, and a lead week says how many weeks ahead
the forecast looks.

- **RMSE:** the error of the ensemble mean. **CRPS:** the error of the whole ensemble, not only of its mean. Lower is better.
- **CRPSS:** the share of the CRPS that a method removes compared with a reference (1 = perfect, 0 = no gain, below 0 = worse than the reference).
  Climatology, the second reference, always forecasts the distribution of the training cases.
- **ACC:** the correlation of forecast and true anomalies, as the mean of the six weeks.
- **Spread/err:** the spread of the ensemble divided by the error of its mean; at 1 they match.
- **BSS:** the Brier skill, the same idea as the CRPSS for the chance of a rare event, here an anomaly above the 98th percentile of the training cases.

All figures are on the **[live results page](https://efkopru.github.io/s2s-transformer-bias-correction/)** and in
[`docs/figures/`](docs/figures).

## What this demonstrates

- **Model:** Space-Time (ViT-style) transformer, fair-CRPS + MSE objective, hand-written NumPy autograd engine, checked against finite differences.
  The same model in PyTorch gives the same output with the same weights (tested).
- **Baselines:** mean/variance debiasing, empirical quantile mapping, linear regression per lead week.
- **Verification:** scores written from scratch and tested against known answers. The test cases are used neither to fit
  a method, nor to choose the training epoch, nor for the seasonal average.

## Quickstart

```bash
pip install -e ".[dev]"               # numpy + matplotlib for the demo, pytest and xarray for the tests
pytest -q                             # run the test suite; the PyTorch tests are skipped without PyTorch
python scripts/run_experiment.py 24   # train + benchmark -> results/metrics.json + docs/figures/*.png
```

`run_experiment.py` reproduces the score table and every figure on CPU in a few minutes, with no downloads or accounts.
The [notebook](notebooks/s2s_bias_correction.ipynb) runs the same experiment step by step and ends with the same table.

## Limits

All numbers and figures come from the synthetic dataset. Its errors are of the kinds that dynamical models typically
show, but their sizes were set by hand and not compared with a real forecast. The results say how the methods compare on
this dataset, not how they would do on real forecasts.

## Real data

`build_real_dataset` in `s2s_bc.data.real` reads real forecasts into the same arrays: the ECMWF ensemble of 2018–2022,
with ERA5 as the truth, from the public WeatherBench2 stores and without an account. These forecasts end at day 15, so
they cover weeks 1 and 2 only. The loader was checked against the raw files on four forecasts; no number or figure here
uses real data. Example, sources and terms: [DETAILS.md](DETAILS.md#real-data).

## Credit and reuse

Copyright (c) 2026 Esad Kopru. You may copy, share and build on this project, and you must give credit when you do:

- **Code** is under the [MIT license](LICENSE): every copy keeps its text and the line "Copyright (c) 2026 Esad Kopru".
- **Documents and figures** are licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): name Esad Kopru, link to this project and to the license, and say what you changed.

The reference to use:

> Kopru, Esad (2026). *S2S Bias Correction: a Space-Time Transformer for Subseasonal Forecast Calibration*. https://github.com/efkopru/s2s-transformer-bias-correction. Licensed CC BY 4.0.

[CREDITS.md](CREDITS.md) has the credit line for a single figure and names the work by others.
