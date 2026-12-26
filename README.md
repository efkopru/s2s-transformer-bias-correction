# S2S Bias Correction — a Space-Time Transformer for subseasonal forecast calibration

By [Esad Kopru](https://www.ekopru.com/). If you copy or use any part of this project, [credit it](#credit-and-reuse).

Transformer-based **bias correction and extreme-event calibration** for subseasonal-to-seasonal
(S2S) ensemble forecasts. A space-time attention model post-processes a dynamical model's ensemble
and is benchmarked against operational baselines with **ACC, RMSE, CRPS, CRPSS, and Brier skill**.
The reproducible demo runs on a physically-motivated synthetic dataset; the **same code runs on
real ERA5 + S2S forecasts** (see [Real data](#real-data)). Full write-up: [DETAILS.md](DETAILS.md).

<p align="center"><img src="docs/figures/crpss_by_lead.png" width="48%"/></p>

*Figure: Esad Kopru, CC BY 4.0.*

## Headline result

Synthetic dataset, held-out test set, anomaly space (lower is better for RMSE/CRPS; for spread/err,
1.0 = calibrated):

| method | RMSE (K) | ACC | CRPS (K) | CRPSS vs raw | spread/err | BSS q90 |
|---|---:|---:|---:|---:|---:|---:|
| Raw dynamical model | 2.510 | 0.582 | 1.468 | +0.000 | 0.50 | −0.020 |
| Mean/Var debias | 2.508 | 0.580 | 1.328 | +0.095 | 1.00 | +0.040 |
| Quantile mapping (EQM) | 2.426 | 0.616 | 1.426 | +0.028 | 0.53 | +0.025 |
| **Space-Time Transformer** | **2.314** | **0.627** | **1.247** | **+0.150** | 1.30 | **+0.052** |

The transformer's CRPSS rises from +0.08 at week 1 to +0.25 at week 6. All figures are on the
**[live results page](https://efkopru.github.io/s2s-transformer-bias-correction/)** and in
[`docs/figures/`](docs/figures).

## What this demonstrates

- **Model:** Space-Time (ViT-style) transformer, tail-weighted fair-CRPS + mean-anchoring MSE
  objective, hand-written NumPy autograd engine, parity PyTorch model.
- **Baselines:** mean/variance debiasing, empirical quantile mapping, Generalised Pareto (EVT) tails.
- **Verification:** scores written from scratch and gradient/known-answer tested.

## Quickstart

```bash
pip install -e .                 # numpy + matplotlib only for the demo
pytest -q                        # run the test suite (metrics, baselines, autograd, model)
python scripts/run_experiment.py 24   # train + benchmark -> results/metrics.json + docs/figures/*.png
```

The [notebook](notebooks/s2s_bias_correction.ipynb) and `run_experiment.py` reproduce every number
and figure here on CPU in a couple of minutes, with no downloads or accounts.

## Limits

All headline numbers and figures come from the synthetic dataset, a *controlled* surrogate whose
error structure mirrors real dynamical models. Real reanalysis and dynamical S2S hindcasts are
multi-gigabyte and need cloud egress, so they cannot download inside CI or reproduce on GitHub
Pages.

## Real data

Sources are public and credential-free: **ERA5** (ARCO-ERA5 / WeatherBench2) and **S2S forecasts**
(WeatherBench2) as anonymous **Zarr** on Google Cloud; the **NASA GEOS-S2S** path is wired through
the IRI Data Library **SubX** endpoint. Loader example: [DETAILS.md](DETAILS.md#real-data).

## Credit and reuse

Copyright (c) 2026 Esad Kopru. You may copy, share and build on this project, and you must give credit when you do:

- **Code** is under the [MIT license](LICENSE): every copy keeps its text and the line "Copyright (c) 2026 Esad Kopru".
- **Documents and figures** are licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): name Esad Kopru, link to this project and to the license, and say what you changed.

The reference to use:

> Kopru, Esad (2026). *S2S Bias Correction: a Space-Time Transformer for Subseasonal Forecast Calibration*. https://github.com/efkopru/s2s-transformer-bias-correction. Licensed CC BY 4.0.

[CREDITS.md](CREDITS.md) has the credit line for a single figure and names the work by others.
