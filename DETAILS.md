# S2S Bias Correction — a Space-Time Transformer for subseasonal forecast calibration: full details

By [Esad Kopru](https://www.ekopru.com/). © 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): if you copy or use any part of this document, [credit it](CREDITS.md).

This file keeps the project's complete write-up; [README.md](README.md) has the short summary.


Transformer-based **bias correction and calibration** of a simulated subseasonal-to-seasonal (S2S)
ensemble forecast. A space-time attention model post-processes the ensemble: it corrects the mean
and widens the spread, which is too narrow in the raw forecast. It is compared with three simpler
corrections, using the usual S2S verification scores: **ACC, RMSE, CRPS, CRPSS, and Brier skill**.

> The demo runs on a physically motivated synthetic dataset; no result here uses real forecasts (see [Real data](#real-data)).

<p align="center"><img src="docs/figures/crpss_by_lead.png" width="48%" alt="Line chart of the skill gain over the raw forecast, weeks 1 to 6"/> <img src="docs/figures/example_maps.png" width="48%" alt="Four maps of week 4: truth, raw forecast, linear regression and transformer"/></p>

## Headline result

154 synthetic test cases, weeks 1 to 6 together. Bold: the best value and those within 0.01 of it (the ACC does not differ).

| method | RMSE (K) | ACC | CRPS (K) | CRPSS vs raw | CRPSS vs climatology | spread/err | BSS q90 | BSS q95 | BSS q98 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw forecast | 2.565 | 0.627 | 1.507 | +0.000 | +0.120 | 0.49 | −0.008 | −0.082 | −0.127 |
| Mean/variance debiasing | 2.557 | 0.626 | 1.356 | +0.100 | +0.208 | **1.00** | +0.058 | −0.062 | −0.177 |
| Quantile mapping | 2.499 | 0.625 | 1.469 | +0.025 | +0.142 | 0.52 | +0.026 | −0.030 | −0.047 |
| Linear regression per week | **2.311** | 0.627 | **1.234** | **+0.181** | **+0.279** | **1.00** | **+0.161** | **+0.113** | **+0.076** |
| Space-Time Transformer | **2.316** | 0.626 | **1.232** | **+0.183** | **+0.280** | 1.08 | **+0.162** | **+0.111** | **+0.070** |

How to read the scores: an anomaly is the difference from the seasonal average, and a lead week says how many weeks ahead
the forecast looks.

- **RMSE:** the error of the ensemble mean. **CRPS:** the error of the whole ensemble, not only of its mean. Lower is better.
- **CRPSS:** the share of the CRPS that a method removes compared with a reference (1 = perfect, 0 = no gain, below 0 = worse than the reference).
  Climatology, the second reference, always forecasts the distribution of the training cases.
- **ACC:** the correlation of forecast and true anomalies, as the mean of the six weeks.
- **Spread/err:** the spread of the ensemble divided by the error of its mean; at 1 they match.
- **BSS:** the Brier skill, the same idea as the CRPSS for the chance of a rare event. BSS q90, q95 and q98: an anomaly above the
  90th, 95th and 98th percentile of the training cases.

What the results show:

- **Transformer and linear regression score alike**, and both beat the other methods in RMSE, CRPS and Brier skill. So on
  this dataset the more complex model brings no advantage.
- **No method raises the ACC.** They correct the size of the anomalies and the spread of the ensemble, not the pattern.
- **ENSO (El Niño):** the simulated amplitude error depends on its strength, which a model of the whole field could use. That
  effect is too small to show in these scores, so they cannot tell whether the transformer uses it.
- **By lead time:** the transformer's gain over the raw forecast (CRPSS) is +0.14 in week 1, +0.11 in week 2, and grows to
  +0.27 in week 6. One reason is that the raw forecast is worse than climatology in weeks 5 and 6. Against climatology, the
  transformer's skill falls from +0.53 in week 1 to +0.13 in week 6.
- **Spread:** the transformer's ensemble is a little too wide (1.08). Its training causes this: the fair CRPS assumes
  independent members, but the corrected members are scaled around one shared mean. With 16 such members and
  normally distributed errors the fair CRPS is best when the spread is 1.14 times the error; on these test cases it is best at
  about 1.1. Mean/variance debiasing and the regression set the spread directly.
- **Rare heat events:** over the six weeks together, the transformer and the regression have positive Brier skill at all three
  percentiles, and the raw forecast is worse than climatology. In weeks 1 and 2 the raw forecast is better than climatology
  too, and at the 98th percentile no method has skill in weeks 5 and 6.
- **Single extremes stay hard:** in the week-4 example, the truth reaches +11.7 K at one point. The ensemble means there are
  +5.5 K (raw), +3.8 K (regression) and +4.0 K (transformer).

## What this demonstrates

- **Transformer bias correction of simulated S2S output** — a Space-Time (ViT-style) attention model
  with patch tokenization, learned spatial + lead-time embeddings, and full space-time self-attention.
- **Probabilistic forecasting & verification** — fair ensemble **CRPS/CRPSS**, **ACC**, **RMSE**,
  Brier skill, reliability diagrams, rank histograms, spread–error ratio (all from scratch and
  tested against known answers).
- **Statistical post-processing baselines** — ensemble mean/variance debiasing, empirical quantile
  mapping, and linear regression per lead week.
- **Extreme values** — a peaks-over-threshold **Generalized Pareto** fit that estimates how rare extreme heat anomalies are
  (return levels). The training cases cover only seven years, so the levels for 10 years and more are rough. No forecast is
  corrected with it.
- **ML engineering** — a hand-written reverse-mode **autograd engine** in NumPy (finite-difference
  gradient-checked). The same model in **PyTorch** gives the same output with the same
  weights and trains in the same way; a test compares the two.
- **Real forecast data** — a loader for the ECMWF ensemble forecasts and ERA5 from cloud-native **Zarr** stores
  (WeatherBench2), for weeks 1 and 2, checked against the raw files. No result here uses it.

## Quickstart

```bash
pip install -e ".[dev]"               # numpy + matplotlib for the demo, pytest and xarray for the tests
pytest -q                             # run the test suite; the PyTorch tests are skipped without PyTorch

python scripts/run_experiment.py 24   # train + benchmark -> results/metrics.json + docs/figures/*.png
python scripts/build_site.py          # render the results page -> docs/index.html

pip install jupyter
jupyter notebook notebooks/s2s_bias_correction.ipynb   # the same experiment step by step
```

`run_experiment.py` reproduces the score table and every figure on CPU in a few minutes, with no downloads or accounts. The
notebook runs the same experiment step by step and ends with the same table.

## How it works

Each forecast case — the ensemble-mean and ensemble-spread anomaly fields, shape `(T, H, W)` — is
split into `P×P` spatial patches. Every `(lead, patch)` pair is a token, and the model applies **full
space-time self-attention**, so a token can use the entire field and all lead times to infer the
large-scale state (e.g. the strength of ENSO), which changes the error of the forecast. The head emits,
per token:

- an additive **mean correction** `delta` for every grid point, and
- a per-token **log spread-inflation** `log_infl`,

giving the corrected ensemble `member = (mean + delta) + exp(log_infl)·(member − mean)`. Training
minimizes **fair CRPS + 0.3 × MSE**: the CRPS term shapes the whole ensemble (probabilistic skill), and
the MSE term is meant to protect the ensemble mean; on this dataset the scores are nearly the same without it. An extra weight on extremes is available
(`tail_weight` in `TrainConfig`) but switched off, because a weight of 2.5 made the corrected
ensemble too wide and its scores worse. The model is built on a from-scratch NumPy autograd engine.

`s2s_bc.models.transformer_torch` is the same model in PyTorch, with the same training. With the same weights, the two
give the same corrected ensemble to within 0.00001 K, and trained from the same start they reach the same scores. The PyTorch
version was tested on the CPU only.

## Repository layout

```
src/s2s_bc/
  data/         synthetic S2S generator (synthetic.py) + loaders for real data (real.py)
  metrics/      RMSE, ACC, fair CRPS/CRPSS, Brier/BSS, reliability, rank histogram, spread-error
  baselines/    mean/var debias, empirical quantile mapping, linear regression, GPD (EVT) tail fit
  autograd.py   minimal reverse-mode tensor autograd (finite-difference checked)
  models/       Space-Time Transformer — NumPy model + PyTorch version + Adam
  calibration/  CRPS + MSE loss with analytic gradient
  eval/         trainer, benchmarking harness, figure generation
notebooks/      s2s_bias_correction.ipynb   (the main walkthrough)
scripts/        run_experiment.py, build_site.py, build_notebook.py
tests/          known-answer + finite-difference + end-to-end tests
docs/           GitHub Pages results page + figures
```

## The synthetic dataset

Real reanalysis and dynamical S2S hindcasts are downloads of many gigabytes. The generator
(`s2s_bc.data.synthetic`) makes a *controlled* stand-in with four kinds of error that dynamical
models typically show: lead-dependent **additive bias**, **conditional/amplitude bias** that depends
on the large-scale ENSO state, **tail compression** (extremes under-forecast), and **ensemble
under-dispersion**. Their sizes are set by hand and were not compared with a real forecast. Because
the data are simulated, the benchmark can be repeated exactly, and the strengths and weaknesses of
each method are easy to see.

The 514 cases are split in time: 297 to fit the transformer, 53 to choose its training epoch, and 154
to test. The simpler corrections are fitted on all 355 cases before the test period. Cases at the
borders are left out, so no week is verified in two parts. The seasonal cycle that is subtracted, and
the climatology in the skill scores, come only from weeks before the test period.

## Real data

`build_real_dataset` in `s2s_bc.data.real` reads real forecasts into the same container, so the corrections, both
versions of the transformer and the scores accept them:

```python
from s2s_bc.data.real import build_real_dataset, RealDataConfig
ds = build_real_dataset(RealDataConfig(start="2020-01-01", end="2020-02-29"))   # nine forecasts, about 0.6 GB
```

- **Sources:** three public [WeatherBench2](https://weatherbench2.readthedocs.io/) stores on Google Cloud, read without an
  account: the ECMWF ensemble forecasts of 2018–2022 (50 members), ERA5 as the truth, and the ERA5 climatology of
  1990–2019, which is subtracted from both.
- **Range:** the forecasts end at day 15, so the loader builds lead weeks 1 and 2 only. Weeks 3 to 6 exist in the
  synthetic data alone.
- **Grid:** the whole globe with 32 latitudes and 64 longitudes; `grid="240x121"` selects 1.5 degrees.
- **Checked:** for four forecasts, every value was compared with the raw files. That is far too few to train on, and no
  number or figure in this project uses real data.
- **Terms:** the ensemble forecasts come from the TIGGE archive. They are for non-commercial research only, with credit to
  ECMWF and TIGGE.

`load_subx_geos_s2s` opens the NASA GEOS-S2S hindcasts of the SubX project (1999–2016) at the IRI Data Library. They reach
45 days and would cover weeks 3 to 6, but `build_real_dataset` does not use them yet.

The optional packages are in `requirements-full.txt` (xarray, zarr, gcsfs, netCDF4, torch). They need Python 3.11 or newer.

## Results

See the **[live results page](https://efkopru.github.io/s2s-transformer-bias-correction/)** (GitHub Pages) for the score table and all figures — skill by lead, reliability, rank histograms,
extreme Brier skill, spread–error ratio, GPD return levels, and example forecast maps. The
figures also live in [`docs/figures/`](docs/figures). The page is rebuilt with every change: a workflow trains the model,
runs the notebook and publishes `docs/`.

## Credit and reuse

Copyright (c) 2026 Esad Kopru. You may copy, share and build on this project, and you must give credit when you do:

- **Code** is under the [MIT license](LICENSE): every copy keeps its text and the line "Copyright (c) 2026 Esad Kopru".
- **Documents and figures** are licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): name Esad Kopru, link to this project and to the license, and say what you changed.

The reference to use:

> Kopru, Esad (2026). *S2S Bias Correction: a Space-Time Transformer for Subseasonal Forecast Calibration*. https://github.com/efkopru/s2s-transformer-bias-correction. Licensed CC BY 4.0.

[CREDITS.md](CREDITS.md) has the credit line for a single figure and names the work by others.
