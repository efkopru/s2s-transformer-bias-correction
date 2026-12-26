# S2S Bias Correction — a Space-Time Transformer for subseasonal forecast calibration: full details

By [Esad Kopru](https://www.ekopru.com/). © 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): if you copy or use any part of this document, [credit it](CREDITS.md).

This file keeps the project's complete write-up; [README.md](README.md) has the short summary.


Transformer-based **bias correction and extreme-event calibration** for subseasonal-to-seasonal
(S2S) ensemble forecasts. A space-time attention model post-processes a dynamical model's
ensemble — removing systematic and state-dependent bias, calibrating the spread, and sharpening
extremes — and is benchmarked against operational baselines with the standard S2S verification
scores: **ACC, RMSE, CRPS, CRPSS, and Brier skill**.

> Built to mirror the *AI in S2S* research problem: post-hoc transformer bias correction and
> extreme calibration of dynamical S2S output, evaluated with deterministic and probabilistic
> skill scores. The reproducible demo runs on a physically-motivated synthetic dataset; the
> **same code runs on real ERA5 + S2S forecasts** (see [Real data](#real-data)).

<p align="center"><img src="docs/figures/crpss_by_lead.png" width="48%"/> <img src="docs/figures/example_maps.png" width="48%"/></p>

## Headline result

Held-out test set, anomaly space (lower is better for RMSE/CRPS; for spread/err, 1.0 = calibrated):

| method | RMSE (K) | ACC | CRPS (K) | CRPSS vs raw | spread/err | BSS q90 |
|---|---:|---:|---:|---:|---:|---:|
| Raw dynamical model | 2.510 | 0.582 | 1.468 | +0.000 | 0.50 | −0.020 |
| Mean/Var debias | 2.508 | 0.580 | 1.328 | +0.095 | 1.00 | +0.040 |
| Quantile mapping (EQM) | 2.426 | 0.616 | 1.426 | +0.028 | 0.53 | +0.025 |
| **Space-Time Transformer** | **2.314** | **0.627** | **1.247** | **+0.150** | 1.30 | **+0.052** |

The transformer leads on every aggregate score, and its probabilistic-skill advantage **grows with
lead time** (CRPSS rises from +0.08 at week 1 to +0.25 at week 6) — exactly where S2S forecasts are
weakest and post-processing matters most. The classical methods are complementary references:
mean/var debias fixes dispersion only, quantile mapping fixes the marginal distribution only; the
transformer fixes both jointly and conditions on the large-scale flow.

## What this demonstrates

Mapped to the skills an S2S / ML-for-climate role needs:

- **Transformer bias correction of dynamical S2S output** — a Space-Time (ViT-style) attention model
  with patch tokenization, learned spatial + lead-time embeddings, and full space-time self-attention.
- **Extreme-event calibration** — a tail-weighted training objective plus a peaks-over-threshold
  **Generalised Pareto** tail model (return levels, smooth exceedance probabilities).
- **Probabilistic forecasting & verification** — fair ensemble **CRPS/CRPSS**, **ACC**, **RMSE**,
  Brier skill, reliability diagrams, rank histograms, spread–error calibration (all from scratch,
  gradient/known-answer tested).
- **Statistical post-processing baselines** — ensemble mean/variance debiasing, empirical quantile
  mapping, EVT tails.
- **ML engineering** — a hand-written reverse-mode **autograd engine** in NumPy (finite-difference
  gradient-checked) and a **parity PyTorch** model for GPU/real-data training.
- **Large spatiotemporal climate data** — real loaders for **ERA5** and **S2S forecasts** as
  cloud-native **Zarr** with **Dask** out-of-core access (ARCO-ERA5 / WeatherBench2; NASA GEOS-S2S
  via SubX).

## Quickstart

```bash
pip install -e .                 # numpy + matplotlib only for the demo
pytest -q                        # run the test suite (metrics, baselines, autograd, model)

python scripts/run_experiment.py 24   # train + benchmark -> results/metrics.json + docs/figures/*.png
python scripts/build_site.py          # render the results page -> docs/index.html
jupyter notebook notebooks/s2s_bias_correction.ipynb   # the executable walkthrough
```

The notebook and `run_experiment.py` reproduce every number and figure here on CPU in a couple of
minutes, with no downloads or accounts.

## How it works

Each forecast case — the ensemble-mean and ensemble-spread anomaly fields, shape `(T, H, W)` — is
split into `P×P` spatial patches. Every `(lead, patch)` pair is a token, and the model applies **full
space-time self-attention**, so a token can use the entire field and all lead times to infer the
large-scale state (e.g. the ENSO phase) that modulates the model's conditional bias. The head emits,
per token:

- a per-gridpoint additive **mean correction** `delta`, and
- a per-token **log spread-inflation** `log_infl`,

giving the corrected ensemble `member = (mean + delta) + exp(log_infl)·(member − mean)`. Training
minimises a **tail-weighted fair-CRPS + mean-anchoring MSE** objective — the CRPS term calibrates the
spread (probabilistic skill), the MSE term protects the deterministic skill (RMSE/ACC), and the tail
weighting targets extremes. The reference model is built on a from-scratch NumPy autograd engine; a
parity PyTorch implementation (`s2s_bc.models.transformer_torch`) trains the same objective on GPU.

## Repository layout

```
src/s2s_bc/
  data/         synthetic S2S generator (synthetic.py) + real ERA5/WB2/SubX loaders (real.py)
  metrics/      RMSE, ACC, fair CRPS/CRPSS, Brier/BSS, reliability, rank histogram, spread-error
  baselines/    mean/var debias, empirical quantile mapping, GPD (EVT) tail model
  autograd.py   minimal reverse-mode tensor autograd (finite-difference checked)
  models/       Space-Time Transformer — NumPy reference + PyTorch parity + Adam
  calibration/  tail-weighted CRPS+MSE loss with analytic gradient
  eval/         trainer, benchmarking harness, figure generation
notebooks/      s2s_bias_correction.ipynb   (the main walkthrough)
scripts/        run_experiment.py, build_site.py, build_notebook.py
tests/          known-answer + finite-difference + end-to-end tests
docs/           GitHub Pages results page + figures
```

## The synthetic dataset

Real reanalysis and dynamical S2S hindcasts are multi-gigabyte and need cloud egress, so they cannot
download inside CI or reproduce on GitHub Pages. The generator (`s2s_bc.data.synthetic`) instead
fabricates a *controlled* surrogate whose error structure mirrors real dynamical models, injecting the
four problems post-processing must fix: lead-dependent **additive bias**, **conditional/amplitude
bias** that depends on the large-scale ENSO state, **tail compression** (extremes under-forecast), and
**ensemble under-dispersion**. This makes the benchmark deterministic and lets each method's strengths
and blind spots be seen cleanly.

## Real data

The loaders in `s2s_bc.data.real` return the **same container**, so switching to real data is a
one-line change:

```python
from s2s_bc.data.real import build_real_dataset, RealDataConfig
ds = build_real_dataset(RealDataConfig(variable="2m_temperature",
                                       region=(20, 55, 230, 300)))   # CONUS
# identical baselines / transformer / metrics from here
```

Sources are public and credential-free: **ERA5** (ARCO-ERA5 / WeatherBench2) and **S2S forecasts**
(WeatherBench2) as anonymous **Zarr** on Google Cloud; the **NASA GEOS-S2S** path is wired through the
IRI Data Library **SubX** endpoint. Install the optional stack with `pip install -r requirements-full.txt`
(xarray, zarr, gcsfs, dask, netCDF4, torch).

## Results

See the **[live results page](https://efkopru.github.io/s2s-transformer-bias-correction/)** (GitHub Pages) for the skill table and all figures — skill by lead, reliability, rank histograms,
extreme Brier skill, spread–error calibration, GPD return levels, and example forecast maps. The
figures also live in [`docs/figures/`](docs/figures).

> The Pages URL is live only after you enable it once: repo **Settings → Pages → Source: “GitHub Actions”**
> (the included workflow trains the model, runs the notebook and publishes `docs/`). Linking to
> `docs/index.html` directly just shows the HTML *source* on github.com, not the rendered page.

## Credit and reuse

Copyright (c) 2026 Esad Kopru. You may copy, share and build on this project, and you must give credit when you do:

- **Code** is under the [MIT license](LICENSE): every copy keeps its text and the line "Copyright (c) 2026 Esad Kopru".
- **Documents and figures** are licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): name Esad Kopru, link to this project and to the license, and say what you changed.

The reference to use:

> Kopru, Esad (2026). *S2S Bias Correction: a Space-Time Transformer for Subseasonal Forecast Calibration*. https://github.com/efkopru/s2s-transformer-bias-correction. Licensed CC BY 4.0.

[CREDITS.md](CREDITS.md) has the credit line for a single figure and names the work by others.
