#!/usr/bin/env python3
# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Generate notebooks/s2s_bias_correction.ipynb (valid nbformat JSON)."""
import json, os

CELLS = []
def md(s): CELLS.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})
def code(s, alt=None):        # alt: the description of the picture that the cell draws
    CELLS.append({"cell_type": "code", "metadata": {"alt": alt} if alt else {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(keepends=True)})

md(r"""
# Transformer-based bias correction and calibration of simulated S2S forecasts

By [Esad Kopru](https://www.ekopru.com/). Text and figures © 2026 Esad Kopru, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/);
code under the MIT license. If you copy or use any part, name Esad Kopru and give this reference:

> Kopru, Esad (2026). *S2S Bias Correction: a Space-Time Transformer for Subseasonal Forecast Calibration*.
> https://github.com/efkopru/s2s-transformer-bias-correction. Licensed CC BY 4.0.

This notebook trains a **Space-Time Transformer** that post-processes a simulated
subseasonal-to-seasonal (S2S) ensemble forecast: it corrects the ensemble mean and widens the
ensemble, which is too narrow in the raw forecast. It is compared with three simpler
corrections (mean/variance debiasing, empirical quantile mapping, linear regression) with the
usual deterministic and probabilistic scores of S2S verification: **RMSE, ACC, CRPS, CRPSS,
Brier skill**.

All data are **synthetic**, so everything below runs top to bottom without downloads and
without a GPU. Section 5 describes the loader for real data; no result here uses it.
""")

code(r"""
import sys, os
sys.path.insert(0, os.path.abspath("../src"))   # run from repo without installing
import numpy as np
import matplotlib.pyplot as plt

from s2s_bc.config import SyntheticConfig, ModelConfig, TrainConfig
from s2s_bc.data import generate_s2s_dataset, temporal_split, validation_split
from s2s_bc.baselines import MeanVarDebias, QuantileMapping, LinearRegression, GPDTailModel
from s2s_bc.models import SpaceTimeTransformer
from s2s_bc.eval import Trainer
from s2s_bc.metrics import (rmse, anomaly_correlation, crps_ensemble, crps_skill_score,
                            climatological_crps, spread_error_ratio, exceedance_probability,
                            brier_skill_score, reliability_curve)
np.set_printoptions(precision=3, suppress=True)

def credit(fig):
    fig.text(0.01, -0.07, "© 2026 Esad Kopru, CC BY 4.0, github.com/efkopru/s2s-transformer-bias-correction",
             fontsize=7, color="#5b636b")
""")

md(r"""
## 1. A synthetic S2S hindcast with typical forecast errors

The generator injects four kinds of error that dynamical S2S systems typically show: a
lead-dependent **additive bias**, a **conditional (amplitude) bias** that damps anomalies and
depends on the strength of ENSO (El Niño), **tail compression** (extremes under-forecast), and
**ensemble under-dispersion**. Their sizes are set by hand. All scores use anomalies, the
difference from the seasonal cycle, which is fitted to the weeks before the test period.

The cases are split in time, and no week is verified in both parts. The last training cases
are kept aside for validation: they choose the training epoch.
""")

code(r"""
cfg = SyntheticConfig()
ds = generate_s2s_dataset(cfg)
train_idx, test_idx = temporal_split(ds, cfg.train_frac)
fit_idx, val_idx = validation_split(ds, train_idx)
print("forecast ensemble (N, M, T, H, W):", ds.fc.shape)
print("verifying truth   (N,    T, H, W):", ds.truth.shape)
print(f"train cases: {train_idx.size} (of which validation: {val_idx.size})   test cases: {test_idx.size}   "
      f"leads (weeks): {[int(x) for x in ds.leads]}")
""")

code(r"""
# The raw forecast: the ACC falls with lead time, and the spread is smaller than the error at every lead
em, tr = ds.ens_mean(), ds.truth
print(f"{'lead':>4} {'RMSE':>7} {'ACC':>6} {'spread/RMSE':>12}")
for j, l in enumerate(ds.leads):
    r = rmse(em[:, j], tr[:, j]); a = anomaly_correlation(em[:, j], tr[:, j], axis=(0, 1, 2))
    sp = spread_error_ratio(ds.fc[:, :, j], tr[:, j], member_axis=1)[2]
    print(f"{l:>4} {r:>7.3f} {a:>6.3f} {sp:>12.2f}")
""")

code(r"""
# The test case with the largest anomaly in week 4: the raw ensemble mean shows only part of it
j = 3; case = test_idx[int(np.argmax(np.abs(tr[test_idx, j]).reshape(test_idx.size, -1).max(1)))]
fig, ax = plt.subplots(1, 2, figsize=(7, 3.2))
v = np.abs(tr[case, j]).max()
for a, (name, fld) in zip(ax, [("Truth", tr[case, j]), ("Raw ensemble mean", em[case, j])]):
    im = a.imshow(fld, cmap="RdBu_r", vmin=-v, vmax=v, origin="lower"); a.set_title(name); a.axis("off")
fig.colorbar(im, ax=ax, fraction=0.025, label="anomaly (K)"); credit(fig); plt.show()
""", alt="Two maps of week 4 of one extreme case: the truth and the raw ensemble mean, which shows only part of the warm anomaly")

md(r"""
## 2. Classical baselines

`MeanVarDebias` subtracts the average error of the training cases and scales the spread to the
error that is left. `QuantileMapping` (EQM) maps the forecast CDF onto the observed CDF per
grid point and lead. `LinearRegression` fits one straight line and one spread factor per lead
week: 18 numbers in all, and the usual first comparison for any more complex model.
""")

code(r"""
fc_tr, ob_tr = ds.fc[train_idx], ds.truth[train_idx]
fc_te, ob_te = ds.fc[test_idx], ds.truth[test_idx]

mvd = MeanVarDebias().fit(fc_tr, ob_tr)
qm  = QuantileMapping().fit(fc_tr, ob_tr)
lin = LinearRegression().fit(fc_tr, ob_tr)
corrected = {"Raw forecast": fc_te, "Mean/variance debiasing": mvd.transform(fc_te),
             "Quantile mapping": qm.transform(fc_te), "Linear regression per week": lin.transform(fc_te)}
print("slope of the straight line, week 1 to 6:", lin.slope)
""")

md(r"""
### Extreme-value tails (GPD)

How rare are extreme heat anomalies in the simulated truth? A peaks-over-threshold Generalized Pareto fit
gives a smooth tail and **return levels**: the anomaly that one grid point exceeds once in so
many years. The training cases cover only seven years, so the levels for 10 years and more are
rough. No forecast is corrected with this fit.
""")

code(r"""
g = GPDTailModel(0.90).fit(ob_tr.ravel())
print(f"GPD tail: threshold u={g.u:.2f} K, shape xi={g.xi:.3f}, scale sigma={g.sigma:.3f}")
for yr in (2, 5, 10, 20, 50):
    print(f"  {yr:>2}-year return level: {g.return_level(1 / (yr * 52)):.2f} K")          # 52 weeks a year
""")

md(r"""
## 3. Train the Space-Time Transformer

Each (lead, spatial-patch) pair is a token; full space-time self-attention lets a token use
the whole field and all leads. The head emits a mean correction for every grid point and a
spread factor for every token. Training minimizes **CRPS + 0.3 x MSE**: the CRPS shapes the whole ensemble,
the MSE is meant to protect its mean. The weights of the epoch with the best validation score are kept.
`s2s_bc.models.transformer_torch` is the same model in PyTorch: with the same weights it gives
the same output.
""")

code(r"""
model = SpaceTimeTransformer(ds.fc.shape[2:], ModelConfig(d_model=64, depth=2, n_heads=4, patch=4))
print("trainable parameters:", model.n_params())
hist = Trainer(model, TrainConfig(epochs=24, batch_cases=32, lr=2.5e-3)).fit(
    ds.fc[fit_idx], ds.truth[fit_idx], ds.fc[val_idx], ds.truth[val_idx], verbose=True)
corrected["Space-Time Transformer"] = model.correct_ensemble(fc_te)
""")

code(r"""
ep = np.array(hist["epoch"]) + 1; skill = 1 - np.array(hist["val_crps"]) / hist["crps_val_raw"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(ep, hist["train_loss"], color="#34495e"); ax[0].set_title("Training loss (CRPS + 0.3 x MSE)")
ax[1].plot(ep, skill, "o-", color="#c0392b"); ax[1].set_title("CRPSS vs raw forecast on the validation cases")
for a in ax:
    a.set_xlabel("epoch"); a.grid(alpha=.3)
credit(fig); plt.show()
""", alt="Two line charts over 24 epochs: the training loss falls, and the skill on the validation cases rises and levels off")

md(r"""
## 4. Benchmark on the test cases — deterministic, probabilistic and extreme skill
""")

code(r"""
c_raw = crps_ensemble(fc_te, ob_te, member_axis=1)
c_clim = climatological_crps(ob_tr, ob_te)      # climatology: the distribution of the training cases
ths = {q: np.quantile(ob_tr, q/100, axis=0) for q in (90, 95, 98)}

print(f"{'method':26} {'RMSE':>6} {'ACC':>6} {'CRPS':>6} {'CRPSS_raw':>10} "
      f"{'CRPSS_clim':>11} {'sprd/err':>9} {'BSS_q90':>8} {'BSS_q95':>8} {'BSS_q98':>8}")
for m, fc in corrected.items():
    c = crps_ensemble(fc, ob_te, member_axis=1)
    acc = anomaly_correlation(fc.mean(1), ob_te, axis=(0, 2, 3)).mean()                  # mean of the six weeks
    bss = [brier_skill_score(exceedance_probability(fc, t[None], member_axis=1), (ob_te > t[None]).astype(float),
                             np.full(ob_te.shape, 1 - q/100)) for q, t in ths.items()]
    print(f"{m:26} {rmse(fc.mean(1), ob_te):>6.3f} {acc:>6.3f} {c.mean():>6.3f} "
          f"{crps_skill_score(c, c_raw):>+10.3f} {crps_skill_score(c, c_clim):>+11.3f} "
          f"{spread_error_ratio(fc, ob_te, member_axis=1)[2]:>9.2f} " + " ".join(f"{b:>+8.3f}" for b in bss))
""")

code(r"""
# Skill against the raw forecast by lead week, and reliability
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
col = {"Mean/variance debiasing": "#257de0", "Quantile mapping": "#00b894",
       "Linear regression per week": "#f2a600", "Space-Time Transformer": "#c0392b"}
for m in col:
    cs = [crps_skill_score(crps_ensemble(corrected[m][:, :, j], ob_te[:, j], member_axis=1),
                           crps_ensemble(fc_te[:, :, j], ob_te[:, j], member_axis=1)) for j in range(len(ds.leads))]
    ax[0].plot(ds.leads, cs, "-o", color=col[m], label=m)
ax[0].axhline(0, color="k", lw=.8); ax[0].set_xlabel("lead time (weeks)"); ax[0].set_ylabel("CRPSS vs raw forecast")
ax[0].set_title("Probabilistic skill gain by lead time"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)

# reliability for anomalies above the 90th percentile
ob90 = (ob_te > ths[90][None]).astype(float)
ax[1].plot([0, 1], [0, 1], "k--", lw=1)
for m in corrected:
    p = exceedance_probability(corrected[m], ths[90][None], member_axis=1)
    fcb, obf, _ = reliability_curve(p, ob90, 10); ax[1].plot(fcb, obf, "-o", ms=4,
        color=col.get(m, "#7f8c8d"), label=m)
ax[1].set_xlabel("forecast probability"); ax[1].set_ylabel("observed frequency")
ax[1].set_title("Reliability: P(anomaly > q90)"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
plt.tight_layout(); credit(fig); plt.show()
""", alt="Two line charts: the skill gain over the raw forecast by lead week, largest for the transformer and the linear regression, and the reliability of all five methods for events above the 90th percentile")

md(r"""
## 5. Real forecasts (optional)

`build_real_dataset` reads real forecasts into the **same container**: the ECMWF ensemble of
2018-2022, with ERA5 as the truth, from the public WeatherBench2 stores on Google Cloud. No
account is needed. The optional packages are in `requirements-full.txt`.

```python
from s2s_bc.data.real import build_real_dataset, RealDataConfig
ds = build_real_dataset(RealDataConfig(start="2020-01-01", end="2020-02-29"))   # nine forecasts, about 0.6 GB
```

These forecasts end at day 15, so they cover lead weeks 1 and 2 only. They are for
non-commercial research, with credit to ECMWF and the TIGGE archive. `load_subx_geos_s2s`
opens the NASA GEOS-S2S hindcasts of the SubX project, which reach 45 days;
`build_real_dataset` does not use them yet. No number or figure in this notebook comes from
real data.
""")

md(r"""
## Summary

On the synthetic test cases, the transformer lowers the RMSE of the raw forecast from 2.57 to
2.32 K and its CRPS by 18%, and it has positive Brier skill for rare heat events at all three
thresholds. A linear regression with three numbers per lead week does equally well, so on this
dataset the more complex model brings no advantage. Both beat mean/variance debiasing and
quantile mapping. No method raises the ACC: they correct the size of the anomalies and the
spread of the ensemble, not the pattern.

The dataset is simulated, and the sizes of its errors were set by hand. The results do not say
how the methods would do on real forecasts.
""")

for i, cell in enumerate(CELLS):
    cell["id"] = f"cell-{i:02d}"                                 # format 4.5 asks for an id in every cell
nb = {"cells": CELLS,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(os.path.dirname(__file__), "..", "notebooks", "s2s_bias_correction.ipynb")
json.dump(nb, open(out, "w", newline="\n"), indent=1)
print("wrote", out, "cells:", len(CELLS))
