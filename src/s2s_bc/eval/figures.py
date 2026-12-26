# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Publication-style result figures (matplotlib, Agg backend)."""
from __future__ import annotations

import os
from typing import Dict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .figure_credit import add_credit

COLORS = {"RAW": "#7f8c8d", "MeanVarDebias": "#2980b9",
          "QuantileMapping": "#27ae60", "Transformer": "#e74c3c"}
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.axisbelow": True})


TITLES = {"crpss_by_lead": "Probabilistic skill gain by lead time", "rmse_by_lead": "Deterministic error by lead time",
          "spread_error": "Ensemble dispersion", "reliability": "Reliability of the 90th-percentile heatwave event",
          "rank_histogram": "Rank histograms", "extreme_bss": "Extreme-event skill", "training_curve": "Training convergence",
          "gpd_tail": "Heatwave return levels", "example_maps": "Forecast anomaly maps of one extreme case"}


def _save(fig, path, tight=True):
    """Save a figure, close it and write the author's credit below it."""
    if tight:
        fig.tight_layout()
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    name = os.path.splitext(os.path.basename(path))[0]
    add_credit(path, TITLES.get(name, name))


def make_all(results: Dict, outdir: str) -> Dict[str, str]:
    os.makedirs(outdir, exist_ok=True)
    methods, leads = results["methods"], results["leads"]
    pl, agg = results["per_lead"], results["aggregate"]
    paths = {}

    # 1. CRPSS vs lead
    fig, ax = plt.subplots(figsize=(6.2, 4))
    for m in methods:
        if m == "RAW":
            continue
        ax.plot(leads, pl[m]["CRPSS"], "-o", color=COLORS[m], label=m, lw=2)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("lead time (weeks)"); ax.set_ylabel("CRPSS vs raw model")
    ax.set_title("Probabilistic skill gain by lead time"); ax.legend()
    paths["crpss_by_lead"] = os.path.join(outdir, "crpss_by_lead.png"); _save(fig, paths["crpss_by_lead"])

    # 2. RMSE vs lead
    fig, ax = plt.subplots(figsize=(6.2, 4))
    for m in methods:
        ax.plot(leads, pl[m]["RMSE"], "-o", color=COLORS[m], label=m, lw=2)
    ax.set_xlabel("lead time (weeks)"); ax.set_ylabel("RMSE (K)")
    ax.set_title("Deterministic error by lead time"); ax.legend()
    paths["rmse_by_lead"] = os.path.join(outdir, "rmse_by_lead.png"); _save(fig, paths["rmse_by_lead"])

    # 3. spread-error ratio by lead (calibration)
    fig, ax = plt.subplots(figsize=(6.2, 4))
    for m in ("RAW", "Transformer"):
        ax.plot(leads, pl[m]["spread_err"], "-o", color=COLORS[m], label=m, lw=2)
    ax.axhline(1, color="k", ls="--", lw=1, label="calibrated")
    ax.set_xlabel("lead time (weeks)"); ax.set_ylabel("spread / RMSE")
    ax.set_title("Ensemble dispersion (1 = calibrated)"); ax.legend()
    paths["spread_error"] = os.path.join(outdir, "spread_error.png"); _save(fig, paths["spread_error"])

    # 4. reliability diagram (q90 heatwave event)
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    for m in methods:
        r = results["reliability"][m]
        fc = [np.nan if v is None else v for v in r["fc"]]
        ob = [np.nan if v is None else v for v in r["obs"]]
        ax.plot(fc, ob, "-o", color=COLORS[m], label=m, ms=4)
    ax.set_xlabel("forecast probability"); ax.set_ylabel("observed frequency")
    ax.set_title("Reliability: P(anomaly > q90)"); ax.legend(fontsize=8)
    paths["reliability"] = os.path.join(outdir, "reliability.png"); _save(fig, paths["reliability"])

    # 5. rank histograms (raw vs transformer)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
    for ax, m in zip(axes, ("RAW", "Transformer")):
        rh = np.array(results["rank_hist"][m], float); rh /= rh.sum()
        ax.bar(np.arange(rh.size), rh, color=COLORS[m], alpha=0.85)
        ax.axhline(1.0 / rh.size, color="k", ls="--", lw=1)
        ax.set_title(f"{m} rank histogram"); ax.set_xlabel("rank of obs in ensemble")
    axes[0].set_ylabel("frequency")
    paths["rank_histogram"] = os.path.join(outdir, "rank_histogram.png"); _save(fig, paths["rank_histogram"])

    # 6. extreme BSS vs threshold
    fig, ax = plt.subplots(figsize=(6.2, 4))
    qs = results["extreme_bss"]["q"]
    for m in methods:
        ax.plot(qs, results["extreme_bss"][m], "-o", color=COLORS[m], label=m, lw=2)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("event threshold (climatological percentile)")
    ax.set_ylabel("Brier skill score vs climatology")
    ax.set_title("Extreme-event skill (heatwave exceedance)"); ax.legend(fontsize=8); ax.set_xticks(qs)
    paths["extreme_bss"] = os.path.join(outdir, "extreme_bss.png"); _save(fig, paths["extreme_bss"])

    # 7. training curve
    h = results["training"]
    fig, ax1 = plt.subplots(figsize=(6.2, 4))
    ax1.plot(h["epoch"], h["train_loss"], color="#34495e", lw=2, label="train loss (tail-wtd CRPS)")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("train loss")
    vc = np.array(h["val_crps"], float); ep = np.array(h["epoch"]); ok = ~np.isnan(vc)
    if ok.any():
        ax2 = ax1.twinx()
        skill = 1 - vc[ok] / h["crps_val_raw"]
        ax2.plot(ep[ok], skill, "o-", color=COLORS["Transformer"], label="val CRPSS vs raw")
        ax2.set_ylabel("val CRPSS vs raw")
        ax2.legend(loc="center right", fontsize=8)
    ax1.legend(loc="upper right", fontsize=8); ax1.set_title("Training convergence")
    paths["training_curve"] = os.path.join(outdir, "training_curve.png"); _save(fig, paths["training_curve"])

    # 8. GPD tail / return levels
    g = results["gpd"]
    fig, ax = plt.subplots(figsize=(6.2, 4))
    ax.plot(g["return_periods"], g["return_levels"], "s-", color="#8e44ad", lw=2)
    ax.set_xscale("log"); ax.set_xlabel("return period (years)")
    ax.set_ylabel("return level (K anomaly)")
    ax.set_title(f"GPD heatwave return levels (xi={g['xi']:.2f}, sigma={g['sigma']:.2f})")
    ax.set_xticks(g["return_periods"]); ax.set_xticklabels(g["return_periods"])
    paths["gpd_tail"] = os.path.join(outdir, "gpd_tail.png"); _save(fig, paths["gpd_tail"])

    # 9. example forecast maps (one extreme case, one lead)
    arr = results["_arrays"]
    truth = arr["truth"]; corr = arr["corr"]
    lead_j = min(3, len(leads) - 1)
    case = int(np.argmax(np.abs(truth[:, lead_j]).reshape(truth.shape[0], -1).max(1)))
    show = [("Truth", truth[case, lead_j])] + \
           [(m, corr[m][case].mean(1)[lead_j]) for m in ("RAW", "QuantileMapping", "Transformer")]
    vlim = np.max([np.abs(v).max() for _, v in show])
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    for ax, (name, field) in zip(axes, show):
        im = ax.imshow(field, cmap="RdBu_r", vmin=-vlim, vmax=vlim, origin="lower")
        ax.set_title(name); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="anomaly (K)")
    fig.suptitle(f"Forecast anomaly, week {leads[lead_j]} (extreme case)", y=1.02)
    paths["example_maps"] = os.path.join(outdir, "example_maps.png")
    _save(fig, paths["example_maps"], tight=False)

    return paths
