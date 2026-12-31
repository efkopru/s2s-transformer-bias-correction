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

from .benchmark import NAMES
from .figure_credit import add_credit

# four hues that also stay apart for color-blind readers; the raw forecast is gray and dashed
COLORS = {"RAW": "#6c7a7d", "MeanVarDebias": "#257de0", "QuantileMapping": "#00b894",
          "LinearRegression": "#f2a600", "Transformer": "#c0392b"}
MARKERS = {"RAW": "s", "MeanVarDebias": "^", "QuantileMapping": "D",
           "LinearRegression": "v", "Transformer": "o"}
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.axisbelow": True})


TITLES = {"crpss_by_lead": "Probabilistic skill gain by lead time", "rmse_by_lead": "Deterministic error by lead time",
          "spread_error": "Ensemble spread divided by the error", "reliability": "Reliability for anomalies above the 90th percentile",
          "rank_histogram": "Rank histograms", "extreme_bss": "Extreme-event skill", "training_curve": "Training convergence",
          "gpd_tail": "Return levels of heat anomalies estimated from the training cases", "example_maps": "Week 4 of one extreme case"}


def _save(fig, path, tight=True):
    """Save a figure, close it and write the author's credit below it."""
    if tight:
        fig.tight_layout()
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    name = os.path.splitext(os.path.basename(path))[0]
    add_credit(path, TITLES.get(name, name))


def _line(ax, x, y, method):
    ax.plot(x, y, "--" if method == "RAW" else "-", marker=MARKERS[method], ms=6, lw=2,
            color=COLORS[method], label=NAMES[method])


def extreme_case(truth, corr, lead_j):
    """The test case with the largest anomaly at one lead: its truth and the ensemble means."""
    case = int(np.argmax(np.abs(truth[:, lead_j]).reshape(truth.shape[0], -1).max(1)))
    means = {m: fc[case].mean(axis=0)[lead_j] for m, fc in corr.items()}      # fc[case]: (M, T, H, W)
    return truth[case, lead_j], means


def make_all(results: Dict, outdir: str) -> Dict[str, str]:
    os.makedirs(outdir, exist_ok=True)
    methods, leads = results["methods"], results["leads"]
    pl = results["per_lead"]
    paths = {}

    # 1. CRPSS vs lead
    fig, ax = plt.subplots(figsize=(6.2, 4))
    for m in methods:
        if m == "RAW":
            continue
        _line(ax, leads, pl[m]["CRPSS"], m)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("lead time (weeks)"); ax.set_ylabel("CRPSS vs raw forecast")
    ax.set_title("Probabilistic skill gain by lead time"); ax.legend()
    paths["crpss_by_lead"] = os.path.join(outdir, "crpss_by_lead.png"); _save(fig, paths["crpss_by_lead"])

    # 2. RMSE vs lead
    fig, ax = plt.subplots(figsize=(6.2, 4))
    for m in methods:
        _line(ax, leads, pl[m]["RMSE"], m)
    ax.set_xlabel("lead time (weeks)"); ax.set_ylabel("RMSE (K)")
    ax.set_title("Deterministic error by lead time"); ax.legend()
    paths["rmse_by_lead"] = os.path.join(outdir, "rmse_by_lead.png"); _save(fig, paths["rmse_by_lead"])

    # 3. spread-error ratio by lead
    fig, ax = plt.subplots(figsize=(6.2, 4))
    for m in methods:
        _line(ax, leads, pl[m]["spread_err"], m)
    ax.axhline(1, color="k", ls=":", lw=1.2, label="spread = error")
    ax.set_xlabel("lead time (weeks)"); ax.set_ylabel("spread / RMSE")
    ax.set_ylim(0, 1.3); ax.set_title("Spread of the ensemble divided by its error"); ax.legend(fontsize=8, ncol=2, loc="lower right")
    paths["spread_error"] = os.path.join(outdir, "spread_error.png"); _save(fig, paths["spread_error"])

    # 4. reliability diagram (anomaly above the 90th percentile)
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    for m in methods:
        r = results["reliability"][m]
        fc = [np.nan if v is None else v for v in r["fc"]]
        ob = [np.nan if v is None else v for v in r["obs"]]
        _line(ax, fc, ob, m)
    ax.set_xlabel("forecast probability"); ax.set_ylabel("observed frequency")
    ax.set_title("Reliability: P(anomaly > q90)"); ax.legend(fontsize=8)
    paths["reliability"] = os.path.join(outdir, "reliability.png"); _save(fig, paths["reliability"])

    # 5. rank histograms (raw vs transformer)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
    for ax, m in zip(axes, ("RAW", "Transformer")):
        rh = np.array(results["rank_hist"][m], float); rh /= rh.sum()
        ax.bar(np.arange(rh.size), rh, color=COLORS[m], alpha=0.85)
        ax.axhline(1.0 / rh.size, color="k", ls="--", lw=1)       # flat = calibrated
        ax.set_xticks(range(0, rh.size, 4))
        ax.set_title(NAMES[m]); ax.set_xlabel("ensemble members below the truth")
    axes[0].set_ylabel("frequency"); fig.suptitle("Rank histograms")
    paths["rank_histogram"] = os.path.join(outdir, "rank_histogram.png"); _save(fig, paths["rank_histogram"])

    # 6. extreme BSS vs threshold
    fig, ax = plt.subplots(figsize=(6.2, 4))
    qs = results["extreme_bss"]["q"]
    for m in methods:
        _line(ax, qs, results["extreme_bss"][m], m)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("event: anomaly above this percentile of the training cases")
    ax.set_ylabel("Brier skill score vs climatology")
    ax.set_title("Extreme-event skill (rare heat events)"); ax.legend(fontsize=8); ax.set_xticks(qs)
    paths["extreme_bss"] = os.path.join(outdir, "extreme_bss.png"); _save(fig, paths["extreme_bss"])

    # 7. training curve
    h = results["training"]
    epoch = np.array(h["epoch"]) + 1
    skill = 1 - np.array(h["val_crps"], float) / h["crps_val_raw"]
    best = int(np.argmax(skill))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))
    ax1.plot(epoch, h["train_loss"], color="#34495e", lw=2)
    ax1.set_xlabel("epoch"); ax1.set_ylabel("CRPS + 0.3 x MSE"); ax1.set_title("Training loss")
    ax2.plot(epoch, skill, "-o", color=COLORS["Transformer"], lw=2, ms=5)
    ax2.plot(epoch[best], skill[best], "o", ms=11, mfc="none", mec="k", label=f"kept: epoch {epoch[best]}")
    ax2.set_xlabel("epoch"); ax2.set_ylabel("CRPSS vs raw forecast"); ax2.set_title("Skill on the validation cases")
    ax2.legend(loc="lower right", fontsize=8)
    paths["training_curve"] = os.path.join(outdir, "training_curve.png"); _save(fig, paths["training_curve"])

    # 8. GPD tail / return levels
    g = results["gpd"]
    fig, ax = plt.subplots(figsize=(6.2, 4))
    ax.plot(g["return_periods"], g["return_levels"], "s-", color="#34495e", lw=2)
    ax.set_xscale("log"); ax.set_xlabel("return period (years)")
    ax.set_ylabel("return level (K anomaly)")
    ax.set_title("Return levels estimated from the training cases\n(one grid point, Generalized Pareto fit)")
    ax.set_xticks(g["return_periods"]); ax.set_xticklabels(g["return_periods"]); ax.minorticks_off()
    paths["gpd_tail"] = os.path.join(outdir, "gpd_tail.png"); _save(fig, paths["gpd_tail"])

    # 9. example forecast maps (one extreme case, one lead)
    arr = results["_arrays"]
    truth = arr["truth"]; corr = arr["corr"]
    lead_j = min(3, len(leads) - 1)
    field, means = extreme_case(truth, corr, lead_j)
    show = [("Truth", field)] + [(NAMES[m], means[m]) for m in ("RAW", "LinearRegression", "Transformer")]
    vlim = np.max([np.abs(v).max() for _, v in show])
    row, col = np.unravel_index(np.argmax(np.abs(field)), field.shape)        # the extreme itself
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    for ax, (name, field) in zip(axes, show):
        im = ax.imshow(field, cmap="RdBu_r", vmin=-vlim, vmax=vlim, origin="lower")
        ax.plot(col, row, "x", color="w", ms=8, mew=2.2); ax.plot(col, row, "x", color="k", ms=7, mew=1)
        ax.set_title(f"{name}\n{field[row, col]:+.1f} K at the cross", fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="anomaly (K)")
    fig.suptitle(f"Week {leads[lead_j]} of one extreme case: the truth and three ensemble means", y=1.08)
    paths["example_maps"] = os.path.join(outdir, "example_maps.png")
    _save(fig, paths["example_maps"], tight=False)

    return paths
