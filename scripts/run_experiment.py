#!/usr/bin/env python3
# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Run the full S2S bias-correction benchmark and write results + figures.

Usage:  python scripts/run_experiment.py [epochs]

Outputs:
    results/metrics.json     all skill scores, per-lead breakdown, training history
    results/summary.txt      human-readable table
    docs/figures/*.png       result figures used by the notebook and Pages site
    results/DONE             sentinel written on success
"""
import json
import os
import sys
import time

import numpy as np


def _san(o):
    if isinstance(o, dict):
        return {k: _san(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_san(x) for x in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return _san(o.tolist())
    return o


sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from s2s_bc.config import SyntheticConfig, ModelConfig, TrainConfig
from s2s_bc.data import generate_s2s_dataset, temporal_split
from s2s_bc.eval.benchmark import run_benchmark
from s2s_bc.eval.figures import make_all

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
FIGS = os.path.join(ROOT, "docs", "figures")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)


def main():
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] generating synthetic S2S dataset ...", flush=True)
    ds = generate_s2s_dataset(SyntheticConfig())
    tr, te = temporal_split(ds, 0.70)
    print(f"  shapes: {ds.shape}  train={tr.size} test={te.size}", flush=True)

    model_cfg = ModelConfig(d_model=64, depth=2, n_heads=4, patch=4)
    train_cfg = TrainConfig(epochs=epochs, batch_cases=32, lr=2.5e-3)  # tuned defaults (tail_weight 2.5, mse_weight 0.3)
    print(f"[{time.strftime('%H:%M:%S')}] training transformer ({epochs} epochs) + baselines ...", flush=True)
    results = run_benchmark(ds, tr, te, model_cfg, train_cfg, verbose=True)
    results["timing_sec"] = round(time.time() - t0, 1)
    results["config"] = dict(synthetic=ds.meta["config"], model=model_cfg.__dict__,
                             train=train_cfg.__dict__)

    print(f"[{time.strftime('%H:%M:%S')}] rendering figures ...", flush=True)
    fig_paths = make_all(results, FIGS)
    results["figures"] = {k: "figures/" + os.path.basename(v) for k, v in fig_paths.items()}

    arrays = results.pop("_arrays")
    with open(os.path.join(RES, "metrics.json"), "w") as f:
        json.dump(_san(results), f, indent=2)
    _write_summary(results, os.path.join(RES, "summary.txt"))

    # also export a tiny real-data slice placeholder note for the figures dir
    open(os.path.join(RES, "DONE"), "w").write(f"ok {results['timing_sec']}s\n")
    print(f"[{time.strftime('%H:%M:%S')}] DONE in {results['timing_sec']}s", flush=True)
    print(open(os.path.join(RES, "summary.txt")).read(), flush=True)


def _write_summary(r, path):
    lines = ["S2S bias correction -- test-set skill (anomaly space)\n",
             f"grid {r['shapes']}  |  transformer params {r['n_params']}  |  {r['timing_sec']}s\n",
             f"{'method':16s} {'RMSE':>6s} {'ACC':>6s} {'CRPS':>6s} {'CRPSS_raw':>10s} "
             f"{'CRPSS_clim':>11s} {'sprd/err':>9s} {'BSS_q90':>8s} {'BSS_q95':>8s} {'BSS_q98':>8s}"]
    for m in r["methods"]:
        a = r["aggregate"][m]
        lines.append(f"{m:16s} {a['RMSE']:6.3f} {a['ACC']:6.3f} {a['CRPS']:6.3f} "
                     f"{a['CRPSS_raw']:+10.3f} {a['CRPSS_clim']:+11.3f} {a['spread_err']:9.2f} "
                     f"{a['BSS_q90']:+8.3f} {a['BSS_q95']:+8.3f} {a['BSS_q98']:+8.3f}")
    open(path, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
