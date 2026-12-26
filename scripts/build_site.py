#!/usr/bin/env python3
# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Build docs/index.html (the GitHub Pages results page) from results/metrics.json.

Numbers are inlined so the page is fully static (works on Pages and from file://).
"""
import json, os

ROOT = os.path.join(os.path.dirname(__file__), "..")
M = json.load(open(os.path.join(ROOT, "results", "metrics.json")))
DOCS = os.path.join(ROOT, "docs")

COLS = [("RMSE", "RMSE (K)", "min"), ("ACC", "ACC", "max"), ("CRPS", "CRPS (K)", "min"),
        ("CRPSS_raw", "CRPSS vs raw", "max"), ("CRPSS_clim", "CRPSS vs clim", "max"),
        ("spread_err", "spread/err", "one"), ("BSS_q90", "BSS q90", "max"),
        ("BSS_q95", "BSS q95", "max"), ("BSS_q98", "BSS q98", "max")]
agg = M["aggregate"]; methods = M["methods"]


def best_method(key, mode):
    vals = {m: agg[m][key] for m in methods}
    if mode == "min":
        return min(vals, key=vals.get)
    if mode == "max":
        return max(vals, key=vals.get)
    return min(vals, key=lambda m: abs(vals[m] - 1.0))


best = {key: best_method(key, mode) for key, _, mode in COLS}

rows = ""
for m in methods:
    cls = ' class="hl"' if m == "Transformer" else ""
    cells = f'<td class="name">{m}</td>'
    for key, _, mode in COLS:
        v = agg[m][key]
        b = " best" if best[key] == m else ""
        sign = "+" if (mode == "max" and v >= 0) else ""
        cells += f'<td class="num{b}">{sign}{v:.3f}</td>'
    rows += f"<tr{cls}>{cells}</tr>\n"
header = "".join(f"<th>{label}</th>" for _, label, _ in COLS)

FIG_ORDER = [("crpss_by_lead", "Probabilistic skill (CRPSS vs the raw model) by lead time. The transformer's advantage grows with lead — exactly where S2S forecasts are weakest."),
             ("rmse_by_lead", "Deterministic error (RMSE) by lead time."),
             ("example_maps", "An extreme case at week 4: the raw ensemble compresses the warm anomaly; the transformer restores its magnitude."),
             ("reliability", "Reliability for the q90 heatwave event — proximity to the diagonal indicates calibrated probabilities."),
             ("rank_histogram", "Rank histograms: the raw ensemble is U-shaped (under-dispersed); the transformer is far flatter (calibrated)."),
             ("spread_error", "Ensemble dispersion (spread/RMSE); 1.0 is perfectly calibrated."),
             ("extreme_bss", "Extreme-event Brier skill vs climatology across thresholds."),
             ("gpd_tail", "Generalised-Pareto heatwave return levels from the peaks-over-threshold fit."),
             ("training_curve", "Training convergence of the NumPy transformer (tail-weighted CRPS + MSE).")]
figs = M.get("figures", {})
fig_html = ""
for key, cap in FIG_ORDER:
    rel = figs.get(key, f"figures/{key}.png")
    fig_html += f'<figure><img src="{rel}" alt="{key}" loading="lazy"><figcaption>{cap}</figcaption></figure>\n'

sh = M["shapes"]; tr = M["training"]
best_val = tr.get("best_val_crps")
crpss_lead = M["per_lead"]["Transformer"]["CRPSS"]

HTML = f"""<!doctype html>
<!-- Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
     Text, tables and figures: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Code: MIT. -->
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Transformer bias correction for S2S forecasts</title>
<meta name="author" content="Esad Kopru"><meta name="copyright" content="© 2026 Esad Kopru">
<link rel="author" href="https://www.ekopru.com/"><link rel="license" href="https://creativecommons.org/licenses/by/4.0/">
<style>
  :root {{ --fg:#1a2230; --mut:#5b6b82; --bg:#f6f8fb; --card:#fff; --line:#e2e8f0;
           --accent:#e74c3c; --good:#178a4c; --good-bg:#e8f6ee; --hl:#fff6f4; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
          color:var(--fg); background:var(--bg); line-height:1.6; }}
  .wrap {{ max-width:1020px; margin:0 auto; padding:40px 22px 80px; }}
  header h1 {{ font-size:30px; margin:0 0 6px; letter-spacing:-.02em; }}
  .sub {{ color:var(--mut); font-size:17px; margin:0 0 18px; }}
  .by {{ margin:0 0 8px; color:var(--mut); }} .by a {{ color:var(--fg); font-weight:600; }}
  .links a {{ display:inline-block; margin-right:14px; color:var(--accent); text-decoration:none; font-weight:600; }}
  .links a:hover {{ text-decoration:underline; }}
  .cards {{ display:flex; gap:14px; flex-wrap:wrap; margin:26px 0; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px 18px; flex:1; min-width:150px; }}
  .card .v {{ font-size:24px; font-weight:700; color:var(--accent); }}
  .card .k {{ font-size:13px; color:var(--mut); }}
  h2 {{ font-size:21px; margin:42px 0 12px; }}
  p {{ color:#33415c; }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--line);
           border-radius:12px; overflow:hidden; font-variant-numeric:tabular-nums; font-size:14px; }}
  th,td {{ padding:9px 10px; text-align:right; border-bottom:1px solid var(--line); }}
  th {{ background:#eef2f7; font-weight:600; color:#33415c; font-size:12.5px; }}
  td.name,th:first-child {{ text-align:left; font-weight:600; }}
  tr.hl td {{ background:var(--hl); }}
  td.best {{ font-weight:800; color:var(--good); background:var(--good-bg); }}
  tr.hl td.best {{ background:#ffe9e3; color:var(--accent); }}
  .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:22px; margin-top:18px; }}
  figure {{ margin:0; background:var(--card); border:1px solid var(--line); border-radius:12px; padding:12px; }}
  figure img {{ width:100%; height:auto; border-radius:6px; }}
  figcaption {{ font-size:13px; color:var(--mut); margin-top:8px; }}
  code {{ background:#eef2f7; padding:1px 6px; border-radius:5px; font-size:13px; }}
  .note {{ font-size:13.5px; color:var(--mut); border-left:3px solid var(--line); padding:4px 0 4px 14px; margin:18px 0; }}
  footer {{ margin-top:50px; color:var(--mut); font-size:13px; border-top:1px solid var(--line); padding-top:18px; }}
  footer p {{ color:inherit; margin:10px 0 0; }} footer strong, .ref {{ color:var(--fg); }} footer a {{ color:inherit; }}
  .ref {{ overflow-wrap:anywhere; user-select:all; -webkit-user-select:all; }}
  @media (max-width:720px) {{ .grid {{ grid-template-columns:1fr; }} table {{ font-size:12px; }} }}
</style></head>
<body><div class="wrap">
<header>
  <h1>Transformer-based bias correction &amp; extreme-event calibration for S2S forecasts</h1>
  <p class="by">By <a rel="author" href="https://www.ekopru.com/">Esad Kopru</a></p>
  <p class="sub">A Space-Time Transformer post-processes subseasonal-to-seasonal ensemble forecasts —
     correcting bias, calibrating spread, and sharpening extremes — benchmarked with ACC, RMSE, CRPS, CRPSS and Brier skill.</p>
  <p class="links">
    <a href="https://github.com/efkopru/s2s-transformer-bias-correction">GitHub repository</a>
    <a href="notebook.html">Executable notebook</a>
    <a href="https://github.com/efkopru/s2s-transformer-bias-correction/blob/main/notebooks/s2s_bias_correction.ipynb">Notebook source</a>
  </p>
</header>

<div class="cards">
  <div class="card"><div class="v">+{agg['Transformer']['CRPSS_raw']:.3f}</div><div class="k">CRPSS vs raw (transformer)</div></div>
  <div class="card"><div class="v">{agg['Transformer']['RMSE']:.2f} K</div><div class="k">test RMSE (best of all methods)</div></div>
  <div class="card"><div class="v">+{crpss_lead[-1]:.2f}</div><div class="k">CRPSS at week {M['leads'][-1]}</div></div>
  <div class="card"><div class="v">{M['n_params']:,}</div><div class="k">trainable parameters</div></div>
</div>

<h2>Test-set skill</h2>
<p>Held-out test set ({sh['N']}-case dataset, {sh['T']} lead weeks on a {sh['H']}&times;{sh['W']} grid), evaluated on anomalies.
   <strong>Green</strong> = best in column; the transformer row is highlighted. Lower is better for RMSE/CRPS; for spread/err, 1.0 is calibrated.</p>
<table><thead><tr><th>method</th>{header}</tr></thead><tbody>
{rows}</tbody></table>
<p class="note">The transformer leads on every aggregate score — deterministic (RMSE, ACC), probabilistic (CRPS, CRPSS) and
   moderate-extreme (BSS q90). <strong>MeanVarDebias</strong> fixes dispersion only; <strong>QuantileMapping</strong> fixes the
   marginal distribution but not dispersion; the transformer fixes both jointly and conditions on the large-scale state.</p>

<h2>Results</h2>
<div class="grid">
{fig_html}</div>

<h2>Method</h2>
<p>Each forecast case — ensemble-mean and ensemble-spread anomaly fields — is split into spatial patches; every
   (lead, patch) pair is a token and the model applies full <strong>space-time self-attention</strong>. The head emits a
   per-gridpoint mean correction and a per-token spread inflation, trained on a <strong>tail-weighted CRPS + mean-anchoring
   MSE</strong> objective. The reference model is implemented in pure NumPy with a hand-written autograd engine (gradient-checked
   against finite differences); a parity <strong>PyTorch</strong> version is provided for GPU training on real data.</p>

<p class="note">Reproducibility: the figures and table above are produced on a physically-motivated <em>synthetic</em> S2S dataset so
   the pipeline runs anywhere with no downloads. The same code runs on real <strong>ERA5 + WeatherBench2 S2S</strong> forecasts
   (public, anonymous Zarr on Google Cloud) via <code>s2s_bc.data.real.build_real_dataset</code>; the NASA GEOS-S2S path is wired
   through the IRI SubX endpoint.</p>

<footer>Generated from <code>results/metrics.json</code> · transformer best-validation CRPS = {best_val:.4f} ·
   training wall-time {M.get('timing_sec','?')} s on CPU.
<p><strong>© 2026 Esad Kopru.</strong> You may copy or adapt the text, tables and figures of this page if you name Esad Kopru, link to the
   project and to the license, <a rel="license" href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>, and say what you changed.
   The code is under the <a href="https://github.com/efkopru/s2s-transformer-bias-correction/blob/main/LICENSE">MIT license</a>: every copy
   keeps the license and the line “Copyright (c) 2026 Esad Kopru”.</p>
<p>The reference to use: <span class="ref">Kopru, Esad (2026). <cite>S2S Bias Correction: a Space-Time Transformer for Subseasonal Forecast
   Calibration</cite>. https://github.com/efkopru/s2s-transformer-bias-correction. Licensed CC BY 4.0.</span></p></footer>
</div></body></html>
"""
open(os.path.join(DOCS, "index.html"), "w", encoding="utf-8", newline="\n").write(HTML)
print("wrote docs/index.html", len(HTML), "bytes")
