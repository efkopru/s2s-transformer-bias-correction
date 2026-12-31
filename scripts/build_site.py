#!/usr/bin/env python3
# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Build docs/index.html (the GitHub Pages results page) from results/metrics.json.

Numbers are inlined so the page is fully static (works on Pages and from file://).  If the
executed notebook is there (docs/notebook.html), its pictures get their descriptions.
"""
import json, os

ROOT = os.path.join(os.path.dirname(__file__), "..")
M = json.load(open(os.path.join(ROOT, "results", "metrics.json")))
DOCS = os.path.join(ROOT, "docs")

COLS = [("RMSE", "RMSE (K)", "min"), ("ACC", "ACC", "max"), ("CRPS", "CRPS (K)", "min"),
        ("CRPSS_raw", "CRPSS vs raw", "max"), ("CRPSS_clim", "CRPSS vs climatology", "max"),
        ("spread_err", "spread/err", "one"), ("BSS_q90", "BSS q90", "max"),
        ("BSS_q95", "BSS q95", "max"), ("BSS_q98", "BSS q98", "max")]
agg = M["aggregate"]; methods = M["methods"]; names = M["names"]


def best_value(key, mode):
    """The best value of a column, or None when the methods differ by no more than 0.01."""
    vals = [round(agg[m][key], 3) for m in methods]
    if max(vals) - min(vals) < 0.0101:
        return None
    if mode == "one":                                             # as close to 1 as possible
        return min(vals, key=lambda v: abs(v - 1.0))
    return min(vals) if mode == "min" else max(vals)


best = {key: best_value(key, mode) for key, _, mode in COLS}

rows = ""
for m in methods:
    cls = ' class="hl"' if m == "Transformer" else ""
    cells = f'<td class="name">{names[m]}</td>'
    for key, _, mode in COLS:
        v = agg[m][key]
        b = " best" if best[key] is not None and abs(round(v, 3) - best[key]) < 0.0101 else ""
        sign = "+" if (mode == "max" and v >= 0) else ""
        cells += f'<td class="num{b}">{sign}{v:.3f}</td>'
    rows += f"<tr{cls}>{cells}</tr>\n"
header = "".join(f"<th>{label}</th>" for _, label, _ in COLS)

tf, lr, raw = agg["Transformer"], agg["LinearRegression"], agg["RAW"]
clim = M["per_lead"]["Transformer"]["CRPSS_clim"]
FIG_ORDER = [("crpss_by_lead", "Line chart of the skill gain over the raw forecast, weeks 1 to 6",
              "Probabilistic skill against the raw forecast (CRPSS) by lead time. The gain of the transformer and of the regression is largest "
              "in weeks 5 and 6, where the raw forecast is worse than climatology. Against climatology, the skill of the transformer falls "
              f"from {clim[0]:.2f} in week 1 to {clim[-1]:.2f} in week 6."),
             ("rmse_by_lead", "Line chart of the error by lead time", "Error of the ensemble mean (RMSE) by lead time."),
             ("example_maps", "Four maps of week 4: truth, raw forecast, linear regression and transformer",
              "An extreme case in week 4. No ensemble mean comes near the extreme at the cross. Both corrections pull the mean toward "
              "zero, because in week 4 much of the raw signal is error."),
             ("reliability", "Reliability diagram for events above the 90th percentile",
              "Reliability for events above the 90th percentile: the closer to the diagonal, the better the probabilities."),
             ("rank_histogram", "Rank histograms of the raw forecast and the transformer",
              "How many ensemble members lie below the truth. For the raw forecast the histogram is U-shaped (its ensemble is too narrow); for the "
              "transformer it is much flatter but higher in the middle (its ensemble is slightly too wide)."),
             ("spread_error", "Line chart of spread divided by error, by lead time", "Spread of the ensemble divided by the error of its mean; at 1 they match."),
             ("extreme_bss", "Line chart of Brier skill at three thresholds",
              "Brier skill for rare heat events, weeks 1 to 6 together. Below zero is worse than always forecasting the climatological chance (10, 5 and 2%)."),
             ("gpd_tail", "Line chart of return levels for 2 to 50 years",
              "The anomaly that one grid point exceeds once in 2 to 50 years, estimated from the training cases with a Generalized Pareto fit. "
              "These cases cover only seven years, so the levels for 10 years and more are rough."),
             ("training_curve", "Two line charts: training loss, and skill on the validation cases",
              "Training of the NumPy transformer: the loss on the fitted cases, and the skill on the validation cases, which choose the epoch.")]
figs = M.get("figures", {})
fig_html = ""
for key, alt, cap in FIG_ORDER:
    rel = figs.get(key, f"figures/{key}.png")
    fig_html += f'<figure><img src="{rel}" alt="{alt}" loading="lazy"><figcaption>{cap}</figcaption></figure>\n'

sh = M["shapes"]; tr = M["training"]
best_epoch = 1 + min(range(len(tr["val_crps"])), key=tr["val_crps"].__getitem__)

HTML = f"""<!doctype html>
<!-- Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
     Text, tables and figures: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Code: MIT. -->
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Transformer bias correction for simulated S2S forecasts</title>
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
  .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:22px; margin-top:18px; }}
  figure {{ margin:0; background:var(--card); border:1px solid var(--line); border-radius:12px; padding:12px; }}
  figure img {{ width:100%; height:auto; border-radius:6px; }}
  figcaption {{ font-size:13px; color:var(--mut); margin-top:8px; }}
  code {{ background:#eef2f7; padding:1px 6px; border-radius:5px; font-size:13px; }}
  .note {{ font-size:13.5px; color:var(--mut); border-left:3px solid var(--line); padding:4px 0 4px 14px; margin:18px 0; }}
  footer {{ margin-top:50px; color:var(--mut); font-size:13px; border-top:1px solid var(--line); padding-top:18px; }}
  footer p {{ color:inherit; margin:10px 0 0; }} footer strong, .ref {{ color:var(--fg); }} footer a {{ color:inherit; }}
  .ref {{ overflow-wrap:anywhere; user-select:all; -webkit-user-select:all; }}
  @media (max-width:720px) {{ .grid {{ grid-template-columns:1fr; }} table {{ display:block; overflow-x:auto; font-size:12px; }} }}
</style></head>
<body><div class="wrap">
<header>
  <h1>Transformer-based bias correction and calibration of simulated S2S forecasts</h1>
  <p class="by">By <a rel="author" href="https://www.ekopru.com/">Esad Kopru</a></p>
  <p class="sub">A Space-Time Transformer corrects a simulated subseasonal-to-seasonal (S2S) ensemble forecast and is compared
     with three simpler corrections. All data are synthetic.</p>
  <p class="links">
    <a href="https://github.com/efkopru/s2s-transformer-bias-correction">GitHub repository</a>
    <a href="notebook.html">Executed notebook</a>
    <a href="https://github.com/efkopru/s2s-transformer-bias-correction/blob/main/notebooks/s2s_bias_correction.ipynb">Notebook source</a>
  </p>
</header>

<div class="cards">
  <div class="card"><div class="v">{tf['RMSE']:.2f} K</div><div class="k">test RMSE of the transformer (raw forecast: {raw['RMSE']:.2f} K)</div></div>
  <div class="card"><div class="v">{tf['CRPSS_raw']:+.3f}</div><div class="k">CRPSS vs raw forecast, transformer</div></div>
  <div class="card"><div class="v">{lr['CRPSS_raw']:+.3f}</div><div class="k">CRPSS vs raw forecast, linear regression</div></div>
  <div class="card"><div class="v">{M['n_params']:,}</div><div class="k">trainable parameters of the transformer</div></div>
</div>

<h2>Test-set skill</h2>
<p>{M['cases']['test']} synthetic test cases ({sh['M']} members, {sh['T']} lead weeks, {sh['H']}&times;{sh['W']} grid), all lead weeks together. No fit and no
   choice of epoch has used them. <strong>Green</strong>: the best value and those within 0.01 of it (the ACC does not differ). The transformer row is highlighted.</p>
<table><thead><tr><th>method</th>{header}</tr></thead><tbody>
{rows}</tbody></table>
<p class="note">The <strong>transformer</strong> and the <strong>linear regression</strong> (one straight line and one spread factor per lead week)
   score alike, and both beat the other methods in RMSE, CRPS and Brier skill. So on this dataset the more complex model brings no advantage. No method
   raises the ACC: they correct the size of the anomalies and the spread of the ensemble, not the pattern. The transformer's ensemble is a little too wide
   ({tf['spread_err']:.2f}). Mean/variance debiasing gets the spread right but hardly lowers the RMSE; quantile mapping corrects the distribution at each
   grid point but leaves the spread too narrow.</p>
<p class="note"><strong>How to read the scores.</strong> An anomaly is the difference from the seasonal average. A lead week says how many weeks ahead the
   forecast looks. RMSE: the error of the ensemble mean. CRPS: the error of the whole ensemble, not only of its mean. For both, lower is better.
   CRPSS: the share of the CRPS that a method removes compared with a reference (1 = perfect, 0 = no gain, below 0 = worse than the reference); climatology always forecasts the distribution
   of the training cases. ACC: the correlation of forecast and true anomalies, as the mean of the six weeks. Spread/err: the spread of the ensemble
   divided by the error of its mean; at 1 they match. BSS: the Brier skill, the same idea as the CRPSS for the chance of a rare event, here an anomaly above the
   90th, 95th and 98th percentile.</p>

<h2>Results</h2>
<div class="grid">
{fig_html}</div>

<h2>Method</h2>
<p>Each forecast case — ensemble-mean and ensemble-spread anomaly fields — is split into spatial patches; every
   (lead, patch) pair is a token and the model applies full <strong>space-time self-attention</strong>. The head emits a
   mean correction for every grid point and a spread factor for every token, trained on <strong>CRPS + 0.3 &times; MSE</strong>. The model
   is implemented in pure NumPy with a hand-written autograd engine (gradient-checked against finite differences).
   The same model in <strong>PyTorch</strong> gives the same output with the same weights (tested).</p>

<p class="note">Reproducibility: all numbers and figures on this page come from a <em>synthetic</em> dataset, so anyone can rerun them
   without downloads. The sizes of its errors are set by hand. A loader for real ECMWF ensemble
   forecasts and ERA5 (weeks 1 and 2) is part of the project, but no result here uses it.</p>

<footer>Generated from <code>results/metrics.json</code> · {M['cases']['fit']} cases to fit, {M['cases']['validation']} to choose the epoch
   (epoch {best_epoch} of {len(tr['epoch'])}), {M['cases']['test']} to test · run time {M.get('timing_sec','?')} s on CPU.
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

# nbconvert leaves out the descriptions of the pictures; they are in the metadata of the notebook's cells
page_path = os.path.join(DOCS, "notebook.html")
if os.path.exists(page_path):
    with open(os.path.join(ROOT, "notebooks", "s2s_bias_correction.ipynb"), encoding="utf-8") as f:
        alts = [c["metadata"]["alt"] for c in json.load(f)["cells"] if "alt" in c["metadata"]]
    with open(page_path, encoding="utf-8") as f:
        page = f.read()
    for alt in alts:
        page = page.replace('alt="No description has been provided for this image"', f'alt="{alt}"', 1)
    with open(page_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(page)
    print("described the pictures of docs/notebook.html:", len(alts))
