# Credit and reuse

*S2S Bias Correction: a Space-Time Transformer for Subseasonal Forecast Calibration* is by **[Esad Kopru](https://www.ekopru.com/)**. Copyright (c) 2026 Esad Kopru.

You may copy, share and build on it, and you must give credit when you do. The licenses ask for it:

| Part | License | What every copy needs |
| --- | --- | --- |
| **Documents and figures** | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | the name Esad Kopru, a link to this project, a link to the license, and a note of what you changed |
| **Code** | [MIT](LICENSE) | the line "Copyright (c) 2026 Esad Kopru" and the text of the license |

- **Documents and figures** are `README.md`, `DETAILS.md`, this file, the pictures in `docs/figures/`, the text, tables and figures of the results page and of the notebook, and the scores in `results/`.
- **Code** is `src/`, `scripts/`, `tests/`, the code cells of the notebook and the files that set the project up.

## The reference to use

> Kopru, Esad (2026). *S2S Bias Correction: a Space-Time Transformer for Subseasonal Forecast Calibration*. https://github.com/efkopru/s2s-transformer-bias-correction. Licensed CC BY 4.0.

Under a single figure:

> Figure: Esad Kopru, CC BY 4.0, https://github.com/efkopru/s2s-transformer-bias-correction.

In code that uses a part of this code:

```text
Copyright (c) 2026 Esad Kopru, MIT license
from https://github.com/efkopru/s2s-transformer-bias-correction
```

Keep the credit where a reader sees it: beside the figure, in the list of references or on the page itself. If you changed something, say so ("adapted from"). Do not suggest that Esad Kopru endorses you or what you made of it.

[CITATION.cff](CITATION.cff) holds the same reference for programs. On GitHub, "Cite this repository" gives it in APA and BibTeX form.

## Work by others

The licenses above cover this project's own work. These parts belong to others and keep their own terms. Crediting Esad Kopru does not replace crediting them:

| Material | Where it is used | Credit |
| --- | --- | --- |
| ERA5 and the ECMWF ensemble forecasts, both read from WeatherBench2 | Read by `src/s2s_bc/data/real.py` when you run it on real data. No figure or score here uses them | Copernicus Climate Change Service (ERA5); ECMWF and the TIGGE archive (ensemble forecasts, CC BY-NC 4.0, for research only); WeatherBench2 |
| NASA GEOS-S2S through the IRI Data Library SubX endpoint | The same file; not used by any figure or score here | NASA and the SubX project, under their own terms |
