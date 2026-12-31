# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Real ensemble forecasts with ERA5 as the truth, in the container of the synthetic data.

This module is optional: no figure or score of the project uses real data. It needs the
packages xarray, zarr and gcsfs (tested with 2026.12, 3.5 and 2026.12), netCDF4 for the SubX
function, and a network connection, but no account.

:func:`build_real_dataset` reads three public WeatherBench2 stores (Zarr on Google Cloud):

* the ECMWF ensemble forecasts of 2018-2022, 50 members,
* ERA5, the truth,
* the ERA5 climatology of 1990-2019.

The forecasts end at day 15, so they give lead weeks 1 and 2 only; weeks 3 to 6 exist in the
synthetic data alone. They come from the TIGGE archive: for non-commercial research only, with
credit to ECMWF and TIGGE. The climatology overlaps the first two forecast years, 2018 and 2019.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib.util import find_spec
from typing import Optional, Tuple

import numpy as np

from ..config import ModelConfig
from .synthetic import SyntheticDataset

WEATHERBENCH2 = "gs://weatherbench2/datasets/"
FORECASTS = "ifs_ens/2018-2022-{}.zarr"
TRUTH = "era5/1959-2023_01_10-6h-{}.zarr"
CLIMATOLOGY = "era5-hourly-climatology/1990-2019_6h_{}.zarr"
GRIDS = {"64x32": "64x32_equiangular_conservative",
         "240x121": "240x121_equiangular_with_poles_conservative"}
SUBX_GEOS = "http://iridl.ldeo.columbia.edu/SOURCES/.Models/.SubX/.GMAO/.GEOS_V2p1/.hindcast"

STEP = np.timedelta64(6, "h")                # time step of all three stores
STEPS_PER_WEEK = 28
DAY = np.timedelta64(1, "D")
WEEK = np.timedelta64(7, "D")
WEEK_ZERO = np.datetime64("2018-01-01")      # init_week counts whole weeks from here


@dataclass
class RealDataConfig:
    """What to read. Forecasts start every 7 days at 00 UTC, from ``start`` up to ``end``."""
    variable: str = "2m_temperature"         # a surface field of all three stores; only this one was tried
    leads: Tuple[int, ...] = (1, 2)          # forecast weeks
    start: str = "2020-01-01"                # nine starts by default, 0.6 GB
    end: str = "2020-02-29"
    members: Optional[int] = None            # keep the first so many of the 50; None keeps all
    region: Optional[Tuple[float, float, float, float]] = None  # lat0, lat1, lon0, lon1 (0-360 E)
    grid: str = "64x32"                      # longitudes x latitudes; or "240x121", 1.5 degrees
    patch: int = ModelConfig.patch           # the model takes whole patches only


def _need(*packages: str) -> None:
    """Stop with one message that names the optional packages that are missing."""
    missing = [p for p in packages if find_spec(p) is None]
    if missing:
        raise ImportError(f"this loader needs {', '.join(missing)}: "
                          "pip install -r requirements-full.txt")


def _open_store(path: str):
    """Open one WeatherBench2 store without an account. Fields are read when they are used."""
    _need("xarray", "zarr", "gcsfs")
    import xarray as xr
    # The wrapper keeps the connections out of zarr's event loop. Left there, they stopped
    # Python from ending in 16 of 40 runs on Windows (zarr 3.5, gcsfs 2026.12).
    return xr.open_zarr(f"asyncwrapper::{WEATHERBENCH2}{path}", chunks=None,
                        decode_timedelta=True, storage_options={"gs": {"token": "anon"}})


def _cut(field, cfg: RealDataConfig):
    """Cut out the region in whole patches, counted from its south-west corner."""
    if cfg.region:
        lat0, lat1, lon0, lon1 = cfg.region
        hair = 1e-6                          # stored coordinates are off by rounding: 30 N is 29.99...
        field = field.sel(latitude=slice(lat0 - hair, lat1 + hair),
                          longitude=slice(lon0 - hair, lon1 + hair))
    rows, cols = (field.sizes[d] // cfg.patch * cfg.patch for d in ("latitude", "longitude"))
    if not (rows and cols):
        raise ValueError(f"region {cfg.region} holds no patch of {cfg.patch} x {cfg.patch} points; "
                         "give south, north, west, east, with longitudes from 0 to 360")
    return field.isel(latitude=slice(rows), longitude=slice(cols))


def _week_steps(week: int) -> np.ndarray:
    """The 28 lead times after day 7*(week-1), up to and including day 7*week."""
    return (week - 1) * WEEK + np.arange(1, STEPS_PER_WEEK + 1) * STEP


def _check(cfg: RealDataConfig, inits, steps, forecasts, era5) -> None:
    """Refuse weeks and dates that the stores do not cover, before any field is read."""
    last_day = int(forecasts["prediction_timedelta"].values[-1] / DAY)
    if min(cfg.leads) < 1 or max(cfg.leads) * 7 > last_day:
        raise ValueError(f"lead weeks {tuple(cfg.leads)}: the public forecasts end at day "
                         f"{last_day}, so only weeks 1 to {last_day // 7} can be built")
    started, observed = forecasts["time"].values, era5["time"].values
    if not (inits.size and np.isin(inits, started).all()
            and np.isin(inits + steps.max(), observed).all()):
        raise ValueError(f"{cfg.start} to {cfg.end} is not covered: forecasts start from "
                         f"{str(started[0])[:10]} to {str(started[-1])[:10]} and the truth ends "
                         f"{str(observed[-1])[:10]}")


def _week_means(field) -> np.ndarray:
    """Mean over each run of 28 steps, latitude first: (..., T * 28, W, H) -> (..., T, H, W)."""
    # Load before the transpose: xarray reads a transposed field point by point.
    x = field.load().transpose(..., "latitude", "longitude").values
    weeks = x.reshape(*x.shape[:-3], -1, STEPS_PER_WEEK, *x.shape[-2:])
    return weeks.mean(axis=-3, dtype=np.float64)


def _read_case(init, steps, forecasts, era5, climatology):
    """Forecast (M, T, H, W) and truth (T, H, W) of one initialization, as anomalies."""
    observed = era5.sel(time=init + steps)
    valid = observed["time"].dt
    normal = _week_means(climatology.sel(hour=valid.hour, dayofyear=valid.dayofyear))
    fc = _week_means(forecasts.sel(time=init, prediction_timedelta=steps)) - normal
    truth = _week_means(observed) - normal
    if np.isnan(fc).any() or np.isnan(truth).any():
        raise ValueError(f"missing values in the forecast of {str(init)[:10]} or in its truth")
    return fc.astype(np.float32), truth.astype(np.float32)


def build_real_dataset(cfg: Optional[RealDataConfig] = None) -> SyntheticDataset:
    """Read forecasts and truth as anomalies from the 1990-2019 climatology (K for temperature).

    Lead week w is the mean of the 28 six-hourly steps after day 7(w-1) up to and including
    day 7w. ERA5 and the climatology (by hour and day of the year) are averaged over the same
    valid times, and the climatology is subtracted from the forecast and from the truth.

    The region is cut to whole patches of the model: rows left over in the north and columns left
    over in the east are dropped. Without a region the default grid keeps the whole globe.

    One initialization downloads about 64 MB for the two weeks (about 234 MB on the 240x121
    grid), and the climatology comes on top, once per call: 7 MB (103 MB). Fewer members or a
    small region do not change that, because each chunk of the store holds all 50 members on the
    whole globe. A missing value raises an error and is never filled; the forecast of 2019-10-17
    is empty in the store.

    `clim_std` is the spread of the loaded truth, not a climatological one, and `enso_valid` is
    NaN, because no ENSO index is read.
    """
    cfg = cfg or RealDataConfig()
    forecasts, era5, climatology = (
        _cut(_open_store(path.format(GRIDS[cfg.grid]))[cfg.variable], cfg)
        for path in (FORECASTS, TRUTH, CLIMATOLOGY))
    inits = np.arange(np.datetime64(cfg.start, "D"), np.datetime64(cfg.end, "D") + DAY, WEEK)
    inits = inits.astype("datetime64[ns]")
    steps = np.concatenate([_week_steps(w) for w in cfg.leads]).astype("timedelta64[ns]")
    _check(cfg, inits, steps, forecasts, era5)

    forecasts, climatology = forecasts.isel(number=slice(cfg.members)), climatology.load()
    cases = [_read_case(t, steps, forecasts, era5, climatology) for t in inits]
    fc, truth = (np.stack(part) for part in zip(*cases))
    return SyntheticDataset(
        fc=fc, truth=truth, leads=np.array(cfg.leads),
        enso_valid=np.full(truth.shape[:2], np.nan, np.float32),   # no ENSO index is read
        init_week=(inits - WEEK_ZERO) // WEEK,
        clim_std=truth.std(axis=(0, 1)),                           # over these cases only
        meta={"config": asdict(cfg), "source": "ECMWF ensemble and ERA5, from WeatherBench2",
              "units": f"{era5.attrs.get('units', 'unit not given')} (anomaly)", "init_time": inits,
              "latitude": era5["latitude"].values, "longitude": era5["longitude"].values})


def load_subx_geos_s2s(cfg: Optional[RealDataConfig] = None):
    """Open the NASA GEOS-S2S hindcasts of the SubX project at the IRI Data Library.

    Returns them as published: an xarray Dataset with dimensions S (start), M (member),
    L (lead in days), Y (latitude) and X (longitude). Of the settings only ``variable`` counts;
    2 m temperature is called ``tas`` there. :func:`build_real_dataset` does not use it.
    """
    _need("xarray", "netCDF4")
    import xarray as xr
    name = (cfg or RealDataConfig()).variable
    name = "tas" if name == "2m_temperature" else name
    return xr.open_dataset(f"{SUBX_GEOS}/.{name}/dods", decode_timedelta=False)
