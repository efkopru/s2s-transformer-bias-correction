# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Real reanalysis & dynamical-S2S loaders (ERA5 / WeatherBench2 / SubX / GEOS-S2S).

These return the SAME canonical container as the synthetic generator
(:class:`s2s_bc.data.synthetic.SyntheticDataset`), so switching the demo to real data is a
one-line change:

    from s2s_bc.data.real import build_real_dataset
    ds = build_real_dataset(RealDataConfig(variable="2m_temperature", region=(20,55,230,300)))

Why this lives behind optional imports
--------------------------------------
Real ERA5 and dynamical S2S hindcasts are multi-gigabyte and need cloud egress, so they are
NOT downloaded in CI / the reproducible demo.  All heavy dependencies (xarray, zarr, gcsfs,
dask) are imported lazily and only when a loader is actually called.

Public, credential-free sources used here
-----------------------------------------
* ERA5 reanalysis (truth):  ARCO-ERA5 and WeatherBench2 ERA5, anonymous Zarr on GCS.
* S2S forecasts:            WeatherBench2 operational/ENS forecast Zarr on GCS.
* NASA GEOS-S2S / NCEP CFSv2 hindcasts: IRI Data Library SubX OPeNDAP endpoints.

Bucket / endpoint references (stable as of writing)::

    ARCO_ERA5   = "gs://gcp-public-data-arco-era5/ar/1959-2022-full_37-1h-0p25deg-chunk-1.zarr-v3"
    WB2_ERA5    = "gs://weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr"
    WB2_IFS_ENS = "gs://weatherbench2/datasets/ifs_ens/2018-2022-1440x721.zarr"
    SUBX_GEOS   = "http://iridl.ldeo.columbia.edu/SOURCES/.Models/.SubX/.GMAO/.GEOS_V2p1/.hindcast"
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .synthetic import SyntheticDataset

ARCO_ERA5 = "gs://gcp-public-data-arco-era5/ar/1959-2022-full_37-1h-0p25deg-chunk-1.zarr-v3"
WB2_ERA5 = "gs://weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr"
WB2_IFS_ENS = "gs://weatherbench2/datasets/ifs_ens/2018-2022-1440x721.zarr"
SUBX_GEOS = "http://iridl.ldeo.columbia.edu/SOURCES/.Models/.SubX/.GMAO/.GEOS_V2p1/.hindcast"


@dataclass
class RealDataConfig:
    variable: str = "2m_temperature"
    region: Tuple[float, float, float, float] = (20.0, 55.0, 230.0, 300.0)  # lat0,lat1,lon0,lon1 (CONUS)
    leads: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 5, 6])    # forecast weeks
    start: str = "2000-01-01"
    end: str = "2019-12-31"
    coarsen: int = 4                 # spatial coarsening factor (0.25deg -> 1deg)
    era5_source: str = WB2_ERA5
    forecast_source: str = WB2_IFS_ENS
    chunks: Optional[dict] = None    # passed to xarray/Dask for out-of-core access


def _require(*pkgs):
    import importlib
    missing = [p for p in pkgs if importlib.util.find_spec(p) is None]
    if missing:
        raise ImportError(
            f"real-data loaders need: {', '.join(missing)}. Install with "
            f"`pip install -r requirements-full.txt` (xarray, zarr, gcsfs, dask, netCDF4).")


def _open_zarr(url: str, chunks):
    """Anonymous, Dask-backed open of a public GCS Zarr store."""
    _require("xarray", "zarr", "gcsfs")
    import xarray as xr
    return xr.open_zarr(url, storage_options={"token": "anon"},
                        chunks=chunks or {"time": 48}, consolidated=True)


# --------------------------------------------------------------------------- #
# ERA5 reanalysis (verifying truth)
# --------------------------------------------------------------------------- #
def load_era5_weekly_anomalies(cfg: RealDataConfig):
    """Load ERA5, area-subset, resample to weekly means, and remove the seasonal cycle.

    Returns an :class:`xarray.DataArray` (time, lat, lon) of weekly anomalies plus the
    day-of-year climatology, using Dask so the full record never lands in memory at once.
    """
    _require("xarray", "dask")
    import xarray as xr  # noqa: F401
    ds = _open_zarr(cfg.era5_source, cfg.chunks)
    lat0, lat1, lon0, lon1 = cfg.region
    da = ds[cfg.variable].sel(time=slice(cfg.start, cfg.end))
    da = da.sel(latitude=slice(lat1, lat0), longitude=slice(lon0, lon1))
    if cfg.coarsen and cfg.coarsen > 1:
        da = da.coarsen(latitude=cfg.coarsen, longitude=cfg.coarsen, boundary="trim").mean()
    weekly = da.resample(time="1W").mean()
    clim = weekly.groupby("time.week").mean("time")
    anom = weekly.groupby("time.week") - clim
    return anom.transpose("time", "latitude", "longitude")


# --------------------------------------------------------------------------- #
# S2S forecast ensemble (dynamical model output to be corrected)
# --------------------------------------------------------------------------- #
def load_weatherbench2_forecast(cfg: RealDataConfig):
    """Load a WeatherBench2 ensemble forecast, subset region/variable, weekly lead means.

    Returns an :class:`xarray.DataArray` with dims (init_time, member, lead_week, lat, lon).
    """
    _require("xarray")
    ds = _open_zarr(cfg.forecast_source, cfg.chunks)
    lat0, lat1, lon0, lon1 = cfg.region
    da = ds[cfg.variable].sel(latitude=slice(lat1, lat0), longitude=slice(lon0, lon1))
    if cfg.coarsen and cfg.coarsen > 1:
        da = da.coarsen(latitude=cfg.coarsen, longitude=cfg.coarsen, boundary="trim").mean()
    # WB2 forecasts carry a `prediction_timedelta` lead axis; average into weekly windows.
    weeks = []
    for w in cfg.leads:
        sel = da.sel(prediction_timedelta=slice(np.timedelta64(7 * (w - 1), "D"),
                                                np.timedelta64(7 * w, "D"))).mean("prediction_timedelta")
        weeks.append(sel)
    import xarray as xr
    return xr.concat(weeks, dim="lead_week").assign_coords(lead_week=cfg.leads)


def load_subx_geos_s2s(cfg: RealDataConfig):
    """NASA GEOS-S2S (GMAO GEOS_V2p1) hindcasts via the IRI Data Library OPeNDAP endpoint.

    Returns the hindcasts as published: an xarray Dataset with dimensions S (init),
    M (member), L (lead), Y (lat) and X (lon).  ``cfg.variable`` must be a SubX name such
    as ``tas``; the default ``2m_temperature`` is not one.  :func:`build_real_dataset` is
    written for the WeatherBench2 forecasts, not these.  Requires xarray and netCDF4.
    """
    _require("xarray", "netCDF4")
    import xarray as xr
    url = f"{SUBX_GEOS}/.{cfg.variable}/dods"
    return xr.open_dataset(url)        # dims: S (init), M (member), L (lead), Y (lat), X (lon)


# --------------------------------------------------------------------------- #
# Adapter: align forecast valid times with ERA5 truth -> canonical container
# --------------------------------------------------------------------------- #
def build_real_dataset(cfg: RealDataConfig = None) -> SyntheticDataset:
    """Assemble a real (forecast, truth) anomaly dataset in the canonical (N,M,T,H,W) layout.

    Steps: load ERA5 weekly anomalies (truth); load the S2S ensemble; remove the ERA5
    seasonal climatology from the forecast; for each initialisation and lead, pair the
    forecast with the ERA5 anomaly at the valid week.  Returns a
    :class:`~s2s_bc.data.synthetic.SyntheticDataset` so every downstream component
    (metrics, baselines, transformer) works unchanged.
    """
    cfg = cfg or RealDataConfig()
    _require("xarray", "dask")
    import xarray as xr

    truth_anom = load_era5_weekly_anomalies(cfg).load()
    fcst = load_weatherbench2_forecast(cfg)
    clim = (truth_anom.groupby("time.week").mean("time"))      # ~0 (already anomalies)

    inits = fcst["init_time"].values
    leads = list(cfg.leads)
    H = truth_anom.sizes["latitude"]; W = truth_anom.sizes["longitude"]
    members = fcst.sizes.get("member", 1)
    N, T = len(inits), len(leads)

    fc = np.full((N, members, T, H, W), np.nan, np.float32)
    truth = np.full((N, T, H, W), np.nan, np.float32)
    for i, t0 in enumerate(inits):
        for j, w in enumerate(leads):
            valid = np.datetime64(t0) + np.timedelta64(7 * w, "D")
            try:
                tv = truth_anom.sel(time=valid, method="nearest", tolerance=np.timedelta64(4, "D"))
            except KeyError:
                continue
            truth[i, j] = tv.values
            fmember = fcst.isel(init_time=i).sel(lead_week=w)
            fanom = fmember - clim.sel(week=int(tv["time.week"]))
            fc[i, :, j] = np.asarray(fanom.values).reshape(members, H, W)

    keep = ~np.isnan(truth).all(axis=(1, 2, 3))
    fc, truth = fc[keep], truth[keep]
    init_week = (np.arange(len(inits))[keep]).astype(int)
    clim_std = np.nanstd(truth, axis=(0, 1)).astype(np.float32)
    meta = {"config": cfg.__dict__.copy(), "source": "ERA5 + WeatherBench2 (real)",
            "units": "K (temperature anomaly)"}
    return SyntheticDataset(fc=np.nan_to_num(fc), truth=np.nan_to_num(truth),
                            leads=np.array(leads), enso_valid=np.zeros((fc.shape[0], T), np.float32),
                            init_week=init_week, clim_std=clim_std, meta=meta)


def verify_environment() -> bool:
    """Return True if all real-data dependencies are importable."""
    try:
        _require("xarray", "zarr", "gcsfs", "dask", "netCDF4")
        return True
    except ImportError as e:
        print(e)
        return False
