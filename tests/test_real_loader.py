# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Tests for the real-data loader on small stand-in stores, without the network.

The stand-ins have the names, axis order and grid of the public stores, and contents
that make every anomaly known in advance: the climatology is random, the true anomaly grows by
1 K per day, and member m of a forecast is off by m K plus 0.5 K per day of lead time.
"""
import numpy as np
import pytest

from s2s_bc.config import ModelConfig
from s2s_bc.data import real, temporal_split
from s2s_bc.data.real import RealDataConfig, build_real_dataset
from s2s_bc.models import SpaceTimeTransformer

xr = pytest.importorskip("xarray")

DAY, HOUR = np.timedelta64(1, "D"), np.timedelta64(1, "h")
LAT, LON = -87.1875 + 5.625 * np.arange(32), 5.625 * np.arange(64)      # latitudes run upward
PATTERN = 0.01 * LAT[:, None] + 0.001 * LON                             # (latitude, longitude)
MEMBERS = np.arange(1, 4)
MEAN_LEAD = np.array([3.625, 10.625])     # days: the mean of 0.25 ... 7 and of 7.25 ... 14


def _store(dims, values, **coords):
    coords.update(longitude=LON, latitude=LAT)
    field = xr.DataArray(values.astype(np.float32), coords, dims, attrs={"units": "K"})
    return xr.Dataset({"2m_temperature": field})


def _stand_ins(first):
    """The three stores for forecasts from ``first`` until eight days later, by public name."""
    normal = 280 + 10 * np.random.default_rng(0).standard_normal((4, 366, 64, 32))

    def truth(time):
        day = time.astype("datetime64[D]")
        day_of_year = (day - day.astype("datetime64[Y]")).astype(int)
        anomaly = ((time - first) / DAY)[..., None, None] + PATTERN.T
        return normal[(time - day) // (6 * HOUR), day_of_year] + anomaly

    starts = first + np.arange(0, 8 * 24, 12) * HOUR
    leads = np.arange(0, 361, 6) * HOUR
    times = first + np.arange(0, 23 * 24, 6) * HOUR
    error = MEMBERS[:, None] + 0.5 * (leads / DAY)
    forecasts = truth(starts[:, None] + leads)[:, None] + error[:, :, None, None]
    grid = "64x32_equiangular_conservative.zarr"
    return {
        f"ifs_ens/2018-2022-{grid}": _store(
            ("time", "number", "prediction_timedelta", "longitude", "latitude"), forecasts,
            time=starts.astype("datetime64[ns]"), number=MEMBERS,
            prediction_timedelta=leads.astype("timedelta64[ns]")),
        f"era5/1959-2023_01_10-6h-{grid}": _store(
            ("time", "longitude", "latitude"), truth(times), time=times.astype("datetime64[ns]")),
        f"era5-hourly-climatology/1990-2019_6h_{grid}": _store(
            ("hour", "dayofyear", "longitude", "latitude"), normal,
            hour=np.arange(0, 24, 6), dayofyear=np.arange(1, 367)),
    }


@pytest.fixture
def stores(monkeypatch):
    """Stand-ins around the turn of the year 2019/2020, in the place of the public stores."""
    made = _stand_ins(np.datetime64("2019-12-25"))
    monkeypatch.setattr(real, "_open_store", made.__getitem__)
    return made


# The valid times cross 1 January, day 366 of a leap year, and 29 February.
@pytest.mark.parametrize("first", ["2019-12-25", "2020-12-25", "2020-02-20"])
def test_known_anomalies(first, monkeypatch):
    first = np.datetime64(first)
    monkeypatch.setattr(real, "_open_store", _stand_ins(first).__getitem__)
    ds = build_real_dataset(RealDataConfig(start=str(first), end=str(first + 7 * DAY)))

    lead = MEAN_LEAD[:, None, None]
    truth = np.array([0.0, 7.0])[:, None, None, None] + lead + PATTERN
    fc = truth[:, None] + MEMBERS[:, None, None, None] + 0.5 * lead
    assert ds.fc.shape == (2, 3, 2, 32, 64) and ds.truth.shape == (2, 2, 32, 64)
    assert ds.fc.dtype == ds.truth.dtype == np.float32
    assert np.allclose(ds.truth, truth, atol=1e-3)
    assert np.allclose(ds.fc, fc, atol=1e-3)


def test_one_week_alone_and_fewer_members(stores):
    both = build_real_dataset(RealDataConfig(start="2019-12-25", end="2019-12-25"))
    ds = build_real_dataset(RealDataConfig(start="2019-12-25", end="2019-12-25", leads=(2,),
                                           members=2))
    assert ds.leads.tolist() == [2]
    assert np.array_equal(ds.fc, both.fc[:, :2, 1:]) and np.array_equal(ds.truth, both.truth[:, 1:])


def test_region_is_cut_to_whole_patches(stores):
    dates = dict(start="2019-12-25", end="2020-01-01")
    ds = build_real_dataset(RealDataConfig(region=(20, 55, 230, 300), **dates))
    # 6 latitudes and 13 longitudes lie inside: the two rows in the north and the last column go
    assert ds.meta["latitude"].tolist() == [25.3125, 30.9375, 36.5625, 42.1875]
    assert ds.meta["longitude"].tolist() == [230.625 + 5.625 * k for k in range(12)]
    globe = build_real_dataset(RealDataConfig(**dates))
    assert np.array_equal(ds.fc, globe.fc[..., 20:24, 41:53])
    assert np.array_equal(ds.truth, globe.truth[..., 20:24, 41:53])
    with pytest.raises(ValueError, match="holds no patch"):
        build_real_dataset(RealDataConfig(region=(20, 30, 230, 300), **dates))


def test_the_model_takes_the_result(stores):
    ds = build_real_dataset(RealDataConfig(start="2019-12-25", end="2019-12-25",
                                           region=(20, 55, 230, 300)))
    model = SpaceTimeTransformer(ds.fc.shape[2:], ModelConfig(d_model=16, depth=1))
    assert np.allclose(model.correct_ensemble(ds.fc), ds.fc, atol=1e-5)   # untrained: no change


def test_finer_grid_loses_the_north_pole():
    field = xr.DataArray(np.zeros((121, 240)), {"latitude": np.linspace(-90, 90, 121),
                                                "longitude": 1.5 * np.arange(240)},
                         ("latitude", "longitude"))
    cut = real._cut(field, RealDataConfig(grid="240x121"))
    assert cut.shape == (120, 240) and cut["latitude"].values[[0, -1]].tolist() == [-90, 88.5]


def test_weeks_and_dates_outside_the_stores_are_refused(stores):
    with pytest.raises(ValueError, match="end at day 15"):
        build_real_dataset(RealDataConfig(start="2019-12-25", end="2020-01-01", leads=(1, 2, 3)))
    for start, end in (("2019-12-18", "2019-12-25"), ("2020-01-01", "2020-01-08"),
                       ("2020-01-01", "2019-12-25")):
        with pytest.raises(ValueError, match="is not covered"):
            build_real_dataset(RealDataConfig(start=start, end=end))
    truth = "era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr"
    stores[truth] = stores[truth].isel(time=slice(60))
    with pytest.raises(ValueError, match="truth ends 2020-01-08"):
        build_real_dataset(RealDataConfig(start="2019-12-25", end="2020-01-01"))


@pytest.mark.parametrize("store, value", [(0, (0, 1, 3, 5, 5)), (1, (3, 5, 5))])
def test_one_missing_value_is_an_error(stores, store, value):
    list(stores.values())[store]["2m_temperature"].values[value] = np.nan
    with pytest.raises(ValueError, match="missing values in the forecast of 2019-12-25"):
        build_real_dataset(RealDataConfig(start="2019-12-25", end="2019-12-25"))


def test_init_week_orders_the_cases(stores):
    ds = build_real_dataset(RealDataConfig(start="2019-12-25", end="2020-01-01", leads=(1,)))
    assert ds.init_week.tolist() == [103, 104]                  # whole weeks since 2018-01-01
    train, test = temporal_split(ds, 0.5)
    assert train.tolist() == [0] and test.tolist() == [1]


def test_missing_packages_are_named():
    with pytest.raises(ImportError, match="needs no_such_package: pip install"):
        real._need("numpy", "no_such_package")


def test_subx_name_of_2m_temperature(monkeypatch):
    monkeypatch.setattr(real, "_need", lambda *packages: None)
    monkeypatch.setattr(xr, "open_dataset", lambda url, **options: url)
    archive = "http://iridl.ldeo.columbia.edu/SOURCES/.Models/.SubX/.GMAO/.GEOS_V2p1/.hindcast"
    assert real.load_subx_geos_s2s() == f"{archive}/.tas/dods"
    assert real.load_subx_geos_s2s(RealDataConfig(variable="pr")) == f"{archive}/.pr/dods"


def test_the_other_fields_of_the_container(stores):
    ds = build_real_dataset(RealDataConfig(start="2019-12-25", end="2020-01-01"))
    # the truth differs only by day: 3.625, 10.625, 10.625 and 17.625 K above the pattern
    assert ds.clim_std.shape == (32, 64) and np.allclose(ds.clim_std, 7 / np.sqrt(2), atol=1e-3)
    assert ds.enso_valid.shape == (2, 2) and np.isnan(ds.enso_valid).all()
    assert ds.meta["units"] == "K (anomaly)"
    assert ds.meta["init_time"].astype("datetime64[D]").astype(str).tolist() == ["2019-12-25", "2020-01-01"]
    with pytest.raises(ValueError, match="only weeks 1 to 2"):
        build_real_dataset(RealDataConfig(start="2019-12-25", end="2020-01-01", leads=(0, 1)))


def test_a_field_without_a_unit(stores):
    for store in stores.values():
        store["2m_temperature"].attrs.clear()              # as 10m_wind_speed in the public stores
    ds = build_real_dataset(RealDataConfig(start="2019-12-25", end="2019-12-25"))
    assert ds.meta["units"] == "unit not given (anomaly)"


def test_public_addresses(monkeypatch):
    monkeypatch.setattr(real, "_need", lambda *packages: None)
    monkeypatch.setattr(xr, "open_zarr", lambda url, **options: (url, options["storage_options"]))
    url, options = real._open_store(real.FORECASTS.format(real.GRIDS["240x121"]))
    assert url == ("asyncwrapper::gs://weatherbench2/datasets/ifs_ens/"
                   "2018-2022-240x121_equiangular_with_poles_conservative.zarr")
    assert options == {"gs": {"token": "anon"}}


def test_a_limit_on_a_grid_line_keeps_that_line():
    # the public stores hold 30 N and 240 E as 29.999999999999996 and 239.99999999999997
    lat, lon = (np.nextafter(x, x - 1) for x in (-90 + 1.5 * np.arange(121), 1.5 * np.arange(240)))
    field = xr.DataArray(np.zeros((121, 240)), {"latitude": lat, "longitude": lon}, ("latitude", "longitude"))
    cut = real._cut(field, RealDataConfig(region=(30, 60, 240, 300)))
    assert np.allclose([cut["latitude"][0], cut["longitude"][0]], [30, 240])
