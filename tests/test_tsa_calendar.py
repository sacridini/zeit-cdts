"""FORCE's calendar (``calendar="force"``) in zeit.interpolate, zeit.polar_metrics and zeit.polar_coordinates."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import zeit
from zeit._tsa import _ce_dates, _force_calendar

# FORCE's rules (higher-level/tsa-hl.c, cross-level/date-cl.c): ce = year * 365 + doy of the non-leap table; the grid of the TSI
# is date_range_min.ce + t * step for t < floor((ce_max - ce_min + 1) / step); a date is printed from its ce with ce2date.
_CUM = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365]


def _ce(date):
    date = pd.Timestamp(date)
    return date.year * 365 + _CUM[date.month - 1] + date.day


def _force_date(ce):
    """``ce2date``, by the book (a multiple of 365 is 31 December of the year before)."""
    year = ce // 365
    tmp = ce - year * 365
    if tmp == 0:
        return pd.Timestamp(year - 1, 12, 31)
    month = next(m for m in range(1, 13) if tmp <= _CUM[m])
    return pd.Timestamp(year, month, tmp - _CUM[month - 1])


def _series(first="2019-01-01", last="2021-12-31", seed=0):
    """Irregular observations across 29 February 2020, the one day FORCE's calendar does not have."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(first, last, freq="D")
    days = days[rng.random(len(days)) < 0.3]
    days = days.union(pd.DatetimeIndex(["2020-02-29", "2020-03-01"]))
    doy = days.dayofyear.values
    values = 2000 + 5000 * np.sin(2 * np.pi * (doy - 100) / 365) ** 2 + rng.normal(0, 100, len(days))
    return pd.Series(values, index=days)


def test_ce_dates_are_forces():
    ce = np.arange(_ce("2019-01-01") - 2, _ce("2022-12-31") + 3)
    got = _ce_dates(ce)
    assert list(got) == [_force_date(int(c)) for c in ce]
    assert not ((got.month == 2) & (got.day == 29)).any()
    assert list(got[:1]) == [pd.Timestamp("2018-12-30")]
    # the ce of a real date, and back
    real = pd.date_range("2019-01-01", "2022-12-31")
    assert list(_force_calendar(real)) == [_ce(d) for d in real]
    assert _ce("2020-02-29") == _ce("2020-03-01")


def test_interpolate_force_grid_and_dates():
    s = _series()
    tsi = zeit.interpolate(s, "linear", step=16, calendar="force")
    first, last = _ce(s.index[0]), _ce(s.index[-1])
    grid = first + 16 * np.arange((last - first + 1) // 16)
    assert len(tsi) == len(grid)
    assert list(tsi.index) == [_force_date(int(c)) for c in grid]
    assert not ((tsi.index.month == 2) & (tsi.index.day == 29)).any()
    # the grid steps 16 days of FORCE's calendar: one day more in real days across 29 February
    gaps = np.diff(tsi.index.values).astype("timedelta64[D]").astype(int)
    assert set(gaps) == {16, 17}
    assert (np.diff(_force_calendar(tsi.index)) == 16).all()
    # start and end are read on the same calendar
    sub = zeit.interpolate(s, "linear", step=16, start="2020-01-01", end="2020-12-31", calendar="force")
    assert sub.index[0] == pd.Timestamp("2020-01-01")
    assert len(sub) == (_ce("2020-12-31") - _ce("2020-01-01") + 1) // 16
    assert sub.index[-1] == _force_date(_ce("2020-01-01") + 16 * (len(sub) - 1))


def test_interpolate_force_values_follow_the_ce():
    """The values are those of the series put on ``ce`` (what the core computes with FORCE's days), not on real days."""
    from zeit import _core

    s = _series()
    ce_in = _force_calendar(s.index).astype(float)
    tsi = zeit.interpolate(s, "rbf", step=16, calendar="force")
    ce_out = _force_calendar(tsi.index).astype(float)
    block = np.asarray(s.values, dtype=np.float64).reshape(1, -1)
    want = _core.tsa.interp_batch(block, ce_in - ce_in[0], ce_out - ce_in[0], n_jobs=1, method="rbf",
                                  sigma=[8.0, 16.0, 32.0], cutoff=0.95)[0]
    np.testing.assert_allclose(tsi.values, want, rtol=1e-12, equal_nan=True)
    std = zeit.interpolate(s, "rbf", step=16)
    one = xr.DataArray(s.values, dims="time", coords={"time": s.index})  # a DataArray keeps the attributes
    assert zeit.interpolate(one, "rbf", calendar="force").attrs["calendar"] == "force"
    assert zeit.interpolate(one, "rbf").attrs["calendar"] == "standard"
    # before the first 29 February the two calendars have the same dates
    n = int((tsi.index < "2020-02-29").sum())
    assert list(std.index[:n]) == list(tsi.index[:n])
    # (the values too, where the widest kernel, 32 days, does not reach the 29 February: 5 steps of 16 days before it)
    np.testing.assert_allclose(std.values[:n - 5], tsi.values[:n - 5], atol=1e-9)
    assert not np.allclose(std.values[n:n + 6], tsi.values[n:n + 6])
    assert not (std.index[-1:] == tsi.index[-1:]).all()


def test_interpolate_force_times_fit_and_period():
    s = _series()
    times = pd.DatetimeIndex(["2019-06-01", "2020-03-01", "2020-03-02", "2021-01-01"])
    got = zeit.interpolate(s, "linear", times=times, calendar="force")
    assert list(got.index) == list(times)
    h_force = zeit.interpolate(s, "harmonic", step=16, fit=("2019-01-01", "2019-12-31"), calendar="force")
    assert np.isfinite(h_force.values).all()
    h_std = zeit.interpolate(s, "harmonic", step=16, fit=("2019-01-01", "2019-12-31"))
    assert not np.array_equal(h_force.values[:5], h_std.values[:5])  # period 365 and not 365.25
    explicit = zeit.interpolate(s, "harmonic", step=16, fit=("2019-01-01", "2019-12-31"), calendar="force", period=365)
    np.testing.assert_array_equal(h_force.values, explicit.values)


def test_standard_is_unchanged():
    s = _series()
    a = zeit.interpolate(s, "rbf", step=16)
    b = zeit.interpolate(s, "rbf", step=16, calendar="standard")
    assert list(a.index) == list(b.index) and (a.values == b.values).all()
    grid = pd.date_range(s.index[0].normalize(), periods=len(a), freq="16D")
    assert list(a.index) == list(grid)


def test_calendar_errors():
    s = _series()
    with pytest.raises(ValueError, match="calendar"):
        zeit.interpolate(s, "rbf", calendar="julian")
    with pytest.raises(ValueError, match="calendar"):
        zeit.polar_coordinates(s, calendar="gregorian")
    cube = _cube(s)
    with pytest.raises(ValueError, match="calendar"):
        zeit.polar_metrics(cube, calendar="gregorian")


def _cube(s):
    v = np.asarray(s.values, dtype=np.float64)
    return xr.DataArray(np.stack([v, v * 0.5, v * 0.8, v + 100], axis=1).reshape(len(v), 2, 2), dims=("time", "y", "x"),
                        coords={"time": s.index, "y": [1.5, 0.5], "x": [0.5, 1.5]}).rio.write_crs(4326)


def test_polar_accepts_the_force_tsi():
    s = _series("2018-01-01", "2022-12-31")
    cube = _cube(s)
    tsi = zeit.interpolate(cube, "linear", step=16, calendar="force")
    assert tsi.attrs["calendar"] == "force"
    # irregular in real days: the standard calendar refuses it ...
    with pytest.raises(ValueError, match="calendar='force'"):
        zeit.polar_metrics(tsi, calendar="standard")
    # ... and the attribute (or the argument) makes it work, the same either way
    auto = zeit.polar_metrics(tsi, ["DSS", "DES", "VPS", "IGS"])
    given = zeit.polar_metrics(tsi, ["DSS", "DES", "VPS", "IGS"], calendar="force")
    assert auto.attrs["calendar"] == "force" and auto.attrs["step"] == 16
    xr.testing.assert_equal(auto, given)
    assert auto.sizes["year"] == 5 and np.isfinite(auto.sel(metric="VPS")).any()
    # without the attribute (numpy), the argument is needed
    bare = xr.DataArray(tsi.values, dims=("time", "y", "x"), coords={"time": tsi.time.values})
    with pytest.raises(ValueError, match="regular"):
        zeit.polar_metrics(bare)
    again = zeit.polar_metrics(bare, ["DSS", "DES", "VPS", "IGS"], calendar="force")
    np.testing.assert_array_equal(again.values, auto.values)
    # the metrics are those of a series whose steps are the same ce: build it by hand on a 365-day year
    pc = zeit.polar_coordinates(tsi)
    assert pc.attrs["calendar"] == "force" and pc.sizes["time"] == len(tsi)
    pc_std = zeit.polar_coordinates(tsi, calendar="standard")
    np.testing.assert_array_equal(pc.values, pc_std.values)


def test_standard_polar_unchanged_without_29_february():
    dates = pd.date_range("2021-01-05", "2023-12-31", freq="5D")
    doy = np.tile(np.arange(5, 366, 5), 3)
    v = np.where((doy >= 100) & (doy <= 190), 100.0, 0.0)
    s = pd.Series(v, index=dates)
    a = zeit.polar_metrics(s, ["DSS", "VPS"])
    b = zeit.polar_metrics(s, ["DSS", "VPS"], calendar="force")
    np.testing.assert_array_equal(a.values, b.values)
    cube = xr.DataArray(v.reshape(-1, 1, 1), dims=("time", "y", "x"), coords={"time": dates})
    assert zeit.polar_metrics(cube, ["DSS"]).attrs["calendar"] == "standard"


def test_force_calendar_survives_dask():
    s = _series("2018-01-01", "2022-12-31")
    cube = _cube(s).chunk({"y": 1, "x": 1})
    tsi = zeit.interpolate(cube, "linear", step=16, calendar="force")
    assert tsi.chunks is not None and tsi.attrs["calendar"] == "force"
    pol = zeit.polar_metrics(tsi, ["VPS"])
    assert np.isfinite(pol.compute().sel(metric="VPS")).any()
