"""zeit.polar_coordinates (FORCE's PCT: the products PCX and PCY): the polar coordinates of each step of a series."""
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import zeit

NAN = np.nan
# The cumulative days before each month, as FORCE's calendar of 365 days (29 February shares day 60 with 1 March).
CUM = np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334])


def _doy(dates):
    d = pd.DatetimeIndex(dates)
    return CUM[d.month.values - 1] + d.day.values


def _expected(values, dates):
    """The formula of polar-hl.c written out: fill the gaps linearly in the day (constant at the ends), clip
    the negatives, x = v cos r and y = v sin r with r = doy / 365 * 2 pi."""
    d = pd.DatetimeIndex(dates)
    doy = _doy(d)
    ce = (d.year.values - d.year.values.min()) * 365 + doy
    v = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(v)
    v = np.interp(ce, ce[ok], v[ok])
    v = np.maximum(v, 0.0)
    r = doy / 365.0 * 2.0 * np.pi
    return v * np.cos(r), v * np.sin(r)


def _series(values, dates):
    return pd.Series(np.asarray(values, dtype=float), index=pd.DatetimeIndex(dates))


DATES = pd.date_range("2020-01-10", periods=40, freq="16D")  # crosses the leap day of 2020 and into 2021
VALUES = np.array([300, 500, NAN, NAN, 4000, 5200, -300, 6100, NAN, 7000] * 3 + [NAN, 2000, -50, 100, 900, 800,
                                                                                  NAN, NAN, 4000, NAN], dtype=float)
VALUES[0] = NAN  # a gap at the start; the last step is a gap too


def test_a_series_with_gaps_and_negatives_by_hand():
    out = zeit.polar_coordinates(_series(VALUES, DATES))
    assert out.dims == ("component", "time")
    assert list(out.component.values) == ["x", "y"]
    assert out.dtype == np.float32
    x, y = _expected(VALUES, DATES)
    np.testing.assert_allclose(out.sel(component="x").values, x, rtol=1e-5, atol=2e-3)
    np.testing.assert_allclose(out.sel(component="y").values, y, rtol=1e-5, atol=2e-3)
    # the gaps are filled (no NaN left), and the negative value is 0
    assert np.isfinite(out.values).all()
    i = int(np.where(VALUES == -300)[0][0])
    assert out.values[0, i] == 0 and out.values[1, i] == 0


def test_the_leap_day_shares_day_60_with_1_march():
    dates = pd.DatetimeIndex(["2020-02-29", "2020-03-01", "2021-03-01"])
    out = zeit.polar_coordinates(_series([100, 100, 100], dates))
    r = 60 / 365 * 2 * np.pi
    want = np.array([100 * np.cos(r), 100 * np.sin(r)], dtype=np.float32)
    for i in range(3):
        np.testing.assert_allclose(out.values[:, i], want, rtol=1e-6)
    # 31 December of a leap year is day 365
    end = zeit.polar_coordinates(_series([10, 10], ["2020-12-30", "2020-12-31"]))
    r = 365 / 365 * 2 * np.pi
    np.testing.assert_allclose(end.values[0, 1], 10 * np.cos(r), rtol=1e-6)
    np.testing.assert_allclose(end.values[1, 1], 10 * np.sin(r), atol=1e-4)


def test_a_quarter_circle_is_on_the_y_axis():
    # day 91.25 is a quarter: 3 April (doy 93) is close; the exact check is the formula above, here the signs
    out = zeit.polar_coordinates(_series([100, 100, 100, 100], ["2021-02-01", "2021-05-01", "2021-08-01", "2021-11-20"]))
    x, y = out.sel(component="x").values, out.sel(component="y").values
    assert y[0] > 0 and x[0] > 0 and y[1] > 0 and x[1] < 0 and y[2] < 0 and x[2] < 0 and y[3] < 0 and x[3] > 0
    np.testing.assert_allclose(np.hypot(x, y), 100, rtol=1e-5)


def _cube(dtype=np.float32, chunks=None):
    rng = np.random.default_rng(3)
    values = rng.uniform(-500, 9000, size=(len(DATES), 3, 4)).astype(dtype)
    values[rng.random(values.shape) < 0.3] = np.nan
    values[:, 0, 0] = np.nan  # a pixel with no valid step
    cube = xr.DataArray(values, dims=("time", "y", "x"),
                        coords={"time": DATES, "y": [2.5, 1.5, 0.5], "x": [0.5, 1.5, 2.5, 3.5]}).rio.write_crs(32633)
    return cube if chunks is None else cube.chunk(chunks)


def test_a_cube_equals_the_formula_per_pixel_and_keeps_the_grid():
    cube = _cube()
    out = zeit.polar_coordinates(cube)
    assert out.dims == ("component", "time", "y", "x") and out.dtype == np.float32
    assert out.rio.crs == cube.rio.crs
    np.testing.assert_array_equal(out.y.values, cube.y.values)
    np.testing.assert_array_equal(out.time.values, cube.time.values)
    for j in range(3):
        for i in range(4):
            s = cube.values[:, j, i]
            if np.isnan(s).all():
                assert np.isnan(out.values[:, :, j, i]).all()
                continue
            x, y = _expected(s, DATES)
            np.testing.assert_allclose(out.values[0, :, j, i], x, rtol=1e-4, atol=0.05)
            np.testing.assert_allclose(out.values[1, :, j, i], y, rtol=1e-4, atol=0.05)


def test_dask_equals_memory():
    cube = _cube()
    mem = zeit.polar_coordinates(cube)
    lazy = zeit.polar_coordinates(cube.chunk({"time": 7, "y": 2, "x": 2}))
    assert isinstance(lazy.data, da.Array)
    np.testing.assert_array_equal(lazy.compute().values, mem.values)


def test_band_picks_the_index_of_a_band_cube():
    cube = _cube()
    both = xr.concat([cube, cube * 0.5], dim=pd.Index(["NDVI", "NIR"], name="band")).transpose("time", "band", "y", "x")
    out = zeit.polar_coordinates(both, band="NIR")
    np.testing.assert_array_equal(out.values, zeit.polar_coordinates(cube * 0.5).values)
    with pytest.raises(ValueError, match="band"):
        zeit.polar_coordinates(both)


def test_numpy_with_dates_and_the_nodata_value():
    cube = _cube()
    ref = zeit.polar_coordinates(cube)
    out = zeit.polar_coordinates(cube.values, dates=DATES)
    np.testing.assert_array_equal(out.values, ref.values)
    ints = np.where(np.isnan(cube.values), -9999, cube.values).astype(np.int16)
    got = zeit.polar_coordinates(ints, dates=DATES, nodata=-9999)
    want = zeit.polar_coordinates(np.where(ints == -9999, np.nan, ints.astype(np.float32)), dates=DATES)
    np.testing.assert_array_equal(got.values, want.values)


def test_all_missing_is_nan_and_the_truncation_is_force_s():
    out = zeit.polar_coordinates(_series([NAN] * 5, pd.date_range("2021-01-01", periods=5, freq="30D")))
    assert out.shape == (2, 5) and np.isnan(out.values).all()
    one = zeit.polar_coordinates(_series([2500.7, 2500.7], ["2021-01-01", "2021-01-02"]))
    # (short) truncates towards zero
    assert np.trunc(one.values).astype(np.int16)[0, 0] == 2500


def test_bad_input():
    with pytest.raises(ValueError, match="order"):
        zeit.polar_coordinates(_series([1, 2, 3], ["2021-03-01", "2021-02-01", "2021-04-01"]))
    with pytest.raises(ValueError, match="dates"):
        zeit.polar_coordinates(np.zeros((3, 2, 2), dtype=np.float32))
