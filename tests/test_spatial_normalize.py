"""zeit.spatial_normalize against numpy computed by brute force, and its rules: nodes, chunks, threads, dates."""
import json

import numpy as np
import pandas as pd
import pytest
import rioxarray  # noqa: F401
import xarray as xr

import zeit

NY, NX = 31, 27


def _cube(nt=3, ny=NY, nx=NX, dtype=np.float32, nan=0.15, seed=1):
    rng = np.random.default_rng(seed)
    values = rng.gamma(4.0, 0.15, (nt, ny, nx)).astype(dtype)
    values[rng.random(values.shape) < nan] = np.nan
    cube = xr.DataArray(values, dims=("time", "y", "x"),
                        coords={"time": pd.date_range("2020-01-01", periods=nt, freq="16D"),
                                "y": 5000.0 - 30 * np.arange(ny), "x": 100.0 + 30 * np.arange(nx)})
    return cube.rio.write_crs("EPSG:32721")


def _maps(ny=NY, nx=NX, seed=2):
    rng = np.random.default_rng(seed)
    mask = rng.random((ny, nx)) < 0.8
    classes = rng.choice([-1, 0, 3, 7], (ny, nx), p=[0.05, 0.05, 0.45, 0.45]).astype(np.int16)
    classes[: ny // 2] = np.where(classes[: ny // 2] == 7, 3, classes[: ny // 2])
    return mask, classes


def _stat(values, total, min_valid, what):
    clear = values[np.isfinite(values)]
    if len(clear) < 25 or len(clear) / total < min_valid:
        return None
    if what == "zscore":
        return clear.mean(), clear.std()
    return np.nanpercentile(clear.astype(np.float64), what)


def _apply(value, ref, method):
    if ref is None or not np.isfinite(value):
        return np.nan
    if method == "difference":
        return value - ref
    if method == "ratio":
        return value / ref if ref > 0 else np.nan
    mean, std = ref
    return (value - mean) / std if std > 0 else np.nan


def _brute(values, *, window=None, region=None, q=None, mask=None, classes=None, method="difference",
           min_valid=0.01, step=1):
    nt, ny, nx = values.shape
    mask = np.ones((ny, nx), bool) if mask is None else mask
    classes = np.ones((ny, nx), int) if classes is None else classes
    what = "zscore" if method == "zscore" else (q if q is not None else (95 if window else 50))
    out = np.full(values.shape, np.nan)
    for t in range(nt):
        image = values[t].astype(np.float64)
        cache = {}

        def stat(c, ys, xs):
            key = (c, ys.start, xs.start, ys.stop, xs.stop)
            if key not in cache:
                members = mask[ys, xs] & (classes[ys, xs] == c)
                cache[key] = _stat(image[ys, xs][members], members.sum(), min_valid, what) if members.any() else None
            return cache[key]

        def around(p, size):
            a = p // step * step
            if p == a:
                return [(a, 1.0)]
            b = min(a + step, size - 1)
            f = (p - a) / (b - a)
            return [(a, 1 - f), (b, f)]

        for y in range(ny):
            for x in range(nx):
                c = classes[y, x]
                if c <= 0:
                    continue
                if region:
                    r = stat(c, slice(y // region * region, min(y // region * region + region, ny)),
                             slice(x // region * region, min(x // region * region + region, nx)))
                else:
                    h = window // 2
                    total = weights = 0.0
                    for yn, wy in around(y, ny):
                        for xn, wx in around(x, nx):
                            node = stat(c, slice(max(yn - h, 0), min(yn + h + 1, ny)),
                                        slice(max(xn - h, 0), min(xn + h + 1, nx)))
                            if wy * wx > 0 and node is not None:
                                total += wy * wx * node
                                weights += wy * wx
                    r = total / weights if weights > 0 else None
                out[t, y, x] = _apply(image[y, x], r, method)
    return out


def _check(out, expected, rtol=1e-6):
    np.testing.assert_array_equal(np.isnan(out), np.isnan(expected))
    ok = np.isfinite(expected)
    assert ok.any()
    # the difference of two close values: absolute to the scale of the values
    np.testing.assert_allclose(out[ok], expected[ok], rtol=rtol, atol=rtol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kwargs", [
    dict(window=9), dict(window=11, percentile=50, method="ratio", min_valid=0.6), dict(window=7, percentile=0),
    dict(window=71, percentile=100),
    dict(region=8), dict(region=10, percentile=90, method="ratio"), dict(region=9, method="zscore"),
    dict(region=200),
])
def test_against_numpy(kwargs, dtype):
    cube = _cube(2, dtype=dtype)
    mask, classes = _maps()
    q = kwargs.get("percentile")
    brute = {k: v for k, v in kwargs.items() if k != "percentile"}
    step = {"step": 1} if "window" in kwargs else {}
    for m, c in ((None, None), (mask, None), (None, classes), (mask, classes)):
        out = zeit.spatial_normalize(cube, mask=m, classes=c, **kwargs, **step)
        assert out.dtype == dtype and out.dims == ("time", "y", "x")
        expected = _brute(cube.values, q=q, mask=m, classes=c, **brute)
        if np.isfinite(expected).any():
            _check(out.values, expected)
        else:   # too few pixels of one class in a small window
            assert np.isnan(out.values).all()


@pytest.mark.parametrize("step", [2, 4, 7, 100])
def test_nodes_and_interpolation(step):
    cube = _cube(2, dtype=np.float64)
    mask, classes = _maps()
    values = cube.values
    values[:, :14, :13] = np.nan   # nodes without a reference
    out = zeit.spatial_normalize(cube, window=11, step=step, mask=mask).values
    expected = _brute(values, window=11, mask=mask, step=step)
    _check(out, expected, 1e-12)
    exact = zeit.spatial_normalize(cube, window=11, step=1, mask=mask).values
    nodes_y = sorted({*range(0, NY, step), NY - 1})
    nodes_x = sorted({*range(0, NX, step), NX - 1})
    at = np.ix_([0, 1], nodes_y, nodes_x)
    np.testing.assert_array_equal(out[at], exact[at])
    out = zeit.spatial_normalize(cube, window=21, step=step, classes=classes).values
    _check(out, _brute(values, window=21, classes=classes, step=step), 1e-12)


@pytest.mark.parametrize("kwargs", [dict(window=9, step=1), dict(window=11, step=4), dict(window=7),
                                    dict(region=8), dict(region=9, method="zscore")])
def test_lazy_has_the_bits_of_memory(kwargs):
    cube = _cube(4)
    mask, classes = _maps()
    memory = zeit.spatial_normalize(cube, mask=mask, classes=classes, **kwargs)
    for chunks in ({"time": 1, "y": 7, "x": 5}, {"time": 3, "y": 13, "x": -1}, {"time": -1, "y": 3, "x": 11}):
        lazy = zeit.spatial_normalize(cube.chunk(chunks), mask=mask, classes=classes, **kwargs)
        assert lazy.chunks == cube.chunk(chunks).chunks
        np.testing.assert_array_equal(lazy.values, memory.values)


@pytest.mark.parametrize("kwargs", [dict(window=15), dict(region=6), dict(window=15, step=1)])
def test_threads_and_dates(kwargs):
    cube = _cube(5, 50, 40)
    one = zeit.spatial_normalize(cube, n_jobs=1, **kwargs).values
    np.testing.assert_array_equal(zeit.spatial_normalize(cube, n_jobs=8, **kwargs).values, one)
    for t in (0, 3):
        np.testing.assert_array_equal(zeit.spatial_normalize(cube.isel(time=[t]), **kwargs).values[0], one[t])
        single = zeit.spatial_normalize(cube.isel(time=t), **kwargs)   # one dated image
        assert single.dims == ("time", "y", "x")
        np.testing.assert_array_equal(single.values[0], one[t])


def test_min_valid_and_min_pixels():
    values = np.full((1, 10, 10), np.nan, np.float32)
    values.ravel()[:24] = 1.0
    cube = _cube(1, 10, 10).copy(data=values)
    assert np.isnan(zeit.spatial_normalize(cube, region=10, min_valid=0).values).all()   # 24 clear
    values.ravel()[24] = 1.0
    assert np.isfinite(zeit.spatial_normalize(cube, region=10, min_valid=0.25).values).sum() == 25
    assert np.isnan(zeit.spatial_normalize(cube, region=10, min_valid=0.26).values).all()
    # the share is of the reference pixels, not of the block
    mask = np.zeros((10, 10), bool)
    mask.ravel()[:30] = True
    assert np.isfinite(zeit.spatial_normalize(cube, region=10, min_valid=0.8, mask=mask).values).sum() == 25
    # equal values: no standard deviation; a reference of zero: no ratio
    flat = cube.copy(data=np.full((1, 10, 10), 0.1, np.float32))
    assert np.isnan(zeit.spatial_normalize(flat, region=10, method="zscore").values).all()
    assert np.isnan(zeit.spatial_normalize(flat * 0, region=10, method="ratio").values).all()


def test_common_drop_disappears_and_patch_stays():
    rng = np.random.default_rng(3)
    base = 0.8 + rng.normal(0, 0.005, (60, 60))
    values = np.stack([base, base - 0.2]).astype(np.float32)   # a dry date
    values[1, 20:28, 30:38] -= 0.3                              # and a clearing
    cube = _cube(2, 60, 60).copy(data=values)
    out = zeit.spatial_normalize(cube, window=31).values
    change = out[1] - out[0]
    assert np.abs(change[20:28, 30:38] + 0.3).max() < 0.01
    change[20:28, 30:38] = 0
    assert np.abs(change).max() < 0.01


def test_output_and_inputs():
    cube = _cube(2)
    cube.name = "ndvi"
    out = zeit.spatial_normalize(cube, window=17)
    assert out.name == "ndvi" and out.rio.crs == cube.rio.crs
    assert out.rio.transform() == cube.rio.transform()
    np.testing.assert_array_equal(out.time, cube.time)
    assert json.loads(out.attrs["spatial_normalize"]) == {
        "window": 17, "region": None, "percentile": 95.0, "method": "difference", "min_valid": 0.01, "step": 2,
        "reference_crc32": None}
    record = json.loads(zeit.spatial_normalize(cube, region=5, method="zscore").attrs["spatial_normalize"])
    assert record["percentile"] is None and record["step"] is None
    # mask and classes as DataArrays on the grid, numpy data with dates, integers with nodata
    mask, classes = _maps()
    like = cube.isel(time=0, drop=True)
    np.testing.assert_array_equal(
        zeit.spatial_normalize(cube, window=9, mask=like.copy(data=mask), classes=like.copy(data=classes)).values,
        zeit.spatial_normalize(cube.values, window=9, mask=mask, classes=classes, dates=cube.time.values).values)
    integers = (cube.fillna(0) * 1000).astype(np.int16)
    whole = zeit.spatial_normalize(integers, region=9)   # no partial block below 25 pixels
    assert whole.dtype == np.float64
    np.testing.assert_array_equal(np.isnan(whole.values), integers.values == 0)


def test_errors():
    cube = _cube(2)
    for kwargs, message in [
        ({"method": "zscore"}, "one of window"), ({"window": 9, "region": 9}, "one of window"), ({"window": 8}, "odd"),
        ({"window": 1}, "odd"), ({"window": 9.0}, "odd"), ({"region": 1}, "at least 2"),
        ({"window": 9, "method": "other"}, "method"), ({"window": 9, "method": "zscore"}, "region"),
        ({"region": 9, "method": "zscore", "percentile": 50}, "percentile"),
        ({"window": 9, "percentile": 101}, "percentile"), ({"window": 9, "min_valid": 2}, "min_valid"),
        ({"window": 9, "step": 0}, "step"), ({"region": 9, "step": 2}, "step"),
        ({"window": 9, "mask": np.ones((3, 3), bool)}, "shape"),
        ({"window": 9, "classes": np.ones((NY, NX))}, "integers"),
        ({"window": 9, "classes": np.arange(NY * NX).reshape(NY, NX) % 34}, "at most 32"),
        ({"window": 9, "classes": np.zeros((NY, NX), int)}, "no pixel"),
    ]:
        with pytest.raises(ValueError, match=message):
            zeit.spatial_normalize(cube, **kwargs)
    shifted = cube.isel(time=0, drop=True).assign_coords(x=cube.x + 30) > 0
    with pytest.raises(ValueError, match="another grid than the data"):
        zeit.spatial_normalize(cube, window=9, mask=shifted)
    with pytest.raises(ValueError, match="another grid than the data"):
        zeit.spatial_normalize(cube, window=9, classes=shifted.astype(int))
    with pytest.raises(ValueError, match="projected CRS"):
        zeit.spatial_normalize(cube.values, dates=cube.time.values)
    with pytest.raises(ValueError, match="one pixel"):
        zeit.spatial_normalize(cube.isel(x=0, y=0), window=9)


@pytest.mark.parametrize("metres, crs, window", [(30, "EPSG:32720", 101), (10, "EPSG:32720", 301),
                                                 (250, "EPSG:32720", 13), (1000, "EPSG:32720", 9)])
def test_default_window_is_3_km(metres, crs, window):
    cube = xr.DataArray(np.random.default_rng(1).random((1, 30, 30)), dims=("time", "y", "x"),
                        coords={"time": pd.date_range("2024", periods=1), "y": -metres * (np.arange(30) + 0.5),
                                "x": metres * (np.arange(30) + 0.5)}).rio.write_crs(crs)
    out = zeit.spatial_normalize(cube)
    assert json.loads(out.attrs["spatial_normalize"])["window"] == window
    np.testing.assert_array_equal(out, zeit.spatial_normalize(cube, window=window))
    with pytest.raises(ValueError, match="projected CRS"):
        zeit.spatial_normalize(cube.rio.write_crs("EPSG:4326"))


def test_default_window_of_a_coarsened_cube():
    """rioxarray keeps the transform of the cube before the coarsen: 10 m, and a window five times too large."""
    cube = xr.DataArray(np.random.default_rng(1).random((1, 150, 150)), dims=("time", "y", "x"),
                        coords={"time": pd.date_range("2024", periods=1), "y": -10.0 * (np.arange(150) + 0.5),
                                "x": 10.0 * (np.arange(150) + 0.5)}).rio.write_crs("EPSG:32720")
    cells = cube.rio.write_transform(cube.rio.transform(recalc=True)).coarsen(y=5, x=5).mean()
    assert cells.rio.transform().a == 10
    assert json.loads(zeit.spatial_normalize(cells).attrs["spatial_normalize"])["window"] == 61


def test_monitor_refuses_another_normalization(tmp_path):
    rng = np.random.default_rng(5)
    dates = pd.date_range("2020-01-05", "2022-06-30", freq="16D")
    cube = xr.DataArray((0.7 + rng.normal(0, 0.02, (len(dates), 24, 26))).astype("float32"), dims=("time", "y", "x"),
                        coords={"time": dates, "y": -15.0 - 30 * np.arange(24), "x": 15.0 + 30 * np.arange(26)}
                        ).rio.write_crs("EPSG:32720")
    forest = np.ones((24, 26), dtype=bool)
    forest[:, :6] = False
    history, new = cube.sel(time=slice(None, "2021")), cube.sel(time="2022")
    kwargs = dict(window=9, mask=forest)
    zeit.monitor(zeit.spatial_normalize(history, **kwargs), train_end=2022, mask=forest, path=tmp_path / "state")
    mon = zeit.open_monitor(tmp_path / "state")
    assert mon.params["spatial_normalize"]["window"] == 9
    for other in (new, zeit.spatial_normalize(new, window=11, mask=forest), zeit.spatial_normalize(new, window=9)):
        with pytest.raises(ValueError, match="was normalized with"):
            mon.update(other)
    # the record goes with the file
    zeit.save_raster(zeit.spatial_normalize(new, **kwargs), tmp_path / "new.tif")
    from_file = mon.update(zeit.load_raster(tmp_path / "new.tif")).compute()
    whole = zeit.monitor(zeit.spatial_normalize(cube, **kwargs), train_end=2022, mask=forest).alerts
    np.testing.assert_array_equal(from_file.alert, whole.alert)
    # the default threshold is the one measured for each kind of series
    assert mon.params["sigmas"] == 11
    assert zeit.monitor(zeit.spatial_normalize(history, **kwargs), train_end=2022, sigmas=4).params["sigmas"] == 4
    raw = zeit.monitor(history, train_end=2022)
    assert raw.params["sigmas"] == 3
    assert raw.params["spatial_normalize"] is None
    with pytest.raises(ValueError, match="was normalized with"):
        raw.update(zeit.spatial_normalize(new, **kwargs))
