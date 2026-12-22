"""zeit.speckle_filter: the filters of Quegan and Yu and of Lee (1980, 1981) for radar backscatter."""
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import zeit

METHODS = ("quegan", "lee", "refined_lee")


def _scene(k=4, h=24, w=21, enl=4.4, seed=0, mu=None, bands=("vv", "vh")):
    """Gamma speckle of `enl` looks on a background `mu` (band, y, x)."""
    rng = np.random.default_rng(seed)
    if mu is None:
        mu = np.array([0.12, 0.03])[: len(bands), None, None] * np.exp(rng.normal(0, 0.3, (len(bands), h, w)))
    arr = rng.gamma(enl, 1.0 / enl, (k,) + mu.shape) * mu
    return xr.DataArray(arr.astype(np.float32), dims=("time", "band", "y", "x"),
                        coords={"time": pd.date_range("2021-06-01", periods=k, freq="12D"), "band": list(bands),
                                "y": np.arange(mu.shape[1]) * -10.0, "x": np.arange(mu.shape[2]) * 10.0},
                        attrs={"units": "linear"}, name="s1").rio.write_crs("EPSG:32720")


def _holes(cube):
    a = cube.values
    a[1, 0, 0, 0] = np.nan
    a[:, 1, 5, 5] = np.nan            # missing on every date
    a[0, 0, 10:17, 3:12] = 0.0        # a hole wider than a sub-window
    a[2, 1, -1, :] = -1.0
    return cube


# the reference: one pixel at a time in numpy -------------------------------------------------------------------

def _window(a, y, x, r):
    """The valid values of the window of radius `r` centred at (y, x), truncated at the border."""
    w = a[max(y - r, 0):max(y + r + 1, 0), max(x - r, 0):max(x + r + 1, 0)]
    return w[np.isfinite(w)]


def _mmse(v, m, var, cu2):
    return m if not var > 0 else m + max((var - m * m * cu2) / (1 + cu2) / var, 0.0) * (v - m)


def _masks():
    dy, dx = np.mgrid[-3:4, -3:4]
    #       bottom   lower-left  left     upper-left     top      upper-right  right     lower-right
    return [dy >= 0, dx <= dy, dx <= 0, dx + dy <= 0, dy <= 0, dx >= dy, dx >= 0, dx + dy >= 0]


def _refined_pixel(a, y, x, cu2):
    subs = [_window(a, y + dy, x + dx, 1) for dy in (-2, 0, 2) for dx in (-2, 0, 2)]
    padded = np.pad(a, 3, constant_values=np.nan)[y:y + 7, x:x + 7]
    mask = np.ones((7, 7), bool)
    if all(s.size for s in subs):
        m = [s.mean() for s in subs]
        sides = [(1, 7, 4, 0), (6, 2, 1, 5), (3, 5, 2, 6), (0, 8, 3, 7)]
        a_, b_, wa, wb = sides[int(np.argmax([abs(m[s[0]] - m[s[1]]) for s in sides]))]
        mask = _masks()[wa if abs(m[a_] - m[4]) <= abs(m[b_] - m[4]) else wb]
    values = padded[mask]
    values = values[np.isfinite(values)]
    if cu2 is None:
        ratios = sorted(s.var() / s.mean() ** 2 for s in subs if s.size >= 2)[:5]
        if not ratios:
            return values.mean()
        cu2 = np.mean(ratios)
    return _mmse(a[y, x], values.mean(), values.var(), cu2)


def _reference(data, method, window=7, enl=None):
    """`data` (time, band, y, x) float64 with NaN where missing."""
    nt, nb, ny, nx = data.shape
    out = np.full(data.shape, np.nan)
    r = window // 2
    for b in range(nb):
        for y in range(ny):
            for x in range(nx):
                if method == "quegan":
                    dates = np.flatnonzero(np.isfinite(data[:, b, y, x]))
                    mean = {t: _window(data[t, b], y, x, r).mean() for t in dates}
                    ratio = sum(data[t, b, y, x] / mean[t] for t in dates)
                    for t in dates:
                        out[t, b, y, x] = mean[t] / len(dates) * ratio
                    continue
                for t in range(nt):
                    a = data[t, b]
                    if not np.isfinite(a[y, x]):
                        continue
                    if method == "lee":
                        v = _window(a, y, x, r)
                        out[t, b, y, x] = _mmse(a[y, x], v.mean(), v.var(), 1 / (enl or 4.4))
                    else:
                        out[t, b, y, x] = _refined_pixel(a, y, x, None if enl is None else 1 / enl)
    return out


def _linear(cube):
    a = cube.values.astype(np.float64)
    return np.where(np.isfinite(a) & (a > 0), a, np.nan)


@pytest.mark.parametrize("method,kw", [("quegan", {}), ("quegan", {"window": 3}), ("lee", {}),
                                       ("lee", {"window": 5, "enl": 9.0}), ("refined_lee", {}),
                                       ("refined_lee", {"enl": 4.4})])
def test_against_the_numpy_reference(method, kw):
    cube = _holes(_scene(k=3, h=19, w=16, seed=1))
    out = zeit.speckle_filter(cube, method, n_jobs=2, **kw)
    assert out.dtype == np.float32 and out.dims == cube.dims and out.shape == cube.shape
    np.testing.assert_allclose(out.values, _reference(_linear(cube), method, **kw), rtol=2e-7, equal_nan=True)


@pytest.mark.parametrize("method", METHODS)
def test_tiny_images(method):
    """Narrower than the window, down to one row and pixels without a single sub-window of two values."""
    for h, w in ((1, 1), (1, 9), (2, 2), (5, 3)):
        cube = _scene(k=3, h=h, w=w, seed=2)
        out = zeit.speckle_filter(cube, method)
        np.testing.assert_allclose(out.values, _reference(_linear(cube), method), rtol=2e-7, equal_nan=True)


def test_mean_kept_and_enl_raised():
    cube = _scene(k=8, h=96, w=96, seed=4, mu=np.full((2, 96, 96), 0.1) * np.array([1.0, 0.3])[:, None, None])
    before = zeit.estimate_enl(cube)["enl"]["vv"]
    assert 4.0 < before < 4.8
    for method, gain in (("quegan", 4.0), ("lee", 4.0), ("refined_lee", 2.0)):
        out = zeit.speckle_filter(cube, method)
        np.testing.assert_allclose(out.mean(("time", "y", "x")), cube.mean(("time", "y", "x")), rtol=0.05)
        assert zeit.estimate_enl(out)["enl"]["vv"] > gain * before, method


@pytest.mark.parametrize("side", ["top", "bottom", "left", "right", "upper left", "lower right", "lower left",
                                  "upper right"])
def test_refined_lee_keeps_a_step(side):
    y, x = np.mgrid[-24:24, -24:24] + 0.5
    bright = {"top": y < 0, "bottom": y > 0, "left": x < 0, "right": x > 0, "upper left": x + y < 0,
              "lower right": x + y > 0, "lower left": x < y, "upper right": x > y}[side]
    truth = np.where(bright, 0.5, 0.05)
    cube = _scene(k=1, seed=5, enl=16.0, mu=truth[None], bands=("vv",)).isel(time=0, band=0)
    near = np.zeros(truth.shape, bool)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        near |= bright != np.roll(bright, (dy, dx), (0, 1))
    near[:4], near[-4:], near[:, :4], near[:, -4:] = False, False, False, False

    def error(out):
        return np.mean(np.abs(out - truth)[near] / truth[near])

    padded = np.pad(cube.values.astype(np.float64), 3, mode="edge")
    boxcar = np.lib.stride_tricks.sliding_window_view(padded, (7, 7)).mean((2, 3))
    refined = zeit.speckle_filter(cube, "refined_lee", enl=16.0).values
    assert error(refined) < 0.25 * error(boxcar)


def test_quegan_keeps_a_target_of_every_date():
    mu = np.full((1, 32, 32), 0.1)
    mu[0, 16, 16] = 10.0
    cube = _scene(k=10, seed=6, mu=mu, bands=("vv",))
    out = zeit.speckle_filter(cube)
    target = out.values[:, 0, 16, 16]
    np.testing.assert_allclose(target.mean(), cube.values[:, 0, 16, 16].mean(), rtol=0.15)
    assert target.min() > 5.0 and out.values[:, 0, 16, 18].max() < 0.5


def test_shapes_attributes_and_inputs(tmp_path):
    cube = _holes(_scene()).assign_coords(platform=("time", ["a"] * 4))
    full = zeit.speckle_filter(cube, "lee")
    assert full.name == "s1" and full.rio.crs == cube.rio.crs and full.attrs["units"] == "linear"
    assert json.loads(full.attrs["speckle_filter"]) == {"method": "lee", "window": 7, "enl": 4.4}
    assert json.loads(zeit.speckle_filter(cube).attrs["speckle_filter"])["enl"] is None
    assert set(full.coords) == set(cube.coords) and "speckle_filter" not in cube.attrs
    shuffled = zeit.speckle_filter(cube.transpose("y", "band", "x", "time"), "lee")
    assert shuffled.dims == ("y", "band", "x", "time")
    np.testing.assert_array_equal(shuffled.transpose(*cube.dims).values, full.values)
    for part in (cube.isel(band=0), cube.isel(time=0), cube.isel(time=0, band=0)):
        out = zeit.speckle_filter(part, "lee")
        assert out.dims == part.dims and out.shape == part.shape
        np.testing.assert_array_equal(out.values, full.sel({d: part[d] for d in ("time", "band")
                                                            if d not in part.dims}).values)
    one_band = zeit.speckle_filter(cube.isel(band=0))      # quegan over (time, y, x)
    np.testing.assert_array_equal(one_band.values, zeit.speckle_filter(cube).isel(band=0).values)
    # a declared nodata value does not survive
    declared = cube.fillna(-9999.0).rio.write_nodata(-9999.0)
    out = zeit.speckle_filter(declared, "lee")
    assert np.isnan(out.rio.nodata) and not (out.values == -9999).any()
    np.testing.assert_array_equal(out.values, full.values)
    # integers, and a file zeit.load_raster reads
    counts = (cube.isel(time=0).fillna(0).clip(0) * 10000).astype(np.uint16)
    np.testing.assert_allclose(zeit.speckle_filter(counts, "lee").values,
                               _reference(_linear(counts.expand_dims("time")), "lee")[0], rtol=2e-7, equal_nan=True)
    path = tmp_path / "s1.tif"
    cube.isel(time=0, drop=True).rio.to_raster(path)
    np.testing.assert_array_equal(zeit.speckle_filter(path, "lee").values,
                                  zeit.speckle_filter(cube.isel(time=0, drop=True), "lee").values)


@pytest.mark.parametrize("method", METHODS)
def test_lazy_and_threads_give_the_same_bits(method):
    da = pytest.importorskip("dask.array")
    cube = _holes(_scene(k=5, h=33, w=29, seed=7))
    whole = zeit.speckle_filter(cube, method, n_jobs=1)
    np.testing.assert_array_equal(zeit.speckle_filter(cube, method, n_jobs=8).values, whole.values)
    for chunks in ((2, 1, (7, 2, 13, 1, 10), (11, 3, 15)), (-1, -1, 33, 9), (1, 2, 7, 2)):
        lazy = cube.copy(data=da.from_array(cube.values, chunks=chunks))
        out = zeit.speckle_filter(lazy, method)
        assert out.chunks is not None and out.shape == cube.shape
        np.testing.assert_array_equal(out.values, whole.values)
    part = cube.isel(time=0, band=0) if method != "quegan" else cube.isel(band=0)
    lazy = part.copy(data=da.from_array(part.values, chunks=part.values.ndim * (8,)))
    np.testing.assert_array_equal(zeit.speckle_filter(lazy, method).values,
                                  zeit.speckle_filter(part, method).values)


def test_errors_and_warnings():
    cube = _scene()
    for kw, match in (({"method": "boxcar"}, "method="), ({"window": 4}, "window="), ({"window": 1}, "window="),
                      ({"method": "refined_lee", "window": 9}, "window of 7"), ({"enl": 4.4}, "does not use enl"),
                      ({"method": "lee", "enl": 0}, "positive")):
        with pytest.raises(ValueError, match=match):
            zeit.speckle_filter(cube, **kw)
    for one in (cube.isel(time=0), cube.isel(time=[0])):
        with pytest.raises(ValueError, match="two dates"):
            zeit.speckle_filter(one)
    with pytest.raises(ValueError, match="in dB"):
        zeit.speckle_filter(zeit.to_db(cube))
    with pytest.raises(ValueError, match="dB"):
        zeit.speckle_filter(cube.copy(data=10 * np.log10(cube.values)).drop_attrs())
    with pytest.raises(ValueError, match="dimensions"):
        zeit.speckle_filter(cube.rename(x="lon"))
    orbits = cube.assign_coords({"sat:relative_orbit": ("time", [83, 83, 10, 10])})
    with pytest.warns(UserWarning, match="relative_orbit"):
        zeit.speckle_filter(orbits)
    with pytest.warns(UserWarning, match="speckle_filter"):
        zeit.omnibus(zeit.speckle_filter(cube))
