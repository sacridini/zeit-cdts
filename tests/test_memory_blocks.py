"""Functions of a window or of a pixel on lazy inputs: by blocks, with the bits of memory; those which need the
whole image say so when it does not fit."""
import os
import tracemalloc

import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
from rasterio.transform import from_origin

import zeit
from zeit import _fields, _memory, _stream, spatial

H, W = 61, 83


def _coords(shape, names):
    coords = {}
    for name, n in zip(names, shape):
        if name == "y":
            coords[name] = 8e6 - 30.0 * (np.arange(n) + 0.5)
        elif name == "x":
            coords[name] = 5e5 + 30.0 * (np.arange(n) + 0.5)
        elif name == "time":
            coords[name] = pd.date_range("2010-01-01", periods=n, freq="MS")
        else:
            coords[name] = [f"c{i}" for i in range(n)]
    return coords


def _cube(values, *lead, attrs=None):
    dims = lead + ("y", "x")
    cube = xr.DataArray(values, dims=dims, coords=_coords(values.shape, dims), attrs=attrs or {})
    return cube.rio.write_crs("EPSG:32721")


def _lazy(cube, side=23):
    return cube.chunk({d: (side if d in ("y", "x") else 1) for d in cube.dims})


def _classes(shape=(H, W), dtype="uint8", seed=0):
    values = np.random.default_rng(seed).integers(0, 5, shape).astype(dtype)
    values[10:14, 20:60] = 0
    return _cube(values).rio.write_nodata(0, encoded=False)


def _floats(shape=(H, W), seed=1, nan=0.01, dtype="float32"):
    rng = np.random.default_rng(seed)
    values = rng.gamma(3.0, 100.0, shape).astype(dtype)
    if nan:
        values[rng.random(shape) < nan] = np.nan
    return values


def _same(lazy, plain):
    """The lazy result is lazy, and computed it is the one of memory, bit for bit."""
    assert lazy.chunks
    got = lazy.compute()
    if isinstance(plain, xr.Dataset):
        assert set(got.data_vars) == set(plain.data_vars)
        for name in plain.data_vars:
            assert got[name].dtype == plain[name].dtype and got[name].values.tobytes() == plain[name].values.tobytes(), name
    else:
        assert got.dtype == plain.dtype and got.values.tobytes() == plain.values.tobytes()
    xr.testing.assert_identical(got, plain)


# ---------------------------------------------------------------------------- windows

@pytest.mark.parametrize("size,iterations", [(3, 1), (5, 3), (9, 4)])
def test_majority_filter(size, iterations):
    cube = _classes()
    plain = zeit.apply_majority_filter(cube, size, iterations=iterations)
    _same(zeit.apply_majority_filter(_lazy(cube), size, iterations=iterations), plain)
    _same(zeit.apply_majority_filter(_lazy(cube, 7), size, iterations=iterations), plain)    # blocks under the margin


def test_majority_filter_of_floats_and_a_small_map():
    cube = _cube(np.round(_floats((6, 5), nan=0.2) / 200).astype("float32"))
    _same(zeit.apply_majority_filter(_lazy(cube, 2), 9, iterations=3),
          zeit.apply_majority_filter(cube, 9, iterations=3))


@pytest.mark.parametrize("method", ["tophat", "sobel"])
@pytest.mark.parametrize("dtype", ["float32", "float64", "uint16"])
def test_edge_gradient_of_one_image(monkeypatch, method, dtype):
    monkeypatch.setattr(_stream, "_GATHER", 100)      # the percentiles narrowed down in passes
    cube = _cube(_floats(nan=0, dtype=dtype))
    plain = zeit.edge_gradient(cube, method)
    for side in (23, 3):
        _same(zeit.edge_gradient(_lazy(cube, side), method), plain)


@pytest.mark.parametrize("combine", ["max", "mean"])
def test_edge_gradient_multitemporal(monkeypatch, combine):
    monkeypatch.setattr(_stream, "_LEAF", 512)        # the pairwise sum cut many times
    values = _floats((4, H, W), nan=0.02)
    values[1] = np.nan                                 # a date without any value
    values[2] = 7.0                                    # and a flat one
    values[0, :40, :40] = np.nan
    cube = _cube(values, "time")
    _same(zeit.edge_gradient(_lazy(cube), "multitemporal", combine=combine),
          zeit.edge_gradient(cube, "multitemporal", combine=combine))


def test_edge_gradient_refuses_the_same():
    cube = _cube(_floats(nan=0.1))
    with pytest.raises(ValueError, match="NaN or infinite"):
        zeit.edge_gradient(_lazy(cube))
    with pytest.raises(ValueError, match="one 2-D image"):
        zeit.edge_gradient(_lazy(_cube(_floats((3, 20, 20)), "time")))


@pytest.mark.parametrize("units,force", [("px", False), ("px", True)])
@pytest.mark.parametrize("radius", [0, 3, 11])
def test_buffer_mask(units, force, radius):
    mask = _cube(np.random.default_rng(3).random((2, H, W)) > 0.995, "time")
    plain = zeit.buffer_mask(mask, radius, units=units, force=force)
    for side in (23, 4):
        _same(zeit.buffer_mask(_lazy(mask, side), radius, units=units, force=force), plain)
    numbers = mask[0].astype("uint8")
    _same(zeit.buffer_mask(_lazy(numbers), radius, units=units, force=force),
          zeit.buffer_mask(numbers, radius, units=units, force=force))
    with pytest.raises(ValueError, match="boolean"):
        zeit.buffer_mask(_lazy(numbers * 7), radius, units=units)


@pytest.mark.parametrize("window", [3, 9])
def test_smooth_probs(window):
    values = np.random.default_rng(4).random((3, H, W)).astype("float32")
    values[:, 30:33, 40:45] = np.nan
    cube = _cube(values, "class")
    plain = spatial.smooth_probs(cube, window)
    for side in (23, 3):
        _same(spatial.smooth_probs(_lazy(cube, side), window), plain)
    with pytest.raises(ValueError, match="probabilities"):
        spatial.smooth_probs(_lazy(cube * 3), window)


@pytest.mark.parametrize("window", [3, 7])
def test_texture(monkeypatch, window):
    monkeypatch.setattr(_stream, "_GATHER", 100)
    cube = _cube(_floats(nan=0.03, dtype="float64"))
    plain = zeit.texture(cube, window=window)
    for side in (23, 3):
        _same(zeit.texture(_lazy(cube, side), window=window), plain)
    _same(zeit.texture(_lazy(cube), window=window, lo=50.0, features=["contrast", "gradient"]),
          zeit.texture(cube, window=window, lo=50.0, features=["contrast", "gradient"]))


@pytest.mark.parametrize("summary", ["median", "mean", "std", "amplitude", "max"])
def test_texture_of_a_series(summary):
    cube = _cube(_floats((7, 40, 50), nan=0.05), "time")
    _same(zeit.texture(_lazy(cube, 17), summary=summary, features=["mean", "entropy"]),
          zeit.texture(cube, summary=summary, features=["mean", "entropy"]))


# ---------------------------------------------------------------------------- pixel by pixel

@pytest.mark.parametrize("lpd", [False, True])
def test_aoa(lpd):
    rng = np.random.default_rng(5)
    cube = _cube(_floats((3, H, W), nan=0.01) / 1000, "band")
    train = pd.DataFrame(rng.random((60, 3)), columns=["c0", "c1", "c2"])
    plain = zeit.aoa(cube, train, lpd=lpd)
    lazy = zeit.aoa(cube.chunk({"band": 1, "y": 23, "x": 23}), train, lpd=lpd)
    _same(lazy, plain)


@pytest.mark.parametrize("kw", [{}, {"step": "dates", "anomaly": "none", "method": "spearman"}, {"anomaly": "harmonic"}])
@pytest.mark.parametrize("driver", ["series", "maps"])
def test_lagged_correlation(kw, driver):
    values = _floats((48, 31, 29), nan=0.05)
    values[:, 3, 4] = np.nan
    x = _cube(values, "time")
    if driver == "series":
        y = pd.Series(np.random.default_rng(6).random(48), index=x.time.values)
    else:
        y = _cube(_floats((48, 31, 29), seed=7), "time")
    plain = zeit.lagged_correlation(x, y, 3, **kw)
    lazy_y = y if driver == "series" else _lazy(y, 11)
    lazy = zeit.lagged_correlation(_lazy(x, 13), lazy_y, 3, **kw)
    _same(lazy, plain)
    assert lazy.attrs["p_threshold"] == plain.attrs["p_threshold"]


# ---------------------------------------------------------------------------- memory

def test_blocks_hold_blocks():
    n, block = 2048, 256
    values = da.random.RandomState(0).randint(0, 5, (n, n), chunks=(block, block)).astype("uint8")
    cube = xr.DataArray(values, dims=("y", "x"))
    tracemalloc.start()
    out = zeit.apply_majority_filter(cube, 3)
    with dask.config.set(scheduler="synchronous"):
        for row in range(0, n, block):
            out.data[row:row + block].compute()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 6 * n * n     # in memory it is 19 times the map


def _path(tmp_path, values, name="map.tif"):
    values = values if values.ndim == 3 else values[None]
    path = tmp_path / name
    with rasterio.open(path, "w", driver="GTiff", count=values.shape[0], height=values.shape[1],
                       width=values.shape[2], dtype=values.dtype, crs="EPSG:32721",
                       transform=from_origin(5e5, 8e6, 30, 30)) as dst:
        dst.write(values)
        for i in range(values.shape[0]):
            dst.set_band_description(i + 1, str(2000 + i))
    return str(path)


def test_a_path_larger_than_the_budget_is_filtered_by_blocks(monkeypatch, tmp_path):
    path = _path(tmp_path, _classes().values)
    plain = zeit.apply_majority_filter(path)
    assert plain.chunks is None
    monkeypatch.setenv("ZEIT_MEMORY", "1KB")
    _same(zeit.apply_majority_filter(path), plain)
    _same(zeit.edge_gradient(path, "sobel"), _fields.edge_gradient(zeit.load_raster(path, chunks=False), "sobel"))


WHOLE = {
    "apply_mmu_filter": lambda m, s, p: zeit.apply_mmu_filter(m),
    "mmu_sieve": lambda m, s, p: zeit.mmu_sieve(m),
    "polygonize": lambda m, s, p: zeit.polygonize(m),
    "apply_bayesian_filter": lambda m, s, p: spatial.apply_bayesian_filter(p),
    "sample_uncertainty": lambda m, s, p: spatial.sample_uncertainty(p[0]),
    "snic": lambda m, s, p: zeit.snic(p),
    "watershed": lambda m, s, p: _fields.watershed(p[0], np.ones((40, 50), "int32")),
    "stochastic_watershed": lambda m, s, p: zeit.stochastic_watershed(p[0], realizations=3),
    "fields": lambda m, s, p: zeit.fields(p[0]),
    "fdr": lambda m, s, p: zeit.fdr(p[0]),
    "eof": lambda m, s, p: zeit.eof(s, 2),
    "parts": lambda m, s, p: zeit.parts(s, partsize=100),
    "emerging_hotspots": lambda m, s, p: zeit.emerging_hotspots(s),
    "autocorrelation_range": lambda m, s, p: zeit.autocorrelation_range(p),
    "estimate_enl": lambda m, s, p: zeit.estimate_enl(s.expand_dims(band=["vv", "vh"], axis=1)),
}


@pytest.mark.parametrize("name", sorted(WHOLE))
def test_the_whole_image_is_asked_for(monkeypatch, name):
    maps = _classes((40, 50))
    series = _cube(_floats((24, 40, 50), nan=0), "time")
    stack = _cube(np.random.default_rng(8).random((2, 40, 50)).astype("float32"), "class")
    monkeypatch.setattr(_memory, "available", lambda: 1000)
    with pytest.raises(MemoryError, match="needs the whole image in memory"):
        WHOLE[name](_lazy(maps), _lazy(series), _lazy(stack))
    if name != "parts":                              # arrays in memory are never refused
        WHOLE[name](maps, series, stack)


def test_a_file_is_asked_for_too(monkeypatch, tmp_path):
    path = _path(tmp_path, _classes().values)
    monkeypatch.setattr(_memory, "available", lambda: 1000)
    for budget in ("1GB", "1KB"):                    # read at once, or lazily
        monkeypatch.setenv("ZEIT_MEMORY", budget)
        with pytest.raises(MemoryError, match="apply_mmu_filter"):
            zeit.apply_mmu_filter(path)


def test_need_says_what_to_do(monkeypatch):
    monkeypatch.setattr(_memory, "available", lambda: 1024 ** 3)
    _memory.need("zeit.fields", 1024 ** 3)
    with pytest.raises(MemoryError, match=r"zeit.fields needs .* about 2\.0 GB, and 1\.0 GB is free: .*fields_tiled"):
        _memory.need("zeit.fields", 2 * 1024 ** 3, _fields._TILED)


@pytest.mark.parametrize("run, values", [
    (lambda c: zeit.interpolate(c, step=1), 365 * 29),                       # a value a day
    (lambda c: zeit.lagged_correlation(c, c, 1).r, 2 * 12 * 29)])            # a value a month, of two series
def test_blocks_count_the_longer_series_a_function_makes(monkeypatch, run, values):
    monkeypatch.setenv("ZEIT_MEMORY", "512MB")
    monkeypatch.setenv("ZEIT_KEEP", "off")
    data = np.random.default_rng(0).random((30, 256, 256), dtype="float32")
    cube = xr.DataArray(data, dims=("time", "y", "x"), coords=dict(
        time=pd.date_range("1990-01-01", periods=30, freq="YS"), y=np.arange(256.0)[::-1], x=np.arange(256.0)))
    with dask.config.set(num_workers=2):
        out = run(cube.chunk({"time": -1, "y": 256, "x": 256}))
        rows, cols = (max(c) for c in out.chunks[-2:])
        assert rows * cols * values * 32 * 2 <= max(512 << 20, 64 * 64 * values * 32 * 2)
