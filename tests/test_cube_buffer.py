"""Tests for Phase 28c: configurable metre buffers around QA mask classes in STAC builders."""
from types import SimpleNamespace

import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import zeit
import zeit.cube as cube_mod
from zeit import _qa
from zeit._tiles._sources import check_recipe, stac_tiles
from zeit.cube import (
    BAP_CLEAR,
    BAP_CLOUD,
    BAP_NO_DATA,
    _qa_states_buffered,
    build_annual_composites,
    build_spectral_temporal_metrics,
    build_time_series,
)

# Landsat Collection 2 QA_PIXEL bits
FILL = 1 << 0
DILATED = 1 << 1
CIRRUS = 1 << 2
CLOUD = 1 << 3
SHADOW = 1 << 4
SNOW = 1 << 5
CLEAR = 1 << 6
WATER = 1 << 7

# HLS Fmask bits
HLS_CIRRUS = 1 << 0
HLS_CLOUD = 1 << 1
HLS_ADJ = 1 << 2
HLS_SHADOW = 1 << 3
HLS_SNOW = 1 << 4
HLS_WATER = 1 << 5

BBOX = [-55.8, -12.6, -55.7, -12.5]


# -------------------------------------------------------------------------------------- helpers & validation
def test_normalize_buffer_and_label():
    assert _qa.normalize_buffer(None) == {}
    assert _qa.normalize_buffer(0) == {}
    assert _qa.normalize_buffer(0.0) == {}
    assert _qa.normalize_buffer({}) == {}

    got = _qa.normalize_buffer(90)
    assert got == {"cloud": 90.0, "shadow": 90.0, "cirrus": 90.0, "snow": 90.0}
    assert _qa.buffer_label(got) == "cloud:90m,shadow:90m,cirrus:90m,snow:90m"

    got = _qa.normalize_buffer({"Snow": 30, "cloud": 300, "cirrus": 0})
    assert list(got.items()) == [("cloud", 300.0), ("snow", 30.0)]
    assert _qa.buffer_label(got) == "cloud:300m,snow:30m"

    # water allowed when in mask
    got_w = _qa.normalize_buffer({"water": 60}, mask=("cloud", "water"))
    assert got_w == {"water": 60.0}

    # water rejected when not in mask
    with pytest.raises(ValueError, match="water.*mask"):
        _qa.normalize_buffer({"water": 60})

    # bool rejected
    with pytest.raises(ValueError):
        _qa.normalize_buffer(True)
    with pytest.raises(ValueError):
        _qa.normalize_buffer({"cloud": True})

    # negative / non-finite / bad types / unknown keys rejected
    for bad in (-10, np.nan, np.inf, "300m", [300]):
        with pytest.raises(ValueError):
            _qa.normalize_buffer(bad)
    with pytest.raises(ValueError, match="Unknown buffer class"):
        _qa.normalize_buffer({"fog": 100})
    with pytest.raises(ValueError):
        _qa.normalize_buffer({"cloud": -1})
    with pytest.raises(ValueError):
        _qa.normalize_buffer({"cloud": np.inf})


def test_buffer_radii_px_force_truncation():
    # FORCE truncates float32(dist) / float32(res)
    assert _qa.buffer_radii_px({"cloud": 300.0, "shadow": 90.0, "snow": 20.0}, 30.0) == {
        "cloud": 10,
        "shadow": 3,
    }
    assert _qa.buffer_radii_px({"cloud": 59.0}, 30.0) == {"cloud": 1}
    assert _qa.buffer_radii_px({"cloud": 29.0}, 30.0) == {}
    with pytest.raises(ValueError, match="resolution_m"):
        _qa.buffer_radii_px({"cloud": 30.0}, 0)
    with pytest.raises(ValueError, match="resolution_m"):
        _qa.buffer_radii_px({"cloud": 30.0}, -10)


def test_class_mask_all_products():
    # landsat_c2: bit 3 is core cloud (NOT bit 1 dilated), fill excluded
    ls = np.array([CLEAR, CLEAR | DILATED, CLEAR | CLOUD, CLEAR | CLOUD | FILL, CLEAR | CIRRUS, CLEAR | SHADOW,
                   CLEAR | SNOW, CLEAR | WATER], dtype="uint16")
    assert _qa.class_mask(ls, "landsat_c2", "cloud").tolist() == [False, False, True, False, False, False, False, False]
    assert _qa.class_mask(ls, "landsat_c2", "cirrus").tolist() == [False, False, False, False, True, False, False, False]
    assert _qa.class_mask(ls, "landsat_c2", "shadow").tolist() == [False, False, False, False, False, True, False, False]
    assert _qa.class_mask(ls, "landsat_c2", "snow").tolist() == [False, False, False, False, False, False, True, False]
    assert _qa.class_mask(ls, "landsat_c2", "water").tolist() == [False, False, False, False, False, False, False, True]

    # scl: 8,9 cloud; 10 cirrus; 3 shadow; 11 snow; 6 water
    scl = np.arange(12, dtype="uint16")
    assert [int(i) for i in scl[_qa.class_mask(scl, "scl", "cloud")]] == [8, 9]
    assert [int(i) for i in scl[_qa.class_mask(scl, "scl", "cirrus")]] == [10]
    assert [int(i) for i in scl[_qa.class_mask(scl, "scl", "shadow")]] == [3]
    assert [int(i) for i in scl[_qa.class_mask(scl, "scl", "snow")]] == [11]
    assert [int(i) for i in scl[_qa.class_mask(scl, "scl", "water")]] == [6]

    # hls_fmask: bit 1 is core cloud (NOT bit 2 adjacent), 255 excluded
    fm = np.array([0, HLS_CIRRUS, HLS_CLOUD, HLS_ADJ, HLS_SHADOW, HLS_SNOW, HLS_WATER, 255], dtype="uint16")
    assert _qa.class_mask(fm, "hls_fmask", "cirrus").tolist() == [False, True, False, False, False, False, False, False]
    assert _qa.class_mask(fm, "hls_fmask", "cloud").tolist() == [False, False, True, False, False, False, False, False]
    assert _qa.class_mask(fm, "hls_fmask", "shadow").tolist() == [False, False, False, False, True, False, False, False]
    assert _qa.class_mask(fm, "hls_fmask", "snow").tolist() == [False, False, False, False, False, True, False, False]
    assert _qa.class_mask(fm, "hls_fmask", "water").tolist() == [False, False, False, False, False, False, True, False]

    # fmask classic: 4 cloud, 2 shadow, 3 snow, 1 water, no cirrus
    cf = np.array([0, 1, 2, 3, 4, 255], dtype="uint16")
    assert _qa.class_mask(cf, "fmask", "cloud").tolist() == [False, False, False, False, True, False]
    assert _qa.class_mask(cf, "fmask", "shadow").tolist() == [False, False, True, False, False, False]
    assert _qa.class_mask(cf, "fmask", "snow").tolist() == [False, False, False, True, False, False]
    assert _qa.class_mask(cf, "fmask", "water").tolist() == [False, True, False, False, False, False]
    assert _qa.class_mask(cf, "fmask", "cirrus").tolist() == [False] * 6

    # 0 never triggers any core class in any product
    for prod in _qa.PRODUCTS:
        for cls in _qa.MASK_CLASSES:
            assert not bool(_qa.class_mask(np.array([0], dtype="uint16"), prod, cls)[0]), (prod, cls)


# --------------------------------------------------------------------------- exact match with zeit.buffer_mask
@pytest.mark.parametrize(
    "product,clear_val,codes",
    [
        ("landsat_c2", CLEAR, {"cloud": CLEAR | CLOUD, "shadow": CLEAR | SHADOW, "cirrus": CLEAR | CIRRUS,
                               "snow": CLEAR | SNOW, "water": CLEAR | WATER}),
        ("scl", 4, {"cloud": 8, "shadow": 3, "cirrus": 10, "snow": 11, "water": 6}),
        ("hls_fmask", 0, {"cloud": HLS_CLOUD, "shadow": HLS_SHADOW, "cirrus": HLS_CIRRUS,
                          "snow": HLS_SNOW, "water": HLS_WATER}),
    ],
)
def test_single_pixel_matches_buffer_mask(product, clear_val, codes):
    res = 30.0
    dist = 90.0  # r = 3 px
    radius = 3
    for cls, code in codes.items():
        qa = np.full((17, 17), clear_val, dtype="uint16")
        qa[8, 8] = code
        mask = (cls,)
        got = _qa.clear_buffered(qa, product, mask=mask, radii={cls: radius})
        seed = np.zeros_like(qa, dtype=bool)
        seed[8, 8] = True
        expected = ~zeit.buffer_mask(seed, dist, units="m", resolution=res, force=False, n_jobs=1)
        np.testing.assert_array_equal(got, expected, err_msg=f"{product}/{cls}")


def test_landsat_dilated_not_redilated_and_hls_adjacent_sums():
    # Landsat: bit 1 (dilated) is masked itself, but NOT re-dilated; bit 3 IS dilated.
    qa_ls = np.full((11, 11), CLEAR, dtype="uint16")
    qa_ls[5, 2] = CLEAR | DILATED
    qa_ls[5, 8] = CLEAR | CLOUD
    got_ls = _qa.clear_buffered(qa_ls, "landsat_c2", mask=("cloud",), radii={"cloud": 2})
    assert not got_ls[5, 2]  # bit 1 masked itself
    assert got_ls[5, 3]      # bit 1 NOT dilated
    assert got_ls[5, 1]
    assert not got_ls[5, 8]  # bit 3 masked
    assert not got_ls[5, 6]  # bit 3 dilated by 2 px
    assert not got_ls[5, 10]

    # HLS: bit 2 (adjacent) stays masked and sums with bit 1 buffer.
    qa_hls = np.full((11, 11), 0, dtype="uint16")
    qa_hls[5, 2] = HLS_ADJ
    qa_hls[5, 8] = HLS_CLOUD
    got_hls = _qa.clear_buffered(qa_hls, "hls_fmask", mask=("cloud",), radii={"cloud": 2})
    assert not got_hls[5, 2]  # bit 2 masked itself
    assert got_hls[5, 3]      # bit 2 NOT re-dilated
    assert not got_hls[5, 8]  # bit 1 masked
    assert not got_hls[5, 6]  # bit 1 dilated by 2 px


# --------------------------------------------------------------------------------- validation before network
def test_bad_buffer_refused_before_network(monkeypatch):
    def no_network(url):
        raise AssertionError("network should not be called")

    monkeypatch.setattr(cube_mod.Client, "open", staticmethod(no_network))
    kw = dict(bbox=BBOX, collection="landsat-c2-l2")
    for build in (build_time_series, build_annual_composites, build_spectral_temporal_metrics):
        extra = dict(bands=["red"]) if build is not build_spectral_temporal_metrics else dict(indices=["NDVI"])
        with pytest.raises(ValueError, match="apply_cloud_mask"):
            build(buffer=60, apply_cloud_mask=False, **kw, **extra)
        with pytest.raises(ValueError, match="water"):
            build(buffer={"water": 60}, **kw, **extra)
        with pytest.raises(ValueError, match="Unknown buffer class"):
            build(buffer={"fog": 60}, **kw, **extra)
        with pytest.raises(ValueError):
            build(buffer=-10, **kw, **extra)
        extra_cbers = (dict(bands=["red"]) if build is not build_spectral_temporal_metrics
                       else dict(indices=["NDVI"], band_map={"nir": "nir", "red": "red"}))
        with pytest.raises(ValueError, match="QA band"):
            build(collection="cbers", bbox=BBOX, buffer=60, **extra_cbers)


# ------------------------------------------------------------------------- chunk-boundary halo & integration
def _make_grid_cube(raw_np, qa_band, chunks, resolution=30.0):
    t, nb, ny, nx = raw_np.shape
    bands = ["red", "nir08", qa_band]
    coords = {
        "time": pd.date_range("2020-06-05", periods=t, freq="15D"),
        "id": ("time", [f"S2_{i}" if qa_band.lower() == "scl" else f"LC08_{i}" for i in range(t)]),
        "platform": ("time", ["sentinel-2b" if qa_band.lower() == "scl" else "landsat-8"] * t),
        "band": bands,
        "y": np.arange(ny, dtype="float64") * -resolution,
        "x": np.arange(nx, dtype="float64") * resolution,
        "scale": (("time", "band"), np.full((t, nb), 1e-4, dtype="float32")),
        "offset": (("time", "band"), np.zeros((t, nb), dtype="float32")),
        "epsg": 32621,
    }
    return xr.DataArray(
        da.from_array(raw_np, chunks=chunks),
        dims=("time", "band", "y", "x"),
        coords=coords,
        attrs={"crs": "epsg:32621", "resolution": resolution},
    )


def _patch_annual(monkeypatch, cube, build, collection, **kw):
    def fake(**k):
        assert k["apply_cloud_mask"] is False and k["dtype"] == "uint16"
        if int(k["start_date"][:4]) != 2020:
            raise ValueError("No images found for the given criteria.")
        return cube

    monkeypatch.setattr(cube_mod, "build_time_series", fake)
    return build(source="earth_search", collection=collection, bbox=[0, 0, 1, 1], start_year=2020, end_year=2020,
                 resolution=30, epsg=32621, **kw)


def test_chunk_boundary_halo_annual_builders(monkeypatch):
    # 2 dates, 2 bands + scl, 16x16 grid, 30 m pixels, buffer={"cloud": 90} -> r=3 px.
    # Put a single cloud pixel on date 0 right at the chunk edge (y=7, x=7) between 8x8 chunks.
    ny, nx = 16, 16
    raw = np.zeros((2, 3, ny, nx), dtype="uint16")
    raw[0, 0] = 1000
    raw[0, 1] = 4000
    raw[0, 2] = 4  # SCL vegetation (clear)
    raw[0, 2, 7, 7] = 9  # cloud at chunk border
    raw[1, 0] = 2000
    raw[1, 1] = 5000
    raw[1, 2] = 4  # all clear on date 1

    single = _make_grid_cube(raw, "scl", chunks=(2, 3, ny, nx))
    chunked = _make_grid_cube(raw, "scl", chunks=(1, 1, 8, 8))

    for method in ("median", "medoid", "bap"):
        a = _patch_annual(monkeypatch, single, build_annual_composites, "sentinel-2-l2a",
                          bands=["red", "nir08"], method=method, clear_count=True, buffer={"cloud": 90})
        b = _patch_annual(monkeypatch, chunked, build_annual_composites, "sentinel-2-l2a",
                          bands=["red", "nir08"], method=method, clear_count=True, buffer={"cloud": 90})
        assert a.attrs["buffer"] == "cloud:90m"
        assert b.attrs["buffer"] == "cloud:90m"
        np.testing.assert_array_equal(a.values, b.values)
        np.testing.assert_array_equal(a.n_clear.values, b.n_clear.values)
        # Neighbor across the chunk boundary (y=8, x=8) must see reduced n_clear=1 (dilated from date 0 cloud)
        assert int(b.n_clear.values[0, 8, 8]) == 1
        assert int(b.n_clear.values[0, 7, 10]) == 1
        assert int(b.n_clear.values[0, 0, 0]) == 2  # far from cloud

    # Small chunks smaller than max_r (4x4 chunks with r=3 -> still matches single chunk!)
    tiny_chunked = _make_grid_cube(raw, "scl", chunks=(1, 1, 2, 2))
    c_tiny = _patch_annual(monkeypatch, tiny_chunked, build_annual_composites, "sentinel-2-l2a",
                           bands=["red", "nir08"], method="median", clear_count=True, buffer={"cloud": 90})
    c_full = _patch_annual(monkeypatch, single, build_annual_composites, "sentinel-2-l2a",
                           bands=["red", "nir08"], method="median", clear_count=True, buffer={"cloud": 90})
    np.testing.assert_array_equal(c_tiny.values, c_full.values)
    np.testing.assert_array_equal(c_tiny.n_clear.values, c_full.n_clear.values)

    # STM
    stm_a = _patch_annual(monkeypatch, single, build_spectral_temporal_metrics, "sentinel-2-l2a",
                          indices=["NDVI"], metrics=["median", "count"], band_map={"nir": "nir08", "red": "red"},
                          buffer={"cloud": 90})
    stm_b = _patch_annual(monkeypatch, chunked, build_spectral_temporal_metrics, "sentinel-2-l2a",
                          indices=["NDVI"], metrics=["median", "count"], band_map={"nir": "nir08", "red": "red"},
                          buffer={"cloud": 90})
    assert stm_a.attrs["buffer"] == "cloud:90m"
    np.testing.assert_array_equal(stm_a.values, stm_b.values)
    assert stm_b.sel(band="NDVI_count").values[0, 8, 8] == 1
    assert stm_b.sel(band="NDVI_count").values[0, 0, 0] == 2


def test_bap_buffered_sky_affects_cloud_distance():
    # Verify _qa_states_buffered promotes dilated sky class to BAP_CLOUD and non-sky to BAP_NO_DATA
    qa = np.full((9, 9), CLEAR, dtype="uint16")
    qa[4, 4] = CLEAR | CLOUD
    qa[0, 0] = CLEAR | SNOW
    states = _qa_states_buffered(qa[None], "qa_pixel", mask=("cloud", "shadow", "cirrus", "snow"),
                                 radii={"cloud": 1, "snow": 1})[0]
    assert states[4, 4] == BAP_CLOUD
    assert states[4, 5] == BAP_CLOUD  # dilated cloud -> BAP_CLOUD
    assert states[0, 0] == BAP_NO_DATA
    assert states[0, 1] == BAP_NO_DATA  # dilated snow -> BAP_NO_DATA
    assert states[8, 8] == BAP_CLEAR


def test_chunk_boundary_halo_build_time_series(monkeypatch):
    ny, nx = 16, 16
    raw = np.zeros((1, 3, ny, nx), dtype="float32")
    raw[0, 0] = 0.2
    raw[0, 1] = 0.5
    raw[0, 2] = 4.0  # SCL clear
    raw[0, 2, 7, 7] = 9.0  # cloud right on border of 8x8 chunks

    items = [SimpleNamespace(id="S2_0", assets={}, properties={"platform": "sentinel-2b", "datetime": "2020-06-05T13:00:00Z"},
                             datetime=pd.Timestamp("2020-06-05T13:00:00Z").to_pydatetime())]
    catalog = SimpleNamespace(search=lambda **k: SimpleNamespace(item_collection=lambda: items))
    monkeypatch.setattr(cube_mod.Client, "open", staticmethod(lambda url: catalog))

    def run_with_chunks(chunks):
        cube = xr.DataArray(
            da.from_array(raw, chunks=chunks),
            dims=("time", "band", "y", "x"),
            coords={"time": pd.to_datetime(["2020-06-05"]), "id": ("time", ["S2_0"]),
                    "platform": ("time", ["sentinel-2b"]), "band": ["red", "nir", "scl"],
                    "y": np.arange(ny, dtype="float64") * -10.0,
                    "x": np.arange(nx, dtype="float64") * 10.0, "epsg": 32621},
        )
        monkeypatch.setattr(cube_mod.stackstac, "stack", lambda its, **k: cube.copy())
        return build_time_series(collection="sentinel-2-l2a", bands=["red", "nir"], bbox=BBOX,
                                 resolution=10, epsg=32621, buffer={"cloud": 30})

    full = run_with_chunks((1, 3, ny, nx))
    chunked = run_with_chunks((1, 1, 8, 8))
    assert full.attrs["buffer"] == "cloud:30m"
    assert chunked.attrs["buffer"] == "cloud:30m"
    np.testing.assert_array_equal(full.values, chunked.values)
    # Pixel (8, 8) is across chunk boundary within r=3 px of (7, 7)
    assert np.isnan(chunked.sel(band="red").values[0, 8, 8])
    assert np.isfinite(chunked.sel(band="red").values[0, 0, 0])


def test_buffer_none_and_zero_identical_to_baseline(monkeypatch):
    ny, nx = 8, 8
    raw = np.zeros((2, 3, ny, nx), dtype="uint16")
    raw[:, 0] = 1000
    raw[:, 1] = 4000
    raw[0, 2] = 4
    raw[0, 2, 4, 4] = 9
    raw[1, 2] = 4
    cube = _make_grid_cube(raw, "scl", chunks=(2, 3, ny, nx))

    base = _patch_annual(monkeypatch, cube, build_annual_composites, "sentinel-2-l2a",
                         bands=["red", "nir08"], method="median", clear_count=True)
    zero = _patch_annual(monkeypatch, cube, build_annual_composites, "sentinel-2-l2a",
                         bands=["red", "nir08"], method="median", clear_count=True, buffer=0)
    assert "buffer" not in base.attrs
    assert "buffer" not in zero.attrs
    np.testing.assert_array_equal(base.values, zero.values)
    np.testing.assert_array_equal(base.n_clear.values, zero.n_clear.values)


def test_stac_tiles_buffer_recipe_roundtrip():
    src = stac_tiles({"t1": BBOX}, bands=["red", "nir"], buffer={"cloud": 300, "shadow": 90})
    recipe = src.recipes["t1"]
    check_recipe(recipe)
    assert recipe["options"]["buffer"] == {"cloud": 300, "shadow": 90}

    src_num = stac_tiles({"t2": BBOX}, bands=["red", "nir"], buffer=60)
    check_recipe(src_num.recipes["t2"])
    assert src_num.recipes["t2"]["options"]["buffer"] == 60
