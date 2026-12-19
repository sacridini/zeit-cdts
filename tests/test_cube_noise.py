"""Tests for Phase 28d: FORCE noise filter ``noise=(above, below)`` in STAC builders."""
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import zeit
import zeit.cube as cube_mod
from zeit._tiles._sources import check_recipe, stac_tiles
from zeit.cube import (
    _apply_qa_and_noise,
    _blue_band_for,
    _check_noise,
    _extra_attrs,
    _find_blue_band,
    _refl_blue_raw,
    build_annual_composites,
    build_spectral_temporal_metrics,
    build_time_series,
)

BBOX = [-55.8, -12.6, -55.7, -12.5]


def _make_raw_cube(raw_np, bands, *, qa_band="scl", resolution=30.0, chunks=(7, -1, 4, 4),
                   scale_val=1e-4, offset_val=0.0):
    t, nb, ny, nx = raw_np.shape
    coords = {
        "time": pd.date_range("2020-06-05", periods=t, freq="15D"),
        "id": ("time", [f"S2_{i}" if qa_band.lower() == "scl" else f"LC08_{i}" for i in range(t)]),
        "platform": ("time", ["sentinel-2b" if qa_band.lower() == "scl" else "landsat-8"] * t),
        "band": list(bands),
        "y": np.arange(ny, dtype="float64") * -resolution,
        "x": np.arange(nx, dtype="float64") * resolution,
        "scale": (("time", "band"), np.full((t, nb), scale_val, dtype="float32")),
        "offset": (("time", "band"), np.full((t, nb), offset_val, dtype="float32")),
        "epsg": 32621,
    }
    return xr.DataArray(
        da.from_array(raw_np, chunks=chunks),
        dims=("time", "band", "y", "x"),
        coords=coords,
        attrs={"crs": "epsg:32621", "resolution": resolution},
    )


def _patch_annual(monkeypatch, cube, build, collection="sentinel-2-l2a", source="earth_search", **kw):
    seen_loads = []

    def fake(**k):
        assert k["apply_cloud_mask"] is False and k["dtype"] == "uint16"
        seen_loads.append(list(k["bands"]))
        if int(k["start_date"][:4]) != 2020:
            raise ValueError("No images found for the given criteria.")
        return cube

    monkeypatch.setattr(cube_mod, "build_time_series", fake)
    out = build(source=source, collection=collection, bbox=[0, 0, 1, 1], start_year=2020, end_year=2020,
                resolution=30, epsg=32621, **kw)
    return out, seen_loads


# -------------------------------------------------------------------------------------- helpers & validation
def test_check_noise_and_blue_band_helpers():
    assert _check_noise(None) is None
    assert _check_noise((3, 1)) == (3.0, 1.0)
    assert _check_noise([3.5, 0]) == (3.5, 0.0)
    assert _check_noise((0, 0)) == (0.0, 0.0)

    for bad in ("3,1", b"31", {"above": 3, "below": 1}, (3,), (3, 1, 2), (-1, 1), (3, -0.1),
                (np.nan, 1), (3, np.inf), (True, 1), (3, False), (3, "1")):
        with pytest.raises(ValueError):
            _check_noise(bad)

    assert _blue_band_for("sentinel-2-l2a", "earth_search") == "blue"
    assert _blue_band_for("sentinel-2-l2a", "planetary_computer") == "B02"
    assert _blue_band_for("landsat-c2-l2", "planetary_computer") == "blue"
    assert _blue_band_for("hls2-l30", "planetary_computer") == "B02"
    assert _blue_band_for("hls2-s30", "planetary_computer") == "B02"
    assert _blue_band_for(["hls2-l30", "hls2-s30"], "planetary_computer") == "blue"
    assert _blue_band_for("sentinel-1-rtc", "planetary_computer") is None

    assert _find_blue_band(["red", "SR_B2"], "landsat-c2-l2", "planetary_computer") == "SR_B2"
    assert _find_blue_band(["red"], "sentinel-2-l2a", "planetary_computer") == "B02"
    assert _find_blue_band(["vv", "vh"], "sentinel-1-rtc", "planetary_computer") is None
    assert _find_blue_band(["red", "blue"], "unknown-col", "earth_search") == "blue"


def test_bad_noise_and_missing_blue_refused_before_network(monkeypatch):
    def no_network(url):
        raise AssertionError("network should not be called")

    monkeypatch.setattr(cube_mod.Client, "open", staticmethod(no_network))
    for build in (build_time_series, build_annual_composites, build_spectral_temporal_metrics):
        extra = dict(bands=["red"]) if build is not build_spectral_temporal_metrics else dict(indices=["NDVI"])
        for bad in ((3,), (-1, 1), (3, np.nan), "3,1", (True, 1)):
            with pytest.raises(ValueError):
                build(collection="sentinel-2-l2a", bbox=BBOX, noise=bad, **extra)
        extra_s1 = (dict(bands=["vv", "vh"]) if build is not build_spectral_temporal_metrics
                    else dict(indices=["vv"]))
        with pytest.raises(ValueError, match="blue band"):
            build(collection="sentinel-1-rtc", source="planetary_computer", bbox=BBOX, noise=(3, 1), **extra_s1)


# ------------------------------------------------------------------ exact parity, restoration, outlier removal
def test_noise_restores_coherent_masked_and_drops_unmasked_spike(monkeypatch):
    # 18 dates, linear blue trajectory around 1000 (with small jitter so RMS > 0).
    # (18 dates ensure a single spike exceeds FORCE's default above=3.0 RMS threshold: sqrt(n/1.5) > 3.)
    # Pixel (0, 0): date 5 is unmasked spike (5000, SCL=4) -> DROPPED; date 10 is masked (SCL=9) but coherent (1000) -> RESTORED.
    # Pixel (0, 1): date 7 is nodata (0, SCL=9) -> NEVER restored.
    # Pixel (1, 0): clean baseline.
    # Pixel (1, 1): date 5 is unmasked spike (6000, SCL=4) -> DROPPED.
    t, ny, nx = 18, 2, 2
    bands = ["red", "nir", "blue", "scl"]
    raw = np.zeros((t, len(bands), ny, nx), dtype="uint16")
    raw[:, 0] = 2000   # red
    raw[:, 1] = 4000   # nir
    raw[:, 2] = 1000   # blue
    raw[:, 3] = 4      # SCL vegetation (clear)

    # Pixel (0, 0): spike at t=5 (unmasked), coherent masked cloud at t=10
    raw[5, 0, 0, 0] = 8000
    raw[5, 2, 0, 0] = 5000
    raw[10, 3, 0, 0] = 9  # cloud

    # Pixel (0, 1): nodata at t=7 (DN=0 in all spectral bands, SCL=9)
    raw[7, 0, 0, 1] = 0
    raw[7, 1, 0, 1] = 0
    raw[7, 2, 0, 1] = 0
    raw[7, 3, 0, 1] = 9

    # Pixel (1, 1): spike at t=5 (unmasked)
    raw[5, 0, 1, 1] = 9000
    raw[5, 2, 1, 1] = 6000

    # Slight jitter so RMS noise > 0 (otherwise every residual > 0 is flagged)
    rng = np.random.default_rng(42)
    jitter = rng.integers(-20, 21, size=t, dtype="int32")
    for ti in range(t):
        if ti != 5:
            raw[ti, 2] = (raw[ti, 2].astype("int32") + jitter[ti]).astype("uint16")
    # Make masked coherent obs at (0, 0), t=10 sit right on the trajectory (1000)
    raw[10, 2, 0, 0] = 1000
    # Ensure nodata pixel stays 0
    raw[7, 2, 0, 1] = 0

    cube = _make_raw_cube(raw, bands, qa_band="scl", chunks=(t, -1, 2, 2))
    times = pd.DatetimeIndex(cube.time.values)

    # Manual ground-truth screen_noise on raw blue reflectance (0 -> NaN)
    raw_blue = raw[:, 2]
    refl_blue = _refl_blue_raw(raw_blue, np.full(t, 1e-4, dtype="float32"), np.zeros(t, dtype="float32"))
    valid_qa = cube_mod._clear_mask(raw[:, 3], "scl", None)
    expected_keep = zeit.screen_noise(
        refl_blue, valid_qa, above=3.0, below=1.0, scale=10000.0, dates=times, arithmetic="force"
    ).values

    assert expected_keep[5, 0, 0] == False    # unmasked spike dropped
    assert expected_keep[10, 0, 0] == True    # masked coherent obs restored
    assert expected_keep[7, 0, 1] == False    # nodata NEVER restored
    assert expected_keep[5, 1, 1] == False    # unmasked spike dropped

    # 1. _apply_qa_and_noise (float cube, matching build_time_series)
    refl_np = np.empty_like(raw, dtype="float32")
    for bi in range(3):
        v = raw[:, bi].astype("float32")
        refl_np[:, bi] = np.where(v == 0, np.nan, v * 1e-4)
    refl_np[:, 3] = raw[:, 3].astype("float32")
    float_cube = xr.DataArray(
        da.from_array(refl_np, chunks=(6, -1, 2, 2)),
        dims=cube.dims, coords={k: v for k, v in cube.coords.items() if k not in ("scale", "offset")},
        attrs=cube.attrs,
    )
    ts_out = _apply_qa_and_noise(
        float_cube, "scl", None, {}, 30.0, True, (3.0, 1.0), "blue", False, "float32"
    ).compute()
    assert ts_out.attrs["noise"] == "above=3,below=1"
    # Kept observations match expected_keep everywhere (ignoring nodata pixel which is already NaN)
    has_val = np.isfinite(ts_out.sel(band="red").values)
    np.testing.assert_array_equal(has_val, expected_keep)

    # 2. build_annual_composites: median, medoid, bap
    for method in ("median", "medoid", "bap"):
        comp, seen = _patch_annual(
            monkeypatch, cube, build_annual_composites,
            bands=["red", "nir"], method=method, clear_count=True, noise=(3, 1),
        )
        assert "blue" in seen[0]             # auto-loaded blue
        assert "blue" not in comp.band.values  # NOT in output
        assert comp.attrs["noise"] == "above=3,below=1"
        comp_c = comp.compute()
        # Expected n_clear matches expected_keep & all output bands nonzero
        ok = (raw[:, [0, 1]] != 0).all(axis=1)
        exp_n = (ok & expected_keep).sum(axis=0)
        np.testing.assert_array_equal(comp_c.n_clear.values[0], exp_n, err_msg=f"method={method}")
        # Spike at (0, 0) did not corrupt median/medoid red reflectance (stays ~0.2, not 0.8)
        assert np.isclose(comp_c.sel(band="red").values[0, 0, 0], 0.2, atol=1e-4)

    # Compare n_clear with noise=None: pixel (0, 0) has same count (1 dropped, 1 restored),
    # pixel (1, 1) has count -1 (spike dropped), pixel (0, 1) stays unchanged (nodata never restored).
    comp_none, seen_none = _patch_annual(
        monkeypatch, cube, build_annual_composites,
        bands=["red", "nir"], method="median", clear_count=True, noise=None,
    )
    assert "blue" not in seen_none[0]
    assert "noise" not in comp_none.attrs
    n_none = comp_none.compute().n_clear.values[0]
    n_noise = _patch_annual(
        monkeypatch, cube, build_annual_composites,
        bands=["red", "nir"], method="median", clear_count=True, noise=(3, 1),
    )[0].compute().n_clear.values[0]
    assert n_noise[1, 1] == n_none[1, 1] - 1
    assert n_noise[0, 1] == n_none[0, 1]

    # 3. build_spectral_temporal_metrics: auto-loads blue, drops it from output, count matches expected_keep
    stm, seen_stm = _patch_annual(
        monkeypatch, cube, build_spectral_temporal_metrics,
        indices=["NDVI"], metrics=("median", "count"), noise=(3, 1),
    )
    assert "blue" in seen_stm[0]
    assert list(stm.band.values) == ["NDVI_median", "NDVI_count"]
    assert stm.attrs["noise"] == "above=3,below=1"
    stm_c = stm.compute()
    ok = (raw[:, [0, 1]] != 0).all(axis=1)
    np.testing.assert_array_equal(stm_c.sel(band="NDVI_count").values[0], (ok & expected_keep).sum(axis=0))


def test_combined_buffer_and_noise_order(monkeypatch):
    # 7 dates, 1x5 grid, 30m resolution. buffer={"cloud": 30} -> radius 1 px.
    # At t=4, pixel (0, 2) is cloud (SCL=9, blue=5000).
    # Buffer masks neighbor (0, 1) (coherent blue=1000) and neighbor (0, 3) (bright edge blue=4000).
    # Noise filter (3, 1) runs AFTER buffer: restores coherent (0, 1) and keeps bright edge (0, 3) masked!
    t, ny, nx = 7, 1, 5
    bands = ["red", "blue", "scl"]
    raw = np.zeros((t, len(bands), ny, nx), dtype="uint16")
    raw[:, 0] = 2000
    raw[:, 1] = 1000
    raw[:, 2] = 4

    jitter = np.array([0, 20, -15, 10, 0, -20, 15], dtype="int32")
    for ti in range(t):
        raw[ti, 1] = (raw[ti, 1].astype("int32") + jitter[ti]).astype("uint16")

    raw[4, 2, 0, 2] = 9       # cloud seed
    raw[4, 1, 0, 2] = 5000    # bright cloud
    raw[4, 1, 0, 1] = 1000    # coherent neighbor masked by buffer -> restored by noise
    raw[4, 1, 0, 3] = 4000    # bright neighbor masked by buffer -> stays masked

    cube = _make_raw_cube(raw, bands, qa_band="scl", resolution=30.0, chunks=(7, -1, 1, 5))
    comp_buf_only, _ = _patch_annual(
        monkeypatch, cube, build_annual_composites,
        bands=["red"], method="median", clear_count=True, buffer={"cloud": 30}, noise=None,
    )
    comp_both, _ = _patch_annual(
        monkeypatch, cube, build_annual_composites,
        bands=["red"], method="median", clear_count=True, buffer={"cloud": 30}, noise=(3, 1),
    )
    n_buf = comp_buf_only.compute().n_clear.values[0, 0]
    n_both = comp_both.compute().n_clear.values[0, 0]
    # Buffer masked (0,1), (0,2), (0,3) at t=4 -> 6 obs each
    assert n_buf.tolist() == [7, 6, 6, 6, 7]
    # Noise restored coherent (0,1) -> 7 obs; bright (0,2) and (0,3) remain masked -> 6 obs
    assert n_both.tolist() == [7, 7, 6, 6, 7]
    assert comp_both.attrs["buffer"] == "cloud:30m"
    assert comp_both.attrs["noise"] == "above=3,below=1"


def test_extra_attrs_and_stac_tiles_recipe():
    assert "noise" not in _extra_attrs("scl", None, None, "rma", None, None)
    assert _extra_attrs("scl", None, None, "rma", None, (3.0, 1.0))["noise"] == "above=3,below=1"

    src = stac_tiles(
        {"t1": BBOX},
        bands=["red", "nir"],
        start_year=2020,
        end_year=2020,
        noise=(3, 1),
    )
    recipe = src.recipes["t1"]
    assert recipe["options"]["noise"] == [3, 1]
    check_recipe(recipe)
