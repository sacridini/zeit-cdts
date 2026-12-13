"""Tests for 2D spatial active sampling (zeit.sample_uncertainty, zeit.sample_confidence,
and zeit._core.active_sample)."""

import numpy as np
import pytest
import xarray as xr

import zeit
from zeit._core import active_sample as core_active_sample


def _assert_chebyshev_spacing(rows: np.ndarray, cols: np.ndarray, window: int) -> None:
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            dist = max(abs(int(rows[i]) - int(rows[j])), abs(int(cols[i]) - int(cols[j])))
            assert dist >= window, f"points ({rows[i]}, {cols[i]}) and ({rows[j]}, {cols[j]}) closer than {window}"


def test_sample_uncertainty_numpy_and_modes():
    rng = np.random.default_rng(42)
    score = rng.uniform(0.0, 1.0, (25, 30))
    score[0, 0] = np.nan
    score[3, 4] = np.inf
    score[5, 6] = -np.inf

    res_max = zeit.sample_uncertainty(score, n=15, window=4, n_jobs=2)
    assert set(res_max.keys()) == {"row", "col", "value"}
    assert res_max["row"].dtype == np.int64
    assert res_max["col"].dtype == np.int64
    assert res_max["value"].dtype == np.float64
    assert len(res_max["row"]) == 15
    assert np.all(np.isfinite(res_max["value"]))
    assert np.all(np.diff(res_max["value"]) <= 0)
    np.testing.assert_allclose(res_max["value"], score[res_max["row"], res_max["col"]])
    _assert_chebyshev_spacing(res_max["row"], res_max["col"], 4)

    # Minimum mode (e.g. selecting lowest scores / inside AOA / minimum uncertainty)
    res_min = zeit.sample_uncertainty(
        score,
        n=12,
        window=4,
        min_value=0.05,
        max_value=0.5,
        mode="minimum",
        n_jobs=1,
    )
    assert set(res_min.keys()) == {"row", "col", "value"}
    assert len(res_min["row"]) == 12
    assert np.all((res_min["value"] >= 0.05) & (res_min["value"] <= 0.5))
    assert np.all(np.diff(res_min["value"]) >= 0)
    _assert_chebyshev_spacing(res_min["row"], res_min["col"], 4)


def test_sample_uncertainty_mask_and_georef_xarray(tmp_path):
    score = np.array([
        [0.95, 0.90, 0.20, 0.85, 0.80],
        [0.10, 0.15, 0.25, 0.30, 0.75],
        [0.60, 0.55, 0.50, 0.45, 0.40],
        [0.10, 0.99, 0.20, 0.70, 0.65],
    ], dtype=np.float32)
    y_coords = np.array([400.0, 390.0, 380.0, 370.0])
    x_coords = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    da = xr.DataArray(
        score,
        dims=("y", "x"),
        coords={"y": y_coords, "x": x_coords},
    ).rio.write_crs("EPSG:32621")

    # Mask mimicking zeit.aoa()["AOA"]: 1=eligible, 0=outside, 255=nodata
    aoa_mask = np.ones((4, 5), dtype=np.uint8)
    aoa_mask[0, 0] = 0     # excludes 0.95
    aoa_mask[3, 1] = 255   # excludes 0.99 via nodata
    mask_da = xr.DataArray(
        aoa_mask,
        dims=("y", "x"),
        coords={"y": y_coords, "x": x_coords},
    ).rio.write_nodata(255)

    res = zeit.sample_uncertainty(da, n=3, window=2, mask=mask_da, mode="maximum")
    assert set(res.keys()) == {"row", "col", "value", "x", "y"}
    np.testing.assert_array_equal(res["row"], [0, 0, 3])
    np.testing.assert_array_equal(res["col"], [1, 3, 3])
    np.testing.assert_allclose(res["value"], [0.90, 0.85, 0.70], atol=1e-6)
    np.testing.assert_allclose(res["x"], x_coords[res["col"]])
    np.testing.assert_allclose(res["y"], y_coords[res["row"]])
    _assert_chebyshev_spacing(res["row"], res["col"], 2)

    # Boolean mask + DataArray with non-y/x spatial dim names (lat, lon)
    lat_da = xr.DataArray(score, dims=("lat", "lon"), coords={"lat": y_coords, "lon": x_coords})
    bool_mask = aoa_mask == 1
    res_lat = zeit.sample_uncertainty(lat_da, n=3, window=2, mask=bool_mask)
    assert set(res_lat.keys()) == {"row", "col", "value", "x", "y"}
    np.testing.assert_allclose(res_lat["x"], x_coords[res_lat["col"]])
    np.testing.assert_allclose(res_lat["y"], y_coords[res_lat["row"]])

    # DataArray without coordinates does not add x/y keys
    plain_da = xr.DataArray(score, dims=("y", "x"))
    res_plain = zeit.sample_uncertainty(plain_da, n=2, window=2)
    assert set(res_plain.keys()) == {"row", "col", "value"}

    # Raster path via _as_map
    tif = tmp_path / "score.tif"
    da.rio.to_raster(tif)
    res_tif = zeit.sample_uncertainty(tif, n=3, window=2, mask=mask_da)
    np.testing.assert_array_equal(res_tif["row"], res["row"])
    np.testing.assert_array_equal(res_tif["col"], res["col"])
    np.testing.assert_allclose(res_tif["x"], res["x"])
    np.testing.assert_allclose(res_tif["y"], res["y"])


def test_sample_confidence_suppresses_border_spike_and_per_class(tmp_path):
    ny, nx = 10, 12
    probs = np.full((3, ny, nx), 0.1, dtype=np.float64)

    # Class 0: isolated high border spike at (0, 0) = 0.99, plus sustained 3x3 core at rows 5..8, cols 2..5
    probs[0, 0, 0] = 0.99
    probs[0, 5:8, 2:5] = 0.88

    # Class 1: isolated spike at (0, 11) = 0.98, plus two well-separated 3x3 cores
    probs[1, 0, 11] = 0.98
    probs[1, 1:4, 1:4] = 0.92
    probs[1, 6:9, 8:11] = 0.78

    # Class 2: all below min_value=0.5 -> yields 0 samples for class 2
    probs[2, :, :] = 0.3

    y_coords = np.linspace(1000.0, 910.0, ny)
    x_coords = np.linspace(500.0, 610.0, nx)
    da = xr.DataArray(
        probs,
        dims=("class", "y", "x"),
        coords={"class": ["forest", "pasture", "water"], "y": y_coords, "x": x_coords},
    ).rio.write_crs("EPSG:32621")

    res = zeit.sample_confidence(da, n=5, window=3, min_value=0.5, n_jobs=2)
    assert set(res.keys()) == {"class", "row", "col", "value", "x", "y", "label"}

    # Class 0: isolated spike at (0, 0) was suppressed; sampled point lies in sustained core
    c0 = res["class"] == 0
    assert c0.sum() == 1
    assert 5 <= res["row"][c0][0] <= 7 and 2 <= res["col"][c0][0] <= 4
    assert np.isclose(res["value"][c0][0], 0.88)
    assert list(res["label"][c0]) == ["forest"]

    # Class 1: isolated spike at (0, 11) suppressed; both cores sampled and spaced >= 3
    c1 = res["class"] == 1
    assert c1.sum() >= 2
    assert not ((res["row"][c1] == 0) & (res["col"][c1] == 11)).any()
    _assert_chebyshev_spacing(res["row"][c1], res["col"][c1], 3)
    assert set(res["label"][c1]) == {"pasture"}

    # Class 2: below min_value -> empty
    assert (res["class"] == 2).sum() == 0

    np.testing.assert_allclose(res["x"], x_coords[res["col"]])
    np.testing.assert_allclose(res["y"], y_coords[res["row"]])

    # Mask excludes class 0's core
    mask = np.ones((ny, nx), dtype=bool)
    mask[5:8, 2:5] = False
    res_masked = zeit.sample_confidence(da, n=5, window=3, min_value=0.5, mask=mask)
    assert (res_masked["class"] == 0).sum() == 0
    assert (res_masked["class"] == 1).sum() >= 2

    # Plain numpy array + DataArray without class coords
    res_np = zeit.sample_confidence(probs, n=5, window=3, min_value=0.5, n_jobs=1)
    assert set(res_np.keys()) == {"class", "row", "col", "value"}
    np.testing.assert_array_equal(res_np["class"], res["class"])
    np.testing.assert_array_equal(res_np["row"], res["row"])
    np.testing.assert_array_equal(res_np["col"], res["col"])
    np.testing.assert_allclose(res_np["value"], res["value"])

    no_cls_coord = xr.DataArray(probs, dims=("class", "y", "x"), coords={"y": y_coords, "x": x_coords})
    res_nocls = zeit.sample_confidence(no_cls_coord, n=5, window=3, min_value=0.5)
    assert set(res_nocls.keys()) == {"class", "row", "col", "value", "x", "y"}

    # Multi-band GeoTIFF path
    tif = tmp_path / "probs.tif"
    da.rio.to_raster(tif)
    res_tif = zeit.sample_confidence(tif, n=5, window=3, min_value=0.5)
    assert "label" in res_tif and "x" in res_tif and "y" in res_tif
    np.testing.assert_array_equal(res_tif["row"], res["row"])
    np.testing.assert_array_equal(res_tif["col"], res["col"])


def test_empty_and_edge_cases():
    score = np.array([[0.2, 0.4], [0.8, 0.9]], dtype=np.float64)
    res_zero = zeit.sample_uncertainty(score, n=0, window=2)
    assert len(res_zero["row"]) == 0 and len(res_zero["col"]) == 0 and len(res_zero["value"]) == 0

    da_empty = xr.DataArray(
        np.empty((2, 0, 0), dtype=np.float64),
        dims=("class", "y", "x"),
        coords={"class": ["a", "b"], "y": np.array([], dtype=float), "x": np.array([], dtype=float)},
    )
    res_empty = zeit.sample_confidence(da_empty, n=5, window=3)
    assert len(res_empty["class"]) == 0
    assert len(res_empty["x"]) == 0 and len(res_empty["y"]) == 0 and len(res_empty["label"]) == 0


def test_validation_and_core_bindings():
    score = np.ones((4, 5), dtype=np.float64)
    probs = np.ones((2, 4, 5), dtype=np.float64)

    with pytest.raises(ValueError, match="2-D"):
        zeit.sample_uncertainty(probs)
    with pytest.raises(ValueError, match="class, y, x"):
        zeit.sample_confidence(score)
    with pytest.raises(ValueError, match="at least 1 class"):
        zeit.sample_confidence(np.empty((0, 4, 5)))
    with pytest.raises(ValueError, match="window"):
        zeit.sample_uncertainty(score, window=0)
    with pytest.raises(ValueError, match="non-negative"):
        zeit.sample_uncertainty(score, n=-1)
    with pytest.raises(ValueError, match="min_value"):
        zeit.sample_uncertainty(score, min_value=0.9, max_value=0.1)
    with pytest.raises(ValueError, match="min_value"):
        zeit.sample_uncertainty(score, min_value=float("nan"))
    with pytest.raises(ValueError, match="mode"):
        zeit.sample_uncertainty(score, mode="median")
    with pytest.raises(ValueError, match="2-D"):
        zeit.sample_uncertainty(score, mask=np.ones((1, 4, 5), dtype=bool))
    with pytest.raises(ValueError, match="spatial shape"):
        zeit.sample_uncertainty(score, mask=np.ones((4, 6), dtype=bool))
    with pytest.raises(ValueError, match="spatial shape"):
        zeit.sample_confidence(probs, mask=np.ones((3, 5), dtype=bool))
    with pytest.raises(ValueError, match="dtype"):
        zeit.sample_uncertainty(score, mask=np.full((4, 5), "a"))

    # Direct Rust binding checks: Fortran-order + case-insensitive mode + errors
    f_score = np.asfortranarray(np.arange(20, dtype=np.float32).reshape(4, 5))
    r, c, v = core_active_sample.sample_grid(f_score, n=2, window=2, mode="MAXIMUM")
    assert list(r) == [3, 3] and list(c) == [4, 2]
    np.testing.assert_allclose(v, [19.0, 17.0])

    with pytest.raises(ValueError, match="mode"):
        core_active_sample.sample_grid(score, mode="bogus")
    with pytest.raises(ValueError, match="mask shape"):
        core_active_sample.sample_grid(score, mask=np.ones((3, 5), dtype=np.uint8))
    with pytest.raises(ValueError, match="mask shape"):
        core_active_sample.sample_per_class(probs, mask=np.ones((3, 5), dtype=np.uint8))


def test_active_sample_exported_in_all():
    for name in ("sample_uncertainty", "sample_confidence"):
        assert name in zeit.__all__ and callable(getattr(zeit, name))
