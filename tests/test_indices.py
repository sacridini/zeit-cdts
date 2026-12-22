import numpy as np
import pytest
import xarray as xr

from zeit.indices import (
    INDICES, canonical_index, compute_indices, index_array, parse_metrics, resolve_band,
    temporal_metrics,
)


def _bands(**values):
    return lambda role: np.asarray(values[role], dtype=np.float32)


def _ndfi_reference(spectrum):
    """NDFI written out: Souza et al. (2005)'s endmembers, fully constrained least squares
    (scipy's NNLS with the sum-to-one row), then (GVs - (NPV + soil)) / (GVs + NPV + soil)."""
    from scipy.optimize import nnls

    E = np.array([[500, 900, 400, 6100, 3000, 1000], [0] * 6, [1400, 1700, 2200, 3000, 5500, 3000],
                  [2000, 3000, 3400, 5800, 6000, 5800], [9000, 9600, 8000, 7800, 7200, 6500]]) / 10000
    A = np.vstack([E.T, 1000 * np.ones(5)])
    gv, shade, npv, soil, _ = nnls(A, np.append(spectrum, 1000))[0]
    gvs = gv / (1 - shade)
    return (gvs - (npv + soil)) / (gvs + npv + soil)


def test_index_values():
    get = _bands(blue=0.04, green=0.08, red=0.05, nir=0.30, swir1=0.15, swir2=0.08, vv=0.20, vh=0.04)
    expected = {
        "NDVI": (0.30 - 0.05) / (0.30 + 0.05),
        "EVI": 2.5 * (0.30 - 0.05) / (0.30 + 6 * 0.05 - 7.5 * 0.04 + 1),
        "SAVI": 1.5 * (0.30 - 0.05) / (0.30 + 0.05 + 0.5),
        "kNDVI": np.tanh(((0.30 - 0.05) / (0.30 + 0.05)) ** 2),
        "NBR": (0.30 - 0.08) / (0.30 + 0.08),
        "NDMI": (0.30 - 0.15) / (0.30 + 0.15),
        "NDWI": (0.08 - 0.30) / (0.08 + 0.30),
        "MNDWI": (0.08 - 0.15) / (0.08 + 0.15),
        "NDFI": _ndfi_reference([0.04, 0.08, 0.05, 0.30, 0.15, 0.08]),
        "TCB": 0.2043 * 0.04 + 0.4158 * 0.08 + 0.5524 * 0.05 + 0.5741 * 0.30 + 0.3124 * 0.15 + 0.2303 * 0.08,
        "TCG": -0.1603 * 0.04 - 0.2819 * 0.08 - 0.4934 * 0.05 + 0.7940 * 0.30 - 0.0002 * 0.15 - 0.1446 * 0.08,
        "TCW": 0.0315 * 0.04 + 0.2021 * 0.08 + 0.3102 * 0.05 + 0.1594 * 0.30 - 0.6806 * 0.15 - 0.6109 * 0.08,
    }
    expected["TCD"] = expected["TCB"] - expected["TCG"] - expected["TCW"]
    expected.update(VHVV=0.04 / 0.20, RVI=4 * 0.04 / (0.20 + 0.04))
    assert set(expected) == set(INDICES)
    for name, value in expected.items():
        np.testing.assert_allclose(index_array(name, get), value, rtol=1e-5, err_msg=name)


def test_index_array_undefined_is_nan():
    get = _bands(red=[0.0, np.nan, 0.1], nir=[0.0, 0.3, 0.3])
    out = index_array("NDVI", get)
    assert out.dtype == np.float32
    assert np.isnan(out[:2]).all() and np.isfinite(out[2])


def test_canonical_index():
    assert canonical_index("ndvi") == "NDVI"
    assert canonical_index("KNDVI") == "kNDVI"
    assert canonical_index("nir") is None


def test_parse_metrics():
    assert parse_metrics(["Median", "P05", "p90", "std", "p5"]) == ["median", "p5", "p90", "std"]
    assert parse_metrics("iqr") == ["iqr"]
    for bad in (["p101"], ["variance"], []):
        with pytest.raises(ValueError):
            parse_metrics(bad)


def test_temporal_metrics_match_numpy():
    rng = np.random.default_rng(0)
    metrics = ["median", "mean", "std", "min", "max", "p10", "p90", "iqr", "count"]
    for t in (1, 2, 7, 30):
        a = rng.random((t, 130, 9)).astype("float32")
        a[a < 0.3] = np.nan
        a[:, 0, 0] = np.nan  # no valid observation
        got = temporal_metrics(a, metrics)
        assert got.shape == (len(metrics), 130, 9) and got.dtype == np.float32
        with np.errstate(all="ignore"), pytest.warns(RuntimeWarning):
            ref = [
                np.nanmedian(a, 0), np.nanmean(a, 0), np.nanstd(a, 0), np.nanmin(a, 0),
                np.nanmax(a, 0), np.nanpercentile(a, 10, 0), np.nanpercentile(a, 90, 0),
                np.nanpercentile(a, 75, 0) - np.nanpercentile(a, 25, 0),
            ]
        for k, r in enumerate(ref):
            np.testing.assert_allclose(got[k], r, rtol=1e-5, atol=1e-6, err_msg=metrics[k])
        np.testing.assert_array_equal(got[-1], np.isfinite(a).sum(0))
        assert np.isnan(got[:-1, 0, 0]).all() and got[-1, 0, 0] == 0


def test_temporal_metrics_empty_time_axis():
    out = temporal_metrics(np.empty((0, 3, 4), dtype="float32"), ["median", "count"])
    assert np.isnan(out[0]).all() and (out[1] == 0).all()


def test_resolve_band():
    assert resolve_band("nir", ["B04", "B08", "SCL"]) == "B08"
    assert resolve_band("nir", ["red", "nir08"]) == "nir08"
    assert resolve_band("nir", ["red", "nir", "nir08"]) == "nir"       # Earth Search S2: B08
    assert resolve_band("nir", ["B8A"], {"nir": "B8A"}) == "B8A"
    with pytest.raises(ValueError, match="swir2"):
        resolve_band("swir2", ["red", "nir08"])


def _cube(dtype="float32"):
    rng = np.random.default_rng(1)
    data = rng.uniform(0.01, 0.5, size=(4, 3, 5, 6))
    data[0, 0, 0, 0] = np.nan
    data = np.nan_to_num(data).astype(dtype) if np.dtype(dtype).kind in "iu" else data.astype(dtype)
    return xr.DataArray(
        data, dims=("time", "band", "y", "x"),
        coords={"band": ["red", "nir08", "swir22"],
                "common_name": ("band", ["red", "nir", "swir22"]),
                "time": np.arange(4), "y": np.arange(5), "x": np.arange(6)},
        attrs={"crs": "epsg:32722"},
    )


def test_compute_indices_on_cube():
    cube = _cube()
    out = compute_indices(cube.chunk({"time": 1}), ["ndvi", "NBR"])
    assert out.dims == cube.dims and out.band.values.tolist() == ["NDVI", "NBR"]
    assert out.attrs == cube.attrs and out.dtype == np.float32
    out = out.compute()
    red, nir, swir2 = (cube.sel(band=b).values for b in ("red", "nir08", "swir22"))
    np.testing.assert_allclose(out.sel(band="NDVI").values, (nir - red) / (nir + red), rtol=1e-6)
    np.testing.assert_allclose(out.sel(band="NBR").values, (nir - swir2) / (nir + swir2), rtol=1e-6)
    assert np.isnan(out.values[0, 0, 0, 0])


def test_compute_indices_errors():
    with pytest.raises(ValueError, match="reflectance"):
        compute_indices(_cube("uint16"), ["NDVI"])
    with pytest.raises(ValueError, match="Unknown index"):
        compute_indices(_cube(), ["NDXI"])
    with pytest.raises(ValueError, match="blue"):
        compute_indices(_cube(), ["EVI"])


def _radar(names=("vv", "vh"), units="linear"):
    rng = np.random.default_rng(2)
    data = rng.uniform(0.01, 0.4, size=(3, 2, 4, 5)).astype("float32")
    data[0, 0, 0, 0] = np.nan
    data[0, 1, 0, 1] = 0.0          # no return: missing, not a ratio of 0
    data[0, 0, 0, 2] = -0.5
    return xr.DataArray(data, dims=("time", "band", "y", "x"),
                        coords={"band": list(names), "time": np.arange(3), "y": np.arange(4), "x": np.arange(5)},
                        attrs={"units": units})


@pytest.mark.parametrize("names", [("vv", "vh"), ("VV", "VH"), ("gamma0_vv", "gamma0_vh"),
                                   ("sigma0_vv", "sigma0_vh"), ("s1_vv", "s1_vh"), ("vv_linear", "vh_linear")])
def test_radar_indices_and_band_names(names):
    cube = _radar(names)
    out = compute_indices(cube.chunk({"time": 1}), ["vhvv", "rvi"])
    assert out.chunks is not None and out.band.values.tolist() == ["VHVV", "RVI"]
    vv, vh = cube.values[:, 0], cube.values[:, 1]
    ok = (vv > 0) & (vh > 0)
    np.testing.assert_allclose(out.values[:, 0][ok], (vh / vv)[ok], rtol=1e-6)
    np.testing.assert_allclose(out.values[:, 1][ok], (4 * vh / (vv + vh))[ok], rtol=1e-6)
    assert np.isnan(out.values[0, :, 0, :3]).all() and np.isnan(out.values).sum() == 6


def test_radar_index_of_arrays_and_band_map():
    out = index_array("RVI", _bands(vv=[0.2, 0.0, 0.2, -1.0], vh=[0.04, 0.04, 0.0, 0.04]))
    np.testing.assert_allclose(out[0], 4 * 0.04 / 0.24, rtol=1e-6)
    assert np.isnan(out[1:]).all()
    cube = _radar(("a", "b"))
    assert compute_indices(cube, "VHVV", band_map={"vv": "a", "vh": "b"}).sizes["band"] == 1


def test_radar_indices_refuse_db_and_optical():
    with pytest.raises(ValueError, match="from_db"):
        compute_indices(_radar(units="dB"), ["RVI"])
    with pytest.raises(ValueError, match="'vh' band"):
        compute_indices(_cube(), ["VHVV"])


def test_radar_index_is_refused_by_the_optical_builders():
    from zeit.cube import build_spectral_temporal_metrics

    for collection in ("landsat-c2-l2", "sentinel-1-rtc"):
        with pytest.raises(ValueError, match="radar index"):   # before any request
            build_spectral_temporal_metrics(collection=collection, bbox=[0, 0, 1, 1], indices=["rvi"])


def test_db_without_units_is_refused_in_memory_and_the_index_has_no_units():
    cube = _radar()
    db = (10 * np.log10(cube.where(cube > 0))).drop_attrs()
    with pytest.raises(ValueError, match="from_db"):
        compute_indices(db, ["RVI"])
    assert "units" not in compute_indices(cube, ["RVI"]).attrs and cube.attrs["units"] == "linear"
