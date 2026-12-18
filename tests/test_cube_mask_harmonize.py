"""The STAC builders' ``mask=`` (snow, water... as classes of the QA band) and ``harmonize=`` (Landsat OLI <->
ETM+, Roy et al. 2016). No network: the scenes are stand-ins."""
from types import SimpleNamespace

import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import zeit.cube as cube_mod
from zeit import _bandpass
from zeit.cube import (
    _clear_mask, _qa_states, build_annual_composites, build_spectral_temporal_metrics, build_time_series,
    BAP_CLEAR, BAP_CLOUD, BAP_NO_DATA,
)
from test_cube_fixes import FILL, DILATED, CIRRUS, CLOUD, SHADOW, SNOW, CLEAR, WATER, _catalog, _qa_cube

DEFAULT = ("cloud", "shadow", "cirrus", "snow")   # the default mask since 3.13.0 (it kept snow before)
BBOX = [-55.8, -12.6, -55.7, -12.5]


# ------------------------------------------------------------------------------------------ the classes
def test_each_landsat_class_is_masked_only_when_asked():
    bits = dict(cloud=[DILATED, CLOUD], shadow=[SHADOW], cirrus=[CIRRUS], snow=[SNOW], water=[WATER])
    for name, bs in bits.items():
        for bit in bs:
            qa = np.array([CLEAR | bit], dtype="uint16")
            assert _clear_mask(qa, "qa_pixel", (name,)).tolist() == [False], (name, bit)
            others = tuple(c for c in cube_mod.MASK_CLASSES if c != name)
            assert _clear_mask(qa, "qa_pixel", others).tolist() == [True], (name, bit)
    # the clear bit is only required with "cloud"; the fill bit always masks
    assert _clear_mask(np.array([0, SNOW], dtype="uint16"), "qa_pixel", ("snow",)).tolist() == [True, False]
    assert _clear_mask(np.array([0], dtype="uint16"), "qa_pixel", ("cloud",)).tolist() == [False]
    assert _clear_mask(np.array([CLEAR | FILL], dtype="uint16"), "qa_pixel", ()).tolist() == [False]
    assert _clear_mask(np.array([CLEAR | SNOW | WATER | CLOUD], dtype="uint16"), "QA_PIXEL", ()).tolist() == [True]


def test_each_scl_class_is_masked_only_when_asked():
    classes = dict(cloud=(8, 9), shadow=(3,), cirrus=(10,), snow=(11,), water=(6,))
    qa = np.arange(0, 12, dtype="uint16")
    for name, cls in classes.items():
        got = _clear_mask(qa, "SCL", (name,))
        assert [int(c) for c in qa[~got]] == sorted({0, 1, 2, *cls}), name
    assert [int(c) for c in qa[_clear_mask(qa, "scl", ())]] == [3, 4, 5, 6, 7, 8, 9, 10, 11]


def test_each_fmask_bit_is_masked_only_when_asked():
    bits = dict(cloud=(2, 4), shadow=(8,), cirrus=(1,), snow=(16,), water=(32,))
    for name, bs in bits.items():
        for b in bs:
            qa = np.array([b], dtype="uint16")
            assert _clear_mask(qa, "Fmask", (name,)).tolist() == [False], (name, b)
            others = tuple(c for c in cube_mod.MASK_CLASSES if c != name)
            assert _clear_mask(qa, "Fmask", others).tolist() == [True], (name, b)
    assert _clear_mask(np.array([255, 0], dtype="uint16"), "Fmask", ()).tolist() == [False, True]


def test_default_classes_are_the_default_rule():
    qa = np.arange(65536, dtype="uint16")
    np.testing.assert_array_equal(_clear_mask(qa, "qa_pixel", DEFAULT), _clear_mask(qa, "qa_pixel"))
    scl = np.arange(256, dtype="uint16")
    np.testing.assert_array_equal(_clear_mask(scl, "SCL", DEFAULT), _clear_mask(scl, "SCL"))
    fm = np.arange(256, dtype="uint16")
    np.testing.assert_array_equal(_clear_mask(fm, "Fmask", DEFAULT), _clear_mask(fm, "Fmask"))
    assert _clear_mask(np.array([255], dtype="uint16"), "Fmask", DEFAULT).tolist() == [False]


def test_normalize_mask():
    assert cube_mod._normalize_mask(None) == DEFAULT == cube_mod._normalize_mask("default")   # 3.13.0: not None
    assert cube_mod._normalize_mask("none") == () == cube_mod._normalize_mask(["none"])
    assert cube_mod._normalize_mask("snow") == ("snow",)
    assert cube_mod._normalize_mask(["Water", "cloud", "cloud"]) == ("cloud", "water")
    assert cube_mod._normalize_mask([]) == ()
    with pytest.raises(ValueError, match="fog.*cloud.*shadow.*cirrus.*snow.*water"):
        cube_mod._normalize_mask(["cloud", "fog"])


def test_bap_states_with_a_mask():
    qa = np.array([CLEAR, CLEAR | SNOW, CLEAR | WATER, CLEAR | SHADOW, CLOUD, FILL], dtype="uint16")
    # 3.13.0: the default masks snow too, a masked snow pixel is no observation
    assert _qa_states(qa, "qa_pixel").tolist() == [BAP_CLEAR, BAP_NO_DATA, BAP_CLEAR, BAP_CLOUD, BAP_CLOUD, BAP_NO_DATA]
    got = _qa_states(qa, "qa_pixel", ("cloud", "shadow", "snow"))
    # a masked snow pixel is no observation (not a cloud), water stays clear
    assert got.tolist() == [BAP_CLEAR, BAP_NO_DATA, BAP_CLEAR, BAP_CLOUD, BAP_CLOUD, BAP_NO_DATA]
    np.testing.assert_array_equal(_qa_states(qa, "qa_pixel", DEFAULT), _qa_states(qa, "qa_pixel"))
    scl = np.arange(12, dtype="uint16")
    np.testing.assert_array_equal(_qa_states(scl, "SCL", DEFAULT), _qa_states(scl, "SCL"))
    assert _qa_states(np.array([11, 4], dtype="uint16"), "SCL", ("snow",)).tolist() == [BAP_NO_DATA, BAP_CLEAR]


# ----------------------------------------------------------------------------------------- the options
def test_bad_options_are_refused_before_any_network(monkeypatch):
    def no_network(url):
        raise AssertionError("network")

    monkeypatch.setattr(cube_mod.Client, "open", staticmethod(no_network))
    kw = dict(bbox=BBOX, collection="landsat-c2-l2")
    for build in (build_time_series, build_annual_composites, build_spectral_temporal_metrics):
        extra = dict(bands=["red"]) if build is build_time_series else (
            dict(indices=["NDVI"]) if build is build_spectral_temporal_metrics else dict(bands=["red"]))
        with pytest.raises(ValueError, match="Unknown mask"):
            build(mask=["cloud", "fog"], **kw, **extra)
        with pytest.raises(ValueError, match="apply_cloud_mask"):
            build(mask="snow", apply_cloud_mask=False, **kw, **extra)
        with pytest.raises(ValueError, match="fit"):
            build(fit="lsq", **kw, **extra)
        with pytest.raises(ValueError, match="harmonize"):
            build(harmonize="etm", **kw, **extra)
        for collection in ("sentinel-2-l2a", "hls2-l30", "HLSS30.v2.0"):
            with pytest.raises(ValueError, match="Landsat Collection 2"):
                build(harmonize="oli_to_etm", bbox=BBOX, collection=collection, **extra)
    with pytest.raises(ValueError, match="float dtype"):
        build_time_series(harmonize="oli_to_etm", dtype="uint16", **kw, bands=["red"])
    with pytest.raises(ValueError, match="Landsat Collection 2"):
        build_time_series(harmonize="oli_to_etm", bbox=BBOX, collection=["hls2-l30", "hls2-s30"],
                          bands=["blue"])


def test_mask_needs_a_qa_band():
    with pytest.raises(ValueError, match="QA band"):
        build_annual_composites(collection="cbers", bbox=BBOX, bands=["red"], mask=["snow"])


# ---------------------------------------------------------------------------- a mask in the annual builders
def _scenes(dn, qa, ids, platform=None, bands=("red", "nir08"), start="2019-06-05"):
    """(time, band, 1, 1) uint16 cube [bands..., qa_pixel] of reflectance x 10000 ``dn`` (time, band)."""
    dn, qa = np.atleast_2d(np.asarray(dn)), np.asarray(qa)
    t, nb = dn.shape[0], len(bands) + 1
    raw = np.zeros((t, nb, 1, 1), dtype="uint16")
    raw[:, :-1, 0, 0] = dn
    raw[:, -1, 0, 0] = qa
    coords = {"time": pd.date_range(start, periods=t, freq="10D"), "id": ("time", list(ids)),
              "band": list(bands) + ["qa_pixel"], "y": [0.0], "x": [0.0],
              "scale": (("time", "band"), np.full((t, nb), 1e-4, dtype="float32")),
              "offset": (("time", "band"), np.zeros((t, nb), dtype="float32")), "epsg": 32621}
    if platform is not None:
        coords["platform"] = ("time", list(platform))
    return xr.DataArray(da.from_array(raw, chunks=(1, 1, 1, 1)), dims=("time", "band", "y", "x"), coords=coords,
                        attrs={"crs": "epsg:32621", "resolution": 30})


def _annual(monkeypatch, cube, build=build_annual_composites, **kw):
    def fake(**k):
        assert k["apply_cloud_mask"] is False and k["dtype"] == "uint16"
        if int(k["start_date"][:4]) != 2019:
            raise ValueError("No images found for the given criteria.")
        return cube

    monkeypatch.setattr(cube_mod, "build_time_series", fake)
    return build(collection="landsat-c2-l2", bbox=[0, 0, 1, 1], start_year=2019, end_year=2019, **kw)


def test_mask_snow_changes_the_composite_and_n_clear(monkeypatch):
    cube = _scenes([[1000, 4000], [3000, 4000], [5000, 4000]], [CLEAR, CLEAR | SNOW, CLEAR | WATER],
                   ["LC08_a", "LC08_b", "LC08_c"])
    for method in ("median", "medoid", "bap"):
        base = _annual(monkeypatch, cube, bands=["red"], method=method, clear_count=True)
        assert base.attrs["mask"] == "cloud,shadow,cirrus,snow"     # 3.13.0: snow is in the default
        assert base.n_clear.values.ravel().tolist() == [2]
        snow = _annual(monkeypatch, cube, bands=["red"], method=method, clear_count=True,
                       mask=("cloud", "shadow", "snow"))
        assert snow.attrs["mask"] == "cloud,shadow,snow"
        assert snow.n_clear.values.ravel().tolist() == [2], method
        both = _annual(monkeypatch, cube, bands=["red"], method=method, clear_count=True, mask=["water", "snow"])
        assert both.attrs["mask"] == "snow,water" and both.n_clear.values.ravel().tolist() == [1]
        assert both.values.ravel()[0] == pytest.approx(0.1)       # the only scene left, 1000 x 1e-4
    median = _annual(monkeypatch, cube, bands=["red"], method="median", mask=("snow", "cloud"))
    assert median.values.ravel()[0] == pytest.approx((0.1 + 0.5) / 2)      # snow (0.3) is out
    # the default now masks snow as well: the same as mask=("snow", "cloud") here
    assert _annual(monkeypatch, cube, bands=["red"], method="median").values.ravel()[0] == pytest.approx(0.3)
    water = _annual(monkeypatch, cube, bands=["red"], method="median", clear_count=True, mask=[*DEFAULT, "water"])
    assert water.n_clear.values.ravel().tolist() == [1] and water.values.ravel()[0] == pytest.approx(0.1)
    # the empty mask removes only the pixels without data
    allq = _scenes([[1000, 4000], [3000, 4000]], [CLOUD | CLEAR, SHADOW], ["LC08_a", "LC08_b"])
    out = _annual(monkeypatch, allq, bands=["red"], method="median", mask=[], clear_count=True)
    assert out.n_clear.values.ravel().tolist() == [2] and out.values.ravel()[0] == pytest.approx(0.2)
    assert _annual(monkeypatch, cube, bands=["red"], method="median").dims == ("time", "band", "y", "x")


def test_mask_none_is_the_default_rule(monkeypatch):
    cube = _scenes([[1000, 4000], [3000, 4000], [5000, 4000]], [CLEAR | WATER, CLEAR | SNOW, CLEAR | SHADOW],
                   ["LC08_a", "LC08_b", "LC08_c"])
    a = _annual(monkeypatch, cube, bands=["red"], method="median", clear_count=True)
    b = _annual(monkeypatch, cube, bands=["red"], method="median", clear_count=True, mask=DEFAULT)
    np.testing.assert_array_equal(a.values, b.values)
    np.testing.assert_array_equal(a.n_clear.values, b.n_clear.values)
    assert a.values.ravel()[0] == pytest.approx(0.1)


def test_bap_ignores_a_snow_pixel_when_masked(monkeypatch):
    # the later scene (nearer the target day of the year, so it scores higher) is snow
    cube = _scenes([[1000, 4000], [3000, 4000]], [CLEAR, CLEAR | SNOW], ["LC08_a", "LC08_b"], start="2019-07-10")
    kw = dict(bands=["red"], method="bap", target_doy=200 + 10)
    # 3.13.0: the default masks snow, so the earlier clear scene wins; without snow in the mask the snow scene does
    assert _annual(monkeypatch, cube, **kw).values.ravel()[0] == pytest.approx(0.1)
    assert _annual(monkeypatch, cube, mask=["cloud", "shadow", "cirrus"], **kw).values.ravel()[0] == pytest.approx(0.3)


def test_mask_in_spectral_temporal_metrics(monkeypatch):
    cube = _scenes([[1000, 4000], [3000, 4000], [5000, 4000]], [CLEAR, CLEAR | SNOW, CLEAR],
                   ["LC08_a", "LC08_b", "LC08_c"])
    kw = dict(build=build_spectral_temporal_metrics, indices=["red"], metrics=["median", "count"],
              band_map={"red": "red"})
    base = _annual(monkeypatch, cube, **kw)
    assert base.attrs["mask"] == "cloud,shadow,cirrus,snow"     # 3.13.0: snow is in the default
    assert base.sel(band="red_count").values.ravel()[0] == 2
    assert _annual(monkeypatch, cube, mask=["cloud", "shadow", "cirrus"], **kw).sel(band="red_count").values.ravel()[0] == 3
    out = _annual(monkeypatch, cube, mask=("cloud", "shadow", "snow"), **kw)
    assert out.attrs["mask"] == "cloud,shadow,snow"
    assert out.sel(band="red_count").values.ravel()[0] == 2
    assert out.sel(band="red_median").values.ravel()[0] == pytest.approx(0.3)


# ----------------------------------------------------------------------------------------- harmonization
def test_lines_directions():
    assert _bandpass.roy_2016_lines("etm_to_oli", "rma") == _bandpass.ROY_2016["rma"]
    assert _bandpass.roy_2016_lines("etm_to_oli", "ols") == _bandpass.ROY_2016["ols"]
    x = np.linspace(0.01, 0.6, 7)
    for role, (a, b) in _bandpass.ROY_2016["rma"].items():
        s, i = _bandpass.roy_2016_lines("oli_to_etm", "rma")[role]
        # LT-GEE 0.1's harmonizationRoy: (OLI - itcp) / slope
        np.testing.assert_allclose(s * x + i, (x - b) / a, rtol=1e-12, atol=1e-12)
        # OLI -> ETM+ -> OLI is the identity with RMA
        np.testing.assert_allclose(a * (s * x + i) + b, x, atol=1e-12)


def _etm_oli_cube():
    """A Landsat 7 and a Landsat 8 scene, one pixel: red 0.2 and 0.3, nir 0.4 and 0.5, a coastal band."""
    return _scenes([[2000, 4000, 1500], [3000, 5000, 1500]], [CLEAR, CLEAR], ["LE07_L2SP_x", "LC08_L2SP_y"],
                   bands=("red", "nir08", "coastal"))


@pytest.mark.parametrize("fit", ["rma", "ols"])
def test_harmonize_adjusts_only_the_right_sensor(monkeypatch, fit):
    cube = _etm_oli_cube()
    roy_to_oli = _bandpass.roy_2016_lines("etm_to_oli", fit)
    roy_to_etm = _bandpass.roy_2016_lines("oli_to_etm", fit)
    f = lambda line, x: line[0] * x + line[1]
    kw = dict(bands=["red", "nir08", "coastal"], method="median")
    plain = _annual(monkeypatch, cube, **kw)
    np.testing.assert_allclose(plain.values.ravel(), [0.25, 0.45, 0.15], rtol=1e-6)

    to_oli = _annual(monkeypatch, cube, harmonize="etm_to_oli", fit=fit, **kw)
    exp = [(f(roy_to_oli["red"], 0.2) + 0.3) / 2, (f(roy_to_oli["nir"], 0.4) + 0.5) / 2, 0.15]   # coastal as is
    np.testing.assert_allclose(to_oli.values.ravel(), exp, rtol=1e-5)
    assert to_oli.attrs["harmonized"] == f"ETM+/TM -> OLI: Roy et al. (2016), {fit.upper()}"

    to_etm = _annual(monkeypatch, cube, harmonize="oli_to_etm", fit=fit, **kw)
    exp = [(0.2 + f(roy_to_etm["red"], 0.3)) / 2, (0.4 + f(roy_to_etm["nir"], 0.5)) / 2, 0.15]
    np.testing.assert_allclose(to_etm.values.ravel(), exp, rtol=1e-5)
    assert to_etm.attrs["harmonized"] == f"OLI -> ETM+: Roy et al. (2016), {fit.upper()}"
    assert "harmonized" not in plain.attrs


def test_harmonize_default_fit_is_rma(monkeypatch):
    cube = _etm_oli_cube()
    a = _annual(monkeypatch, cube, bands=["red"], method="median", harmonize="oli_to_etm")
    b = _annual(monkeypatch, cube, bands=["red"], method="median", harmonize="oli_to_etm", fit="rma")
    np.testing.assert_array_equal(a.values, b.values)
    assert a.attrs["harmonized"].endswith("RMA")


def test_harmonize_sensor_from_platform_or_id(monkeypatch):
    ids = ["scene_one", "scene_two"]       # the ids say nothing: the platform coordinate does
    cube = _scenes([[2000, 4000], [3000, 5000]], [CLEAR, CLEAR], ids, platform=["landsat-7", "landsat-8"])
    got = _annual(monkeypatch, cube, bands=["red"], method="median", harmonize="etm_to_oli")
    ref = _annual(monkeypatch, _etm_oli_cube(), bands=["red"], method="median", harmonize="etm_to_oli")
    np.testing.assert_allclose(got.values, ref.values)
    # landsat-5 is TM: adjusted with etm_to_oli too; an unknown platform with a Landsat id falls back to the id
    cube = _scenes([[2000, 4000], [2000, 4000]], [CLEAR, CLEAR], ["LT05_x", "LC09_y"], platform=["landsat-5", "?"])
    got = _annual(monkeypatch, cube, bands=["red"], method="median", harmonize="etm_to_oli")
    line = _bandpass.ROY_2016["rma"]["red"]
    assert got.values.ravel()[0] == pytest.approx((line[0] * 0.2 + line[1] + 0.2) / 2, rel=1e-5)


def test_harmonize_unknown_sensor_is_an_error(monkeypatch):
    cube = _scenes([[2000, 4000], [3000, 5000]], [CLEAR, CLEAR], ["scene_one", "scene_two"])
    with pytest.raises(ValueError, match="sensor of the date 2019-06-05"):
        _annual(monkeypatch, cube, bands=["red"], method="median", harmonize="etm_to_oli")


def test_the_scene_chosen_depends_on_the_harmonization(monkeypatch):
    # one band, three scenes: the medoid is the middle value. The two Landsat 7 scenes are 0.2 and 0.3 and the
    # Landsat 8 one sits just under 0.3, but taken to ETM+ it goes above it.
    s, i = _bandpass.roy_2016_lines("oli_to_etm", "rma")["red"]
    oli = 0.3 - 0.0004
    assert s * oli + i > 0.3 > oli, "the numbers of this test assume Roy's red line"
    dn = [[2000, 0], [3000, 0], [round(oli * 1e4), 0]]
    cube = _scenes(dn, [CLEAR] * 3, ["LE07_a", "LE07_b", "LC08_c"], bands=("red", "nir08"))
    kw = dict(bands=["red"], method="medoid")
    assert _annual(monkeypatch, cube, **kw).values.ravel()[0] == pytest.approx(round(oli * 1e4) * 1e-4)
    out = _annual(monkeypatch, cube, harmonize="oli_to_etm", **kw).values.ravel()[0]
    assert out == pytest.approx(0.3, rel=1e-6)          # the Landsat 7 scene, not the adjusted Landsat 8 one
    # method="bap": the values of the chosen scene are adjusted too
    one = _scenes([[3000, 4000]], [CLEAR], ["LC08_a"])
    got = _annual(monkeypatch, one, bands=["red", "nir08"], method="bap", harmonize="oli_to_etm")
    lines = _bandpass.roy_2016_lines("oli_to_etm", "rma")
    np.testing.assert_allclose(got.values.ravel(), [lines["red"][0] * 0.3 + lines["red"][1],
                                                    lines["nir"][0] * 0.4 + lines["nir"][1]], rtol=1e-5)


def test_harmonize_with_scale_and_offset(monkeypatch):
    # Landsat C2: reflectance = DN * 2.75e-5 - 0.2, then the line
    cube = _etm_oli_cube()
    cube = cube.assign_coords(scale=(("time", "band"), np.full((2, 4), 2.75e-5, dtype="float32")),
                              offset=(("time", "band"), np.full((2, 4), -0.2, dtype="float32")))
    got = _annual(monkeypatch, cube, bands=["red"], method="median", harmonize="etm_to_oli")
    s, i = _bandpass.ROY_2016["rma"]["red"]
    r7, r8 = 2000 * 2.75e-5 - 0.2, 3000 * 2.75e-5 - 0.2
    assert got.values.ravel()[0] == pytest.approx(((s * r7 + i) + r8) / 2, abs=1e-6)


def test_harmonize_in_spectral_temporal_metrics(monkeypatch):
    cube = _etm_oli_cube()
    kw = dict(build=build_spectral_temporal_metrics, indices=["NBR"], metrics=["median"],
              band_map={"nir": "nir08", "swir2": "red"})
    plain = _annual(monkeypatch, cube, **kw)
    out = _annual(monkeypatch, cube, harmonize="etm_to_oli", mask=("cloud", "snow"), **kw)
    assert out.attrs["harmonized"] == "ETM+/TM -> OLI: Roy et al. (2016), RMA" and out.attrs["mask"] == "cloud,snow"
    nir, red = _bandpass.ROY_2016["rma"]["nir"], _bandpass.ROY_2016["rma"]["red"]
    n7, s7 = nir[0] * 0.4 + nir[1], red[0] * 0.2 + red[1]      # the asset "red" is the red role: red's line
    n8, s8 = 0.5, 0.3
    nbr = lambda n, s: (n - s) / (n + s)
    assert out.values.ravel()[0] == pytest.approx(np.median([nbr(n7, s7), nbr(n8, s8)]), rel=1e-4)
    assert plain.values.ravel()[0] != pytest.approx(out.values.ravel()[0], rel=1e-4)


def test_harmonize_and_mask_with_bap(monkeypatch):
    cube = _scenes([[2000, 4000], [3000, 5000]], [CLEAR, CLEAR | SNOW], ["LE07_a", "LC08_b"], start="2019-07-10")
    kw = dict(bands=["red"], method="bap", target_doy=200 + 10, harmonize="etm_to_oli", mask=("cloud", "snow"))
    out = _annual(monkeypatch, cube, **kw)
    s, i = _bandpass.ROY_2016["rma"]["red"]
    assert out.values.ravel()[0] == pytest.approx(s * 0.2 + i, rel=1e-5)      # the Landsat 8 snow scene is out
    assert out.attrs["mask"] == "cloud,snow" and out.attrs["harmonized"].startswith("ETM+/TM -> OLI")


def test_bandpass_adjust_refuses_a_harmonized_cube():
    import zeit

    cube = _scenes([[2000, 4000]], [CLEAR], ["LC08_a"], platform=["landsat-8"]).sel(band=["red", "nir08"])
    cube = cube.astype("float32") * 1e-4
    cube.attrs["harmonized"] = "OLI -> ETM+: Roy et al. (2016), RMA"
    with pytest.raises(ValueError, match="harmonized"):
        zeit.bandpass_adjust(cube)


# --------------------------------------------------------------------------------------- build_time_series
def _stack_items(ids, platforms, dates):
    return [SimpleNamespace(id=i, assets={}, properties={"platform": p, "datetime": f"{d}T13:51:00Z"},
                            datetime=pd.Timestamp(f"{d}T13:51:00Z").to_pydatetime())
            for i, p, d in zip(ids, platforms, dates)]


def _float_stack(monkeypatch, items, values, qa, **kw):
    """`build_time_series` on a stackstac stand-in: ``values`` (time, band) reflectance of red and nir08, ``qa``
    (time,) QA_PIXEL."""
    t = len(items)
    data = np.zeros((t, 3, 1, 1), dtype="float32")
    data[:, :2, 0, 0] = values
    data[:, 2, 0, 0] = qa
    cube = xr.DataArray(
        da.from_array(data, chunks=(1, 1, 1, 1)), dims=("time", "band", "y", "x"),
        coords={"time": pd.to_datetime([i.properties["datetime"][:10] for i in items]),
                "id": ("time", [i.id for i in items]), "platform": ("time", [i.properties["platform"] for i in items]),
                "band": ["red", "nir08", "qa_pixel"], "y": [0.0], "x": [0.0]})
    monkeypatch.setattr(cube_mod.Client, "open", staticmethod(lambda url: _catalog(items)))
    monkeypatch.setattr(cube_mod.stackstac, "stack", lambda its, **k: cube.copy())
    return build_time_series(collection="landsat-c2-l2", bands=["red", "nir08"], bbox=BBOX, slc_off=True, **kw)


def test_build_time_series_mask_and_harmonize(monkeypatch):
    items = _stack_items(["LE07_a", "LC08_b", "LC08_c"], ["landsat-7", "landsat-8", "landsat-8"],
                         ["2010-06-01", "2015-06-01", "2016-06-01"])
    values = [[0.2, 0.4], [0.3, 0.5], [0.3, 0.5]]
    qa = [CLEAR, CLEAR | SNOW, CLEAR | WATER]
    plain = _float_stack(monkeypatch, items, values, qa)
    # 3.13.0: a collection with a QA band is masked by default (cloud, shadow, cirrus, snow); False opts out
    assert plain.sizes["band"] == 3 and plain.attrs["mask"] == "cloud,shadow,cirrus,snow"
    assert "harmonized" not in plain.attrs
    assert np.isfinite(plain.sel(band="red").values.ravel()).tolist() == [True, False, True]
    off = _float_stack(monkeypatch, items, values, qa, apply_cloud_mask=False)
    assert "mask" not in off.attrs and np.isfinite(off.sel(band="red").values).all()
    masked = _float_stack(monkeypatch, items, values, qa, mask=("cloud", "snow"))
    assert masked.attrs["mask"] == "cloud,snow"
    assert np.isfinite(masked.sel(band="red").values.ravel()).tolist() == [True, False, True]
    default = _float_stack(monkeypatch, items, values, qa, apply_cloud_mask=True)
    assert default.attrs["mask"] == "cloud,shadow,cirrus,snow"
    assert np.isfinite(default.sel(band="red").values.ravel()).tolist() == [True, False, True]
    both = _float_stack(monkeypatch, items, values, qa, mask=["snow"], harmonize="oli_to_etm", fit="ols")
    assert both.attrs["harmonized"] == "OLI -> ETM+: Roy et al. (2016), OLS" and both.attrs["mask"] == "snow"
    s, i = _bandpass.roy_2016_lines("oli_to_etm", "ols")["red"]
    red = both.sel(band="red").values.ravel()
    assert red[0] == pytest.approx(0.2) and np.isnan(red[1]) and red[2] == pytest.approx(s * 0.3 + i, rel=1e-5)
    assert both.sel(band="qa_pixel").values.ravel()[0] == CLEAR       # the QA band is untouched
