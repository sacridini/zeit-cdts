"""The one QA-mask convention of Zeit (3.13.0): cloud, shadow, cirrus and snow are masked by default, not water; the
user opts out explicitly (``mask="none"`` or ``apply_cloud_mask=False``). The algorithms with a QA logic of their own
(``qa_to_fmask``, the Fmask codes of CCDC...) keep their behaviour. No network."""
import warnings

import numpy as np
import pytest
import rasterio
import xarray as xr
from rasterio.transform import from_origin

import zeit
import zeit.cube as cube_mod
from zeit import _qa
from zeit.cube import _clear_mask, build_time_series
from test_cube_fixes import FILL, DILATED, CIRRUS, CLOUD, SHADOW, SNOW, CLEAR, WATER, _catalog
from test_cube_mask_harmonize import _float_stack, _stack_items, BBOX

DEFAULT = ("cloud", "shadow", "cirrus", "snow")
ALL = ("cloud", "shadow", "cirrus", "snow", "water")

# product -> (bits or codes of each class, what is always masked, a clear code)
LANDSAT = dict(cloud=[DILATED, CLOUD], shadow=[SHADOW], cirrus=[CIRRUS], snow=[SNOW], water=[WATER])
SCL = dict(cloud=[8, 9], shadow=[3], cirrus=[10], snow=[11], water=[6])
HLS = dict(cloud=[2, 4], shadow=[8], cirrus=[1], snow=[16], water=[32])
FMASK = dict(cloud=[4], shadow=[2], snow=[3], water=[1])


def _others(name, mask=ALL):
    return tuple(c for c in mask if c != name)


# ------------------------------------------------------------------------------------- the module itself
def test_normalize_mask():
    assert _qa.normalize_mask(None) == DEFAULT == _qa.normalize_mask("default") == _qa.DEFAULT_MASK
    assert "water" not in _qa.DEFAULT_MASK
    assert _qa.normalize_mask("none") == () == _qa.normalize_mask([]) == _qa.normalize_mask(("none",))
    assert _qa.normalize_mask("Snow") == ("snow",)
    assert _qa.normalize_mask(["water", "cloud", "cloud"]) == ("cloud", "water")
    with pytest.raises(ValueError, match="fog.*none"):
        _qa.normalize_mask(["cloud", "fog"])
    assert _qa.mask_label(None) == "cloud,shadow,cirrus,snow" and _qa.mask_label("none") == "none"
    assert _qa.landsat_bits(None) == (1 | 0b1010 | 16 | 4 | 32, True)
    assert _qa.landsat_bits("none") == (1, False)
    assert _qa.landsat_bits("water") == (1 | 128, False)


def test_landsat_classes():
    qa = np.arange(256, dtype="int64")
    for name, bits in LANDSAT.items():
        for bit in bits:
            code = np.array([CLEAR | bit])
            assert not _qa.clear(code, "landsat_c2", (name,))[0], (name, bit)
            assert _qa.clear(code, "landsat_c2", _others(name))[0], (name, bit)
            # by default everything but water is masked
            assert _qa.clear(code, "landsat_c2")[0] == (name == "water"), (name, bit)
    none = _qa.clear(qa, "landsat_c2", "none")
    assert none.tolist() == [(c & FILL) == 0 for c in qa]          # only the fill goes
    assert _qa.clear(np.array([CLEAR | WATER]), "landsat_c2", DEFAULT)[0]
    assert not _qa.clear(np.array([CLEAR | WATER]), "landsat_c2", ALL)[0]
    assert not _qa.clear(np.array([0]), "landsat_c2")[0]            # the clear bit is needed with "cloud"


def test_scl_classes():
    qa = np.arange(0, 14)
    for name, cls in SCL.items():
        got = _qa.clear(qa, "scl", (name,))
        assert [int(c) for c in qa[~got]] == sorted({0, 1, 2, 12, 13, *cls}), name
    assert [int(c) for c in qa[_qa.clear(qa, "scl")]] == [4, 5, 6, 7]       # 6 water and 7 unclassified stay
    assert [int(c) for c in qa[_qa.clear(qa, "scl", "none")]] == list(range(3, 12))
    assert [int(c) for c in qa[_qa.clear(qa, "scl", ALL)]] == [4, 5, 7]


def test_hls_fmask_classes():
    for name, bits in HLS.items():
        for b in bits:
            code = np.array([b])
            assert not _qa.clear(code, "hls_fmask", (name,))[0], (name, b)
            assert _qa.clear(code, "hls_fmask", _others(name))[0], (name, b)
            assert _qa.clear(code, "hls_fmask")[0] == (name == "water"), (name, b)
    assert _qa.clear(np.array([255, 0]), "hls_fmask", "none").tolist() == [False, True]
    assert _qa.clear(np.array([255]), "hls_fmask", [])[0] == False  # noqa: E712


def test_classic_fmask_classes():
    qa = np.array([0, 1, 2, 3, 4, 5, 100, 255])
    assert _qa.clear(qa, "fmask").tolist() == [True, True, False, False, False, False, False, False]
    assert _qa.clear(qa, "fmask", ALL).tolist() == [True, False, False, False, False, False, False, False]
    assert _qa.clear(qa, "fmask", "none").tolist() == [True, True, True, True, True, False, False, False]
    # cirrus has no code: it changes nothing
    np.testing.assert_array_equal(_qa.clear(qa, "fmask", ("cirrus",)), _qa.clear(qa, "fmask", "none"))
    with pytest.raises(ValueError, match="unknown QA product"):
        _qa.clear(qa, "x")


# ------------------------------------------------------- the same answer from every entry point
CODES = {
    "landsat_c2": np.arange(0, 256),
    "scl": np.arange(0, 12),
    "hls_fmask": np.concatenate([np.arange(0, 64), [255]]),
    "fmask": np.array([0, 1, 2, 3, 4, 255]),
}
BAND = {"landsat_c2": "qa_pixel", "scl": "scl", "hls_fmask": "Fmask"}   # the STAC assets (HLS: "Fmask")
MASKS = [None, "none", ["snow"], ["water", "cloud"], ALL, DEFAULT]


@pytest.mark.parametrize("rule", list(CODES))
@pytest.mark.parametrize("mask", MASKS, ids=str)
def test_all_entry_points_agree(rule, mask):
    codes = CODES[rule]
    ref = _qa.clear(codes, rule, mask)
    np.testing.assert_array_equal(zeit.qa_mask(codes, rule, mask), ref)
    np.testing.assert_array_equal(zeit.qa_mask(xr.DataArray(codes, dims="x"), rule, mask).values, ref)
    if rule in BAND:
        np.testing.assert_array_equal(
            _clear_mask(codes.astype("uint16"), BAND[rule], None if mask is None else _qa.normalize_mask(mask)), ref)


@pytest.mark.parametrize("rule", list(CODES))
@pytest.mark.parametrize("mask", MASKS, ids=str)
def test_load_raster_agrees(tmp_path, rule, mask):
    codes = CODES[rule].astype("uint8")
    n = len(codes)
    t = from_origin(500000.0, 8000000.0, 30.0, 30.0)
    for folder, name, arr in (("d", "LC08_20200115_SR.tif", np.ones((1, 1, n), "float32")),
                              ("q", "QA_20200115.tif", codes.reshape(1, 1, n))):
        (tmp_path / folder).mkdir(exist_ok=True)
        with rasterio.open(tmp_path / folder / name, "w", driver="GTiff", height=1, width=n, count=1,
                           dtype=arr.dtype, crs="EPSG:32722", transform=t) as dst:
            dst.write(arr)
    kw = {} if mask is None else dict(mask=mask)
    out = zeit.load_raster(str(tmp_path / "d"), qa=str(tmp_path / "q"), qa_rule=rule, **kw)
    np.testing.assert_array_equal(np.isfinite(out.values).reshape(-1), _qa.clear(CODES[rule], rule, mask))


def test_load_raster_mask_errors(tmp_path):
    t = from_origin(500000.0, 8000000.0, 30.0, 30.0)
    p = tmp_path / "LC08_20200115_SR.tif"
    with rasterio.open(p, "w", driver="GTiff", height=1, width=2, count=1, dtype="float32", crs="EPSG:32722",
                       transform=t) as dst:
        dst.write(np.ones((1, 1, 2), "float32"))
    with pytest.raises(ValueError, match="needs qa"):
        zeit.load_raster(str(p), mask="snow")
    with pytest.raises(ValueError, match="Unknown mask"):
        zeit.load_raster(str(p), qa=str(p), qa_rule="scl", mask="fog")
    with pytest.raises(ValueError, match="own logic"):
        zeit.load_raster(str(p), qa=str(p), qa_rule="nonzero", mask="snow")


def test_qa_mask_mask_option():
    codes = np.arange(0, 12)
    with pytest.raises(ValueError, match="own logic"):
        zeit.qa_mask(codes, "force", "snow")
    with pytest.raises(ValueError, match="own logic"):
        zeit.qa_mask(codes, "nonzero", ["cloud"])
    with pytest.raises(ValueError, match="Unknown mask"):
        zeit.qa_mask(codes, "scl", "fog")
    # the rules with their own logic are as they were
    np.testing.assert_array_equal(zeit.qa_mask(codes, "nonzero"), codes != 0)
    np.testing.assert_array_equal(zeit.qa_mask(np.array([0, 1, 2, 8, 16, 32]), "force"),
                                  [True, False, False, False, False, True])
    # NaN and negative codes are never usable, whatever the mask
    q = np.array([np.nan, -1.0, 64.0, 255.0])
    assert zeit.qa_mask(q, "landsat_c2", "none").tolist() == [False, False, True, False]


# ------------------------------------------------------------------------------------------- Earth Engine
def test_gee_bad_bits_default_and_none(monkeypatch):
    pytest.importorskip("ee")
    from test_gee_harmonization import _collection, _ops

    calls = _collection(monkeypatch)
    assert [a[0] for a in _ops(calls, "LC08", "bitwiseAnd")] == [_qa.landsat_bits(None)[0], 64]
    assert _qa.landsat_bits(None)[0] == 1 | 0b1010 | 16 | 4 | 32
    calls = _collection(monkeypatch, mask="none")
    assert [a[0] for a in _ops(calls, "LE07", "bitwiseAnd")] == [1] and not _ops(calls, "LE07", "gt")
    calls = _collection(monkeypatch, mask=ALL)
    assert [a[0] for a in _ops(calls, "LT05", "bitwiseAnd")] == [1 | 0b1010 | 16 | 4 | 32 | 128, 64]
    # the helper checks and normalizes, the default is a tuple
    import zeit.gee.harmonization as hz
    assert hz.check_mask_harmonize(None, None, "rma") == DEFAULT
    assert hz.check_mask_harmonize("none", None, "rma") == ()


# ------------------------------------------------------------------------------------- build_time_series
def test_build_time_series_masks_by_default_and_opts_out(monkeypatch):
    items = _stack_items(["LC08_a", "LC08_b", "LC08_c", "LC08_d"], ["landsat-8"] * 4,
                         ["2015-06-01", "2015-07-01", "2015-08-01", "2015-09-01"])
    values = [[0.2, 0.4]] * 4
    qa = [CLEAR, CLEAR | SNOW, CLEAR | WATER, CLEAR | CIRRUS]
    default = _float_stack(monkeypatch, items, values, qa)
    assert np.isfinite(default.sel(band="red").values.ravel()).tolist() == [True, False, True, False]
    assert default.attrs["mask"] == "cloud,shadow,cirrus,snow"
    none = _float_stack(monkeypatch, items, values, qa, mask="none")
    assert np.isfinite(none.sel(band="red").values).all() and none.attrs["mask"] == "none"
    off = _float_stack(monkeypatch, items, values, qa, apply_cloud_mask=False)
    assert np.isfinite(off.sel(band="red").values).all() and "mask" not in off.attrs
    water = _float_stack(monkeypatch, items, values, qa, mask=ALL)
    assert np.isfinite(water.sel(band="red").values.ravel()).tolist() == [True, False, False, False]
    # an explicit mask of classes with the opt-out is a contradiction; "none" with it is not
    with pytest.raises(ValueError, match="apply_cloud_mask"):
        _float_stack(monkeypatch, items, values, qa, mask="snow", apply_cloud_mask=False)
    _float_stack(monkeypatch, items, values, qa, mask="none", apply_cloud_mask=False)


def test_integer_path_writes_zero_where_masked(monkeypatch):
    items = _stack_items(["LC08_a", "LC08_b", "LC08_c"], ["landsat-8"] * 3, ["2015-06-01", "2015-07-01", "2015-08-01"])
    data = np.full((3, 3, 1, 1), 1000, dtype="uint16")
    data[:, 2, 0, 0] = [CLEAR, CLEAR | SNOW, CLEAR | WATER]
    import dask.array as da
    import pandas as pd

    def run(**kw):
        cube = xr.DataArray(
            da.from_array(data, chunks=(1, 1, 1, 1)), dims=("time", "band", "y", "x"),
            coords={"time": pd.to_datetime([i.properties["datetime"][:10] for i in items]),
                    "id": ("time", [i.id for i in items]),
                    "platform": ("time", [i.properties["platform"] for i in items]),
                    "band": ["red", "nir08", "qa_pixel"], "y": [0.0], "x": [0.0]})
        monkeypatch.setattr(cube_mod.Client, "open", staticmethod(lambda url: _catalog(items)))
        monkeypatch.setattr(cube_mod.stackstac, "stack", lambda its, **k: cube.copy())
        return build_time_series(collection="landsat-c2-l2", bands=["red", "nir08"], bbox=BBOX, slc_off=True,
                                 dtype="uint16", **kw)

    out = run()
    assert out.dtype == np.uint16 and out.attrs["mask"] == "cloud,shadow,cirrus,snow"
    assert out.sel(band="red").values.ravel().tolist() == [1000, 0, 1000]
    assert out.sel(band="qa_pixel").values.ravel().tolist() == [CLEAR, 0, CLEAR | WATER]   # masked like the rest
    assert out.coords["scale"].shape == (3, 3)
    assert run(mask="none").sel(band="red").values.ravel().tolist() == [1000, 1000, 1000]
    assert run(apply_cloud_mask=False).sel(band="red").values.ravel().tolist() == [1000, 1000, 1000]
    assert run(mask=ALL).sel(band="red").values.ravel().tolist() == [1000, 0, 0]


def test_no_warning_without_a_qa_band_by_default(monkeypatch):
    items = _stack_items(["MOD_a"], ["terra"], ["2015-06-01"])
    cube = xr.DataArray(np.ones((1, 1, 1, 1), "float32"), dims=("time", "band", "y", "x"),
                        coords={"time": pd_time(items), "id": ("time", ["MOD_a"]), "platform": ("time", ["terra"]), "band": ["red"], "y": [0.0], "x": [0.0]})
    monkeypatch.setattr(cube_mod.Client, "open", staticmethod(lambda url: _catalog(items)))
    monkeypatch.setattr(cube_mod.stackstac, "stack", lambda its, **k: cube.copy())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = build_time_series(collection="modis-13q1", bands=["red"], bbox=BBOX)
        assert "mask" not in out.attrs and np.isfinite(out.values).all()
        build_time_series(collection="modis-13q1", bands=["red"], bbox=BBOX, apply_cloud_mask=False)
    # asked for explicitly, it still warns
    with pytest.warns(UserWarning, match="no known QA band"):
        build_time_series(collection="modis-13q1", bands=["red"], bbox=BBOX, apply_cloud_mask=True)


def pd_time(items):
    import pandas as pd

    return pd.to_datetime([i.properties["datetime"][:10] for i in items])


def test_annual_builders_default_mask():
    # the defaults of the signatures: mask=None is the convention, apply_cloud_mask is on
    import inspect

    for fn in (zeit.build_annual_composites, zeit.build_spectral_temporal_metrics):
        sig = inspect.signature(fn).parameters
        assert sig["apply_cloud_mask"].default is True and sig["mask"].default is None
    assert cube_mod.DEFAULT_MASK == DEFAULT and cube_mod.MASK_CLASSES == ALL


# ------------------------------------------------------------------- the algorithms are untouched
# Hardcoded from the implementation before 3.13.0: code -> Fmask code of qa_to_fmask.
QA_TO_FMASK = {
    "landsat_c2": {0: 0, 1: 255, 2: 4, 4: 0, 8: 4, 16: 2, 32: 3, 64: 0, 128: 1, 72: 4, 80: 2, 96: 3, 192: 1,
                   129: 255, 17: 255, 10: 4},
    "scl": dict(zip(range(14), [255, 255, 2, 2, 0, 0, 1, 4, 4, 4, 4, 3, 255, 255])),
    "hls_fmask": {0: 0, 1: 0, 2: 4, 4: 4, 6: 4, 8: 2, 9: 2, 16: 3, 24: 2, 32: 1, 40: 2, 48: 3, 63: 4, 255: 255},
    "fmask": {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 255, 255: 255},
    "nonzero": {0: 4, 1: 0, 7: 0},
    "force": {0: 0, 1: 255, 2: 4, 3: 255, 4: 4, 6: 4, 8: 2, 16: 3, 32: 1, 256: 0, 512: 0, 24: 2},
}


@pytest.mark.parametrize("rule", list(QA_TO_FMASK))
def test_qa_to_fmask_is_unchanged(rule):
    table = QA_TO_FMASK[rule]
    got = zeit.qa_to_fmask(np.array(list(table)), rule)
    assert got.tolist() == list(table.values()), rule
    assert got.dtype == np.uint8


def test_force_rule_is_unchanged():
    # FORCE's SCREEN_QAI: bit 0, cloud state (1-2), shadow (3), snow (4), sub-zero (8), saturation (9)
    codes = np.arange(0, 1024)
    want = (codes & (0x1 | 0x6 | 0x8 | 0x10 | 0x100 | 0x200)) == 0
    np.testing.assert_array_equal(zeit.qa_mask(codes, "force"), want)
    from zeit.qc import QA_RULES
    assert list(QA_RULES) == ["fmask", "landsat_c2", "nonzero", "scl", "hls_fmask", "force"]
