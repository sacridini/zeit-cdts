"""Phase 29b: the flags of FORCE's SCREEN_QAI as a parameter of qa_mask and load_raster."""
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

import zeit

ALL = np.arange(65536, dtype=np.int64)
DEFAULT = "NODATA CLOUD_OPAQUE CLOUD_BUFFER CLOUD_CIRRUS CLOUD_SHADOW SNOW SUBZERO SATURATION"

# name -> (first bit, number of bits, state), from FORCE's enum-cl.h:106-109 and quality-hl.c:44-63
FIELDS = {
    "NODATA": (0, 1, 1), "CLOUD_BUFFER": (1, 2, 1), "CLOUD_OPAQUE": (1, 2, 2), "CLOUD_CIRRUS": (1, 2, 3),
    "CLOUD_SHADOW": (3, 1, 1), "SNOW": (4, 1, 1), "WATER": (5, 1, 1),
    "AOD_INT": (6, 2, 1), "AOD_HIGH": (6, 2, 2), "AOD_FILL": (6, 2, 3),
    "SUBZERO": (8, 1, 1), "SATURATION": (9, 1, 1), "SUN_LOW": (10, 1, 1),
    "ILLUMIN_LOW": (11, 2, 1), "ILLUMIN_POOR": (11, 2, 2), "ILLUMIN_NONE": (11, 2, 3),
    "SLOPED": (13, 1, 1), "WVP_NONE": (14, 1, 1),
}


def _code(shift, nbits, value):
    return value << shift


@pytest.mark.parametrize("name", list(FIELDS))
def test_each_flag(name):
    shift, nbits, state = FIELDS[name]
    for value in range(1 << nbits):
        code = np.array([_code(shift, nbits, value)])
        usable = zeit.qa_mask(code, "force", flags=[name])
        assert bool(usable[0]) == (value != state), (name, value)
    # the other flags are not caught by this one
    others = [n for n in FIELDS if n != name and FIELDS[n][0] != shift]
    code = np.array([_code(shift, nbits, state)])
    assert bool(zeit.qa_mask(code, "force", flags=others)[0])


def test_two_bit_states_are_exclusive():
    # CLOUD_OPAQUE alone does not mask buffer (1) or cirrus (3)
    codes = np.array([0, 1 << 1, 2 << 1, 3 << 1])
    np.testing.assert_array_equal(zeit.qa_mask(codes, "force", flags=["CLOUD_OPAQUE"]), [True, True, False, True])
    codes = np.array([0, 1 << 6, 2 << 6, 3 << 6])
    np.testing.assert_array_equal(zeit.qa_mask(codes, "force", flags="AOD_HIGH"), [True, True, False, True])
    codes = np.array([0, 1 << 11, 2 << 11, 3 << 11])
    np.testing.assert_array_equal(zeit.qa_mask(codes, "force", flags="ILLUMIN_LOW ILLUMIN_NONE"),
                                  [True, False, True, False])


def test_default_list_equals_the_old_rule():
    old = (ALL & 0x31F) == 0
    np.testing.assert_array_equal(zeit.qa_mask(ALL, "force"), old)
    np.testing.assert_array_equal(zeit.qa_mask(ALL, "force", flags=None), old)
    names = DEFAULT.split()
    np.testing.assert_array_equal(zeit.qa_mask(ALL, "force", flags=names), old)
    np.testing.assert_array_equal(zeit.qa_mask(ALL, "force", flags=names[::-1]), old)
    np.testing.assert_array_equal(zeit.qa_mask(ALL, "force", flags=DEFAULT), old)
    np.testing.assert_array_equal(zeit.qa_mask(ALL, "force", flags=", ".join(names)), old)


def test_empty_list_and_invalid_codes():
    assert zeit.qa_mask(ALL, "force", flags=[]).all()
    assert zeit.qa_mask(ALL, "force", flags="").all()
    codes = np.array([np.nan, -1.0, 0.0, 1.0])
    np.testing.assert_array_equal(zeit.qa_mask(codes, "force", flags=[]), [False, False, True, True])


def test_case_and_errors():
    np.testing.assert_array_equal(zeit.qa_mask(ALL, "force", flags=["cloud_opaque", "Snow"]),
                                  zeit.qa_mask(ALL, "force", flags=["CLOUD_OPAQUE", "SNOW"]))
    with pytest.raises(ValueError, match="CLOUD_BUFFER"):
        zeit.qa_mask(ALL, "force", flags=["CLOUD_FOG"])
    with pytest.raises(ValueError, match="only applies to the rule 'force'"):
        zeit.qa_mask(ALL, "fmask", flags=["SNOW"])
    with pytest.raises(ValueError, match="only applies to the rule 'force'"):
        zeit.qa_mask(ALL, "nonzero", flags=[])


def test_dataarray_matches_numpy():
    import xarray as xr
    da = xr.DataArray(ALL.reshape(256, 256), dims=("y", "x"))
    flags = ["WATER", "AOD_FILL", "ILLUMIN_POOR"]
    np.testing.assert_array_equal(zeit.qa_mask(da, "force", flags=flags).values,
                                  zeit.qa_mask(ALL, "force", flags=flags).reshape(256, 256))


def _write(tmp_path, codes):
    t = from_origin(500000.0, 8000000.0, 30.0, 30.0)
    side = int(np.sqrt(codes.size))
    for folder, name, arr in (("d", "LC08_20200115_SR.tif", np.ones((1, side, side), "float32")),
                              ("q", "QA_20200115.tif", codes.astype("uint16").reshape(1, side, side))):
        (tmp_path / folder).mkdir(exist_ok=True)
        with rasterio.open(tmp_path / folder / name, "w", driver="GTiff", height=side, width=side, count=1,
                           dtype=arr.dtype, crs="EPSG:32722", transform=t) as dst:
            dst.write(arr)
    return str(tmp_path / "d"), str(tmp_path / "q")


@pytest.mark.parametrize("flags", [["CLOUD_OPAQUE", "WATER", "AOD_HIGH"], "SUN_LOW, SLOPED", [], None])
def test_load_raster_qa_flags(tmp_path, flags):
    d, q = _write(tmp_path, ALL)
    out = zeit.load_raster(d, qa=q, qa_rule="force", qa_flags=flags)
    np.testing.assert_array_equal(np.isfinite(out.values).reshape(-1), zeit.qa_mask(ALL, "force", flags=flags))


def test_load_raster_qa_flags_errors(tmp_path):
    d, q = _write(tmp_path, ALL[:4])
    with pytest.raises(ValueError, match="only applies to qa_rule='force'"):
        zeit.load_raster(d, qa=q, qa_rule="fmask", qa_flags=["SNOW"])
    with pytest.raises(ValueError, match="needs qa"):
        zeit.load_raster(d, qa_flags=["SNOW"])
    with pytest.raises(ValueError, match="unknown FORCE QAI flag"):
        zeit.load_raster(d, qa=q, qa_rule="force", qa_flags=["FOG"])
