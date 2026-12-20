"""The Landsat Level 1 steps of the core (zeit._core.landsat_l1.run: FORCE's parse_metadata_landsat, bounds_level1,
impulse_noise_level1 and convert_level1) on small synthetic MTL files and digital numbers: the parsed fields, the QAI, the TOA, the
errors. The bit for bit comparison with FORCE's own C functions is benchmarks/vs_originals/force_l1_landsat.py."""
import numpy as np
import pytest

from zeit import _core

run = _core.landsat_l1.run
NX, NY = 12, 10
OFF, SAT = 1, 1 << 9


def mtl(lid, category="T1", nx=NX, ny=NY):
    """A Collection 2 Level 1 MTL file (the file names listed twice, as USGS does)."""
    oli = lid >= 8
    bands = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11"] if oli else (
        ["1", "2", "3", "4", "5", "6_VCID_1", "6_VCID_2", "7", "8"] if lid == 7 else ["1", "2", "3", "4", "5", "6", "7"])
    qmax = 65535 if oli else 255
    refl = [b for b in bands if not (b.startswith("10") or b.startswith("11") if oli else b.startswith("6"))]
    thermal = [b for b in bands if b not in refl]
    pre = f"L{'C' if oli else 'E'}0{lid}_L1TP_190023_20260809_20260816_02_{category}"
    s = "GROUP = LANDSAT_METADATA_FILE\n  GROUP = PRODUCT_CONTENTS\n"
    s += f"    COLLECTION_CATEGORY = \"{category}\"\n" + "".join(f"    FILE_NAME_BAND_{b} = \"{pre}_B{b}.TIF\"\n" for b in bands)
    s += "  END_GROUP = PRODUCT_CONTENTS\n  GROUP = IMAGE_ATTRIBUTES\n"
    s += f"    SPACECRAFT_ID = \"LANDSAT_{lid}\"\n    WRS_PATH = 190\n    WRS_ROW = 23\n    DATE_ACQUIRED = 2026-08-09\n"
    s += "    SCENE_CENTER_TIME = \"09:43:40.4089500Z\"\n  END_GROUP = IMAGE_ATTRIBUTES\n  GROUP = PROJECTION_ATTRIBUTES\n"
    s += f"    GRID_CELL_SIZE_REFLECTIVE = 30.00\n    REFLECTIVE_LINES = {ny}\n    REFLECTIVE_SAMPLES = {nx}\n"
    s += "    CORNER_UL_PROJECTION_X_PRODUCT = 185700.000\n    CORNER_UL_PROJECTION_Y_PRODUCT = 6010200.000\n  END_GROUP = PROJECTION_ATTRIBUTES\n"
    s += "  GROUP = LEVEL1_PROCESSING_RECORD\n" + "".join(f"    FILE_NAME_BAND_{b} = \"{pre}_B{b}.TIF\"\n" for b in bands)
    s += "  END_GROUP = LEVEL1_PROCESSING_RECORD\n  GROUP = LEVEL1_MIN_MAX_RADIANCE\n"
    s += "".join(f"    RADIANCE_MAXIMUM_BAND_{b} = {100 + n}.5\n    RADIANCE_MINIMUM_BAND_{b} = -{n}.25\n" for n, b in enumerate(bands))
    s += "  END_GROUP = LEVEL1_MIN_MAX_RADIANCE\n  GROUP = LEVEL1_MIN_MAX_PIXEL_VALUE\n"
    s += "".join(f"    QUANTIZE_CAL_MAX_BAND_{b} = {qmax}\n    QUANTIZE_CAL_MIN_BAND_{b} = 1\n" for b in bands)
    s += "  END_GROUP = LEVEL1_MIN_MAX_PIXEL_VALUE\n  GROUP = LEVEL1_RADIOMETRIC_RESCALING\n"
    rmul = "0.0001220703125" if oli else "0.0078125"  # 2^-13 and 2^-7: exact in a float
    s += "".join(f"    REFLECTANCE_MULT_BAND_{b} = {rmul}\n" for b in refl)
    s += "".join(f"    REFLECTANCE_ADD_BAND_{b} = -0.250000\n" for b in refl)
    s += "  END_GROUP = LEVEL1_RADIOMETRIC_RESCALING\n  GROUP = LEVEL1_THERMAL_CONSTANTS\n"
    s += "".join(f"    K1_CONSTANT_BAND_{b} = 700.5\n    K2_CONSTANT_BAND_{b} = 1300.25\n" for b in thermal)
    s += "  END_GROUP = LEVEL1_THERMAL_CONSTANTS\nEND_GROUP = LANDSAT_METADATA_FILE\nEND\n"
    return s.encode(), pre


def dn_brick(nb, value, nx=NX, ny=NY):
    return np.full(nb * nx * ny, value, np.uint16)


def test_oli_fields():
    b, pre = mtl(8)
    r = run(b, "/data/scene", 3, False, False)
    assert (r["lid"], r["sensor"], r["dtype"], r["sat"], r["nb"], r["b_temp"], r["b_cirrus"]) == (8, "LND08", 16, 65535, 9, 8, 5)
    assert r["domain"] == ["ULTRABLUE", "BLUE", "GREEN", "RED", "NIR", "CIRRUS", "SWIR1", "SWIR2", "TEMP"]
    assert r["orig_band"] == ["1", "2", "3", "4", "5", "9", "6", "7", "10"]
    assert r["fname"][0] == f"/data/scene/{pre}_B1.TIF" and r["fname"][8] == f"/data/scene/{pre}_B10.TIF"
    assert (r["nx"], r["ny"], r["res"], r["ulx"], r["uly"]) == (NX, NY, 30.0, 185685.0, 6010215.0)
    assert [r[k] for k in ("year", "month", "day", "doy", "hh", "mm", "ss", "tz")] == [2026, 8, 9, 221, 9, 43, 40, 0]
    assert r["refsys_id"] == "190023"
    # the cirrus band is the 9th tag of the file (index 8): lmax 108.5, lmin -8.25
    assert (r["lmax"][5], r["lmin"][5], r["qmax"][5], r["qmin"][5]) == (108.5, -8.25, 65535, 1)
    assert (r["rmul"][5], r["radd"][5]) == (1 / 8192, -0.25)
    assert (r["k1"][8], r["k2"][8]) == (700.5, 1300.25)
    assert r["wavelength"][8] == 11.0 and r["wavelength"].dtype == np.float32
    assert (r["atc_nx"], r["atc_ny"], r["atc_res"]) == (1, 1, 5000.0)
    assert "qai" not in r and "toa" not in r


def test_etm_plus_thermal_band_is_vcid_1():
    b, pre = mtl(7)
    r = run(b, "d", 3, False, False)
    assert (r["sensor"], r["dtype"], r["sat"], r["nb"], r["b_cirrus"]) == ("LND07", 8, 255, 7, None)
    assert r["domain"] == ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2", "TEMP"]
    assert r["fname"][6] == f"d/{pre}_B6_VCID_1.TIF" and r["fname"][5] == f"d/{pre}_B7.TIF"
    # B6_VCID_1 is the 6th tag of the file: lmax 105.5; band 7 is the 8th: 107.5
    assert (r["lmax"][6], r["lmax"][5]) == (105.5, 107.5)


def test_bounds_impulse_and_convert():
    b, _ = mtl(7)  # 8 bit: impulse noise is detected
    nb = 7
    dn = dn_brick(nb, 100).reshape(nb, NY, NX)
    dn[0, 2, 3] = 0  # no-data
    dn[1, 4, 5] = 255  # saturated
    dn[nb - 1, 8, 9] = 255  # the thermal band is not tested for saturation
    dn[2, 6, 6] = 200  # a spike in the red band: impulse noise
    q = run(b, "d", 3, False, False, dn.reshape(-1))["qai"]
    assert q.dtype == np.int16 and q.shape == (NX * NY,)
    q = q.reshape(NY, NX)
    assert q[2, 3] & OFF and q[4, 5] & SAT and not q[4, 5] & OFF and q[8, 9] == 0 and q[6, 6] == 0
    assert int((q & OFF).sum()) == 1
    qi = run(b, "d", 3, False, True, dn.reshape(-1))["qai"].reshape(NY, NX)
    assert qi[6, 6] & OFF and int((qi & OFF).sum()) > 1
    # the buffer of the no-data pixels
    qb = run(b, "d", 3, True, False, dn.reshape(-1))["qai"].reshape(NY, NX)
    assert qb[2, 3] & OFF and qb[2, 4] & OFF and qb[1, 3] & OFF and int((qb & OFF).sum()) > 1
    # the TOA with a constant cos(zen) of 0.5: (-0.25 + 2^-7 * 100) / 0.5 = 1.0625, times 10000
    dn2 = dn_brick(nb, 100)
    r = run(b, "d", 3, False, False, dn2, np.array([0.5], np.float32))
    toa = r["toa"].reshape(nb, NY * NX)
    assert r["toa"].dtype == np.int16 and r["toa"].shape == (nb * NX * NY,)
    assert (toa[:6] == 10625).all()
    assert (toa[6] > 0).all() and (toa[6] <= 32767).all()  # the brightness temperature (K x 100), SHRT_MAX if above
    # a reflectance of zero or less sets the pixel off for the later bands (and the band itself): -9999
    dn3 = dn_brick(nb, 100).reshape(nb, NY, NX)
    dn3[1, 3, 3] = 1
    r = run(b, "d", 3, False, False, dn3.reshape(-1), np.array([0.5], np.float32))
    toa, q = r["toa"].reshape(nb, NY, NX), r["qai"].reshape(NY, NX)
    assert toa[0, 3, 3] == 10625 and (toa[1:, 3, 3] == -9999).all() and q[3, 3] & OFF
    assert q.sum() == q[3, 3]


def test_cirrus_band_zero_is_not_nodata():
    b, _ = mtl(8)
    dn = dn_brick(9, 8192).reshape(9, NY, NX)  # (-0.25 + 2^-13 * 8192) / 0.5 = 1.5
    dn[5, 1, 1] = 0
    r = run(b, "d", 3, False, False, dn.reshape(-1), np.array([0.5], np.float32))
    assert r["qai"].reshape(NY, NX)[1, 1] == 0
    # the reflectance is negative: the cirrus band gets 0 (the others would be set off)
    assert r["toa"].reshape(9, NY, NX)[5, 1, 1] == 0 and r["toa"].reshape(9, NY, NX)[4, 1, 1] == 15000


def test_tier_is_refused_above_the_maximum():
    b, _ = mtl(8, category="T2")
    assert run(b, "d", 2, False, False)["tier"] == 2
    with pytest.raises(ValueError, match="Unacceptable tier"):
        run(b, "d", 1, False, False)


def test_sizes_are_checked():
    b, _ = mtl(8)
    with pytest.raises(ValueError, match="dn has"):
        run(b, "d", 3, False, False, dn_brick(9, 100)[:-1])
    with pytest.raises(ValueError, match="cos_zen has"):
        run(b, "d", 3, False, False, dn_brick(9, 20000), np.zeros(3, np.float32))


def test_a_thermal_band_of_zeros_is_refused():
    b, _ = mtl(8)
    dn = dn_brick(9, 20000).reshape(9, NY, NX)
    dn[8] = 0
    with pytest.raises(ValueError, match="zero-filled temperature"):
        run(b, "d", 3, False, False, dn.reshape(-1))


def test_a_missing_constant_is_refused():
    b, _ = mtl(8)
    with pytest.raises(ValueError, match="Qcalmax"):
        run(b.replace(b"QUANTIZE_CAL_MAX_BAND_3", b"X_BAND_3"), "d", 3, False, False)
    with pytest.raises(ValueError, match="SPACECRAFT_ID"):
        run(b.replace(b"SPACECRAFT_ID", b"X"), "d", 3, False, False)
