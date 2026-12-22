"""The Landsat Level 1 inputs of the Level 2 of Landsat (zeit._landsat_fetch, zeit._landsat_l1): the STAC search, the download from
the requester-pays bucket, the MTL reader and the DN to TOA reflectance and brightness temperature. No network (the STAC client and
the HTTP layer are replaced) but one test, which runs with ZEIT_TEST_NETWORK=1 and asks the open STAC of LandsatLook."""
import datetime
import hashlib
import hmac
import math
import os
import types

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

import zeit
from zeit import _landsat_fetch as lf
from zeit import _landsat_l1 as ll
from zeit import _s2fetch

L8 = "LC08_L1TP_221071_20230725_20230803_02_T1"
L7 = "LE07_L1TP_221071_20230801_20230827_02_T1"
L5 = "LT05_L1TP_221071_20110129_20200823_02_T1"
OLI_BANDS = ("1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11")
SUN_ELEVATION = 40.0


def band_lines(lid):
    """The band tags of a Collection 2 MTL with values made up from the band number."""
    oli = lid >= 8
    bands = [("1", ""), ("2", ""), ("3", ""), ("4", ""), ("5", ""), ("6", ""), ("7", "")] if not oli else \
        [(str(i), "") for i in range(1, 12)]
    if lid == 7:
        bands = [(b, "") for b in ("1", "2", "3", "4", "5")] + [("6", "_VCID_1"), ("6", "_VCID_2"), ("7", ""), ("8", "")]
    return bands


def mtl(lid, name, category="T1", level="L1TP", k=True, extra=""):
    bands = band_lines(lid)
    files, mm, qq, resc, therm = [], [], [], [], []
    for b, s in bands:
        files.append(f'    FILE_NAME_BAND_{b}{s} = "{name}_B{b}{s}.TIF"')
        n = int(b)
        therm_band = (lid >= 8 and b in ("10", "11")) or (lid < 8 and b == "6")
        lmax, lmin = (22.0018, 0.10033) if lid >= 8 else (15.303, 1.238)
        if not therm_band:
            lmax, lmin = 100.0 + n, -1.0 - n / 10
        mm.append(f"    RADIANCE_MAXIMUM_BAND_{b}{s} = {lmax:.5f}\n    RADIANCE_MINIMUM_BAND_{b}{s} = {lmin:.5f}")
        qq.append(f"    QUANTIZE_CAL_MAX_BAND_{b}{s} = {65535 if lid >= 8 else 255}\n    QUANTIZE_CAL_MIN_BAND_{b}{s} = 1")
        resc.append(f"    RADIANCE_MULT_BAND_{b}{s} = {1.5e-3 * n:.5E}\n    RADIANCE_ADD_BAND_{b}{s} = {-0.1 * n:.5f}")
        thermal = (lid >= 8 and b in ("10", "11")) or (lid < 8 and b == "6" and s in ("", "_VCID_1", "_VCID_2"))
        if not thermal and not (lid == 7 and b == "8"):
            resc.append(f"    REFLECTANCE_MULT_BAND_{b}{s} = {(2.0e-5 if lid >= 8 else 1.2e-3) + 1e-6 * n:.5E}\n    REFLECTANCE_ADD_BAND_{b}{s} = {-0.1 + 0.001 * n:.6f}")
        if thermal and k:
            therm.append(f"    K1_CONSTANT_BAND_{b}{s} = {774.8853 if lid >= 8 else 666.09:.4f}\n"
                         f"    K2_CONSTANT_BAND_{b}{s} = {1321.0789 if lid >= 8 else 1282.71:.4f}")
    return f'''GROUP = LANDSAT_METADATA_FILE
  GROUP = PRODUCT_CONTENTS
    LANDSAT_PRODUCT_ID = "{name}"
    PROCESSING_LEVEL = "{level}"
    COLLECTION_NUMBER = 02
    COLLECTION_CATEGORY = "{category}"
{chr(10).join(files)}
  END_GROUP = PRODUCT_CONTENTS
  GROUP = IMAGE_ATTRIBUTES
    SPACECRAFT_ID = "LANDSAT_{lid}"
    WRS_PATH = 221
    WRS_ROW = 71
    DATE_ACQUIRED = 2023-07-25
    SCENE_CENTER_TIME = "13:14:29.8802240Z"
    CLOUD_COVER = 63.73
    SUN_AZIMUTH = 20.5
    SUN_ELEVATION = {SUN_ELEVATION}
    EARTH_SUN_DISTANCE = 1.0163
  END_GROUP = IMAGE_ATTRIBUTES
  GROUP = LEVEL1_MIN_MAX_RADIANCE
{chr(10).join(mm)}
  END_GROUP = LEVEL1_MIN_MAX_RADIANCE
  GROUP = LEVEL1_MIN_MAX_PIXEL_VALUE
{chr(10).join(qq)}
  END_GROUP = LEVEL1_MIN_MAX_PIXEL_VALUE
  GROUP = LEVEL1_RADIOMETRIC_RESCALING
{chr(10).join(resc)}
  END_GROUP = LEVEL1_RADIOMETRIC_RESCALING
  GROUP = LEVEL1_THERMAL_CONSTANTS
{chr(10).join(therm)}
  END_GROUP = LEVEL1_THERMAL_CONSTANTS
  GROUP = PROJECTION_ATTRIBUTES
    MAP_PROJECTION = "UTM"
    DATUM = "WGS84"
    UTM_ZONE = 23
    GRID_CELL_SIZE_PANCHROMATIC = 15.00
    GRID_CELL_SIZE_REFLECTIVE = 30.00
    GRID_CELL_SIZE_THERMAL = 30.00
    REFLECTIVE_LINES = 3
    REFLECTIVE_SAMPLES = 4
    CORNER_UL_LAT_PRODUCT = -15.5
    CORNER_UL_PROJECTION_X_PRODUCT = 331185.000
    CORNER_UL_PROJECTION_Y_PRODUCT = -1716385.000
  END_GROUP = PROJECTION_ATTRIBUTES
{extra}END_GROUP = LANDSAT_METADATA_FILE
END
'''


def write_product(folder, lid, name, dn=None, **kw):
    """A product folder: the MTL and one tiny TIF for each band file the MTL names."""
    folder.mkdir(parents=True, exist_ok=True)
    text = mtl(lid, name, **kw)
    (folder / f"{name}_MTL.txt").write_text(text)
    desc = ll.describe_mtl(text)
    dtype = "uint16" if lid >= 8 else "uint8"
    for i, b in enumerate(desc["bands"]):
        a = np.full((3, 4), (20000 + 1000 * i) if lid >= 8 else (100 + 10 * i), dtype=dtype) if dn is None else np.asarray(dn[i], dtype=dtype)
        with rasterio.open(folder / b["file"], "w", driver="GTiff", height=3, width=4, count=1, dtype=dtype,
                           crs="EPSG:32623", transform=from_origin(331170, -1716370, 30, 30)) as d:
            d.write(a, 1)
    return desc


# --- the MTL --------------------------------------------------------------------------------------------------------------------


def test_the_mtl_of_oli_gives_the_scene_and_the_bands_in_the_order_of_force():
    d = ll.describe_mtl(mtl(8, L8))
    assert d["product"] == L8 and d["sensor"] == "LND08" and d["spacecraft"] == "LANDSAT_8"
    assert d["datetime"] == datetime.datetime(2023, 7, 25, 13, 14, 29, 880224, tzinfo=datetime.timezone.utc)
    assert d["doy"] == 206 and d["wrs"] == "221071" and (d["path"], d["row"]) == (221, 71)
    assert d["sun_elevation"] == SUN_ELEVATION and d["dtype_bits"] == 16 and d["saturation"] == 65535
    assert (d["nrows"], d["ncols"], d["resolution"]) == (3, 4, 30.0)
    # the corner of the MTL is a pixel centre: 15 m to the upper left, as FORCE does
    assert d["transform"] == (30.0, 0.0, 331170.0, 0.0, -30.0, -1716370.0)
    assert d["epsg"] == 32623        # UTM zone 23 north also south of the equator (negative y), as USGS distributes it
    assert [b["name"] for b in d["bands"]] == ["ULTRABLUE", "BLUE", "GREEN", "RED", "NIR", "CIRRUS", "SWIR1", "SWIR2", "TEMP"]
    assert [b["band"] for b in d["bands"]] == ["1", "2", "3", "4", "5", "9", "6", "7", "10"]
    cirrus, temp = d["bands"][5], d["bands"][8]
    assert cirrus["file"] == f"{L8}_B9.TIF" and cirrus["rmul"] == np.float32(2.9e-5) and cirrus["lmax"] == np.float32(109.0)
    assert temp["file"] == f"{L8}_B10.TIF" and temp["k1"] == np.float32(774.8853) and temp["k2"] == np.float32(1321.0789)
    assert "rmul" not in temp and temp["qmax"] == 65535 and temp["qmin"] == 1


def test_the_mtl_of_etm_plus_reads_the_thermal_band_of_vcid_1_and_tm_the_plain_one():
    d7 = ll.describe_mtl(mtl(7, L7))
    assert [b["name"] for b in d7["bands"]] == ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2", "TEMP"]
    assert d7["bands"][-1]["file"] == f"{L7}_B6_VCID_1.TIF" and d7["sensor"] == "LND07"
    assert d7["dtype_bits"] == 8 and d7["saturation"] == 255
    assert d7["bands"][5]["band"] == "7"
    d5 = ll.describe_mtl(mtl(5, L5))
    assert d5["sensor"] == "LND05" and d5["bands"][-1]["file"] == f"{L5}_B6.TIF"


def test_a_tm_mtl_without_k1_and_k2_takes_the_constants_of_force():
    d = ll.describe_mtl(mtl(5, L5, k=False))
    assert (d["bands"][-1]["k1"], d["bands"][-1]["k2"]) == (np.float32(607.76), np.float32(1260.56))
    d = ll.describe_mtl(mtl(7, L7, k=False))
    assert (d["bands"][-1]["k1"], d["bands"][-1]["k2"]) == (np.float32(666.09), np.float32(1282.71))
    with pytest.raises(ValueError, match="k1, k2"):
        ll.describe_mtl(mtl(8, L8, k=False))


def test_the_tier_is_one_for_l1tp_in_t1_two_for_t2_and_three_for_rt():
    assert ll.describe_mtl(mtl(8, L8))["tier"] == 1
    assert ll.describe_mtl(mtl(8, L8, category="T2"))["tier"] == 2
    assert ll.describe_mtl(mtl(8, L8, category="RT"))["tier"] == 3
    assert ll.describe_mtl(mtl(5, L5, level="L1GS", category="T2"))["tier"] == 2
    assert ll.describe_mtl(mtl(5, L5, level="L1GT", category="T1"))["tier"] == 2      # not L1TP: FORCE's second tier
    assert [lf.tier_of(c, lv) for c, lv in (("T1", "L1TP"), ("T2", "L1TP"), ("RT", "L1GT"), ("T1", "L1GT"))] == [1, 2, 3, 2]


def test_a_collection_one_mtl_without_the_reflectance_factors_is_refused_with_the_reason():
    text = "\n".join(l for l in mtl(8, L8).splitlines() if "REFLECTANCE_" not in l)
    with pytest.raises(ValueError, match="REFLECTANCE_MULT_BAND_n"):
        ll.describe_mtl(text)


def test_an_mss_mission_or_a_missing_tag_is_an_error():
    with pytest.raises(ValueError, match="MSS"):
        ll.describe_mtl(mtl(8, L8).replace('"LANDSAT_8"', '"LANDSAT_3"'))
    with pytest.raises(ValueError, match="WRS_PATH"):
        ll.describe_mtl(mtl(8, L8).replace("WRS_PATH", "WRS_PATH_X"))


def test_read_landsat_l1_reads_the_folder_and_checks_the_tier_and_the_files(tmp_path):
    write_product(tmp_path / L8, 8, L8)
    s = zeit.read_landsat_l1(tmp_path / L8)
    assert s.desc["sensor"] == "LND08" and s.tier == 1 and len(s.bands) == 9
    dn = s.read_dn()
    assert dn.shape == (9, 3, 4) and dn.dtype == np.uint16 and dn[2, 0, 0] == 22000
    write_product(tmp_path / "t2", 8, L8, category="T2")
    assert zeit.read_landsat_l1(tmp_path / "t2").tier == 2
    assert zeit.read_landsat_l1(tmp_path / "t2", max_tier=2).tier == 2
    with pytest.raises(ValueError, match="tier of the product is 2"):
        zeit.read_landsat_l1(tmp_path / "t2", max_tier=1)
    (tmp_path / L8 / f"{L8}_B5.TIF").unlink()
    with pytest.raises(ValueError, match="B5.TIF"):
        zeit.read_landsat_l1(tmp_path / L8)
    with pytest.raises(ValueError, match="no \\*MTL"):
        zeit.read_landsat_l1(tmp_path)


# --- DN to TOA reflectance and brightness temperature ------------------------------------------------------------------------


def hand_toa(desc, dn, band, cos):
    b = desc["bands"][band]
    return (float(b["radd"]) + float(b["rmul"]) * dn) / cos * 10000.0


def hand_bt(desc, dn):
    b = desc["bands"][-1]
    rad = (float(b["lmax"]) - float(b["lmin"])) / (float(b["qmax"]) - float(b["qmin"])) * (dn - float(b["qmin"])) + float(b["lmin"])
    return float(b["k2"]) / math.log(float(b["k1"]) / rad + 1.0) * 100.0


def far_from_integer(x):
    return abs(x - round(x)) > 1e-2


def test_dn_to_toa_is_the_formula_of_force_cut_towards_zero():
    d = ll.describe_mtl(mtl(8, L8))
    cos = math.sin(math.radians(SUN_ELEVATION))
    dns = np.array([[20011, 12345, 25034]], dtype=np.uint16)
    dn = np.stack([np.broadcast_to(dns + 1000 * i, (2, 3)) for i in range(9)]).astype(np.uint16)
    toa, off = ll.dn_to_toa(dn, d)
    assert toa.dtype == np.int16 and toa.shape == (9, 2, 3) and not off.any()
    for band in range(8):
        for j in range(3):
            x = hand_toa(d, float(dn[band, 0, j]), band, cos)
            assert far_from_integer(x) and x > 0
            assert toa[band, 0, j] == int(x), (band, j, x)
    for j in range(3):
        x = hand_bt(d, float(dn[8, 0, j]))
        assert far_from_integer(x)
        assert toa[8, 0, j] == int(x)
    assert 25000 < toa[8, 0, 0] < 40000            # kelvin x 100, a plausible temperature


def test_dn_to_toa_uses_the_cosine_of_the_zenith_given_per_pixel():
    d = ll.describe_mtl(mtl(8, L8))
    dn = np.full((9, 2, 2), 29876, dtype=np.uint16)
    cos = np.array([[0.5, 0.6], [0.7, 0.8]])
    toa, _ = ll.dn_to_toa(dn, d, cos)
    for i in range(2):
        for j in range(2):
            x = hand_toa(d, 29876.0, 3, cos[i, j])
            assert far_from_integer(x) and toa[3, i, j] == int(x)


def test_void_pixels_saturated_pixels_and_non_positive_reflectance_follow_force():
    d = ll.describe_mtl(mtl(8, L8))
    dn = np.full((9, 1, 5), 30000, dtype=np.uint16)
    dn[2, 0, 0] = 0                        # void in a band: no data in all bands
    dn[5, 0, 1] = 0                        # a void cirrus is not a void pixel
    dn[3, 0, 2] = 65535                    # saturated: flagged, but converted
    dn[8, 0, 3] = 0                        # a void thermal band is no data too
    dn[4, 0, 4] = 100                      # reflectance under zero: no data from that band on
    off, sat = ll.bounds(dn, d)
    assert off.tolist() == [[True, False, False, True, False]] and sat.tolist() == [[False, False, True, False, False]]
    toa, off = ll.dn_to_toa(dn, d)
    assert (toa[:, 0, 0] == ll.NODATA).all() and (toa[:, 0, 3] == ll.NODATA).all()
    assert toa[5, 0, 1] == 0 and (toa[[0, 1, 2, 3, 4, 6, 7], 0, 1] > 0).all()
    assert toa[3, 0, 2] > 0
    assert toa[4, 0, 4] == ll.NODATA and toa[3, 0, 4] > 0       # the bands before it keep their value
    assert (toa[5:, 0, 4] == ll.NODATA).all() and off[0, 4] and not off[0, 1]


def test_the_cirrus_band_takes_zero_where_its_reflectance_is_not_positive():
    d = ll.describe_mtl(mtl(8, L8))
    dn = np.full((9, 1, 1), 30000, dtype=np.uint16)
    dn[5] = 1
    toa, off = ll.dn_to_toa(dn, d)
    assert toa[5, 0, 0] == 0 and not off[0, 0] and toa[6, 0, 0] > 0


def test_the_brightness_temperature_is_capped_and_a_zero_filled_one_is_an_error():
    d = ll.describe_mtl(mtl(8, L8))
    dn = np.full((9, 1, 2), 30000, dtype=np.uint16)
    dn[8, 0, 1] = 65534                    # a hot pixel: capped at 32767
    toa, _ = ll.dn_to_toa(dn, d)
    assert 0 < toa[8, 0, 1] <= 32767
    dn[8] = 0
    with pytest.raises(ValueError, match="zero-filled temperature"):
        ll.dn_to_toa(dn, d)


def test_tm_bt_and_toa_use_the_8_bit_calibration():
    d = ll.describe_mtl(mtl(5, L5))
    dn = np.stack([np.full((1, 2), 200 + 5 * i if i < 6 else 150, dtype=np.uint8) for i in range(7)])
    toa, _ = ll.dn_to_toa(dn, d)
    cos = math.sin(math.radians(SUN_ELEVATION))
    x = hand_toa(d, 200.0, 0, cos)
    assert toa[0, 0, 0] == int(x)
    assert toa[6, 0, 0] == int(hand_bt(d, 150.0))


def test_scene_to_toa_reads_the_files_and_the_sun_of_the_mtl(tmp_path):
    write_product(tmp_path / L8, 8, L8)
    s = zeit.read_landsat_l1(tmp_path / L8)
    toa, off = s.to_toa()
    want, _ = ll.dn_to_toa(s.read_dn(), s.desc)
    assert (toa == want).all() and toa.shape == (9, 3, 4) and not off.any()
    with pytest.raises(ValueError, match="dn must be"):
        s.to_toa(np.zeros((3, 3, 4), dtype=np.uint16))


# --- find_landsat_l1 ----------------------------------------------------------------------------------------------------------------


def stac_item(name, category="T1", correction="L1TP", cloud=10.0, when="2023-07-25T13:14:29.880224Z", sun=43.2):
    s3 = lf._S3_ROOT + lf.s3_prefix(name)
    assets = {}
    for i, suffix in enumerate(("B1.TIF", "B2.TIF", "MTL.txt", "MTL.json")):
        fname = f"{name}_{suffix}"
        assets[f"a{i}"] = types.SimpleNamespace(extra_fields={
            "alternate": {"s3": {"href": s3 + fname, "storage:requester_pays": True}},
            "file:checksum": "1340" + hashlib.sha512(fname.encode()).hexdigest()})
    assets["thumb"] = types.SimpleNamespace(extra_fields={})
    props = {"landsat:collection_category": category, "landsat:correction": correction, "eo:cloud_cover": cloud,
             "landsat:cloud_cover_land": cloud, "view:sun_elevation": sun}
    return types.SimpleNamespace(id=name, properties=props, assets=assets,
                                 datetime=datetime.datetime.fromisoformat(when.replace("Z", "+00:00")))


class FakeSearch:
    def __init__(self, items, calls):
        self._items, self._calls = items, calls

    def search(self, **kw):
        self._calls.append(kw)
        return types.SimpleNamespace(items=lambda: iter(self._items))


@pytest.fixture
def stac(monkeypatch):
    calls, items = [], []
    monkeypatch.setattr(_s2fetch, "_stac_client", lambda url: calls.append(url) or FakeSearch(items, calls))
    return calls, items


def test_find_builds_the_search_and_returns_a_table(stac):
    calls, items = stac
    items += [stac_item(L8, when="2023-07-25T13:14:29Z"), stac_item("LC09_L1TP_221071_20230802_20230803_02_T1", cloud=3.0,
                                                                      when="2023-08-02T13:14:26Z")]
    df = zeit.find_landsat_l1("221071", start="2023-07-01", end="2023-08-31", max_cloud=30, sensors=["LC08", "LND09"], tier=2)
    assert calls[0] == "https://landsatlook.usgs.gov/stac-server"
    kw = calls[1]
    assert kw["collections"] == ["landsat-c2l1"] and kw["datetime"] == "2023-07-01T00:00:00Z/2023-08-31T23:59:59Z"
    assert kw["query"] == {"landsat:wrs_path": {"eq": "221"}, "landsat:wrs_row": {"eq": "071"},
                           "platform": {"in": ["LANDSAT_8", "LANDSAT_9"]},
                           "landsat:collection_category": {"in": ["T1", "T2"]}, "eo:cloud_cover": {"lte": 30.0}}
    assert "bbox" not in kw
    assert list(df.columns) == ["product", "datetime", "sensor", "wrs", "path", "row", "tier", "category", "correction",
                                "cloud_cover", "cloud_cover_land", "sun_elevation", "s3", "files"]
    assert df["product"].tolist() == [L8, "LC09_L1TP_221071_20230802_20230803_02_T1"]
    r = df.iloc[0]
    assert (r.sensor, r.wrs, r.path, r.row, r.tier, r.category, r.correction) == ("LND08", "221071", 221, 71, 1, "T1", "L1TP")
    assert str(r.datetime) == "2023-07-25 13:14:29+00:00" and r.sun_elevation == 43.2
    assert r.s3 == f"s3://usgs-landsat/collection02/level-1/standard/oli-tirs/2023/221/071/{L8}/"
    assert set(r.files) == {f"{L8}_B1.TIF", f"{L8}_B2.TIF", f"{L8}_MTL.txt", f"{L8}_MTL.json"}      # the asset without S3 is out
    f = r.files[f"{L8}_B1.TIF"]
    assert f["href"] == r.s3 + f"{L8}_B1.TIF" and f["sha512"] == hashlib.sha512(f"{L8}_B1.TIF".encode()).hexdigest()


def test_find_takes_wrs_as_a_pair_or_a_box_and_defaults_to_tier_one_and_all_sensors(stac):
    calls, items = stac
    zeit.find_landsat_l1(wrs=(193, 23))
    q = calls[1]["query"]
    assert (q["landsat:wrs_path"], q["landsat:wrs_row"]) == ({"eq": "193"}, {"eq": "023"})
    assert q["platform"] == {"in": ["LANDSAT_4", "LANDSAT_5", "LANDSAT_7", "LANDSAT_8", "LANDSAT_9"]}
    assert q["landsat:collection_category"] == {"in": ["T1"]} and "eo:cloud_cover" not in q and "datetime" not in calls[1]
    zeit.find_landsat_l1(bbox=(-47.5, -15.8, -47.4, -15.7), tier=3, limit=5)
    assert calls[3]["bbox"] == [-47.5, -15.8, -47.4, -15.7] and calls[3]["limit"] == 5
    assert calls[3]["query"]["landsat:collection_category"] == {"in": ["T1", "T2", "RT"]} and "landsat:wrs_path" not in calls[3]["query"]


def test_find_keeps_only_the_tier_asked_even_if_the_server_sends_more(stac):
    calls, items = stac
    items += [stac_item(L8),
              stac_item("LT05_L1GS_221071_20110419_20200822_02_T2", category="T2", correction="L1GS", when="2011-04-19T12:00:00Z"),
              stac_item("LC08_L1GT_221071_20230101_20230102_02_RT", category="RT", correction="L1GT", when="2023-01-01T12:00:00Z")]
    assert zeit.find_landsat_l1("221071", tier=1)["product"].tolist() == [L8]
    df = zeit.find_landsat_l1("221071", tier=2)
    assert df["tier"].tolist() == [2, 1] and df["category"].tolist() == ["T2", "T1"]
    assert len(zeit.find_landsat_l1("221071", tier=3)) == 3


def test_find_limit_keeps_the_most_recent_and_the_other_sensors_are_dropped(stac):
    calls, items = stac
    items += [stac_item(f"LC08_L1TP_221071_2023{m:02d}01_2023{m:02d}02_02_T1", when=f"2023-{m:02d}-01T12:00:00Z") for m in (9, 8, 7)]
    items.append(stac_item("LE07_L1TP_221071_20230601_20230602_02_T1", when="2023-06-01T12:00:00Z"))
    df = zeit.find_landsat_l1("221071", sensors=["LC08"], limit=2)
    assert calls[1]["sortby"] == "-properties.datetime"
    assert df["datetime"].dt.month.tolist() == [8, 9]            # sorted by date
    assert len(zeit.find_landsat_l1("221071", sensors=["LC08"])) == 3        # the LE07 is not of the sensors asked


def test_find_without_results_gives_an_empty_table_and_bad_arguments_fail_before_any_request(stac):
    calls, _ = stac
    df = zeit.find_landsat_l1("221071")
    assert len(df) == 0 and "product" in df.columns
    n = len(calls)
    for kw, msg in ((dict(), "wrs= .* or bbox="), (dict(wrs="22107"), "not a WRS-2"), (dict(wrs=(0, 5)), "outside"),
                    (dict(wrs="221071", tier=4), "tier must be"), (dict(wrs="221071", sensors=["LM01"]), "unknown Landsat sensor"),
                    (dict(wrs="221071", limit=0), "limit"), (dict(bbox=(1, 1, 0, 0)), "bbox"), (dict(wrs=(1, 2, 3)), "path, row")):
        with pytest.raises(ValueError, match=msg):
            zeit.find_landsat_l1(**kw)
    assert len(calls) == n


def test_sensor_names_of_the_product_of_force_and_of_the_platform_are_the_same():
    assert {lf.sensor_code(s) for s in ("LC08", "lc08", "LND08", "Landsat 8", "LANDSAT_8", "landsat-8")} == {"LC08"}
    assert [lf.sensor_code(s) for s in ("LT04", "LND05", "LE07", "LND09")] == ["LT04", "LT05", "LE07", "LC09"]


# --- download_landsat_l1 -------------------------------------------------------------------------------------------------------------


KEY = "AKIAIOSFODNN7EXAMPLE"
SECRET = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"


@pytest.fixture
def aws(monkeypatch, tmp_path):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", KEY)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SECRET)
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    monkeypatch.setattr(_s2fetch, "_sleep", lambda s: None)


class Response:
    def __init__(self, status=200, content=b"", length=None):
        self.status_code, self.content = status, content
        self.headers = {} if length is False else {"Content-Length": str(len(content) if length is None else length)}

    def iter_content(self, n):
        for i in range(0, len(self.content), 7):
            yield self.content[i:i + 7]

    def close(self):
        pass


class FakeS3:
    """Replaces ``_send_s3``: the objects of the bucket by key, the requests seen, and failures to play in order."""

    def __init__(self, monkeypatch, objects):
        self.objects, self.requests, self.failures = objects, [], {}
        monkeypatch.setattr(lf, "_send_s3", self.send)

    def send(self, url, headers):
        key = url.split(".amazonaws.com/", 1)[1]
        self.requests.append((url, dict(headers)))
        queue = self.failures.get(key)
        if queue:
            return queue.pop(0)
        if key not in self.objects:
            return Response(404)
        return Response(200, self.objects[key])


def bucket(name):
    prefix = lf.s3_prefix(name)
    return {prefix + f: (f"data of {f}").encode() * 20 for f in lf.wanted_files(name, None) + [f"{name}_ANG.txt", f"{name}_QA_PIXEL.TIF"]}


def test_wanted_files_are_the_mtl_and_what_force_reads_by_sensor():
    assert lf.wanted_files(L8) == [f"{L8}_MTL.txt"] + [f"{L8}_B{b}.TIF" for b in (1, 2, 3, 4, 5, 9, 6, 7, 10)]
    assert lf.wanted_files(L7) == [f"{L7}_MTL.txt"] + [f"{L7}_{b}.TIF" for b in ("B1", "B2", "B3", "B4", "B5", "B7", "B6_VCID_1")]
    assert lf.wanted_files(L5) == [f"{L5}_MTL.txt"] + [f"{L5}_B{b}.TIF" for b in (1, 2, 3, 4, 5, 7, 6)]
    assert lf.wanted_files(L8, ["b4", "QA_PIXEL", "ANG", "B4.TIF", "MTL"]) == [f"{L8}_MTL.txt", f"{L8}_B4.TIF", f"{L8}_QA_PIXEL.TIF", f"{L8}_ANG.txt"]


def test_the_bucket_layout_is_built_from_the_name():
    assert lf.s3_prefix(L8) == f"collection02/level-1/standard/oli-tirs/2023/221/071/{L8}/"
    assert lf.s3_prefix(L7) == f"collection02/level-1/standard/etm/2023/221/071/{L7}/"
    assert lf.s3_prefix(L5) == f"collection02/level-1/standard/tm/2011/221/071/{L5}/"
    assert lf.product_name(f"C:\\data\\{L8}\\") == L8 and lf.product_name(f"/x/{L8}") == L8
    for bad in ("LC08_L2SP_221071_20230725_20230803_02_T1", "S2B_MSIL1C_20230728T132239_N0509_R038_T23LKC_20230728T150149.SAFE",
                "LM01_L1TP_221071_19750725_20200803_02_T2"):
        with pytest.raises(ValueError, match="not the name of a Landsat"):
            lf.product_name(bad)


def test_download_without_requester_pays_says_who_pays_and_asks_for_credentials(tmp_path, aws, monkeypatch):
    s3 = FakeS3(monkeypatch, bucket(L8))
    with pytest.raises(ValueError, match=r"requester pays.*charged.*requester_pays=True.*AWS_ACCESS_KEY_ID"):
        zeit.download_landsat_l1(L8, tmp_path)
    assert s3.requests == [] and not (tmp_path / L8).exists()


def test_download_without_credentials_is_a_short_error_before_any_request(tmp_path, monkeypatch):
    for v in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE", "AWS_DEFAULT_PROFILE"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "none"))
    s3 = FakeS3(monkeypatch, bucket(L8))
    with pytest.raises(RuntimeError, match=r"no AWS credentials found.*AWS_ACCESS_KEY_ID"):
        zeit.download_landsat_l1(L8, tmp_path / "out", requester_pays=True)
    assert s3.requests == []


def test_credentials_come_from_the_environment_then_the_credentials_file(tmp_path, monkeypatch):
    for v in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE", "AWS_DEFAULT_PROFILE"):
        monkeypatch.delenv(v, raising=False)
    f = tmp_path / "credentials"
    f.write_text("[default]\naws_access_key_id = AAA\naws_secret_access_key = sss\n\n[work]\naws_access_key_id=BBB\n"
                 "aws_secret_access_key=ttt\naws_session_token=zzz\n")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(f))
    assert lf._aws_credentials() == dict(key="AAA", secret="sss", token=None)
    monkeypatch.setenv("AWS_PROFILE", "work")
    assert lf._aws_credentials() == dict(key="BBB", secret="ttt", token="zzz")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ENV")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "envsecret")
    assert lf._aws_credentials() == dict(key="ENV", secret="envsecret", token=None)


def test_the_signature_is_aws_version_4_with_the_requester_header():
    now = datetime.datetime(2024, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)
    key = f"collection02/level-1/standard/oli-tirs/2023/221/071/{L8}/{L8}_MTL.txt"
    h = lf.sign_request(dict(key=KEY, secret=SECRET, token="tok"), key, now)
    empty = hashlib.sha256(b"").hexdigest()
    assert h["x-amz-request-payer"] == "requester" and h["x-amz-date"] == "20240102T030405Z" and h["x-amz-content-sha256"] == empty
    assert h["x-amz-security-token"] == "tok" and "host" not in h
    signed = "host;x-amz-content-sha256;x-amz-date;x-amz-request-payer;x-amz-security-token"
    canonical = "\n".join(["GET", "/" + key, "", f"host:{lf._HOST}\nx-amz-content-sha256:{empty}\nx-amz-date:20240102T030405Z\n"
                           "x-amz-request-payer:requester\nx-amz-security-token:tok\n", signed, empty])
    to_sign = "\n".join(["AWS4-HMAC-SHA256", "20240102T030405Z", "20240102/us-west-2/s3/aws4_request",
                         hashlib.sha256(canonical.encode()).hexdigest()])
    k = ("AWS4" + SECRET).encode()
    for part in ("20240102", "us-west-2", "s3", "aws4_request"):
        k = hmac.new(k, part.encode(), hashlib.sha256).digest()
    sig = hmac.new(k, to_sign.encode(), hashlib.sha256).hexdigest()
    assert h["Authorization"] == (f"AWS4-HMAC-SHA256 Credential={KEY}/20240102/us-west-2/s3/aws4_request, "
                                  f"SignedHeaders={signed}, Signature={sig}")
    assert "x-amz-security-token" not in lf.sign_request(dict(key=KEY, secret=SECRET, token=None), key, now)


def test_download_by_name_writes_the_layout_of_the_usgs_package_and_the_reader_reads_it(tmp_path, aws, monkeypatch):
    lid, objs = 8, bucket(L8)
    desc = ll.describe_mtl(mtl(lid, L8))
    prefix = lf.s3_prefix(L8)
    objs[prefix + f"{L8}_MTL.txt"] = mtl(lid, L8).encode()
    s3 = FakeS3(monkeypatch, objs)
    # tiny real TIFs in place of the fake bytes, so that the reader can open what was downloaded
    write_product(tmp_path / "src", lid, L8)
    for b in desc["bands"]:
        objs[prefix + b["file"]] = (tmp_path / "src" / b["file"]).read_bytes()
    path = zeit.download_landsat_l1(L8, tmp_path / "out", requester_pays=True)
    assert path == tmp_path / "out" / L8
    assert sorted(p.name for p in path.iterdir()) == sorted(lf.wanted_files(L8))            # no .part left, no ANG or QA
    assert len(s3.requests) == 10
    url, h = s3.requests[0]
    assert url.startswith(f"https://usgs-landsat.s3.us-west-2.amazonaws.com/{prefix}") and h["x-amz-request-payer"] == "requester"
    assert h["Authorization"].startswith(f"AWS4-HMAC-SHA256 Credential={KEY}/")
    assert zeit.read_landsat_l1(path).read_dn().shape == (9, 3, 4)
    before = len(s3.requests)
    assert zeit.download_landsat_l1(L8, tmp_path / "out", requester_pays=True) == path        # all there: nothing asked
    assert len(s3.requests) == before


def test_download_of_a_row_checks_the_sha512_takes_extra_bands_and_a_table_gives_the_list(tmp_path, aws, monkeypatch):
    objs = bucket(L8)
    s3 = FakeS3(monkeypatch, objs)
    prefix = lf.s3_prefix(L8)
    files = {f"{L8}_{x}": dict(href=lf._S3_ROOT + prefix + f"{L8}_{x}", sha512=hashlib.sha512(objs[prefix + f"{L8}_{x}"]).hexdigest())
             for x in ("MTL.txt", "B1.TIF", "B4.TIF", "QA_PIXEL.TIF")}
    import pandas as pd
    df = pd.DataFrame([dict(product=L8, files=files)])
    out = zeit.download_landsat_l1(df, tmp_path, requester_pays=True, bands=["B1", "B4", "QA_PIXEL"], n_jobs=2)
    assert out == [tmp_path / L8] and sorted(p.name for p in out[0].iterdir()) == sorted(files)
    assert len(s3.requests) == 4
    row = df.iloc[0]
    # one file damaged on disk: only it is downloaded again
    (out[0] / f"{L8}_B4.TIF").write_bytes(b"damaged")
    zeit.download_landsat_l1(row, tmp_path, requester_pays=True, bands=["B1", "B4", "QA_PIXEL"])
    assert len(s3.requests) == 5 and s3.requests[-1][0].endswith(f"{L8}_B4.TIF")
    assert (out[0] / f"{L8}_B4.TIF").read_bytes() == objs[prefix + f"{L8}_B4.TIF"]


def test_a_wrong_sha512_or_a_short_body_is_asked_again_then_an_error_and_no_part_is_left(tmp_path, aws, monkeypatch):
    objs = bucket(L8)
    s3 = FakeS3(monkeypatch, objs)
    prefix = lf.s3_prefix(L8)
    good = objs[prefix + f"{L8}_B1.TIF"]
    sha = hashlib.sha512(good).hexdigest()
    row = {"product": L8, "files": {f"{L8}_B1.TIF": dict(href=lf._S3_ROOT + prefix + f"{L8}_B1.TIF", sha512=sha)}}
    import pandas as pd
    row = pd.Series(row)
    s3.failures[prefix + f"{L8}_B1.TIF"] = [Response(200, b"wrong" * 30), Response(200, good, length=len(good) + 5), Response(503), Response(200, good)]
    path = zeit.download_landsat_l1(row, tmp_path, requester_pays=True, bands=["B1"])
    assert (path / f"{L8}_B1.TIF").read_bytes() == good
    assert sorted(p.name for p in path.iterdir()) == sorted([f"{L8}_B1.TIF", f"{L8}_MTL.txt"]) and len(s3.requests) == 5
    s3.failures[prefix + f"{L8}_B2.TIF"] = [Response(200, b"x" * 10)] * 5
    row = pd.Series({"product": L8, "files": {f"{L8}_B2.TIF": dict(href=lf._S3_ROOT + prefix + f"{L8}_B2.TIF", sha512="0" * 128)}})
    with pytest.raises(_s2fetch.ChecksumError, match="SHA-512"):
        zeit.download_landsat_l1(row, tmp_path, requester_pays=True, bands=["B2"])
    assert not list((tmp_path / L8).glob("*.part")) and not (tmp_path / L8 / f"{L8}_B2.TIF").exists()


def test_access_denied_and_missing_files_have_clear_errors(tmp_path, aws, monkeypatch):
    s3 = FakeS3(monkeypatch, {})
    with pytest.raises(FileNotFoundError, match="not in the bucket usgs-landsat"):
        zeit.download_landsat_l1(L8, tmp_path / "a", requester_pays=True, n_jobs=1)
    objs = bucket(L8)
    s3 = FakeS3(monkeypatch, objs)
    s3.failures[lf.s3_prefix(L8) + f"{L8}_MTL.txt"] = [Response(403)]
    with pytest.raises(PermissionError, match="credentials.*requester pays"):
        zeit.download_landsat_l1(L8, tmp_path / "b", requester_pays=True, n_jobs=1)
    with pytest.raises(ValueError, match="n_jobs"):
        zeit.download_landsat_l1(L8, tmp_path / "c", requester_pays=True, n_jobs=0)
    with pytest.raises(ValueError, match="not the name of a Landsat"):
        zeit.download_landsat_l1("LC08_nothing", tmp_path / "d", requester_pays=True)


def test_the_default_destination_is_the_landsat_l1_cache(tmp_path, aws, monkeypatch):
    monkeypatch.setenv("ZEIT_CACHE_DIR", str(tmp_path / "cache"))
    FakeS3(monkeypatch, bucket(L8))
    assert zeit.download_landsat_l1(L8, requester_pays=True) == tmp_path / "cache" / "landsat-l1" / L8


# --- the open STAC, for real -----------------------------------------------------------------------------------------------------


@pytest.mark.skipif(not os.environ.get("ZEIT_TEST_NETWORK"), reason="set ZEIT_TEST_NETWORK=1 to ask the real STAC of LandsatLook")
def test_find_asks_the_real_stac_of_landsatlook():
    df = zeit.find_landsat_l1("221071", start="2023-07-01", end="2023-08-15", tier=1, sensors=["LC08", "LC09", "LE07"])
    assert len(df) >= 5
    assert (df["wrs"] == "221071").all() and (df["tier"] == 1).all() and df["sensor"].isin(["LND08", "LND09", "LND07"]).all()
    assert L8 in df["product"].tolist()
    r = df[df["product"] == L8].iloc[0]
    assert r.s3 == f"s3://usgs-landsat/collection02/level-1/standard/oli-tirs/2023/221/071/{L8}/"
    f = r.files[f"{L8}_B1.TIF"]
    assert f["href"] == r.s3 + f"{L8}_B1.TIF" and len(f["sha512"]) == 128
    assert f"{L8}_MTL.txt" in r.files
    few = zeit.find_landsat_l1("221071", start="2023-01-01", end="2023-12-31", limit=3)
    assert len(few) == 3
