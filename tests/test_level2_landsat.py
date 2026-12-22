"""``zeit.level2`` on a Landsat Level 1 folder (zeit._level2_landsat), on small synthetic scenes written to disk: the reading,
the geography, the DEM, the water vapour, Zeit's Fmask and the Dataset. The correction itself is zeit._core.l2scene, compared
with FORCE's force-l2ps by benchmarks/vs_originals/force_l2ps_landsat.py."""
import math

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform
from test_landsat_l1_core import mtl as core_mtl

import zeit
from zeit import _core, _level2_landsat, _level2_series, _s2fetch, cli
from zeit import _landsat_l1 as ll

NX, NY = 240, 220
SUN_ELEVATION, SUN_AZIMUTH = 45.0, 150.0
CLOUD = (slice(90, 130), slice(100, 140))
BOA = ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"]
# TOA reflectance of the ground and of the cloud, and the temperatures in kelvin
GROUND = {"ULTRABLUE": 0.11, "BLUE": 0.09, "GREEN": 0.08, "RED": 0.06, "NIR": 0.30, "CIRRUS": 0.002, "SWIR1": 0.18, "SWIR2": 0.09,
          "TEMP": 296.0}
WHITE = {"ULTRABLUE": 0.55, "BLUE": 0.55, "GREEN": 0.54, "RED": 0.56, "NIR": 0.60, "CIRRUS": 0.03, "SWIR1": 0.40, "SWIR2": 0.30,
         "TEMP": 262.0}


def mtl_text(lid, category="T1", uly=5800000.0, ulx=400000.0, zone=33, time="09:43:40"):
    """The MTL of the core's tests with what the Python reader and the Fmask also need: the sun, UTM and the corner."""
    text = core_mtl(lid, category=category, nx=NX, ny=NY)[0].decode()
    text = text.replace("    WRS_PATH", f"    SUN_ELEVATION = {SUN_ELEVATION}\n    SUN_AZIMUTH = {SUN_AZIMUTH}\n    WRS_PATH")
    text = text.replace("CORNER_UL_PROJECTION_X_PRODUCT = 185700.000", f"CORNER_UL_PROJECTION_X_PRODUCT = {ulx:.3f}")
    text = text.replace("CORNER_UL_PROJECTION_Y_PRODUCT = 6010200.000", f"CORNER_UL_PROJECTION_Y_PRODUCT = {uly:.3f}")
    text = text.replace("09:43:40", time)  # UTC: the core computes the sun from the place and the time
    return text.replace("    GRID_CELL_SIZE_REFLECTIVE", f'    MAP_PROJECTION = "UTM"\n    UTM_ZONE = {zone}\n    GRID_CELL_SIZE_REFLECTIVE')


def digital_numbers(desc, where=CLOUD, shadow=None, rough=0.15):
    """The DNs of the ground with a bright cold square (``where``), from the calibration of the MTL; ``shadow`` is a darker
    square and ``rough`` the size of the waves of the ground."""
    rng = np.random.default_rng(3)
    i, j = np.mgrid[0:NY, 0:NX]
    texture = 1 + rough * np.sin(i / 7.0) * np.cos(j / 11.0) + 0.04 * rng.standard_normal((NY, NX))
    cloud = np.zeros((NY, NX), bool)
    cloud[where] = True
    dark = np.ones((NY, NX))
    if shadow is not None:
        dark[shadow] = 0.4
    cz = math.sin(math.radians(SUN_ELEVATION))
    top = desc["saturation"]
    out = []
    for b in desc["bands"]:
        v = np.where(cloud, WHITE[b["name"]], GROUND[b["name"]])
        if b["thermal"]:
            v = v + 2.0 * (texture - 1)
            radiance = float(b["k1"]) / (np.exp(float(b["k2"]) / v) - 1)
            d = (radiance - b["lmin"]) / (b["lmax"] - b["lmin"]) * (b["qmax"] - b["qmin"]) + b["qmin"]
        else:
            d = (v * dark * texture * cz - b["radd"]) / b["rmul"]
        out.append(np.clip(np.rint(d), 1, top - 1))
    dn = np.stack(out).astype(np.uint16)
    dn[:, :, :6] = 0  # no data at the edge of the swath
    return dn


def write_tif(path, a, epsg, uly, ulx=400000.0):
    with rasterio.open(path, "w", driver="GTiff", height=a.shape[0], width=a.shape[1], count=1, dtype=a.dtype, crs=f"EPSG:{epsg}",
                       transform=from_origin(ulx - 15, uly + 15, 30, 30)) as d:
        d.write(a, 1)


def make_scene(root, lid=8, category="T1", uly=5800000.0, zone=33, time="09:43:40", **ground):
    """A product folder and its DEM; the MTL is written after the bands, as GDAL deletes a neighbouring MTL on overwrite."""
    folder = root / f"scene{lid}"
    folder.mkdir(parents=True)
    text = mtl_text(lid, category=category, uly=uly, zone=zone, time=time)
    desc = ll.describe_mtl(text)
    dn = digital_numbers(desc, **ground)
    for k, b in enumerate(desc["bands"]):
        write_tif(folder / b["file"], dn[k].astype(np.uint16 if lid >= 8 else np.uint8), 32600 + zone, uly)
    i, j = np.mgrid[0:NY, 0:NX]
    dem = (300 + i + 0.5 * j).astype(np.float32)
    write_tif(root / "dem.tif", dem, 32600 + zone, uly)
    (folder / "scene_MTL.txt").write_text(text)
    return folder, root / "dem.tif", dn, dem


@pytest.fixture(scope="module")
def oli(tmp_path_factory):
    return make_scene(tmp_path_factory.mktemp("oli"), 8)


@pytest.fixture(scope="module")
def tm(tmp_path_factory):
    return make_scene(tmp_path_factory.mktemp("tm"), 5)


def direct(folder, dn, dem, flags, *, epsg=32633, wvp=2.0, **switches):
    """``run_landsat`` called by hand with what ``level2`` should hand it."""
    mtl = (folder / "scene_MTL.txt").read_bytes()
    desc = _core.l2scene.describe_landsat(mtl, str(folder), 1)
    ulx, uly, res, nx, ny = desc["geo_grid"]
    jj, ii = np.meshgrid(np.arange(nx), np.arange(ny))
    lon, lat = transform(f"EPSG:{epsg}", "EPSG:4326", (ulx + jj.ravel() * res).tolist(), (uly - ii.ravel() * res).tolist())

    def to_geo(x, y):
        a, b = transform(f"EPSG:{epsg}", "EPSG:4326", [x], [y])
        return a[0], b[0]

    params = {k: True for k in "domulti doenv doatmo dotopo dobrdf doaod odst ovzn ohot oaod owvp impulse".split()}
    params.update(dem_nodata=-32767, buffer_nodata=False, erase_cloud=False, wvp=wvp, n_jobs=4, **switches)
    return _core.l2scene.run_landsat(mtl, str(folder), 1, dn.ravel(), np.ascontiguousarray(flags, np.int16).ravel(),
                                     np.ascontiguousarray(dem, np.float32).ravel(), np.array(lon), np.array(lat), to_geo, params)


@pytest.mark.parametrize("name, lid, sensor, fmask_sensor", [("oli", 8, "LND08", "L_OLI_TIRS"), ("tm", 5, "LND05", "L_TM")])
def test_the_dataset_of_a_scene(request, name, lid, sensor, fmask_sensor):
    folder, dem, _, _ = request.getfixturevalue(name)
    ds = zeit.level2(folder, dem=dem, water_vapor=2.0, n_jobs=4)
    assert list(ds.band.values) == BOA and ds.boa.shape == (6, NY, NX) and ds.boa.dtype == np.int16
    assert set(ds.data_vars) == {"boa", "qai", "dst", "vzn", "hot", "aod", "wvp"}
    assert ds.rio.crs.to_epsg() == 32633 and ds.rio.transform()[:6] == (30.0, 0.0, 399985.0, 0.0, -30.0, 5800015.0)
    assert float(ds.x[0]) == 400000.0 and float(ds.y[0]) == 5800000.0
    assert ds.boa.rio.nodata == -9999
    a = ds.attrs
    assert a["sensor"] == sensor and "baseline" not in a and a["wrs"] == "190023" and a["tier"] == 1
    assert a["datetime"] == "2026-08-09T09:43:40Z" and a["water_vapor_source"] == "constant"
    assert a["water_vapor_cm"] == pytest.approx(2.0) and a["fmask_sensor"] == fmask_sensor
    assert a["fmask_sun_zenith"] == 90 - SUN_ELEVATION and a["fmask_sun_azimuth"] == SUN_AZIMUTH and a["fmask_dem"] is True
    assert "Landsat" in a["provenance"] and "product" in a
    off = ds.qai.values & 1
    assert off[:, :6].all() and not off[20:-20, 20:-20].any()
    assert (ds.boa.values[:, off == 0] > -9999).mean() > 0.99


@pytest.mark.parametrize("name", ["oli", "tm"])
def test_with_flags_it_is_exactly_the_core(request, name):
    folder, dem_file, dn, dem = request.getfixturevalue(name)
    flags = np.zeros((NY, NX), np.int16)
    flags[CLOUD] = 2 << 1
    flags[20:30, 20:30] = 1 << 3
    ds = zeit.level2(folder, dem=dem_file, water_vapor=2.0, flags=flags, n_jobs=4)
    r = direct(folder, dn, dem, flags)
    np.testing.assert_array_equal(ds.boa.values.ravel(), r["boa"])
    for k in ("qai", "dst", "vzn", "hot", "aod", "wvp"):
        np.testing.assert_array_equal(ds[k].values.ravel(), r[k], err_msg=k)
    assert not any(k.startswith("fmask_") for k in ds.attrs)


def test_aod_green_is_the_green_band_of_tm(tm):
    folder, dem_file, dn, dem = tm
    flags = np.zeros((NY, NX), np.int16)
    ds = zeit.level2(folder, dem=dem_file, water_vapor=2.0, flags=flags, n_jobs=4)
    r = direct(folder, dn, dem, flags)
    assert r["aod_scene"][1] != r["aod_scene"][2]  # green and red (place 2 is red on TM, green on OLI and Sentinel-2)
    assert ds.attrs["aod_green"] == r["aod_scene"][1]


@pytest.mark.parametrize("name, sensor, cirrus", [("oli", "L_OLI_TIRS", True), ("tm", "L_TM", False)])
def test_the_fmask_gets_the_brightness_temperature_and_finds_the_cold_cloud(request, monkeypatch, name, sensor, cirrus):
    folder, dem_file, _, _ = request.getfixturevalue(name)
    seen = {}
    real = _core.fmask_run.run_fmask

    def spy(*args, **kw):
        seen.update(args=args, kw=kw)
        return real(*args, **kw)

    monkeypatch.setattr(_core.fmask_run, "run_fmask", spy)
    ds = zeit.level2(folder, dem=dem_file, water_vapor=2.0, n_jobs=4)
    assert seen["kw"]["sensor"] == sensor
    bt = seen["kw"]["bt"].reshape(NY, NX)
    assert bt[110, 120] == pytest.approx((262.0 - 273.15) * 100, abs=200)  # degrees Celsius x 100
    assert bt[20, 20] == pytest.approx((296.0 - 273.15) * 100, abs=200)
    assert (bt[:, :6] == -9999).all() and (seen["args"][2].reshape(NY, NX)[:, :6] == -9999).all()
    assert (seen["args"][8].size > 0) == cirrus and seen["args"][12].size == seen["args"][13].size == 0
    assert seen["args"][2].reshape(NY, NX)[20, 20] == pytest.approx(900, abs=300)  # blue, reflectance x 10000
    cloud = (ds.qai.values >> 1) & 3
    assert (cloud[CLOUD] == 2).mean() > 0.9
    assert (cloud[20:60, 20:60] == 2).mean() < 0.05
    assert (cloud == 2).mean() == pytest.approx(1600 / (NY * NX), rel=0.3)


@pytest.mark.parametrize("lid", [8, 5])
def test_the_fmask_finds_the_shadow_the_sun_of_the_mtl_casts(tmp_path, lid):
    # a cloud 3700 m over the ground and the sun of the MTL (45 degrees high, azimuth 150): the shadow is 3700 / 30 = 123
    # pixels away to the azimuth 330, 107 rows up and 62 columns to the left
    cloud, shadow = (slice(165, 195), slice(140, 180)), (slice(58, 88), slice(78, 118))
    folder, dem, _, _ = make_scene(tmp_path, lid, where=cloud, shadow=shadow, rough=0.02)
    placed = np.zeros((NY, NX), bool)
    placed[shadow] = True
    grid = rasterio.open(dem)
    flat = tmp_path / "flat.tif"
    with rasterio.open(flat, "w", **grid.profile) as d:
        d.write(np.full((NY, NX), 500, np.float32), 1)
    grid.close()
    for name, kw in (("relief", dict(dem=dem)), ("no DEM", dict(topography=False)), ("flat", dict(dem=flat))):
        q = zeit.level2(folder, water_vapor=2.0, n_jobs=4, shadow_buffer=0, **kw).qai.values
        found = (q >> 3 & 1) > 0
        assert found[placed].mean() > 0.9, name
        assert found.sum() < 1.6 * placed.sum(), name  # the Fmask itself grows the shadow by 3 pixels


def test_the_saturated_visible_pixels_reach_the_fmask(tmp_path, monkeypatch):
    folder, _, _, _ = make_scene(tmp_path, 5)
    text = (folder / "scene_MTL.txt").read_text()
    blue = folder / ll.describe_mtl(text)["bands"][0]["file"]
    with rasterio.open(blue) as d:
        a = d.read(1)
    a[50, 60] = 255
    write_tif(blue, a, 32633, 5800000.0)
    (folder / "scene_MTL.txt").write_text(text)
    seen = {}
    real = _core.fmask_run.run_fmask

    def spy(*args, **kw):
        seen["satu"] = args[9].reshape(NY, NX).copy()
        return real(*args, **kw)

    monkeypatch.setattr(_core.fmask_run, "run_fmask", spy)
    zeit.level2(folder, water_vapor=2.0, topography=False, n_jobs=4)
    assert seen["satu"][50, 60] == 1 and seen["satu"].sum() == 1


def test_water_vapor_is_required_and_checked(oli, tmp_path):
    folder = oli[0]
    with pytest.raises(ValueError, match="no water vapour band.*WATER_VAPOR = NULL.*water_vapor=0"):
        zeit.level2(folder, topography=False)
    for bad in (-0.1, 15.5, np.nan, np.inf):
        with pytest.raises(ValueError, match="water_vapor must be from 0 to 15"):
            zeit.level2(folder, topography=False, water_vapor=bad)
    with pytest.raises(TypeError, match="water_vapor"):
        zeit.level2(folder, topography=False, water_vapor=True)
    with pytest.raises(ValueError, match="is not a folder"):
        zeit.level2(folder, topography=False, water_vapor=str(tmp_path / "nothing"))
    with pytest.raises(ValueError, match="no WVP_"):
        zeit.level2(folder, topography=False, water_vapor=tmp_path)
    ds = zeit.level2(folder, topography=False, water_vapor=0, fmask=False, n_jobs=4)
    assert ds.attrs["water_vapor_cm"] == 0.0


def test_the_wvp_tables_of_force(oli, tmp_path):
    folder = oli[0]
    lon, lat = transform("EPSG:32633", "EPSG:4326", [403600.0], [5796700.0])
    (tmp_path / "WVP_0000-08-00.txt").write_text(f"{lon[0]:.3f} {lat[0]:.3f} 1.5 MOD\n")
    (tmp_path / "WVP_2026-08-09.txt").write_text(f"{lon[0]:.3f} {lat[0]:.3f} 3.25 MOD\n")
    ds = zeit.level2(folder, topography=False, water_vapor=tmp_path, fmask=False, n_jobs=4)
    assert ds.attrs["water_vapor_cm"] == pytest.approx(3.25) and ds.attrs["water_vapor_source"] == str(tmp_path)


def test_merge_and_tier_are_errors(oli, tmp_path):
    with pytest.raises(ValueError, match="merge is for Sentinel-2"):
        zeit.level2(oli[0], topography=False, water_vapor=2.0, merge="improphe")
    with pytest.raises(ValueError, match="max_tier must be 1, 2 or 3"):
        zeit.level2(oli[0], topography=False, water_vapor=2.0, max_tier=4)
    folder = make_scene(tmp_path, 8, category="T2")[0]
    with pytest.raises(ValueError, match="above max_tier=1"):
        zeit.level2(folder, topography=False, water_vapor=2.0)
    with pytest.raises(ValueError, match="above max_tier=1"):
        zeit.level2(zeit.read_landsat_l1(folder), topography=False, water_vapor=2.0)
    ds = zeit.level2(zeit.read_landsat_l1(folder), topography=False, water_vapor=2.0, max_tier=2, fmask=False, n_jobs=4)
    assert ds.attrs["tier"] == 2
    with pytest.raises(ValueError, match="topography=True needs the DEM"):
        zeit.level2(folder, water_vapor=2.0)


def test_sentinel2_takes_no_water_vapor(tmp_path):
    with pytest.raises(ValueError, match="water_vapor is for Landsat only"):
        zeit.level2(tmp_path / "x.SAFE", topography=False, water_vapor=2.0)


def cirrus_scene(root, lid):
    """A scene with a strip of thin cirrus (TOA 0.015 in the cirrus band, which TM lacks) on rows 60 to 99, over the ring and
    the top of the cloud. A thicker one (0.03) the Fmask, which also reads the band, takes for cloud."""
    folder, dem, dn, _ = make_scene(root, lid)
    text = (folder / "scene_MTL.txt").read_text()
    desc = ll.describe_mtl(text)
    bands = [b["name"] for b in desc["bands"]]
    if "CIRRUS" in bands:
        k = bands.index("CIRRUS")
        b = desc["bands"][k]
        a = dn[k].copy()
        a[60:100, 6:] = np.rint((0.015 * math.sin(math.radians(SUN_ELEVATION)) - b["radd"]) / b["rmul"])
        write_tif(folder / b["file"], a, 32633, 5800000.0)
        (folder / "scene_MTL.txt").write_text(text)
    return folder, dem


def test_the_cirrus_band_sets_the_cloud_state_3_and_nothing_else(tmp_path):
    folder, dem = cirrus_scene(tmp_path, 8)
    kw = dict(dem=dem, water_vapor=2.0, n_jobs=4)
    ds = zeit.level2(folder, **kw)
    off = zeit.level2(folder, cirrus=False, **kw)
    q, p = ds.qai.values, off.qai.values
    state, before = (q >> 1) & 3, (p >> 1) & 3
    assert not (before == 3).any()
    # the strip, and the cloud square (0.03 in the cirrus band), where there was no cloud yet: the cloud and its ring win
    strip = np.zeros((NY, NX), bool)
    strip[60:100, 6:] = True
    strip[CLOUD] = True
    assert ((state == 3) == (strip & (before == 0) & (q & 1 == 0))).all()
    assert (state == 3).sum() > 5000 and (before[CLOUD] == 2).mean() > 0.9
    assert (before[strip] == 2).any() and (before[strip] == 1).any()
    np.testing.assert_array_equal(state[before > 0], before[before > 0])
    # off, shadow, snow, water, sun, illumination and slope; the aerosol and what the surface reflectance flags (bits 6 to 9)
    # follow the dark targets, which leave the cirrus out as they leave the cloud
    np.testing.assert_array_equal(q & ~(3 << 1 | 15 << 6), p & ~(3 << 1 | 15 << 6))
    assert ds.attrs["fmask_cirrus"] == pytest.approx((state == 3).sum() / (q & 1 == 0).sum())
    assert ds.attrs["fmask_cirrus_buffer_m"] == 0.0
    assert not {"fmask_cirrus", "fmask_cirrus_buffer_m"} & set(off.attrs)
    # the buffer: 3 pixels of 30 m around the strip
    wide = zeit.level2(folder, cirrus_buffer=90, **kw)
    w = (wide.qai.values >> 1) & 3
    assert w[58, 30] == 3 and w[102, 30] == 3 and state[58, 30] == 0 and state[102, 30] == 0 and wide.attrs["fmask_cirrus_buffer_m"] == 90.0


def test_no_cirrus_with_flags_without_the_fmask_or_on_tm(tmp_path):
    folder, dem = cirrus_scene(tmp_path, 8)
    kw = dict(dem=dem, water_vapor=2.0, n_jobs=4)
    for extra in (dict(flags=np.zeros((NY, NX), np.int16)), dict(fmask=False)):
        ds = zeit.level2(folder, cirrus_buffer=90.0, **extra, **kw)
        assert not ((ds.qai.values >> 1) & 3 == 3).any() and "fmask_cirrus" not in ds.attrs
    folder, dem = cirrus_scene(tmp_path / "tm", 5)
    ds = zeit.level2(folder, dem=dem, water_vapor=2.0, n_jobs=4)
    assert not ((ds.qai.values >> 1) & 3 == 3).any()
    assert "fmask_sensor" in ds.attrs and "fmask_cirrus" not in ds.attrs


def test_the_southern_hemisphere_has_a_northern_zone_and_negative_y(tmp_path):
    folder, dem_file, dn, dem = make_scene(tmp_path, 8, uly=-1700000.0, zone=23, time="13:14:29")
    scene = zeit.read_landsat_l1(folder)
    assert scene.desc["epsg"] == 32623 and scene.crs.to_epsg() == 32623
    desc = _level2_landsat._descriptor(scene, 1)
    lon, lat = _level2_landsat._geography(desc)
    assert (lat < -15).all() and (lat > -16).all() and (lon > -47).all() and (lon < -45).all()
    ds = zeit.level2(folder, dem=dem_file, water_vapor=2.0, n_jobs=4)
    assert ds.rio.crs.to_epsg() == 32623 and float(ds.y[0]) == -1700000.0
    on = (ds.qai.values & 1) == 0
    assert on.mean() > 0.9
    boa = ds.boa.values[:, on]
    assert ((boa > 0) & (boa < 10000)).mean() > 0.95


def test_the_files_must_be_on_the_grid_of_the_mtl(tmp_path):
    folder = make_scene(tmp_path, 8)[0]
    text = (folder / "scene_MTL.txt").read_text()
    red = folder / ll.describe_mtl(text)["bands"][3]["file"]
    write_tif(red, np.ones((NY, NX - 1), np.uint16), 32633, 5800000.0)
    (folder / "scene_MTL.txt").write_text(text)
    with pytest.raises(ValueError, match="the MTL says 220 x 240"):
        zeit.level2(folder, topography=False, water_vapor=2.0)
    write_tif(red, np.ones((NY, NX), np.uint16), 32633, 5800030.0)
    (folder / "scene_MTL.txt").write_text(text)
    with pytest.raises(ValueError, match="the transform of"):
        zeit.read_landsat_l1(folder)
    write_tif(red, np.ones((NY, NX), np.uint16), 32634, 5800000.0)
    (folder / "scene_MTL.txt").write_text(text)
    with pytest.raises(ValueError, match="different CRS"):
        zeit.read_landsat_l1(folder)


def test_the_reference_moves_the_scene(tmp_path):
    folder, dem_file, dn, _ = make_scene(tmp_path, 8)
    nir = dn[4].astype(np.float32)
    write_tif(tmp_path / "ref.tif", nir, 32633, 5800000.0 - 2 * 30.0, ulx=400000.0 + 3 * 30.0)
    kw = dict(dem=dem_file, water_vapor=2.0, fmask=False, n_jobs=4)
    plain = zeit.level2(folder, **kw)
    ds = zeit.level2(folder, reference=tmp_path / "ref.tif", **kw)
    assert ds.attrs["coreg_success"], ds.attrs["coreg_reason"]
    assert ds.attrs["coreg_x_shift_px"] == pytest.approx(3, abs=0.1)
    assert ds.attrs["coreg_y_shift_px"] == pytest.approx(2, abs=0.1)
    assert (ds.qai.values[:2] & 1).all() and not np.array_equal(ds.boa.values, plain.boa.values)
    same = zeit.level2(folder, reference=tmp_path / "ref.tif", coreg_band="nir", **kw)
    np.testing.assert_array_equal(same.boa.values, ds.boa.values)
    for band in ("BROADNIR", "TEMP"):
        with pytest.raises(ValueError, match="coreg_band must be one of"):
            zeit.level2(folder, reference=tmp_path / "ref.tif", coreg_band=band, **kw)


def test_glo30_asks_for_the_box_of_the_scene(oli, monkeypatch):
    folder, dem_file = oli[0], oli[1]
    boxes = []
    monkeypatch.setattr(_s2fetch, "download_dem", lambda area: boxes.append(area) or dem_file)
    ds = zeit.level2(folder, dem="glo30", water_vapor=2.0, fmask=False, n_jobs=4)
    w, s, e, n = boxes[0]
    lon, lat = transform("EPSG:32633", "EPSG:4326", [403600.0], [5796700.0])
    assert w < lon[0] < e and s < lat[0] < n and e - w < 0.2 and n - s < 0.1
    np.testing.assert_array_equal(ds.boa.values, zeit.level2(folder, dem=dem_file, water_vapor=2.0, fmask=False, n_jobs=4).boa.values)


def test_save_and_open_again(oli, tmp_path):
    ds = zeit.level2(oli[0], dem=oli[1], water_vapor=2.0, n_jobs=4)
    ds.zeit.save(tmp_path / "out")
    with rasterio.open(tmp_path / "out" / "boa.tif") as d:
        assert d.count == 6 and d.crs.to_epsg() == 32633 and d.nodata == -9999
        np.testing.assert_array_equal(d.read(), ds.boa.values)


def test_the_series_is_for_sentinel2_only(oli, tmp_path):
    for kw in ({"water_vapor": 2.0}, {"max_tier": 2}, {"impulse_noise": False}):
        with pytest.raises(TypeError, match="for Landsat only"):
            _level2_series.run_series(out_dir=tmp_path, products=[oli[0]], dem=None, level2_kw=kw)
    with pytest.raises(ValueError, match="not the name of a Sentinel-2 L1C product"):
        _level2_series.run_series(out_dir=tmp_path, products=[oli[0]], dem=None, level2_kw={"topography": False})


def test_the_cli_passes_the_water_vapor(monkeypatch, tmp_path):
    calls = []

    class Saved:
        class zeit:
            save = staticmethod(lambda path: None)

    monkeypatch.setattr(zeit, "level2", lambda safe, **kw: calls.append(kw) or Saved)
    for text, value in (("2.5", 2.5), (str(tmp_path), str(tmp_path))):
        cli.main(["level2", "folder", "--out", str(tmp_path), "--water-vapor", text])
        assert calls[-1]["water_vapor"] == value
    with pytest.raises(SystemExit, match="Sentinel-2"):
        cli.main(["level2", "--tile", "23LKC", "--start", "2023-07-01", "--end", "2023-07-02", "--out", str(tmp_path),
                  "--water-vapor", "2"])
