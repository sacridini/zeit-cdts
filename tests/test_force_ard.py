"""zeit.load_force_ard: FORCE's ARD datacube (layout, tiles, files, bands, filters), on a small cube written here."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
from rasterio.transform import from_origin

import zeit
from zeit._force_ard import FORCE_RADAR, FORCE_SENSORS, read_datacube_definition

# datacube-definition.prj as FORCE 3.11.00 writes it (write_datacube_def, cube-cl.c), here with 8 x 8 pixel tiles
WKT = ('PROJCS["WGS 84 / UTM zone 33N",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,'
       'AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],'
       'UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]],'
       'PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",15],'
       'PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],PARAMETER["false_northing",0],'
       'UNIT["metre",1,AUTHORITY["EPSG","9001"]],AXIS["Easting",EAST],AXIS["Northing",NORTH],AUTHORITY["EPSG","32633"]]')
DEFINITION = (f"PROJECTION = {WKT}\nORIGIN_GEO_X = 15.000000\nORIGIN_GEO_Y = 45.150000\nORIGIN_MAP_X = 500000.000000\n"
              "ORIGIN_MAP_Y = 5000000.000000\nTILE_SIZE_X = 240.000000\nTILE_SIZE_Y = 240.000000\n")
N = 8
RES = 30.0
TILES = [(10, 20), (11, 20), (10, 21), (11, 21)]
S2 = list(FORCE_SENSORS["SEN2A"][1])
L8 = list(FORCE_SENSORS["LND08"][1])
DATES_A = list(pd.date_range("2018-01-03", periods=30, freq="9D").strftime("%Y%m%d"))
DATES_B = [DATES_A[3]] + ["20180210", "20180601"]      # one day SEN2A has as well: two observations
DATES_L = ["20180120", "20180305", "20180422", "20181201"]
MISSING = ((11, 21), "SEN2A", DATES_A[5])              # the tile lacks this file


def _write(path, data, tx, ty, nodata):
    data = np.atleast_3d(data) if data.ndim < 3 else data
    transform = from_origin(500000.0 + tx * 240.0, 5000000.0 - ty * 240.0, RES, RES)
    with rasterio.open(path, "w", driver="GTiff", width=N, height=N, count=data.shape[0], dtype="int16", crs=WKT,
                       transform=transform, nodata=nodata) as dst:
        dst.write(data)


def _series(rng, nt, nb, kind):
    """(nt, nb, N, N) int16 BOA and (nt, N, N) QAI: a seasonal series with spikes the QAI lets through, clouds that
    are as clear as the series (the filter restores them) and ones that are not, and no data."""
    t = np.arange(nt)
    base = 1200 + 600 * np.sin(2 * np.pi * t / nt)[:, None, None] + rng.normal(0, 30, (nt, N, N))
    boa = np.stack([base * (0.6 + 0.1 * b) + 100 * b for b in range(nb)], axis=1)
    qai = np.zeros((nt, N, N), np.int16)
    spike = rng.random((nt, N, N)) < 0.05
    spike[[0, -1]] = False
    boa[spike[:, None].repeat(nb, 1)] += 3500
    cloud = rng.random((nt, N, N)) < 0.15
    qai[cloud] = 4                                                  # cloud opaque
    qai[rng.random((nt, N, N)) < 0.04] |= 8                         # shadow
    qai[rng.random((nt, N, N)) < 0.03] |= 32                        # water: not masked by default
    dirty = cloud & (rng.random((nt, N, N)) < 0.7)
    boa[dirty[:, None].repeat(nb, 1)] += 2500                       # the cloudy value really is cloudy
    nod = rng.random((nt, N, N)) < 0.03
    qai[nod] = 1
    boa[nod[:, None].repeat(nb, 1)] = -9999
    free = (qai == 0) & (rng.random((nt, N, N)) < 0.02)             # no data in the BOA, but the QAI says clear
    boa[free[:, None].repeat(nb, 1)] = -9999
    return np.clip(boa, -9999, 32000).astype(np.int16), qai


@pytest.fixture(scope="module")
def ard(tmp_path_factory):
    root = tmp_path_factory.mktemp("ard")
    (root / "datacube-definition.prj").write_text(DEFINITION)
    rng = np.random.default_rng(7)
    for tx, ty in TILES:
        folder = root / f"X{tx:04d}_Y{ty:04d}"
        folder.mkdir()
        for sensor, dates, nb in (("SEN2A", DATES_A, 10), ("SEN2B", DATES_B, 10), ("LND08", DATES_L, 6)):
            boa, qai = _series(rng, len(dates), nb, sensor)
            for i, d in enumerate(dates):
                if ((tx, ty), sensor, d) == MISSING:
                    continue
                _write(folder / f"{d}_LEVEL2_{sensor}_BOA.tif", boa[i], tx, ty, -9999)
                _write(folder / f"{d}_LEVEL2_{sensor}_QAI.tif", qai[i][None], tx, ty, 1)
    (root / "tiles.til").write_text("2\nX0010_Y0020\nX0011_Y0021\n")
    return root


def _by_hand(root, tile, sensor, dates, bands, noise_band, above, below, flags=None):
    """The same chain from the files with the public functions, one tile and one sensor."""
    names = list(FORCE_SENSORS[sensor][1])
    read = [b for b in names if b in set(bands) | {noise_band}]
    boa, qai = [], []
    for d in dates:
        f = Path(root) / tile / f"{d}_LEVEL2_{sensor}_BOA.tif"
        with rasterio.open(f) as s:
            boa.append(s.read([names.index(b) + 1 for b in read]))
        with rasterio.open(str(f).replace("_BOA", "_QAI")) as s:
            qai.append(s.read(1))
    boa, qai = np.stack(boa), np.stack(qai)
    time = pd.to_datetime(dates, format="%Y%m%d")
    valid = zeit.qa_mask(xr.DataArray(qai, dims=("time", "y", "x"), coords={"time": time}), "force", flags=flags)
    keep = valid
    if above or below:
        band = xr.DataArray(boa[:, read.index(noise_band)], dims=("time", "y", "x"), coords={"time": time})
        keep = zeit.screen_noise(band, valid, above=above, below=below)
    boa = boa[:, [read.index(b) for b in bands]]
    out = np.where(keep.values[:, None] & (boa != -9999), boa.astype(np.float32), np.float32(np.nan))
    return out, keep.values, valid.values


def _tile_dates(root, tile, sensor):
    return sorted(p.name[:8] for p in (Path(root) / tile).glob(f"*_{sensor}_BOA.tif"))


def test_definition(ard):
    g = read_datacube_definition(ard)
    assert g["wkt"] == WKT
    assert g["origin_geo"] == (15.0, 45.15) and g["origin_map"] == (500000.0, 5000000.0)
    assert g["tile_size"] == (240.0, 240.0)


def test_definition_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_datacube_definition(tmp_path)
    (tmp_path / "datacube-definition.prj").write_text(DEFINITION + "EXTRA = 1\n")
    with pytest.raises(ValueError, match="unknown tag"):
        read_datacube_definition(tmp_path)
    (tmp_path / "datacube-definition.prj").write_text("\n".join(DEFINITION.splitlines()[:5]))
    with pytest.raises(ValueError, match="missing"):
        read_datacube_definition(tmp_path)


def test_grid_and_lazy(ard):
    c = zeit.load_force_ard(ard, sensors=["SEN2A"])
    assert c.dims == ("time", "band", "y", "x") and c.dtype == np.float32
    assert hasattr(c.data, "dask")
    assert c.shape == (len(DATES_A), 10, 2 * N, 2 * N)
    assert list(c.band.values) == S2
    assert c.rio.crs.to_epsg() == 32633
    assert float(c.x[0]) == 500000.0 + 10 * 240.0 + 15.0 and float(c.y[0]) == 5000000.0 - 20 * 240.0 - 15.0
    assert float(c.x[1] - c.x[0]) == RES and float(c.y[0] - c.y[1]) == RES
    assert c.attrs["tiles"] == ["X0010_Y0020", "X0011_Y0020", "X0010_Y0021", "X0011_Y0021"]
    assert c.attrs["origin_map"] == [500000.0, 5000000.0] and c.attrs["tile_size"] == [240.0, 240.0]
    assert c.attrs["force_projection"] == WKT and c.attrs["flags"] == "default"
    assert list(c.sensor.values) == ["SEN2A"] * len(DATES_A)
    assert (np.diff(c.time.values.astype("int64")) > 0).all()


def test_tiles_til_list_ranges(ard):
    names = lambda c: c.attrs["tiles"]
    a = zeit.load_force_ard(ard, tiles=ard / "tiles.til", sensors=["SEN2A"], bands=["RED"])
    assert names(a) == ["X0010_Y0020", "X0011_Y0021"]
    assert a.shape[2:] == (2 * N, 2 * N)                                  # their bounding box, the other two are NaN
    assert bool(a.isel(y=slice(0, N), x=slice(N, 2 * N)).isnull().all())
    b = zeit.load_force_ard(ard, tiles=["X0011_Y0020", "X0010_Y0020"], sensors=["SEN2A"], bands=["RED"])
    assert names(b) == ["X0010_Y0020", "X0011_Y0020"] and b.shape[2:] == (N, 2 * N)
    c = zeit.load_force_ard(ard, tiles=((10, 11), (20, 20)), sensors=["SEN2A"], bands=["RED"])
    d = zeit.load_force_ard(ard, x_tiles=(10, 11), y_tiles=(20, 20), sensors=["SEN2A"], bands=["RED"])
    assert names(c) == names(d) == names(b)
    xr.testing.assert_identical(c, d)
    e = zeit.load_force_ard(ard, tiles=ard / "tiles.til", y_tiles=(21, 21), sensors=["SEN2A"], bands=["RED"])
    assert names(e) == ["X0011_Y0021"]
    f = zeit.load_force_ard(ard, tiles="X0011_Y0021", sensors=["SEN2A"], bands=["RED"])
    assert names(f) == ["X0011_Y0021"]
    with pytest.raises(ValueError, match="no BOA"):
        zeit.load_force_ard(ard, x_tiles=(50, 60))
    with pytest.raises(ValueError, match="named like"):
        zeit.load_force_ard(ard, tiles=["0010_0020"])


def test_mosaic_equals_tiles(ard):
    kw = dict(sensors=["SEN2A"], bands=["BLUE", "NIR"], above_noise=3, below_noise=1)
    mosaic = zeit.load_force_ard(ard, **kw).compute()
    per_tile = zeit.load_force_ard(ard, mosaic=False, **kw)
    assert list(per_tile) == ["X0010_Y0020", "X0011_Y0020", "X0010_Y0021", "X0011_Y0021"]
    key = list(zip(mosaic.time.dt.strftime("%Y%m%d"), mosaic.sensor.values))
    pasted = np.full(mosaic.shape, np.nan, np.float32)
    for name, cube in per_tile.items():
        tx, ty = int(name[1:5]) - 10, int(name[7:11]) - 20
        v = cube.compute()
        for i, k in enumerate(zip(v.time.dt.strftime("%Y%m%d"), v.sensor.values)):
            pasted[key.index(k), :, ty * N:(ty + 1) * N, tx * N:(tx + 1) * N] = v.values[i]
    np.testing.assert_array_equal(mosaic.values, pasted)
    # the tile that lacks a file: its block is NaN on that date, the other tiles' are not
    j = key.index((DATES_A[5], "SEN2A"))
    assert bool(mosaic.isel(time=j, y=slice(N, 2 * N), x=slice(N, 2 * N)).isnull().all())
    assert not bool(mosaic.isel(time=j, y=slice(0, N), x=slice(0, N)).isnull().all())
    assert len(per_tile["X0011_Y0021"].time) == len(DATES_A) - 1


def test_filters_sensors_dates_doy(ard):
    kw = dict(tiles="X0010_Y0020", bands=["RED"])
    both = zeit.load_force_ard(ard, sensors=["SEN2A", "SEN2B"], **kw)
    assert len(both.time) == len(DATES_A) + len(DATES_B)
    same = both.where(both.time == pd.Timestamp(DATES_A[3]), drop=True)
    assert list(same.sensor.values) == ["SEN2A", "SEN2B"]              # two observations, as FORCE's file listing
    assert (np.diff(both.time.values.astype("int64")) >= 0).all()
    mixed = zeit.load_force_ard(ard, sensors=["SEN2A", "LND08"], **kw)
    assert set(mixed.sensor.values) == {"SEN2A", "LND08"}
    allsens = zeit.load_force_ard(ard, **kw)                           # None: every sensor in the files
    assert len(allsens.time) == len(DATES_A) + len(DATES_B) + len(DATES_L)
    s = zeit.load_force_ard(ard, sensors=["SEN2A"], start="2018-03-01", end="2018-05-31", **kw)
    assert s.time.min() >= pd.Timestamp("2018-03-01") and s.time.max() <= pd.Timestamp("2018-05-31")
    want = [d for d in DATES_A if "20180301" <= d <= "20180531"]
    assert list(s.time.dt.strftime("%Y%m%d").values) == want
    # DOY_RANGE: FORCE's days, no leap day (these dates are in 2018); across the new year the range wraps
    doy = lambda c: pd.DatetimeIndex(c.time.values).dayofyear.values
    r = zeit.load_force_ard(ard, sensors=["SEN2A"], doy=(100, 200), **kw)
    assert len(r.time) and ((doy(r) >= 100) & (doy(r) <= 200)).all()
    w = zeit.load_force_ard(ard, sensors=["SEN2A"], doy=(300, 60), **kw)
    assert len(w.time) and ((doy(w) >= 300) | (doy(w) <= 60)).all()
    one = zeit.load_force_ard(ard, sensors=["SEN2A"], doy=(100, 100), **kw)
    assert len(one.time) == len(DATES_A)                               # FORCE: first == last is every day
    off = zeit.load_force_ard(ard, sensors=["SEN2A"], doy=(0, 100), **kw)
    assert len(off.time) == len(DATES_A)                               # FORCE: not both positive, no window
    with pytest.raises(ValueError, match="no BOA"):
        zeit.load_force_ard(ard, sensors=["SEN2A"], start="2030-01-01", **kw)


def test_force_calendar_in_dates(tmp_path):
    """29 February is day 60 as 1 March, and 31 December of a leap year is day 365."""
    (tmp_path / "datacube-definition.prj").write_text(DEFINITION)
    folder = tmp_path / "X0000_Y0000"
    folder.mkdir()
    rng = np.random.default_rng(1)
    for d in ("20200229", "20200301", "20201231", "20200228"):
        _write(folder / f"{d}_LEVEL2_LND08_BOA.tif", rng.integers(0, 3000, (6, N, N)).astype(np.int16), 0, 0, -9999)
        _write(folder / f"{d}_LEVEL2_LND08_QAI.tif", np.zeros((1, N, N), np.int16), 0, 0, 1)
    c = zeit.load_force_ard(tmp_path, doy=(60, 60))
    assert len(c.time) == 4
    c = zeit.load_force_ard(tmp_path, doy=(60, 61))
    assert c.time.dt.strftime("%Y%m%d").values.tolist() == ["20200229", "20200301"]
    c = zeit.load_force_ard(tmp_path, doy=(365, 366))
    assert c.time.dt.strftime("%Y%m%d").values.tolist() == ["20201231"]
    c = zeit.load_force_ard(tmp_path, start="2020-03-01", end="2020-03-01")   # 29 February has the same day
    assert c.time.dt.strftime("%Y%m%d").values.tolist() == ["20200229", "20200301"]


def test_bands_by_sensor(ard):
    tile = "X0010_Y0020"
    both = zeit.load_force_ard(ard, tiles=tile, sensors=["SEN2A", "LND08"])
    assert list(both.band.values) == L8                                 # the bands they share, the first sensor's order
    s2 = zeit.load_force_ard(ard, tiles=tile, sensors=["SEN2A"], bands=["NIR", "RED"])
    assert list(s2.band.values) == ["RED", "NIR"]                       # in the sensor's order
    with rasterio.open(Path(ard) / tile / f"{DATES_A[0]}_LEVEL2_SEN2A_BOA.tif") as src:
        raw = src.read().astype(np.float32)
    raw[raw == -9999] = np.nan
    got = both.isel(time=both.sensor.values == "SEN2A").isel(time=0).values
    qai = rasterio.open(Path(ard) / tile / f"{DATES_A[0]}_LEVEL2_SEN2A_QAI.tif").read(1)
    ok = zeit.qa_mask(qai, "force")
    for k, name in enumerate(L8):
        want = np.where(ok, raw[S2.index(name)], np.nan)                # LND08's NIR is SEN2A's NIR (band 8), not band 4
        np.testing.assert_array_equal(got[k], want)
    with pytest.raises(ValueError, match="common bands"):
        zeit.load_force_ard(ard, tiles=tile, sensors=["SEN2A", "LND08"], bands=["REDEDGE1"])
    with pytest.raises(ValueError, match="unknown sensors"):
        zeit.load_force_ard(ard, sensors=["SEN9"])


@pytest.mark.parametrize("bands,noise_band,expect", [
    (None, None, "BLUE"),                                               # the shortest wavelength of all the bands
    (["RED", "NIR"], None, "RED"),                                      # FORCE with INDEX = NDVI
    (["RED", "NIR"], "NIR", "NIR"),
    (["NIR", "SWIR1"], "BLUE", "BLUE"),                                 # a band the cube does not keep
])
def test_filter_equals_by_hand(ard, bands, noise_band, expect):
    tile = "X0010_Y0020"
    got = zeit.load_force_ard(ard, tiles=tile, sensors=["SEN2A"], bands=bands, noise_band=noise_band,
                              above_noise=3, below_noise=1)
    assert got.attrs["noise_band"] == expect and got.attrs["above_noise"] == 3 and got.attrs["below_noise"] == 1
    names = bands or S2
    names = [b for b in S2 if b in names]
    want, keep, valid = _by_hand(ard, tile, "SEN2A", _tile_dates(ard, tile, "SEN2A"), names, expect, 3.0, 1.0)
    assert list(got.band.values) == names
    np.testing.assert_array_equal(got.values, want)
    assert (keep != valid).any()                                         # the filter did something here
    assert (keep & ~valid).any() and (valid & ~keep).any()               # it restored and removed observations


def test_filter_uses_the_raw_values(ard):
    """A filter on values already NaN under the mask restores nothing: the reader must pass the raw ones."""
    tile = "X0010_Y0020"
    on = zeit.load_force_ard(ard, tiles=tile, sensors=["SEN2A"], bands=["RED"], above_noise=3, below_noise=1)
    off = zeit.load_force_ard(ard, tiles=tile, sensors=["SEN2A"], bands=["RED"])
    assert int(on.notnull().sum()) != int(off.notnull().sum())
    restored = on.notnull() & off.isnull()
    assert bool(restored.any())


def test_flags(ard):
    tile = "X0010_Y0020"
    flags = ["NODATA", "CLOUD_OPAQUE", "WATER"]
    got = zeit.load_force_ard(ard, tiles=tile, sensors=["SEN2A"], bands=["RED", "NIR"], flags=flags,
                              above_noise=3, below_noise=1)
    want, keep, valid = _by_hand(ard, tile, "SEN2A", _tile_dates(ard, tile, "SEN2A"), ["RED", "NIR"], "RED", 3.0, 1.0,
                                 flags=flags)
    np.testing.assert_array_equal(got.values, want)
    assert got.attrs["flags"] == flags
    default = zeit.load_force_ard(ard, tiles=tile, sensors=["SEN2A"], bands=["RED", "NIR"])
    other = zeit.load_force_ard(ard, tiles=tile, sensors=["SEN2A"], bands=["RED", "NIR"], flags=flags)
    assert int(default.notnull().sum()) != int(other.notnull().sum())
    with pytest.raises(ValueError):
        zeit.load_force_ard(ard, tiles=tile, flags=["NOT_A_FLAG"])


def test_no_filter_is_the_raw_read(ard):
    tile = "X0010_Y0020"
    got = zeit.load_force_ard(ard, tiles=tile, sensors=["SEN2B"])
    dates = _tile_dates(ard, tile, "SEN2B")
    boa = np.stack([rasterio.open(Path(ard) / tile / f"{d}_LEVEL2_SEN2B_BOA.tif").read() for d in dates]).astype(np.float32)
    qai = np.stack([rasterio.open(Path(ard) / tile / f"{d}_LEVEL2_SEN2B_QAI.tif").read(1) for d in dates])
    ok = (qai >= 0) & ((qai & 0x31F) == 0)                              # the default list, as qa_mask("force")
    want = np.where(ok[:, None] & (boa != -9999), boa, np.nan)
    np.testing.assert_array_equal(got.values, want)
    assert got.attrs["noise_band"] is None


def test_eager_equals_lazy(ard):
    kw = dict(tiles=["X0010_Y0020", "X0011_Y0020"], sensors=["SEN2A", "SEN2B"], bands=["RED", "NIR"], above_noise=3,
              below_noise=1)
    lazy = zeit.load_force_ard(ard, **kw)
    eager = zeit.load_force_ard(ard, chunks=None, **kw)
    assert not hasattr(eager.data, "dask") and hasattr(lazy.data, "dask")
    np.testing.assert_array_equal(lazy.values, eager.values)
    assert eager.attrs["removed"] > 0 and eager.attrs["restored"] > 0
    small = zeit.load_force_ard(ard, chunks={"y": 3, "x": 5, "time": 4}, **kw)
    np.testing.assert_array_equal(small.values, eager.values)
    assert small.chunks[0][0] == 4 and small.chunks[2][0] == 3 and small.chunks[3][0] == 5


def test_missing_qai(ard, tmp_path):
    (tmp_path / "datacube-definition.prj").write_text(DEFINITION)
    folder = tmp_path / "X0000_Y0000"
    folder.mkdir()
    _write(folder / "20200101_LEVEL2_LND08_BOA.tif", np.zeros((6, N, N), np.int16), 0, 0, -9999)
    with pytest.raises(FileNotFoundError, match="QAI"):
        zeit.load_force_ard(tmp_path)


def test_repeated_dates_downstream(ard):
    """Two observations on one day go through the functions of the TSA chain."""
    c = zeit.load_force_ard(ard, tiles="X0010_Y0020", sensors=["SEN2A", "SEN2B"], bands=["RED", "NIR"])
    ndvi = ((c.sel(band="NIR") - c.sel(band="RED")) / (c.sel(band="NIR") + c.sel(band="RED"))).compute()
    assert ndvi.time.to_index().duplicated().any()
    tsi = zeit.interpolate(ndvi, method="rbf", step=16, start="2018-01-01", end="2018-12-31")
    assert tsi.shape[0] > 10 and bool(np.isfinite(tsi).any())
    assert zeit.temporal_metrics(ndvi, ["mean", "count"], by="month").shape[1] == 12


def _force_sensors_json():
    for base in (os.environ.get("FORCE_SRC"), r"C:\Users\eduar\Documents\dev\force", str(Path.home() / "dev" / "force")):
        if base and (Path(base) / "misc" / "runtime-data" / "sensors.json").is_file():
            return Path(base) / "misc" / "runtime-data" / "sensors.json"
    return None


def test_sensor_table_is_forces():
    path = _force_sensors_json()
    if path is None:
        pytest.skip("FORCE's source (misc/runtime-data/sensors.json) is not here; set FORCE_SRC")
    sensors = json.loads(path.read_text())
    assert set(sensors) == set(FORCE_SENSORS)
    assert set(FORCE_RADAR) == {k for k in sensors if k.startswith(("S1", "VV", "FULL"))}
    for key, (name, bands) in FORCE_SENSORS.items():
        assert sensors[key]["name"] == name and tuple(sensors[key]["band_names"]) == bands, key


# ---- radar (SIG, no quality file) -------------------------------------------------------------------------------------------

RADAR_DATES = ["20180105", "20180117", "20180129", "20180210"]


@pytest.fixture(scope="module")
def radar(tmp_path_factory):
    """One tile of S1AID, 2 bands (VV, VH) of dB x 100: VV no data in one pixel, VH in another, on the first date."""
    root = tmp_path_factory.mktemp("radar")
    (root / "datacube-definition.prj").write_text(DEFINITION)
    folder = root / "X0000_Y0000"
    folder.mkdir()
    rng = np.random.default_rng(3)
    data = []
    for i, d in enumerate(RADAR_DATES):
        sig = np.stack([rng.integers(-2000, 200, (N, N)), rng.integers(-2800, -800, (N, N))]).astype(np.int16)
        if i == 0:
            sig[0, 0, 0] = -9999
            sig[1, 1, 1] = -9999
        _write(folder / f"{d}_LEVEL2_S1AID_SIG.tif", sig, 0, 0, -9999)
        data.append(sig)
    return root, np.stack(data)


def test_radar_reads_sig_as_in_the_files(radar):
    root, sig = radar
    for kw in ({}, {"sensors": ["S1AID"]}, {"product": "SIG", "quality": "NULL"}):
        c = zeit.load_force_ard(root, **kw)
        assert list(c.band.values) == ["VV", "VH"] and c.dtype == np.float32 and c.name == "sig"
        assert "scale" not in c.attrs and "units" not in c.attrs
        assert c.attrs["product"] == "SIG" and c.attrs["quality"] == "NULL" and c.attrs["sensors"] == ["S1AID"]
        both = (sig == -9999).any(axis=1, keepdims=True)                 # a no data in one band read drops both
        np.testing.assert_array_equal(c.values, np.where(both, np.nan, sig.astype(np.float32)))
    np.testing.assert_array_equal(zeit.load_force_ard(root, chunks=None).values, c.values)


def test_radar_no_data_of_the_bands_read(radar):
    root, sig = radar
    vv = zeit.load_force_ard(root, bands=["VV"]).values[0, 0]
    assert np.isnan(vv[0, 0]) and vv[1, 1] == sig[0, 0, 1, 1]           # VH's no data does not drop VV alone
    both = zeit.load_force_ard(root, bands=["VV", "VH"]).values[0, 0]
    assert np.isnan(both[1, 1])
    open_qai = zeit.load_force_ard(root, flags=["CLOUD_OPAQUE"]).values  # NODATA not screened: per band only
    assert open_qai[0, 0, 1, 1] == sig[0, 0, 1, 1] and np.isnan(open_qai[0, 1, 1, 1])


def test_radar_noise_filter_and_nodata_from_the_file(radar, tmp_path):
    root, sig = radar
    c = zeit.load_force_ard(root, bands=["VH"], above_noise=3, below_noise=1)
    assert c.attrs["noise_band"] == "VH"
    (tmp_path / "datacube-definition.prj").write_text(DEFINITION)
    folder = tmp_path / "X0000_Y0000"
    folder.mkdir()
    other = np.where(sig[0] == -9999, -32768, sig[0]).astype(np.int16)
    _write(folder / "20180105_LEVEL2_S1AID_SIG.tif", other, 0, 0, -32768)
    got = zeit.load_force_ard(tmp_path).values
    np.testing.assert_array_equal(got[0], zeit.load_force_ard(root).values[0])
    _write(folder / "20180105_LEVEL2_S1AID_SIG.tif", other, 0, 0, None)
    with pytest.raises(ValueError, match="no data value"):
        zeit.load_force_ard(tmp_path)


def test_radar_refusals(radar, ard):
    root, _ = radar
    with pytest.raises(ValueError, match="not in the files"):
        zeit.load_force_ard(root, bands=["HH"])
    with pytest.raises(ValueError, match="no band in common"):
        zeit.load_force_ard(root, sensors=["S1AID", "SEN2A"])
    with pytest.raises(ValueError, match="no BOA"):
        zeit.load_force_ard(root, sensors=["S1AID"], product="BOA", quality="QAI")
    with pytest.raises(FileNotFoundError, match="QAI"):
        zeit.load_force_ard(root, quality="QAI")


def test_optical_ignores_radar_files_and_other_products(ard, tmp_path):
    (tmp_path / "datacube-definition.prj").write_text(DEFINITION)
    folder = tmp_path / "X0000_Y0000"
    folder.mkdir()
    boa = np.full((6, N, N), 100, np.int16)
    boa[0, 0, 0] = -9999
    boa[1, 1, 1] = -9999
    _write(folder / "20180105_LEVEL2_LND08_BOA.tif", boa, 0, 0, -9999)
    _write(folder / "20180105_LEVEL2_LND08_QAI.tif", np.zeros((1, N, N), np.int16), 0, 0, 1)
    _write(folder / "20180105_LEVEL2_S1AID_SIG.tif", np.zeros((2, N, N), np.int16), 0, 0, -9999)
    c = zeit.load_force_ard(tmp_path)
    assert c.attrs["sensors"] == ["LND08"] and c.attrs["scale"] == 10000.0 and c.name == "boa"
    assert "product" not in c.attrs and float(c.values[0, 1, 0, 0]) == 100         # the QAI decides, band by band
    n = zeit.load_force_ard(tmp_path, quality="NULL")                               # no QAI: any band read
    assert np.isnan(n.values[0, :, 0, 0]).all() and np.isnan(n.values[0, :, 1, 1]).all()
    assert n.attrs["quality"] == "NULL" and n.attrs["scale"] == 10000.0
    _write(folder / "20180105_LEVEL2_LND08_TOA.tif", boa, 0, 0, -9999)
    _write(folder / "20180105_LEVEL2_LND08_INF.tif", np.zeros((2, N, N), np.int16), 0, 0, -9999)
    t = zeit.load_force_ard(tmp_path, product="TOA", quality="INF")
    assert t.name == "toa" and t.sizes["time"] == 1
