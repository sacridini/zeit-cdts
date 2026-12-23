"""zeit.save_force_tsa: FORCE's TSA files from Zeit's products (names, tiles, 16-bit values, descriptions, metadata)."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
from rasterio.crs import CRS

import zeit
from zeit._force_ard import read_datacube_definition
from zeit._force_tsa_io import CAT_BANDS, TREND_BANDS, target_sensor

# datacube-definition.prj as FORCE 3.11.00 writes it (write_datacube_def, cube-cl.c), here with 8 x 8 pixel tiles
WKT = ('PROJCS["WGS 84 / UTM zone 33N",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,'
       'AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],'
       'UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]],'
       'PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",15],'
       'PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],PARAMETER["false_northing",0],'
       'UNIT["metre",1,AUTHORITY["EPSG","9001"]],AXIS["Easting",EAST],AXIS["Northing",NORTH],AUTHORITY["EPSG","32633"]]')
DEFINITION = (f"PROJECTION = {WKT}\nORIGIN_GEO_X = 15.000000\nORIGIN_GEO_Y = 45.150000\nORIGIN_MAP_X = 500000.000000\n"
              "ORIGIN_MAP_Y = 5000000.000000\nTILE_SIZE_X = 240.000000\nTILE_SIZE_Y = 240.000000\n")
RES = 30.0
N = 8                                  # pixels of a tile side
X0, Y0 = 10, 20                        # the first tile of the cube; it has 2 x 2 tiles
RANGE = ("2018-01-01", "2021-12-31")
TILES = [(10, 20), (11, 20), (10, 21), (11, 21)]


def _attrs():
    return {"force_projection": WKT, "origin_geo": [15.0, 45.15], "origin_map": [500000.0, 5000000.0],
            "tile_size": [240.0, 240.0], "resolution": [RES, RES], "sensors": ["SEN2A", "SEN2B"]}


def _coords(nx=2 * N, ny=2 * N, col0=0, row0=0):
    xs = 500000.0 + X0 * 240.0 + (col0 + np.arange(nx) + 0.5) * RES
    ys = 5000000.0 - Y0 * 240.0 - (row0 + np.arange(ny) + 0.5) * RES
    return xs, ys


def _cube(values, times, **extra):
    """A (time, y, x) cube on the 2 x 2 tiles with the attrs ``load_force_ard`` puts on its cubes."""
    xs, ys = _coords()
    coords = {"time": pd.DatetimeIndex(times), "y": ys, "x": xs}
    coords.update(extra)
    return xr.DataArray(np.asarray(values, dtype=np.float32), dims=("time", "y", "x"), coords=coords, attrs=_attrs())


@pytest.fixture(scope="module")
def tsi():
    """A regular series of 16 days over 4 years with a seasonal curve, gaps and a pixel without values."""
    rng = np.random.default_rng(3)
    dates = pd.date_range("2018-01-01", periods=91, freq="16D")
    t = np.arange(len(dates))
    base = 4000 + 3000 * np.sin(2 * np.pi * (t[:, None, None] - 8) / (365.0 / 16)) + rng.normal(0, 60, (len(t), 16, 16))
    base[rng.random(base.shape) < 0.1] = np.nan
    base[:, 0, 0] = np.nan                                          # a pixel without any value
    base[:, 0, 1] = 5000.0                                          # a constant pixel
    return _cube(np.trunc(base), dates)


def _open(root, tile, product, **kw):
    hits = sorted((Path(root) / tile).glob(f"*_{product}.tif"))
    assert len(hits) == 1, (tile, product, hits)
    return rasterio.open(hits[0], **kw)


def _tile_values(root, tile, product):
    with _open(root, tile, product) as ds:
        return ds.read().astype(np.int64), list(ds.descriptions)


def _stitch(root, product, *, row=slice(None)):
    """The product of the four tiles as one (bands, 16, 16) array."""
    top = np.concatenate([_tile_values(root, f"X{x:04d}_Y0020", product)[0] for x in (10, 11)], axis=2)
    bottom = np.concatenate([_tile_values(root, f"X{x:04d}_Y0021", product)[0] for x in (10, 11)], axis=2)
    return np.concatenate([top, bottom], axis=1)


# ---- the names, the tiles, the file ----------------------------------------------------------------------------------------

def test_series_names_tiles_and_file(tmp_path, tsi):
    sensor = ["SEN2A" if i % 2 == 0 else "SEN2B" for i in range(tsi.sizes["time"])]
    raw = tsi.assign_coords(sensor=("time", sensor))
    raw = raw.assign_coords(time=raw.time + pd.Timedelta(days=2))            # raw dates, not the grid's
    written = zeit.save_force_tsa(raw, tmp_path, name="TSS", index="NDVI", grid=raw, date_range=RANGE)
    assert len(written) == 4
    assert sorted(p.parent.name for p in written) == ["X0010_Y0020", "X0010_Y0021", "X0011_Y0020", "X0011_Y0021"]
    assert {p.name for p in written} == {"20180101-20211231_001-365_HL_TSA_SEN2L_NDVI_TSS.tif"}   # SEN2A + SEN2B: SEN2L
    assert (tmp_path / "datacube-definition.prj").read_text() == DEFINITION
    values, desc = _tile_values(tmp_path, "X0010_Y0020", "TSS")
    assert values.shape == (91, N, N)
    assert desc[0] == "20180103_SEN2A" and desc[1] == "20180119_SEN2B"
    with _open(tmp_path, "X0011_Y0021", "TSS") as ds:
        assert ds.dtypes[0] == "int16" and ds.nodata == -9999
        assert ds.crs == CRS.from_wkt(WKT)
        assert tuple(ds.transform)[:6] == (30.0, 0.0, 500000.0 + 11 * 240.0, 0.0, -30.0, 5000000.0 - 21 * 240.0)
        assert ds.block_shapes[0] == (256, 256) or ds.block_shapes[0] == (N, N) or ds.profile["tiled"]
        assert ds.interleaving.name.lower() == "band"
        assert ds.compression.value.lower() in ("zstd", "deflate")
        tags = ds.tags(1, ns="FORCE")
        assert tags == {"Domain": "NDVI_TSS", "Wavelength": "2018.005", "Wavelength_unit": "decimal year",
                        "Scale": "10000.000", "Sensor": "SEN2A", "Date": "2018-01-03T00:00:00.0Z"}
        assert ds.tags(ns="FORCE")["FORCE_product"] == "TSS"
        assert ds.tags(ns="FORCE")["FORCE_description"] == "FORCE Time Series Analysis"
    # the same values as the cube, truncated; NaN is the no data value
    whole = _stitch(tmp_path, "TSS")
    want = np.where(np.isnan(raw.values), -9999, np.trunc(raw.values)).astype(np.int64)
    assert (whole == want).all()


def test_truncation_toward_zero_and_nodata(tmp_path):
    data = np.full((2, 2 * N, 2 * N), np.nan, np.float32)
    data[0, 0, 0], data[0, 0, 1], data[0, 0, 2], data[0, 0, 3] = -1.9, 1.9, -0.5, -9999.0
    data[1, 0, 0] = 32767.9
    cube = _cube(data, ["2018-01-01", "2018-01-17"])
    zeit.save_force_tsa(cube, tmp_path, name="TSI", index="EVI", target="SEN2A", grid=cube, date_range=RANGE)
    whole = _stitch(tmp_path, "TSI")
    assert whole[0, 0, :4].tolist() == [-1, 1, 0, -9999]
    assert whole[1, 0, 0] == 32767
    assert whole[0, 1, 0] == -9999
    assert _tile_values(tmp_path, "X0010_Y0020", "TSI")[1] == ["20180101", "20180117"]
    with _open(tmp_path, "X0010_Y0020", "TSI") as ds:
        assert ds.tags(2, ns="FORCE")["Sensor"] == "BLEND"
        assert ds.tags(2, ns="FORCE")["Domain"] == "EVI_TSI"


def test_values_past_16_bits_wrap_like_force_and_warn(tmp_path):
    cube = _cube(np.full((1, 2 * N, 2 * N), 40000.0), ["2018-01-01"])
    with pytest.warns(UserWarning, match="wrapped"):
        zeit.save_force_tsa(cube, tmp_path, name="TSI", index="NDVI", target="SEN2A", grid=cube, date_range=RANGE)
    assert (_stitch(tmp_path, "TSI") == 40000 - 65536).all()                  # (short)40000


def test_existing_files_need_overwrite_and_definition_is_kept(tmp_path, tsi):
    zeit.save_force_tsa(tsi, tmp_path, name="TSI", index="NDVI", grid=tsi, date_range=RANGE)
    prj = tmp_path / "datacube-definition.prj"
    prj.write_text("kept")
    with pytest.raises(FileExistsError, match="overwrite"):
        zeit.save_force_tsa(tsi, tmp_path, name="TSI", index="NDVI", grid=tsi, date_range=RANGE)
    zeit.save_force_tsa(tsi, tmp_path, name="TSI", index="NDVI", grid=tsi, date_range=RANGE, overwrite=True)
    assert prj.read_text() == "kept"                                          # as FORCE: written only when it is not there


def test_tiles_subfolders_and_partial_cube(tmp_path, tsi):
    only = zeit.save_force_tsa(tsi, tmp_path, name="TSI", index="NDVI", grid=tsi, date_range=RANGE, tiles=["X0011_Y0021"],
                               subfolders=True)
    assert [p.relative_to(tmp_path).parts[:2] for p in only] == [("X0011_Y0021", "TSI")]
    # a cube that covers a part of a tile: the file is the whole tile, no data outside
    xs, ys = _coords(nx=5, ny=3, col0=2, row0=1)
    part = xr.DataArray(np.full((1, 3, 5), 7.0, np.float32), dims=("time", "y", "x"),
                        coords={"time": pd.DatetimeIndex(["2018-01-01"]), "y": ys, "x": xs}, attrs=_attrs())
    out = tmp_path / "part"
    zeit.save_force_tsa(part, out, name="TSI", index="NDVI", target="SEN2A", grid=part, date_range=RANGE)
    v, _ = _tile_values(out, "X0010_Y0020", "TSI")
    assert v.shape == (1, N, N)
    assert (v[0, 1:4, 2:7] == 7).all() and v[0, 0, 0] == -9999 and (v == 7).sum() == 15


def test_grid_from_folder_file_and_dict(tmp_path, tsi):
    ard = tmp_path / "ard"
    ard.mkdir()
    (ard / "datacube-definition.prj").write_text(DEFINITION)
    bare = xr.DataArray(tsi.values, dims=tsi.dims, coords={k: v for k, v in tsi.coords.items()})      # no attrs
    names = []
    for i, grid in enumerate((ard, ard / "datacube-definition.prj", read_datacube_definition(ard))):
        out = tmp_path / f"o{i}"
        names += [p.name for p in zeit.save_force_tsa(bare, out, name="TSI", index="NDVI", grid=grid, sensors=["LND08"],
                                                      date_range=RANGE)]
        assert (out / "datacube-definition.prj").read_text() == DEFINITION
    assert set(names) == {"20180101-20211231_001-365_HL_TSA_LND08_NDVI_TSI.tif"}


# ---- the target sensor -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("sensors, target", [
    (["SEN2A"], "SEN2A"), (["SEN2A", "SEN2B"], "SEN2L"), (["SEN2A", "SEN2B", "SEN2C"], "SEN2L"), (["sen2a", "sen2b"], "SEN2L"),
    (["LND08"], "LND08"), (["LND08", "LND09"], "LNDLG"), (["LND07", "LND08", "LND09"], "LNDLG"),
    (["LND08", "SEN2A"], "LNDLG"), (["LND08", "LND09", "SEN2A", "SEN2B"], "LNDLG"), (["MOD01", "MOD02"], "MODIS"),
    (["SEN2B", "MOD01"], "LNDLG"), (["SEN2A", "SEN2A"], "SEN2A"),
])
def test_target_sensor_names(sensors, target, tmp_path):
    assert target_sensor(sensors) == target
    cube = _cube(np.zeros((1, 2 * N, 2 * N)), ["2018-01-01"])
    p = zeit.save_force_tsa(cube, tmp_path, name="TSI", index="NDVI", sensors=sensors, grid=cube, date_range=RANGE,
                            tiles=["X0010_Y0020"])
    assert p[0].name == f"20180101-20211231_001-365_HL_TSA_{target}_NDVI_TSI.tif"


def test_target_from_the_cube_and_explicit(tmp_path):
    cube = _cube(np.zeros((1, 2 * N, 2 * N)), ["2018-01-01"])                  # attrs['sensors'] = SEN2A, SEN2B
    p = zeit.save_force_tsa(cube, tmp_path / "a", name="TSI", index="NDVI", grid=cube, date_range=RANGE, tiles=["X0010_Y0020"])
    assert "_SEN2L_" in p[0].name
    p = zeit.save_force_tsa(cube, tmp_path / "b", name="TSI", index="NDVI", grid=cube, date_range=RANGE, tiles=["X0010_Y0020"],
                            target="LNDLG")
    assert "_LNDLG_" in p[0].name
    with pytest.raises(ValueError, match="no generic FORCE sensor"):
        target_sensor(["RGB", "LND08"])
    with pytest.raises(ValueError, match="unknown sensor"):
        target_sensor(["SENTINEL"])
    with pytest.raises(ValueError, match="unknown target sensor"):
        zeit.save_force_tsa(cube, tmp_path / "c", name="TSI", index="NDVI", grid=cube, date_range=RANGE, target="SEN2X")


def test_date_and_doy_ranges_in_the_name(tmp_path, tsi):
    p = zeit.save_force_tsa(tsi, tmp_path, name="TSI", index="NDVI", grid=tsi, sensors=["SEN2A"], tiles=["X0010_Y0020"],
                            date_range=("2018-03-05", "2021-11-30"), doy_range=(60, 300))
    assert p[0].name == "20180305-20211130_060-300_HL_TSA_SEN2A_NDVI_TSI.tif"
    p = zeit.save_force_tsa(tsi, tmp_path / "d", name="TSI", index="NDVI", grid=tsi, sensors=["SEN2A"], tiles=["X0010_Y0020"])
    assert p[0].name.startswith("20180101-20211211_001-365_")                  # the first and the last date of the series


# ---- the products ----------------------------------------------------------------------------------------------------------

def test_stm(tmp_path, tsi):
    names = ["min", "p1", "p10", "p25", "median", "p75", "p90", "p99", "max", "mean", "std", "range", "iqr", "skew", "kurtosis",
             "count"]
    stm = zeit.temporal_metrics(tsi, names, n_jobs=2)
    zeit.save_force_tsa(stm, tmp_path, index="NDVI", grid=tsi, sensors=["SEN2A"], date_range=RANGE)       # the name: STM
    whole = _stitch(tmp_path, "STM")
    _, desc = _tile_values(tmp_path, "X0010_Y0020", "STM")
    assert desc == ["MIN", "Q01", "Q10", "Q25", "Q50", "Q75", "Q90", "Q99", "MAX", "AVG", "STD", "RNG", "IQR", "SKW", "KRT", "NUM"]
    v = {m: stm.sel(metric=m).values.astype(np.float64) for m in names}
    ok = ~np.isnan(v["mean"])
    assert (whole[names.index("mean")][ok] == np.trunc(v["mean"][ok])).all()
    assert (whole[names.index("p10")][ok] == np.trunc(v["p10"][ok])).all()
    # FORCE's range and IQR are differences of truncated values; the moments times 1000, clamped to 30000
    assert (whole[names.index("range")][ok] == (np.trunc(v["max"]) - np.trunc(v["min"]))[ok]).all()
    assert (whole[names.index("iqr")][ok] == (np.trunc(v["p75"]) - np.trunc(v["p25"]))[ok]).all()
    sk = np.clip(v["skew"] * 1000, -30000, 30000)
    good = ok & ~np.isnan(sk)
    assert (whole[names.index("skew")][good] == np.trunc(sk[good])).all()
    assert (whole[names.index("count")][ok] == v["count"][ok]).all()
    # the pixel without values: no data in every band
    assert (whole[:, 0, 0] == -9999).all()
    # the constant pixel: standard deviation 0, skewness and kurtosis 0/0 are 0 as FORCE's (short) of a NaN
    assert whole[names.index("std"), 0, 1] == 0 and whole[names.index("skew"), 0, 1] == 0
    assert whole[names.index("kurtosis"), 0, 1] == 0 and whole[names.index("mean"), 0, 1] == 5000


def test_folds(tmp_path, tsi):
    fby = zeit.temporal_metrics(tsi, ["mean", "std"], by="year", n_jobs=2)
    with pytest.raises(ValueError, match="choose it with metric="):
        zeit.save_force_tsa(fby, tmp_path, index="NDVI", grid=tsi, sensors=["SEN2A"], date_range=RANGE)
    zeit.save_force_tsa(fby, tmp_path, index="NDVI", grid=tsi, sensors=["SEN2A"], date_range=RANGE, metric="mean")
    whole = _stitch(tmp_path, "FBY")
    _, desc = _tile_values(tmp_path, "X0010_Y0020", "FBY")
    assert desc == ["YEAR-2018", "YEAR-2019", "YEAR-2020", "YEAR-2021"]
    mean = fby.sel(metric="mean").values
    assert (whole[~np.isnan(mean)] == np.trunc(mean[~np.isnan(mean)])).all() and (whole[np.isnan(mean)] == -9999).all()
    with _open(tmp_path, "X0010_Y0021", "FBY") as ds:
        assert ds.tags(2, ns="FORCE") == {"Domain": "NDVI_FBY", "Wavelength": "2019.000", "Wavelength_unit": "year",
                                          "Scale": "10000.000", "Sensor": "BLEND", "Date": "2019-01-01T00:00:00.0Z"}
    # the other periods: descriptions, wavelength unit and the date FORCE gives them (the year 2000)
    for by, code, first, last, unit in (("quarter", "FBQ", "QUARTER-1", "QUARTER-4", "quarter"), ("month", "FBM", "MONTH-01", "MONTH-12", "month"),
                                        ("week", "FBW", "WEEK-01", "WEEK-52", "week"), ("doy", "FBD", "DOY-001", "DOY-365", "day of year")):
        fold = zeit.temporal_metrics(tsi, ["mean"], by=by, n_jobs=2)
        out = tmp_path / by
        zeit.save_force_tsa(fold, out, index="NDVI", grid=tsi, sensors=["SEN2A"], date_range=RANGE)
        values, desc = _tile_values(out, "X0010_Y0020", code)
        assert desc[0] == first and desc[-1] == last and len(desc) == values.shape[0]
        with _open(out, "X0010_Y0020", code) as ds:
            assert ds.tags(1, ns="FORCE")["Wavelength_unit"] == unit
    with _open(tmp_path / "week", "X0010_Y0020", "FBW") as ds:
        assert ds.tags(52, ns="FORCE")["Date"] == "2000-12-24T00:00:00.0Z" and ds.tags(52, ns="FORCE")["Wavelength"] == "52.000"
    with _open(tmp_path / "quarter", "X0010_Y0020", "FBQ") as ds:
        assert ds.tags(4, ns="FORCE")["Date"] == "2000-10-01T00:00:00.0Z"


def test_fold_count_and_moments(tmp_path, tsi):
    fold = zeit.temporal_metrics(tsi, ["count"], by="quarter", n_jobs=2)
    zeit.save_force_tsa(fold, tmp_path, index="NDVI", grid=tsi, sensors=["SEN2A"], date_range=RANGE)
    whole = _stitch(tmp_path, "FBQ")
    n = fold.sel(metric="count").values
    assert (whole[:, 0, 0] == -9999).all()                                   # no value: FORCE's NUM is no data
    assert (whole[n > 0] == n[n > 0]).all()
    skew = zeit.temporal_metrics(tsi, ["skew"], by="year", n_jobs=2)
    out = tmp_path / "s"
    zeit.save_force_tsa(skew, out, index="NDVI", grid=tsi, sensors=["SEN2A"], date_range=RANGE)
    x = skew.sel(metric="skew").values
    ok = ~np.isnan(x)
    assert (_stitch(out, "FBY")[ok] == np.trunc(np.clip(x[ok] * 1000, -30000, 30000))).all()


def test_polar_metrics_trend_and_change(tmp_path, tsi):
    metrics = ["DSS", "DPY", "DPV", "VPS", "LGS", "IGS", "RMR"]
    pol = zeit.polar_metrics(tsi, metrics, n_jobs=2)
    zeit.save_force_tsa(pol, tmp_path, index="NDVI", grid=tsi, sensors=["SEN2A"], date_range=RANGE)
    assert sorted(p.name.split("_NDVI_")[1] for p in (tmp_path / "X0010_Y0020").glob("*.tif")) == sorted(
        f"{m}-POL.tif" for m in metrics)
    years = np.arange(4)
    for m in metrics:
        values, desc = _tile_values(tmp_path, "X0010_Y0020", f"{m}-POL")
        assert desc == ["YEAR-2018", "YEAR-2019", "YEAR-2020", "YEAR-2021"]
        x = pol.sel(metric=m).values.astype(np.float64)
        if m in ("DSS", "DPY"):
            x = x + 365.0 * years[:, None, None]                              # FORCE's dates: from 1 January of the first year
        want = np.where(np.isnan(x), -9999, np.trunc(x)).astype(np.int64)
        assert (_stitch(tmp_path, f"{m}-POL") == want).all()
    with _open(tmp_path, "X0010_Y0020", "VPS-POL") as ds:
        assert ds.tags(3, ns="FORCE")["Date"] == "2020-01-01T00:00:00.0Z" and ds.tags(3, ns="FORCE")["Domain"] == "NDVI_VPS-POL"
    # the trend of a value metric: TRO, with RSQ times 10000
    series = np.trunc(pol.sel(metric="VPS")).astype("float32")
    trend = zeit.linear_trend(series, n_jobs=2)
    zeit.save_force_tsa(trend, tmp_path, name="VPS-TRO", index="NDVI", grid=tsi, sensors=["SEN2A"], date_range=RANGE)
    t, desc = _tile_values(tmp_path, "X0010_Y0020", "VPS-TRO")
    assert desc == list(TREND_BANDS)
    for k, v in enumerate(("mean", "offset", "slope", "pct_gain", "abs_gain", "rsq", "sig", "rmse", "mae", "maxe", "num", "len")):
        x = trend[v].values[:N, :N].astype(np.float64) * (10000 if v == "rsq" else 1)
        ok = ~np.isnan(x)
        assert (t[k][ok] == np.trunc(x[ok])).all(), v
    # the change of a value metric: CAO, YEAR-OF-CHANGE the year, LOSS from the truncated change and offset
    change = zeit.cat(series, n_jobs=2)
    zeit.save_force_tsa(change, tmp_path, name="VPS-CAO", index="NDVI", grid=tsi, sensors=["SEN2A"], date_range=RANGE)
    c, desc = _tile_values(tmp_path, "X0010_Y0020", "VPS-CAO")
    assert desc == list(CAT_BANDS)
    ok = ~np.isnan(change["change"].values[:N, :N])
    assert (c[0][ok] == np.trunc(change["change"].values[:N, :N][ok])).all()
    year = change["change_time"].values[:N, :N][ok]
    assert (c[2][ok] == year).all() and set(np.unique(year)) <= {2018.0, 2019.0, 2020.0, 2021.0}
    offset = c[CAT_BANDS.index("TOTAL-OFFSET")].astype(np.float32)
    with np.errstate(all="ignore"):
        loss = np.where(offset > 0, np.trunc(c[0].astype(np.float32) / np.where(offset > 0, offset, 1) * np.float32(100)), 0)
    assert (c[1][ok] == loss[ok]).all()
    rsq = CAT_BANDS.index("TOTAL-RSQ")
    x = change["total_rsq"].values[:N, :N] * 10000
    good = ~np.isnan(x)
    assert (c[rsq][good] == np.trunc(x[good])).all()
    # a dict of results for TRO
    zeit.save_force_tsa({"VPS": trend, "LGS": zeit.linear_trend(pol.sel(metric="LGS"), n_jobs=2)}, tmp_path / "d", name="TRO",
                        index="NDVI", grid=tsi, sensors=["SEN2A"], date_range=RANGE)
    assert sorted(p.name.split("_NDVI_")[1] for p in (tmp_path / "d" / "X0011_Y0021").glob("*.tif")) == ["LGS-TRO.tif", "VPS-TRO.tif"]


def test_trend_of_polar_dates_in_continuous_days(tmp_path, tsi):
    """FORCE reads the nine polar dates in continuous days (in_ce): mean, slope times 1000, gains and R-squared change."""
    xs, ys = _coords()
    dates = np.array([[100.0, 100.5, 101.0, 101.5, 102.0], [100.0, 100.5, np.nan, 101.5, 102.0]])
    series = np.empty((5, 2 * N, 2 * N), np.float32)
    series[:, :, :N] = dates[0][:, None, None]
    series[:, :, N:] = dates[1][:, None, None]
    da = xr.DataArray(series, dims=("year", "y", "x"), coords={"year": np.arange(2018, 2023), "y": ys, "x": xs}, attrs=_attrs())
    trend = zeit.linear_trend(da, n_jobs=1)
    with pytest.raises(ValueError, match="series="):
        zeit.save_force_tsa(trend, tmp_path, name="DSS-TRO", index="NDVI", grid=da, sensors=["SEN2A"], date_range=RANGE)
    zeit.save_force_tsa(trend, tmp_path, name="DSS-TRO", index="NDVI", grid=da, sensors=["SEN2A"], date_range=RANGE, series=da)
    t, _ = _tile_values(tmp_path, "X0010_Y0020", "DSS-TRO")
    mean, offset, slope, pct, gain, rsq, sig = (t[TREND_BANDS.index(b), 0, 0] for b in TREND_BANDS[:7])
    assert slope == 500 and gain == 2500 and offset == 100         # (slope - 365 + 365) per year times 1000, times 5 steps
    assert mean == 101 and rsq == 10000 and pct == int(np.float32(500) * 5 / 100 * 100)
    # a missing step moves the mean of the continuous days (the steps' positions)
    cont = np.array([100.0, 100.5, 101.5, 102.0]) + 365.0 * np.array([0, 1, 3, 4])
    want_mean = int(np.trunc(cont.mean() - (365 * 4) // 2))
    t2, _ = _tile_values(tmp_path, "X0011_Y0020", "DSS-TRO")
    assert t2[0, 0, 0] == want_mean


def test_polar_coordinates(tmp_path, tsi):
    pct = zeit.polar_coordinates(tsi, n_jobs=2)
    written = zeit.save_force_tsa(pct, tmp_path, index="NDVI", grid=tsi, sensors=["SEN2A"], date_range=RANGE)
    assert sorted({p.name.split("_NDVI_")[1] for p in written}) == ["PCX.tif", "PCY.tif"]
    x = _stitch(tmp_path, "PCX")
    want = np.trunc(pct.sel(component="x").values.astype(np.float64))
    ok = ~np.isnan(want)
    assert (x[ok] == want[ok]).all()
    # a pixel without any value is 0 (FORCE: v = nodata < 0 is 0), not no data
    assert (x[:, 0, 0] == 0).all() and (_stitch(tmp_path, "PCY")[:, 0, 0] == 0).all()
    _, desc = _tile_values(tmp_path, "X0010_Y0020", "PCX")
    assert desc[0] == "20180101" and len(desc) == 91
    only = zeit.save_force_tsa(pct.sel(component="y"), tmp_path / "y", name="PCY", index="NDVI", grid=tsi, sensors=["SEN2A"],
                               date_range=RANGE)
    assert only[0].name.endswith("_PCY.tif")


def test_name_is_guessed_from_zeit_products(tmp_path, tsi):
    stm = zeit.temporal_metrics(tsi, ["mean"], n_jobs=1)
    fbm = zeit.temporal_metrics(tsi, ["mean"], by="month", n_jobs=1)
    pol = zeit.polar_metrics(tsi, ["VPS"], n_jobs=1)
    rbf = zeit.interpolate(tsi, "linear", step=16, n_jobs=1)
    got = {}
    for key, prod in (("STM", stm), ("FBM", fbm), ("POL", pol), ("TSI", rbf)):
        p = zeit.save_force_tsa(prod, tmp_path / key, index="NDVI", grid=tsi, sensors=["LND08"], date_range=RANGE,
                                tiles=["X0010_Y0020"])
        got[key] = p[0].name.split("_NDVI_")[1]
    assert got == {"STM": "STM.tif", "FBM": "FBM.tif", "POL": "VPS-POL.tif", "TSI": "TSI.tif"}


# ---- the errors -------------------------------------------------------------------------------------------------------------

def test_errors(tmp_path, tsi):
    stm = zeit.temporal_metrics(tsi, ["mean"], n_jobs=1)
    kw = dict(index="NDVI", grid=tsi, sensors=["SEN2A"], date_range=RANGE)
    with pytest.raises(ValueError, match="unknown FORCE product"):
        zeit.save_force_tsa(stm, tmp_path, name="XYZ", **kw)
    with pytest.raises(ValueError, match="unknown FORCE product"):
        zeit.save_force_tsa(stm, tmp_path, name="DSS-POLY", **kw)
    with pytest.raises(ValueError, match="name= is needed"):
        zeit.save_force_tsa(tsi.rename("x"), tmp_path, **kw)
    with pytest.raises(ValueError, match="index= is needed"):
        zeit.save_force_tsa(stm, tmp_path, grid=tsi, sensors=["SEN2A"], date_range=RANGE)
    with pytest.raises(ValueError, match="date_range= is needed"):
        zeit.save_force_tsa(stm, tmp_path, index="NDVI", grid=tsi, sensors=["SEN2A"])
    with pytest.raises(ValueError, match="no datacube grid"):
        bare = xr.DataArray(tsi.values, dims=tsi.dims, coords=dict(tsi.coords))
        zeit.save_force_tsa(bare, tmp_path, name="TSI", index="NDVI", sensors=["SEN2A"], date_range=RANGE)
    with pytest.raises(FileNotFoundError):
        zeit.save_force_tsa(tsi, tmp_path, name="TSI", index="NDVI", grid=tmp_path / "nowhere", sensors=["SEN2A"], date_range=RANGE)
    with pytest.raises(ValueError, match="sensor"):
        zeit.save_force_tsa(tsi, tmp_path, name="TSS", index="NDVI", grid=tsi, sensors=["SEN2A", "SEN2B"], date_range=RANGE)
    with pytest.raises(ValueError, match="statistic"):
        zeit.save_force_tsa(zeit.temporal_metrics(tsi, ["p0"], n_jobs=1), tmp_path, **kw)
    with pytest.raises(ValueError, match="FBY needs a product along 'year'"):
        zeit.save_force_tsa(zeit.temporal_metrics(tsi, ["mean"], by="month", n_jobs=1), tmp_path, name="FBY", metric="mean", **kw)
    with pytest.raises(ValueError, match="unknown polar metric"):
        zeit.save_force_tsa({"XXX": zeit.linear_trend(tsi.rename(time="year").isel(year=slice(0, 5)), n_jobs=1)}, tmp_path,
                            name="TRO", **kw)
    with pytest.raises(ValueError, match="no tile to write"):
        zeit.save_force_tsa(tsi, tmp_path, name="TSI", tiles=["X0099_Y0099"], index="NDVI", grid=tsi, sensors=["SEN2A"],
                            date_range=RANGE)


def _attrs_only():
    """A grid without sensors: the dict of ``read_datacube_definition``."""
    return {"wkt": WKT, "origin_geo": (15.0, 45.15), "origin_map": (500000.0, 5000000.0), "tile_size": (240.0, 240.0)}


def test_cube_off_the_grid(tmp_path):
    xs, ys = _coords()
    cube = xr.DataArray(np.zeros((1, 2 * N, 2 * N), np.float32), dims=("time", "y", "x"),
                        coords={"time": pd.DatetimeIndex(["2018-01-01"]), "y": ys, "x": xs + 7.0}, attrs=_attrs())
    with pytest.raises(ValueError, match="not on the pixel grid"):
        zeit.save_force_tsa(cube, tmp_path, name="TSI", index="NDVI", grid=cube, sensors=["SEN2A"], date_range=RANGE)
    cube = xr.DataArray(np.zeros((1, 2 * N, 2 * N), np.float32), dims=("time", "y", "x"),
                        coords={"time": pd.DatetimeIndex(["2018-01-01"]), "y": ys[::-1], "x": xs}, attrs=_attrs())
    with pytest.raises(ValueError, match="must decrease"):
        zeit.save_force_tsa(cube, tmp_path, name="TSI", index="NDVI", grid=cube, sensors=["SEN2A"], date_range=RANGE)


# ---- from FORCE's ARD cube ----------------------------------------------------------------------------------------------------

def test_round_trip_from_load_force_ard(tmp_path):
    """load_force_ard -> index -> TSS -> save_force_tsa, with the grid and the sensors of the cube."""
    ard = tmp_path / "ard"
    ard.mkdir()
    (ard / "datacube-definition.prj").write_text(DEFINITION)
    rng = np.random.default_rng(5)
    dates = [("20180105", "SEN2A"), ("20180110", "SEN2B"), ("20180120", "SEN2A")]
    for tx, ty in ((10, 20), (11, 20)):
        folder = ard / f"X{tx:04d}_Y{ty:04d}"
        folder.mkdir()
        for d, sensor in dates:
            for kind, data, nodata in (("BOA", rng.integers(500, 4000, (10, N, N)).astype("int16"), -9999),
                                       ("QAI", np.zeros((1, N, N), "int16"), 1)):
                with rasterio.open(folder / f"{d}_LEVEL2_{sensor}_{kind}.tif", "w", driver="GTiff", width=N, height=N,
                                   count=data.shape[0], dtype="int16", crs=WKT, nodata=nodata,
                                   transform=rasterio.transform.from_origin(500000.0 + tx * 240.0, 5000000.0 - ty * 240.0, RES, RES)) as dst:
                    dst.write(data)
    cube = zeit.load_force_ard(ard, sensors=["SEN2A", "SEN2B"], bands=["RED", "NIR"], chunks=None)
    ndvi = ((cube.sel(band="NIR", drop=True) - cube.sel(band="RED", drop=True))
            / (cube.sel(band="NIR", drop=True) + cube.sel(band="RED", drop=True))) * 10000
    out = tmp_path / "higher"
    written = zeit.save_force_tsa(ndvi, out, name="TSS", index="NDVI", grid=cube, date_range=("2018-01-01", "2018-12-31"))
    assert {p.name for p in written} == {"20180101-20181231_001-365_HL_TSA_SEN2L_NDVI_TSS.tif"}
    assert sorted(p.parent.name for p in written) == ["X0010_Y0020", "X0011_Y0020"]
    values, desc = _tile_values(out, "X0011_Y0020", "TSS")
    assert desc == ["20180105_SEN2A", "20180110_SEN2B", "20180120_SEN2A"]
    want = np.trunc(ndvi.values[:, :, N:])
    assert (values == want).all()
    assert read_datacube_definition(out)["origin_map"] == (500000.0, 5000000.0)


def test_radar_products_have_no_reflectance_scale(tmp_path, tsi):
    zeit.save_force_tsa(tsi, tmp_path, name="TSI", index="VV", target="S1AID", grid=tsi, date_range=RANGE)
    with _open(tmp_path, "X0010_Y0020", "TSI") as ds:
        tags = ds.tags(1, ns="FORCE")
    assert "Scale" not in tags and tags["Domain"] == "VV_TSI"
