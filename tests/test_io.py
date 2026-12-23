import json
import os

import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
from rasterio.transform import from_origin

import zeit
from zeit.io import load_raster, save_raster

TRANSFORM = from_origin(-63.0, -10.0, 0.001, 0.001)


def write_stack(path, array, descriptions=None, nodata=None, tags=None, crs="EPSG:4326"):
    count = array.shape[0]
    profile = dict(driver="GTiff", height=array.shape[1], width=array.shape[2], count=count,
                   dtype=array.dtype.name, crs=crs, transform=TRANSFORM)
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array)
        for i, desc in enumerate(descriptions or [], start=1):
            dst.set_band_description(i, desc)
        if tags:
            dst.update_tags(**tags)
    return str(path)


@pytest.fixture
def ndvi(tmp_path):
    rng = np.random.default_rng(0)
    array = rng.integers(2000, 9000, size=(5, 20, 30), dtype=np.int16)
    path = write_stack(tmp_path / "ndvi.tif", array, [f"yr{y}" for y in range(1985, 1990)])
    return path, array


def test_exported_at_top_level():
    assert zeit.load_raster is load_raster


def test_band_descriptions_give_the_time_axis(ndvi):
    path, array = ndvi
    cube = load_raster(path)
    assert cube.dims == ("time", "y", "x")
    assert cube.time.dt.year.values.tolist() == [1985, 1986, 1987, 1988, 1989]
    assert cube.dtype == np.int16
    assert cube.rio.crs.to_epsg() == 4326
    assert cube.rio.transform() == TRANSFORM
    np.testing.assert_array_equal(cube.values, array)
    assert cube.chunks is None


@pytest.mark.parametrize("labels, expected", [
    (["1990", "1991", "1992"], ["1990-01-01", "1991-01-01", "1992-01-01"]),
    (["year_2000", "year_2001", "year_2002"], ["2000-01-01", "2001-01-01", "2002-01-01"]),
    (["2020-01-15", "2020-02-16", "2020-03-01"], ["2020-01-15", "2020-02-16", "2020-03-01"]),
    (["20200115", "20200216", "20200301"], ["2020-01-15", "2020-02-16", "2020-03-01"]),
    (["2020_01_15", "2020_02_16", "2020_03_01"], ["2020-01-15", "2020-02-16", "2020-03-01"]),
    (["NDVI_2020-01-15", "NDVI_2020-02-16", "NDVI_2020-03-01"], None),  # a date_band stack
])
def test_description_layouts(tmp_path, labels, expected):
    path = write_stack(tmp_path / "s.tif", np.ones((3, 4, 5), dtype=np.float32), labels)
    cube = load_raster(path)
    if expected is None:
        assert cube.dims == ("time", "band", "y", "x")
        assert cube.band.values.tolist() == ["NDVI"]
    else:
        assert cube.dims == ("time", "y", "x")
        assert [str(t)[:10] for t in cube.time.values] == expected


def test_date_band_descriptions_give_a_4d_cube(tmp_path):
    labels = [f"{d}_{b}" for d in ("2021-01-01", "2021-02-01") for b in ("red", "nir")]
    array = np.arange(4 * 3 * 3, dtype=np.int16).reshape(4, 3, 3)
    cube = load_raster(write_stack(tmp_path / "s.tif", array, labels))
    assert cube.dims == ("time", "band", "y", "x")
    assert cube.band.values.tolist() == ["red", "nir"]   # the file's order, not alphabetical
    np.testing.assert_array_equal(cube.sel(time="2021-02-01", band="nir").values, array[3])
    np.testing.assert_array_equal(cube.sel(time="2021-01-01", band="red").values, array[0])


def test_start_year_and_dates(tmp_path):
    path = write_stack(tmp_path / "plain.tif", np.ones((4, 3, 3), dtype=np.int16))
    assert load_raster(path).dims == ("band", "y", "x")  # no dates: the algorithms ask for them
    assert load_raster(path, start_year=2001).time.dt.year.values.tolist() == [2001, 2002, 2003, 2004]
    cube = load_raster(path, dates=["2020-05-01", "2020-06-01", "2020-07-01", "2020-08-01"])
    assert cube.time.dt.month.values.tolist() == [5, 6, 7, 8]
    assert load_raster(path, dates=[1990, 1991, 1992, 1993]).time.dt.year.values[0] == 1990
    with pytest.raises(ValueError, match="dates for"):
        load_raster(path, dates=[1990, 1991])
    with pytest.raises(ValueError, match="not both"):
        load_raster(path, dates=[1, 2, 3, 4], start_year=1990)


def test_dates_override_descriptions(ndvi):
    path, _ = ndvi
    assert load_raster(path, start_year=2000).time.dt.year.values[0] == 2000


def test_time_tag_and_sidecar_csv(tmp_path):
    times = ["2019-03-01", "2019-04-01", "2019-05-01"]
    path = write_stack(tmp_path / "tagged.tif", np.ones((3, 3, 3), dtype=np.int16),
                       tags={"ZEIT_TIME": json.dumps(times)})
    assert [str(t)[:10] for t in load_raster(path).time.values] == times

    path = write_stack(tmp_path / "old.tif", np.ones((3, 3, 3), dtype=np.int16))
    pd.DataFrame({"Date": times}).to_csv(tmp_path / "old_dates.csv", index=False)
    assert [str(t)[:10] for t in load_raster(path).time.values] == times


def test_band_selection(ndvi):
    path, array = ndvi
    cube = load_raster(path, band=[2, 3])
    assert cube.time.dt.year.values.tolist() == [1986, 1987]
    single = load_raster(path, band=1)
    assert single.dims == ("y", "x")
    np.testing.assert_array_equal(single.values, array[0])


def test_lazy_chunks_and_clip(ndvi):
    path, array = ndvi
    lazy = load_raster(path, chunks="auto")
    assert lazy.chunks is not None
    np.testing.assert_array_equal(lazy.values, array)

    x0, y1 = -63.0, -10.0
    part = load_raster(path, clip=(x0, y1 - 0.0099, x0 + 0.0099, y1))
    assert part.sizes["y"] == 10 and part.sizes["x"] == 10
    np.testing.assert_array_equal(part.values, array[:, :10, :10])


def test_masked(tmp_path):
    array = np.array([[[1.0, -9999.0], [3.0, 4.0]]] * 3, dtype=np.float32)
    path = write_stack(tmp_path / "f.tif", array, nodata=-9999)
    cube = load_raster(path, start_year=2000)
    assert np.isnan(cube.values[:, 0, 1]).all()
    assert load_raster(path, start_year=2000, masked=False).values[0, 0, 1] == -9999

    ints = write_stack(tmp_path / "i.tif", array.astype(np.int16), nodata=-9999)
    kept = load_raster(ints, start_year=2000)
    assert kept.dtype == np.int16 and kept.rio.nodata == -9999
    floats = load_raster(ints, start_year=2000, masked=True)
    assert np.issubdtype(floats.dtype, np.floating) and np.isnan(floats.values[0, 0, 1])


def test_folder_of_single_date_files(tmp_path):
    folder = tmp_path / "series"
    folder.mkdir()
    for i, d in enumerate(["20220301", "20220101", "20220201"]):
        write_stack(folder / f"LC08_{d}_ndvi.tif", np.full((1, 3, 3), i, dtype=np.int16))
    cube = load_raster(str(folder))
    assert cube.dims == ("time", "y", "x")
    assert cube.time.dt.month.values.tolist() == [1, 2, 3]  # sorted by date
    assert cube.isel(time=0).values[0, 0] == 1
    assert load_raster(str(folder / "*.tif")).sizes["time"] == 3
    files = sorted(str(p) for p in folder.iterdir())
    assert load_raster(files).sizes["time"] == 3


@pytest.mark.parametrize("name, expected, rest", [
    ("CHIRPS_2001-02", "2001-02-01", "CHIRPS"),
    ("precip_2001_02", "2001-02-01", "precip"),
    ("evi_200102", "2001-02-01", "evi"),
    ("CHIRPS-2.0.2001.02", "2001-02-01", "CHIRPS-2.0"),
    ("ERA5_2001", "2001-01-01", "ERA5"),
    ("2001-12", "2001-12-01", ""),
    ("S2A_MSIL2A_20230105T143731_N0509_R096_T20LKP_20230105T185050", "2023-01-05", None),
    ("LC08_L2SP_221071_20230105_20230112_02_T1", "2023-01-05", None),
    ("MOD13Q1.A2001017.h12v10.061.2020290123456", "2001-01-17", None),
    ("scene_2023-01-05_red", "2023-01-05", "scene__red"),
    ("evi_20010230", None, None),  # not a date, and not a month either
    ("evi_2001-02-30", "2001", None),  # an impossible day is not read as a month
    ("tile_221071_2001", "2001-01-01", None),
    ("evi_200113", None, None),  # month 13
    ("tile_218012", None, None),  # a path/row, not December 2180
])
def test_find_date_layouts(name, expected, rest):
    from zeit._time import find_date

    found = find_date(name)
    if expected is None:
        assert found is None
        return
    if expected == "2001":  # only checks that the month is not taken from the invalid date
        assert found is None or found[0].day == 1 and found[0].month == 1
        return
    assert found[0] == pd.Timestamp(expected)
    if rest is not None:
        assert found[1] == rest


def test_folder_of_monthly_files_without_date_format(tmp_path):
    styles = ("CHIRPS_{y}-{m:02d}", "precip_{y}_{m:02d}", "evi_{y}{m:02d}", "CHIRPS-2.0.{y}.{m:02d}")
    for n, style in enumerate(styles):
        folder = tmp_path / f"style{n}"
        folder.mkdir()
        for m in range(1, 13):
            write_stack(folder / (style.format(y=2001, m=m) + ".tif"), np.full((1, 3, 3), m, dtype=np.int16))
        cube = load_raster(str(folder))
        assert cube.sizes["time"] == 12, style
        assert cube.time.dt.month.values.tolist() == list(range(1, 13)), style
        assert (cube.time.dt.year.values == 2001).all() and (cube.time.dt.day.values == 1).all()
        assert cube.isel(time=4).values[0, 0] == 5


def test_folder_with_pattern_and_bands(tmp_path):
    for d in ("20220101", "20220115"):
        for b in ("B02", "B03"):
            write_stack(tmp_path / f"S2_{d}_{b}.tif", np.ones((1, 3, 3), dtype=np.uint16))
    cube = load_raster(str(tmp_path), pattern=r"_(?P<date>\d{8})_(?P<band>B\d{2})\.tif$")
    assert cube.dims == ("time", "band", "y", "x")
    assert cube.band.values.tolist() == ["B02", "B03"]
    assert cube.sizes["time"] == 2


def test_folder_errors(tmp_path):
    write_stack(tmp_path / "a.tif", np.ones((1, 3, 3), dtype=np.int16))
    write_stack(tmp_path / "b.tif", np.ones((1, 3, 3), dtype=np.int16))
    with pytest.raises(ValueError, match="no date found"):
        load_raster(str(tmp_path))
    assert load_raster(str(tmp_path), start_year=2010).time.dt.year.values.tolist() == [2010, 2011]

    other = tmp_path / "grid"
    other.mkdir()
    write_stack(other / "x_2001.tif", np.ones((1, 3, 3), dtype=np.int16))
    write_stack(other / "x_2002.tif", np.ones((1, 4, 3), dtype=np.int16))
    with pytest.raises(ValueError, match="grid"):
        load_raster(str(other))
    with pytest.raises(FileNotFoundError):
        load_raster(str(tmp_path / "missing.tif"))


def test_xarray_and_numpy_inputs(ndvi):
    path, array = ndvi
    reference = load_raster(path)

    da = xr.DataArray(array, dims=("t", "lat", "lon"), coords={"t": [2000, 2001, 2002, 2003, 2004]})
    cube = load_raster(da)
    assert cube.dims == ("time", "y", "x")
    assert cube.time.dt.year.values[0] == 2000

    cube = load_raster(array, start_year=1985, like=path)
    assert cube.dims == ("time", "y", "x")
    assert cube.rio.crs.to_epsg() == 4326
    np.testing.assert_allclose(cube.x.values, reference.x.values)

    ds = xr.Dataset({"ndvi": reference})
    assert load_raster(ds).dims == ("time", "y", "x")

    with pytest.raises(ValueError, match="cells"):
        load_raster(array[:, :5], start_year=1985, like=path)


def test_zarr_and_netcdf_round_trip(ndvi, tmp_path):
    path, array = ndvi
    cube = load_raster(path)
    store = str(tmp_path / "cube.zarr")
    cube.to_dataset(name="data").to_zarr(store, mode="w")
    back = load_raster(store)
    assert back.dims == ("time", "y", "x")
    assert back.time.dt.year.values.tolist() == cube.time.dt.year.values.tolist()
    np.testing.assert_array_equal(back.values, array)

    nc = str(tmp_path / "cube.nc")
    try:
        cube.to_dataset(name="data").to_netcdf(nc)
    except (ImportError, ValueError):
        pytest.skip("no netCDF engine installed")
    assert load_raster(nc).dims == ("time", "y", "x")


@pytest.mark.parametrize("suffix", [".nc", ".zarr"])
def test_a_cube_with_attributes_the_format_cannot_hold_is_written(ndvi, tmp_path, suffix):
    """build_time_series leaves stackstac's RasterSpec in the attributes: the cube could not be saved."""
    from collections import namedtuple
    if suffix == ".nc" and not {"netcdf4", "h5netcdf", "scipy"} & set(xr.backends.list_engines()):
        pytest.skip("no netCDF engine installed")
    spec = namedtuple("RasterSpec", "epsg bounds")(32720, (0.0, 0.0, 1.0, 1.0))
    cube = load_raster(ndvi[0])
    cube["time"] = cube.time.values.astype("datetime64[ns]") + np.timedelta64(35_612_345_678_000, "ns")   # 09:53:32.3
    cube.attrs.update(spec=spec, orbit="83 descending", resolution=10.0, flag=True, nothing=None, box=(1.0, 2.0),
                      transform=cube.rio.transform())
    cube["x"].attrs["spec"] = spec
    lists = np.empty(cube.sizes["time"], dtype=object)
    lists[:] = [["VV", "VH"]] * len(lists)
    cube = cube.assign_coords({"sar:polarizations": ("time", lists), "proj:shape": ((), None),
                               "sat:relative_orbit": ("time", np.full(len(lists), 83))})
    before = dict(cube.attrs)
    back = load_raster(str(save_raster(cube, tmp_path / f"cube{suffix}")))
    np.testing.assert_array_equal(back.values, ndvi[1])
    assert abs(back.time.values - cube.time.values).max() <= np.timedelta64(1, "us")
    assert back.attrs["orbit"] == "83 descending" and back.attrs["resolution"] == 10.0
    assert "32720" in back.attrs["spec"] and list(back.attrs["box"]) == [1.0, 2.0]
    assert back["sat:relative_orbit"].values.tolist() == [83] * len(lists)
    assert back["sat:relative_orbit"].attrs == {}
    assert "VV" in str(back["sar:polarizations"].values[0]) and cube["sar:polarizations"].values[0] == ["VV", "VH"]
    assert back.rio.write_crs(32720).rio.transform() == cube.rio.transform()     # what every algorithm does to a result
    assert cube.attrs == before and cube.attrs["spec"] is spec and cube["x"].attrs["spec"] is spec


def test_an_integer_map_made_from_a_float_cube_is_written(tmp_path):
    """``(cube < x).astype("uint8")`` keeps the cube's NaN nodata, which no integer can hold."""
    cube = xr.DataArray(np.array([[1.0, np.nan], [3.0, 4.0]], "float32"), dims=("y", "x"),
                        coords={"y": [15.0, 5.0], "x": [5.0, 15.0]}).rio.write_crs(32720)
    for where in ("attrs", "encoding"):
        mask = cube.rio.write_nodata(np.nan, encoded=where == "encoding")
        attrs, encoding = dict(mask.attrs), dict(mask.encoding)
        mask = (mask > 2).astype("uint8")
        mask.attrs, mask.encoding = attrs, encoding
        with rasterio.open(save_raster(mask, tmp_path / f"{where}.tif")) as src:
            assert src.nodata is None and src.dtypes == ("uint8",)
            np.testing.assert_array_equal(src.read(1), [[0, 0], [1, 1]])
        np.testing.assert_array_equal(zeit.mmu_sieve(mask, 1), [[0, 0], [1, 1]])
        polygons = zeit.polygonize(mask, min_pixels=1)
        assert float(polygons[polygons.value == 1].area.sum()) == 200


def test_validate_warnings(tmp_path):
    array = np.random.rand(2, 5, 5).astype(np.float32)
    path = write_stack(tmp_path / "small.tif", array)
    with pytest.warns(UserWarning) as record:
        load_raster(path, validate="landtrendr")
    messages = [str(w.message) for w in record]
    assert any("annual time series" in m for m in messages)
    assert any("unscaled" in m for m in messages)
    with pytest.warns(UserWarning, match="dense time series"):
        load_raster(path, validate="ccdc")
    with pytest.raises(ValueError, match="validate"):
        load_raster(path, validate="bogus")


def test_save_then_load_keeps_data(tmp_path):
    array = np.random.randint(0, 10000, size=(10, 50, 50), dtype=np.int16)
    file_path = str(tmp_path / "dummy_stack.tif")
    save_raster(array, file_path)
    cube = load_raster(file_path)
    assert cube.shape == (10, 50, 50)
    np.testing.assert_array_equal(cube.values, array)


# ---------------------------------------------------------------------------
# save_raster
# ---------------------------------------------------------------------------

def test_save_returns_path_and_adds_extension(ndvi, tmp_path):
    path, _ = ndvi
    cube = load_raster(path)
    out = save_raster(cube.isel(time=0), tmp_path / "out" / "first")
    assert out == tmp_path / "out" / "first.tif" and out.exists()
    assert zeit.save_raster is save_raster


def test_round_trip_keeps_dates_georef_and_type(ndvi, tmp_path):
    path, array = ndvi
    cube = load_raster(path)
    out = save_raster(cube, tmp_path / "copy.tif")
    with rasterio.open(out) as src:
        assert src.descriptions == ("1985", "1986", "1987", "1988", "1989")
        assert src.transform == TRANSFORM and src.crs.to_epsg() == 4326
        assert src.dtypes[0] == "int16"
        assert "ZEIT_TIME" in src.tags()
    back = load_raster(out)
    assert back.dims == ("time", "y", "x")
    assert back.time.values.tolist() == cube.time.values.tolist()
    np.testing.assert_array_equal(back.values, array)


def test_sub_annual_dates_use_iso_descriptions(tmp_path):
    times = pd.to_datetime(["2021-01-05", "2021-02-10"])
    da = xr.DataArray(np.ones((2, 3, 3), dtype=np.float32), dims=("time", "y", "x"),
                      coords={"time": times, "y": [2.5, 1.5, 0.5], "x": [0.5, 1.5, 2.5]}).rio.write_crs(3857)
    out = save_raster(da, tmp_path / "s.tif")
    with rasterio.open(out) as src:
        assert src.descriptions == ("2021-01-05", "2021-02-10")
        assert src.transform == from_origin(0, 3, 1, 1)
    assert load_raster(out).time.values.tolist() == da.time.values.tolist()


def test_4d_cube_writes_date_band_descriptions(tmp_path):
    times = pd.to_datetime(["2021-01-01", "2021-02-01"])
    data = np.arange(2 * 2 * 3 * 3, dtype=np.int16).reshape(2, 2, 3, 3)
    da = xr.DataArray(data, dims=("time", "band", "y", "x"),
                      coords={"time": times, "band": ["red", "nir"], "y": [2.5, 1.5, 0.5], "x": [0.5, 1.5, 2.5]})
    out = save_raster(da.rio.write_crs(4326), tmp_path / "s.tif")
    with rasterio.open(out) as src:
        assert src.descriptions == ("2021-01-01_red", "2021-01-01_nir", "2021-02-01_red", "2021-02-01_nir")
    back = load_raster(out)
    assert back.dims == ("time", "band", "y", "x")
    np.testing.assert_array_equal(back.sel(band="nir").values, data[:, 1])


def test_4d_cube_saved_date_after_date(tmp_path):
    # a band x time cube is written as time x band: every band of a date together, the dates in ZEIT_TIME
    times = pd.to_datetime(["2021-01-01", "2021-02-01", "2021-03-01"])
    data = np.arange(2 * 3 * 3 * 3, dtype=np.int16).reshape(2, 3, 3, 3)
    da = xr.DataArray(data, dims=("band", "time", "y", "x"),
                      coords={"time": times, "band": ["red", "nir"], "y": [2.5, 1.5, 0.5], "x": [0.5, 1.5, 2.5]})
    out = save_raster(da.rio.write_crs(4326), tmp_path / "s.tif")
    with rasterio.open(out) as src:
        assert src.descriptions[:3] == ("2021-01-01_red", "2021-01-01_nir", "2021-02-01_red")
        assert json.loads(src.tags()["ZEIT_TIME"])[1].startswith("2021-02-01")
        np.testing.assert_array_equal(src.read(4), data[1, 1])
    back = load_raster(out)
    assert back.dims == ("time", "band", "y", "x")
    np.testing.assert_array_equal(back.sel(band="red").values, data[0])

    # other band names: the dates from the tag, the names a date's
    out = save_raster(da.rio.write_crs(4326), tmp_path / "named.tif", band_names=["r", "n"] * 3)
    back = load_raster(out)
    assert back.dims == ("time", "band", "y", "x")
    assert back.band.values.tolist() == ["r", "n"]
    np.testing.assert_array_equal(back.sel(band="n", time="2021-03-01").values, data[1, 2])


def test_sidecar_csv_of_several_bands_a_date(tmp_path):
    # 3 dates x 2 bands in 6 bands without names, the dates in a CCDC_Dates.csv (cdts' columns)
    array = np.arange(6 * 3 * 3, dtype=np.int16).reshape(6, 3, 3)
    path = write_stack(tmp_path / "CCDC.tif", array)
    pd.DataFrame({"Date": ["2020-02-04", "2020-05-26", "2020-06-20"], "Fractional_Year": [2020.09, 2020.4, 2020.47],
                  "Ordinal_Day": [737459, 737571, 737596]}).to_csv(tmp_path / "CCDC_Dates.csv", index=False)
    cube = load_raster(path)
    assert cube.dims == ("time", "band", "y", "x")
    assert cube.band.values.tolist() == [1, 2]
    assert [str(t)[:10] for t in cube.time.values] == ["2020-02-04", "2020-05-26", "2020-06-20"]
    np.testing.assert_array_equal(cube.sel(time="2020-05-26", band=2).values, array[3])

    # the bands named, the same names each date
    path = write_stack(tmp_path / "named.tif", array, ["red", "nir"] * 3)
    pd.DataFrame({"Date": ["2020-02-04", "2020-05-26", "2020-06-20"]}).to_csv(tmp_path / "named_dates.csv",
                                                                                index=False)
    cube = load_raster(path)
    assert cube.band.values.tolist() == ["red", "nir"]
    np.testing.assert_array_equal(cube.sel(time="2020-06-20", band="red").values, array[4])

    # dates that do not divide the bands: none
    path = write_stack(tmp_path / "odd.tif", array[:5])
    pd.DataFrame({"Date": ["2020-02-04", "2020-05-26"]}).to_csv(tmp_path / "odd_dates.csv", index=False)
    assert load_raster(path).dims == ("band", "y", "x")


def test_numpy_with_like_and_explicit_georef(ndvi, tmp_path):
    path, array = ndvi
    cube = load_raster(path)
    for like in (path, cube):
        out = save_raster(array[0], tmp_path / "m.tif", like=like)
        with rasterio.open(out) as src:
            assert src.transform == TRANSFORM and src.crs.to_epsg() == 4326
    out = save_raster(array[0], tmp_path / "e.tif", crs="EPSG:32721", transform=from_origin(0, 0, 30, 30))
    with rasterio.open(out) as src:
        assert src.crs.to_epsg() == 32721 and src.transform.a == 30
    with pytest.raises(ValueError, match="cells"):
        save_raster(array[0, :5], tmp_path / "bad.tif", like=path)


def test_reference_cube_is_a_deprecated_alias(ndvi, tmp_path):
    path, array = ndvi
    with pytest.warns(DeprecationWarning, match="like="):
        out = save_raster(array[0], tmp_path / "m.tif", reference_cube=load_raster(path))
    with rasterio.open(out) as src:
        assert src.transform == TRANSFORM


def test_no_georeferencing_warns(tmp_path):
    with pytest.warns(UserWarning, match="no georeferencing"):
        save_raster(np.ones((3, 3), dtype=np.uint8), tmp_path / "plain.tif")


def test_nodata_and_types(tmp_path):
    georef = dict(crs="EPSG:4326", transform=TRANSFORM)
    floats = np.array([[1.0, np.nan], [3.0, 4.0]], dtype=np.float32)
    with rasterio.open(save_raster(floats, tmp_path / "nan.tif", **georef)) as src:
        assert np.isnan(src.nodata)
    with rasterio.open(save_raster(floats, tmp_path / "fill.tif", nodata=-1, **georef)) as src:
        assert src.nodata == -1 and src.read(1)[0, 1] == -1
    with rasterio.open(save_raster(floats, tmp_path / "int.tif", dtype="int16", nodata=0, **georef)) as src:
        assert src.dtypes[0] == "int16" and src.read(1)[0, 1] == 0
    with rasterio.open(save_raster(floats > 2, tmp_path / "bool.tif", **georef)) as src:
        assert src.dtypes[0] == "uint8"
    with rasterio.open(save_raster(np.array([[1, 300]], dtype=np.int64).repeat(2, 0), tmp_path / "i64.tif", **georef)) as src:
        assert src.dtypes[0] == "uint16"
    with pytest.raises(ValueError, match="NaN"):
        save_raster(np.ones((2, 2), dtype=np.int16), tmp_path / "x.tif", nodata=np.nan, **georef)

    masked = load_raster(write_stack(tmp_path / "m.tif", np.array([[[1.0, -9999.0]]] * 2, dtype=np.float32), nodata=-9999),
                         start_year=2000)
    with rasterio.open(save_raster(masked, tmp_path / "m2.tif")) as src:
        assert src.nodata == -9999 and src.read(1)[0, 1] == -9999


def test_dict_and_dataset_to_folder_or_stack(ndvi, tmp_path):
    path, array = ndvi
    cube = load_raster(path)
    events = {"yod": array[0].astype(np.uint16), "magnitude": array[1].astype(np.float32), "scalar": 3}
    folder = save_raster(events, tmp_path / "events", like=cube)
    assert folder.is_dir()
    assert sorted(p.name for p in folder.iterdir()) == ["magnitude.tif", "yod.tif"]
    with rasterio.open(folder / "yod.tif") as src:
        assert src.dtypes[0] == "uint16" and src.transform == TRANSFORM

    stack = save_raster(events, tmp_path / "events.tif", like=cube)
    with rasterio.open(stack) as src:
        assert src.count == 2 and src.descriptions == ("yod", "magnitude")
        assert src.dtypes[0] == "float32"

    ds = xr.Dataset({"a": cube.isel(time=0, drop=True), "b": cube.isel(time=1, drop=True)})
    folder = save_raster(ds, tmp_path / "ds")
    with rasterio.open(folder / "b.tif") as src:
        assert src.transform == TRANSFORM
        np.testing.assert_array_equal(src.read(1), array[1])


def test_dask_written_block_by_block(ndvi, tmp_path):
    path, array = ndvi
    lazy = load_raster(path, chunks={"time": -1, "y": 7, "x": -1})
    out = save_raster(lazy, tmp_path / "lazy.tif")
    np.testing.assert_array_equal(load_raster(out).values, array)


def test_cog_and_other_formats(ndvi, tmp_path):
    path, array = ndvi
    cube = load_raster(path)
    cog = save_raster(cube, tmp_path / "cog.tif", driver="COG")
    assert cog.exists() and not list(tmp_path.glob("*__tmp__*"))
    np.testing.assert_array_equal(load_raster(cog).values, array)

    store = save_raster(cube, tmp_path / "cube.zarr")
    back = load_raster(store)
    assert back.time.values.tolist() == cube.time.values.tolist()
    np.testing.assert_array_equal(back.values, array)

    img = save_raster(cube.isel(time=0), tmp_path / "map.img")
    with rasterio.open(img) as src:
        assert src.driver == "HFA"


def test_save_raster_writes_category_names_and_a_colour_table(tmp_path):
    classes = np.array([[0, 1, 2], [2, 1, 0]], dtype="uint8")
    for name, driver in (("lc.tif", None), ("lc_cog.tif", "COG")):
        path = save_raster(classes, tmp_path / name, crs="EPSG:32723", transform=from_origin(0, 2, 1, 1), nodata=0,
                           categories={1: "forest", 3: "a < b"}, colors={1: "#2ca02c", 2: (31, 119, 180)},
                           driver=driver)
        with rasterio.open(path) as src:
            cmap = src.colormap(1)
            assert cmap[1] == (44, 160, 44, 255) and cmap[2] == (31, 119, 180, 255) and cmap[0] == (0, 0, 0, 0)
            assert np.array_equal(src.read(1), classes)
        xml = (tmp_path / (name + ".aux.xml")).read_text(encoding="utf-8")
        names = [part.split("</Category>")[0] for part in xml.split("<Category>")[1:]]
        assert names == ["", "forest", "", "a &lt; b"]          # index = value


def test_save_raster_categories_and_colors_are_checked(tmp_path):
    one = np.zeros((2, 2), dtype="float32")
    with pytest.raises(ValueError, match="uint8 or uint16"):
        save_raster(one, tmp_path / "a.tif", colors={1: "#000000"})
    with pytest.raises(ValueError, match="non-negative"):
        save_raster(one.astype("uint8"), tmp_path / "b.tif", categories={-1: "x"})
    with pytest.raises(ValueError, match="colour"):
        save_raster(one.astype("uint8"), tmp_path / "c.tif", colors={1: "green"})
    with pytest.raises(ValueError, match="one map"):
        save_raster({"a": xr.DataArray(one, dims=("y", "x"))}, tmp_path / "d", categories={1: "x"})


@pytest.mark.parametrize("ids, bands", [
    (["S1B_IW_GRDH_1SDV_20210606T094849_20210606T094914_027234_0340D3_E46A",
      "S1A_IW_GRDH_1SDV_20210612T094937_20210612T095002_038305_04853B_06D6"], ["VV", "VH"]),
    (["1_1_LC08_217076_20200105", "1_2_LE07_217076_20200113"], ["SR_B2", "SR_B3"]),
    (["20240101T131239_20240101T131240_T23KPQ", "20240106T131241_20240106T131242_T23KPQ"], ["blue", "red"]),
    (["1_T23KPQ_20240101T130000", "2_T23KPQ_20240106T130001"], ["NDVI"]),
])
def test_scene_ids_of_an_earth_engine_stack_are_not_part_of_the_band_names(ids, bands):
    from zeit._time import dates_from_labels

    dates, names = dates_from_labels([f"{i}_{b}" for i in ids for b in bands])
    assert names == bands * 2 and len(dates.unique()) == 2


def test_band_names_that_repeat_or_do_not_match_stay_as_they_are():
    from zeit._time import dates_from_labels

    for labels in (["2020-01-05_S2_red", "2020-01-05_S2_nir", "2020-02-05_S2_red", "2020-02-05_S2_nir"],
                   ["2020-01-05_red", "2020-02-05_nir"], ["2020-01-05_red", "2020-01-05_nir", "2020-02-05_red"]):
        assert dates_from_labels(labels)[1] == [lab[11:] for lab in labels]
