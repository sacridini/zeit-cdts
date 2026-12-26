"""Stacks with two images on the same date (Landsat 7 and 9, HLS L30 and S30): each is a time step of its own."""
import warnings

import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr

import zeit
from zeit._time import dates_from_labels

LANDSAT = ["1_1_LC08_193023_20230603", "1_2_LC09_192023_20230604", "2_2_LE07_192024_20230611", "1_2_LC09_193023_20230611"]
HLS = ["2_T32UQD_20230602T100601", "1_T32UQD_20230602T100153", "1_T32UQD_20230604T095549"]
S2 = ["20230602T100601_20230602T100832_T33UVU", "20230602T100601_20230602T100832_T33UUU",
      "20230605T101601_20230605T101743_T33UVU"]


def _stack(path, labels):
    data = np.arange(len(labels), dtype="float32")[:, None, None] + np.zeros((1, 2, 3), "float32")
    with rasterio.open(path, "w", driver="GTiff", width=3, height=2, count=len(labels), dtype="float32", crs=32723,
                       transform=rasterio.transform.from_origin(3e5, 9e5, 30, 30)) as dst:
        dst.write(data)
        dst.descriptions = labels
    return str(path)


@pytest.mark.parametrize("ids", [LANDSAT, HLS, S2, LANDSAT[2:] + ["1_1_LC08_193023_20230619", "2_2_LE07_193023_20230619"]])
@pytest.mark.parametrize("bands", [["NDVI"], ["SR_B2", "SR_B3"], ["mean_ndvi", "std_ndvi"], ["B2", "B3", "B4"]])
@pytest.mark.parametrize("chunks", [None, "auto"])
def test_two_images_on_a_date_are_two_steps(tmp_path, ids, bands, chunks):
    path = _stack(tmp_path / "dense_stack.tif", [f"{i}_{b}" for i in ids for b in bands])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        cube = zeit.load_raster(path, chunks=chunks)
    values = cube.values.reshape(len(ids), len(bands), 2, 3)
    assert (values[..., 0, 0] == np.arange(len(ids) * len(bands)).reshape(len(ids), -1)).all()   # the file's order
    assert list(cube.time.values) == sorted(cube.time.values) and len(cube.time) == len(ids)
    if len(bands) > 1:
        assert list(cube.band.values) == bands


def test_bands_picked_from_different_images_are_not_mixed(tmp_path):
    path = _stack(tmp_path / "s.tif", [f"{i}_{b}" for i in LANDSAT for b in ("red", "nir")])
    cube = zeit.load_raster(path, band=[5, 8])   # the red of Landsat 7 and the nir of Landsat 9, on one date
    got = cube.values[..., 0, 0]
    assert cube.sizes["time"] == 2
    np.testing.assert_array_equal(got, [[4, np.nan], [np.nan, 7]])


def test_an_image_without_a_band_does_not_take_it_from_the_next(tmp_path):
    path = _stack(tmp_path / "s.tif", ["2020-01-05_red", "2020-01-05_red", "2020-01-05_nir", "2020-02-05_red", "2020-02-05_nir"])
    np.testing.assert_array_equal(zeit.load_raster(path).values[..., 0, 0], [[0, np.nan], [1, 2], [3, 4]])


@pytest.mark.parametrize("bands", [None, ["red", "nir"]])
def test_save_raster_and_back(tmp_path, bands):
    times = pd.DatetimeIndex(["2020-01-05", "2020-01-05", "2020-02-05"])
    shape = (3, 2, 3) if bands is None else (3, 2, 2, 3)
    cube = xr.DataArray(np.arange(np.prod(shape), dtype="float32").reshape(shape), coords={"time": times},
                        dims=("time", "y", "x") if bands is None else ("time", "band", "y", "x"))
    cube = cube.assign_coords(y=[15., -15.], x=[15., 45., 75.])
    if bands:
        cube = cube.assign_coords(band=bands)
    back = zeit.load_raster(zeit.save_raster(cube.rio.write_crs(32723), tmp_path / "c.tif"))
    assert back.dims == cube.dims and list(back.time.values) == list(times)
    np.testing.assert_array_equal(back.values, cube.values)


def test_a_sidecar_csv_with_a_repeated_date(tmp_path):
    path = str(tmp_path / "s.tif")
    with rasterio.open(path, "w", driver="GTiff", width=3, height=2, count=6, dtype="float32") as dst:
        dst.write(np.arange(6, dtype="float32")[:, None, None] + np.zeros((1, 2, 3), "float32"))
    pd.DataFrame({"Date": ["2020-01-05", "2020-01-05", "2020-02-05"]}).to_csv(tmp_path / "s_dates.csv", index=False)
    np.testing.assert_array_equal(zeit.load_raster(path).values[..., 0, 0], [[0, 1], [2, 3], [4, 5]])


@pytest.mark.parametrize("labels", [
    ["2020-01-05_B2_ndvi", "2020-01-05_B3_ndvi", "2020-02-05_B2_ndvi"],
    ["2020-01-05_mean_ndvi", "2020-01-05_std_ndvi", "2020-02-05_mean_ndvi"],
    ["20200105_x_ndvi", "20200105_y_ndvi", "20200205_x_ndvi"]])
def test_a_missing_band_is_not_read_as_a_second_image(labels):
    assert dates_from_labels(labels)[1] == [lab.split("_", 1)[1] for lab in labels]


def test_names_that_do_not_repeat_warn(tmp_path):
    path = _stack(tmp_path / "s.tif", ["2020-01-05_a", "2020-02-05_b", "2020-03-05_c"])
    with pytest.warns(UserWarning, match="most of the cube is NaN"):
        zeit.load_raster(path)
