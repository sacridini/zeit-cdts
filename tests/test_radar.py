"""zeit.to_db and zeit.from_db: linear radar backscatter in decibels and back."""
import warnings

import dask.array as da
import numpy as np
import pytest
import rioxarray  # noqa: F401
import xarray as xr

import zeit


def test_numpy_round_trip_without_warnings():
    x = np.array([1.0, 10.0, 0.01, 0.0, -1.0, np.nan, np.inf], dtype="float32")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        db = zeit.to_db(x)
        back = zeit.from_db(db)
        assert np.isnan(zeit.from_db(np.array([np.inf, -np.inf, 1e6], dtype="float32"))).all()
    assert isinstance(db, np.ndarray) and db.dtype == np.float32
    np.testing.assert_allclose(db, [0, 10, -20, np.nan, np.nan, np.nan, np.nan], atol=1e-5)
    np.testing.assert_allclose(back, [1, 10, 0.01, np.nan, np.nan, np.nan, np.nan], rtol=1e-6)
    assert zeit.to_db(x.astype("float64")).dtype == np.float64


def cube(values, **attrs):
    out = xr.DataArray(np.array(values), dims=("y", "x"), coords={"y": [1.0, 0.0], "x": [0.0, 1.0]},
                       attrs=attrs, name="vv")
    return out.rio.write_crs("EPSG:32722")


def test_a_lazy_dataarray_stays_lazy_and_keeps_its_georeferencing():
    data = cube(np.array([[1.0, 100.0], [-32768.0, 0.0]], dtype="float32"), long_name="gamma0")
    data = data.rio.write_nodata(-32768.0).chunk({"x": 1})
    out = zeit.to_db(data)
    assert isinstance(out.data, da.Array) and out.dtype == np.float32 and out.name == "vv"
    assert out.rio.crs == data.rio.crs and out.attrs["long_name"] == "gamma0" and out.attrs["units"] == "dB"
    assert np.isnan(out.rio.nodata) and "_FillValue" in out.attrs and np.isnan(out.attrs["_FillValue"])
    np.testing.assert_allclose(out.values, [[0, 20], [np.nan, np.nan]])
    back = zeit.from_db(out)
    assert back.attrs["units"] == "linear" and isinstance(back.data, da.Array)
    np.testing.assert_allclose(back.values, [[1, 100], [np.nan, np.nan]], rtol=1e-6)
    assert data.attrs["_FillValue"] == -32768.0   # the input is left as it was


def test_the_nodata_of_a_db_raster_is_nan():
    data = cube(np.array([[0.0, -9999.0], [10.0, -10.0]])).rio.write_nodata(-9999.0)
    out = zeit.from_db(data)
    assert out.dtype == np.float64 and np.isnan(out.rio.nodata)
    np.testing.assert_allclose(out.values, [[1, np.nan], [10, 0.1]])


def test_the_units_are_not_converted_twice():
    with pytest.raises(ValueError, match="already in dB"):
        zeit.to_db(cube([[1.0, 2.0], [3.0, 4.0]], units="dB"))
    with pytest.raises(ValueError, match="already in linear"):
        zeit.from_db(cube([[1.0, 2.0], [3.0, 4.0]], units="linear"))


def test_the_db_check_reads_one_chunk_of_a_lazy_cube():
    import dask.array as da

    from zeit._radar import probe_median

    read = []

    def block(block_info=None):
        read.append(block_info[None]["chunk-location"])
        return np.full(block_info[None]["chunk-shape"], -8.0, np.float32)

    lazy = da.map_blocks(block, chunks=((1,) * 5, (1, 1), (50, 50, 50), (50, 50, 50)), dtype=np.float32, meta=np.empty((0,) * 4, np.float32))
    cube = xr.DataArray(lazy, dims=("time", "band", "y", "x"))
    assert probe_median(cube) == -8.0
    assert len(read) == 1
    with pytest.raises(ValueError, match="dB"):
        zeit.speckle_filter(cube)
