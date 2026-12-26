"""zeit.confirm_alerts: S-CCD on the alerted pixels alone."""

import dask
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import zeit
from zeit import _monitor

BANDS = ["blue", "green", "red", "nir", "swir1", "swir2"]
DATES = pd.date_range("2018-01-05", "2024-12-20", freq="16D")
CUT = DATES.get_loc(DATES[DATES >= "2024-03-01"][0])
FOREST, SOIL = np.array([300, 500, 400, 3500, 1600, 700.0]), np.array([700, 1000, 1500, 2300, 3300, 2700.0])


def _bands(shape=(6, 8), cut=None):
    """Forest with seasons and noise, cleared from CUT on where ``cut``."""
    rng = np.random.default_rng(4)
    t = 2 * np.pi * DATES.dayofyear.values / 365.25
    v = FOREST[None, :, None, None] * (1 + 0.06 * np.sin(t)[:, None, None, None])
    v = v + rng.normal(0, 25, (len(DATES), 6) + shape)
    if cut is not None:
        v[CUT:] = np.where(cut, SOIL[None, :, None, None] + rng.normal(0, 40, v[CUT:].shape), v[CUT:])
    cube = xr.DataArray(v, dims=("time", "band", "y", "x"),
                        coords={"time": DATES, "band": BANDS, "y": 7e6 - 30.0 * np.arange(shape[0]),
                                "x": 5e5 + 30.0 * np.arange(shape[1])})
    return cube.rio.write_crs(32720)


def _alerts(like, code, date):
    """Maps of an alert monitor: ``code`` and ``date`` per pixel."""
    when = np.where(code > 0, date.astype("datetime64[ns]"), np.datetime64("NaT", "ns"))
    out = xr.Dataset({"alert": (("y", "x"), code.astype(np.uint8)), "alert_date": (("y", "x"), when)},
                     coords={"y": like.y, "x": like.x})
    return out.rio.write_crs(32720)


@pytest.fixture
def scene():
    cut = np.zeros((6, 8), bool)
    cut[1:4, 2:6] = True
    code = np.where(cut, 2, 0)
    code[5, 7], code[0, 0] = 2, 1  # a false alert, and a provisional one
    cube = _bands(cut=cut)
    return cube, cut, _alerts(cube, code, DATES[CUT].to_datetime64())


def test_what_sccd_says_of_each_alert(scene):
    cube, cut, alerts = scene
    out = zeit.confirm_alerts(alerts, cube, n_jobs=2)
    a = out.agreement.values
    assert (a[cut] == 2).all() and a[5, 7] == 0
    assert (a[(alerts.alert.values != 2)] == 255).all()  # the others were not looked at
    assert (out.sccd_date.values[cut] == DATES[CUT].to_datetime64()).all()
    assert np.isnat(out.sccd_date.values[~cut]).all() and np.isnan(out.sccd_magnitude.values[:, ~cut]).all()
    assert list(out.band.values) == BANDS
    assert np.allclose(out.sccd_magnitude.values[:, cut].mean(axis=1), SOIL - FOREST, atol=250)
    xr.testing.assert_identical(out[["alert", "alert_date"]].drop_vars("band", errors="ignore").drop_attrs(),
                                alerts.drop_attrs())
    # the provisional ones too
    assert zeit.confirm_alerts(alerts, cube, codes=(1, 2), n_jobs=2).agreement.values[0, 0] == 0


def test_the_numbers_are_those_of_the_monitor_of_every_pixel(scene):
    cube, cut, alerts = scene
    out = zeit.confirm_alerts(alerts, cube, n_jobs=2)
    every = zeit.monitor(cube, method="sccd", n_jobs=2).alerts
    np.testing.assert_array_equal(out.sccd_magnitude.values[:, cut], every.magnitude.values[:, cut])
    np.testing.assert_array_equal(out.sccd_date.values[cut], every.alert_date.values[cut])


def test_the_window_and_the_provisional_answer(scene):
    cube, cut, alerts = scene
    late = alerts.assign(alert_date=alerts.alert_date + np.timedelta64(100, "D"))
    a = zeit.confirm_alerts(late, cube, n_jobs=2).agreement.values
    assert (a[cut] == 3).all()  # the S-CCD change is another one, and no model since
    assert (zeit.confirm_alerts(late, cube, window=100, n_jobs=2).agreement.values[cut] == 2).all()
    a = zeit.confirm_alerts(alerts, cube[: CUT + 3], n_jobs=2)  # three observations after the cut
    assert (a.agreement.values[cut] == 1).all() and (a.sccd_date.values[cut] == DATES[CUT].to_datetime64()).all()
    assert np.isfinite(a.sccd_magnitude.values[:, cut]).all()


def test_unknown_without_a_model_at_the_alert(scene):
    cube, cut, alerts = scene
    a = zeit.confirm_alerts(alerts, cube[CUT - 10:], n_jobs=2).agreement.values
    assert (a[alerts.alert.values == 2] == 3).all()
    # the model starts after the alert
    early = alerts.assign(alert_date=alerts.alert_date - np.timedelta64(8 * 365, "D"))
    assert zeit.confirm_alerts(early, cube, n_jobs=2).agreement.values[5, 7] == 3


def test_a_confirmed_change_under_new_anomalies():
    """A cut two years ago, a new model since, and new anomalies now: the alert of the cut is confirmed."""
    first = 60
    cube = _bands((1, 1))
    cube[first:] = cube[first:] + (SOIL - FOREST)[None, :, None, None]
    cube[-3:] = cube[-3:] + np.array([300, 400, 800, -900, 900, 900.0])[None, :, None, None]  # another loss
    maps = zeit.monitor(cube, method="sccd").alerts
    assert maps.alert.values[0, 0] == 1  # what the maps show is the anomaly
    alerts = _alerts(cube, np.array([[2]]), DATES[first].to_datetime64())
    out = zeit.confirm_alerts(alerts, cube)
    assert out.agreement.values[0, 0] == 2 and out.sccd_date.values[0, 0] == DATES[first].to_datetime64()


def test_lazy_cube_reads_only_the_blocks_with_alerts(scene, monkeypatch):
    cube, cut, alerts = scene
    want = zeit.confirm_alerts(alerts, cube, n_jobs=2)
    monkeypatch.setattr(_monitor, "BLOCK", 2)
    read = []

    def note(block, block_info=None):
        read.append(block_info[0]["chunk-location"][2:])
        return block

    lazy = cube.chunk({"time": -1, "band": -1, "y": 2, "x": 2})
    lazy = lazy.copy(data=lazy.data.map_blocks(note, dtype=lazy.dtype, meta=np.empty((0,) * 4)))
    got = zeit.confirm_alerts(alerts.chunk(), lazy, n_jobs=2).compute()
    xr.testing.assert_identical(got, want)
    rows, cols = np.nonzero(alerts.alert.values == 2)
    assert set(read) == set(zip(rows // 2, cols // 2))


def test_no_alert_qa_one_pixel_and_saving(scene, tmp_path):
    cube, cut, alerts = scene
    none = alerts.assign(alert=alerts.alert * 0)
    out = zeit.confirm_alerts(none, cube, n_jobs=2)
    assert (out.agreement.values == 255).all() and out.sccd_magnitude.sizes["band"] == 6
    qa = np.zeros((len(DATES), 6, 8))
    qa[CUT:, 1, 2] = 4  # always cloudy after the cut
    out = zeit.confirm_alerts(alerts, cube, qa=qa, n_jobs=2)
    assert out.agreement.values[1, 2] == 0 and out.agreement.values[1, 3] == 2
    folder = zeit.save_raster(out, tmp_path / "checked")
    assert zeit.load_raster(folder / "sccd_magnitude.tif").sizes["band"] == 6
    one_file = zeit.load_raster(zeit.save_raster(out, tmp_path / "all.tif"))  # one band per map, 6 of magnitude
    np.testing.assert_array_equal(one_file.sel(band="sccd_magnitude_4").values, out.sccd_magnitude.values[3])
    np.testing.assert_array_equal(one_file.sel(band="agreement").values == 2, out.agreement.values == 2)
    frame = cube[:, :, 1, 3].to_pandas()
    one = zeit.confirm_alerts(alerts.isel(y=1, x=3, drop=True), frame)
    assert one.agreement.ndim == 0 and int(one.agreement) == 2 and one.sccd_magnitude.dims == ("band",)


def test_after_an_ewmacd_monitor_and_after_an_sccd_one(scene):
    cube, cut, _ = scene
    ndvi = (cube.sel(band="nir") - cube.sel(band="red")) / (cube.sel(band="nir") + cube.sel(band="red"))
    mon = zeit.monitor(ndvi.drop_vars("band", errors="ignore"), train_end=2023, sigmas=5, n_jobs=2)
    out = zeit.confirm_alerts(mon.alerts, cube, n_jobs=2)
    assert (out.agreement.values[cut] == 2).all() and not (out.agreement.values[~cut] == 2).any()
    three = zeit.monitor(cube, method="sccd", bands=["red", "nir", "swir1"], n_jobs=2).alerts
    out = zeit.confirm_alerts(three, cube, n_jobs=2)  # the maps already have a band axis, another one
    assert list(out.sccd_band.values) == BANDS and list(out.band.values) == ["red", "nir", "swir1"]


def test_errors(scene):
    cube, _, alerts = scene
    with pytest.raises(ValueError, match="alert and alert_date"):
        zeit.confirm_alerts(alerts.alert, cube)
    with pytest.raises(TypeError, match="sigmas"):
        zeit.confirm_alerts(alerts, cube, sigmas=3)
    with pytest.raises(ValueError, match="codes"):
        zeit.confirm_alerts(alerts, cube, codes=(0,))
    with pytest.raises(ValueError, match="window"):
        zeit.confirm_alerts(alerts, cube, window=-1)
    with pytest.raises(ValueError, match="another grid"):
        zeit.confirm_alerts(alerts.assign_coords(x=alerts.x + 30), cube)
    with pytest.raises(ValueError, match="mask has the shape"):
        zeit.confirm_alerts(alerts.isel(x=slice(1, None)), cube)
