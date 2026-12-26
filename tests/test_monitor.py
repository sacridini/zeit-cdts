"""zeit.monitor: the alerts that go on from the saved state. Any split of the dates gives the
alerts of all of them at once, the events are those of zeit.ewmacd, and the rules of the dates
and of the grid."""

import logging

import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
from rasterio.transform import from_origin

import zeit
from zeit._time import fractional_years

DATE_MAPS = ("alert_date", "confirm_date", "last_observation")


def _dates(first=2005, last=2012, per_year=14, seed=1):
    rng = np.random.default_rng(seed)
    return pd.DatetimeIndex([np.datetime64(f"{y}-01-01") + np.timedelta64(int(d), "D") for y in range(first, last + 1)
                             for d in np.sort(rng.choice(365, per_year, replace=False))])


def _cube(ny=12, nx=15, seed=2, noise=25.0, dates=None):
    """Seasonal series with losses, gains, recoveries, second drops, clouds and empty dates."""
    dates = _dates() if dates is None else dates
    rng = np.random.default_rng(seed)
    n, t = ny * nx, fractional_years(dates)
    th = 2 * np.pi * dates.dayofyear.to_numpy() / 365
    v = 500 + 120 * np.sin(th) - 60 * np.cos(th) + rng.normal(0, 1, (n, len(t))) * rng.uniform(0.3, 1.5, (n, 1)) * noise
    for _ in range(2):
        at = rng.uniform(2008.5, 2012.9, (n, 1))
        until = at + rng.choice([0.3, 1.0, 10.0], (n, 1))
        v += np.where((t[None, :] >= at) & (t[None, :] < until),
                      rng.choice([-200.0, -90.0, -60.0, 0.0, 90.0], (n, 1)), 0.0)
    v[rng.random(v.shape) < rng.uniform(0, 0.5, (n, 1))] = np.nan
    v[0] = np.nan  # a pixel without a model
    v[:, 60] = np.nan  # a date without a clear pixel
    cube = xr.DataArray(v.T.reshape(len(t), ny, nx), dims=("time", "y", "x"),
                        coords={"time": dates, "y": 8000000 - 30.0 * np.arange(ny), "x": 500000 + 30.0 * np.arange(nx)})
    return cube.rio.write_crs("EPSG:32720")


def _same(a, b, but=("new",)):
    xr.testing.assert_identical(a.drop_vars(list(but)), b.drop_vars(list(but)))


def _columns(mon):
    """The model and state of the pixels of the mask, row by row, out of the blocks."""
    out, position = {}, np.cumsum(mon._mask.ravel()).reshape(mon._mask.shape) - 1
    for key, entry in mon._blocks.items():
        r, c = (int(v[1:]) * mon._size for v in key.split("_"))
        where = position[r:r + mon._size, c:c + mon._size][mon._mask[r:r + mon._size, c:c + mon._size]]
        for kind in ("model", "state"):
            for name, column in mon._store.load(entry[kind]).items():
                if name not in out:
                    out[name] = np.zeros(column.shape[:-1] + (int(mon._mask.sum()),), dtype=column.dtype)
                out[name][..., where] = column
    return out


def _state(mon):
    return {k: (v.dtype.str, v.shape, v.tobytes()) for k, v in sorted(_columns(mon).items())}, \
        mon._monitor_start, mon.dates.tolist()


def _split(cube, cuts, **kw):
    """Trained on the first part, then one update per other part."""
    mon = zeit.monitor(cube.isel(time=slice(0, cuts[0])), **kw)
    for a, b in zip(cuts, list(cuts[1:]) + [cube.sizes["time"]]):
        mon.update(cube.isel(time=slice(a, b)))
    return mon


# ---------------------------------------------------------------------------
# Splits and the batch
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("persistence", [1, 3])
def test_any_split_gives_the_alerts_of_one_go(precision, persistence):
    cube = _cube()
    kw = dict(train_end=2008, sigmas=1.5, persistence=persistence, precision=precision)
    whole = zeit.monitor(cube, **kw)
    rng = np.random.default_rng(4)
    for cuts in [[42, 43], [43, 50, 70], sorted(rng.choice(np.arange(43, 112), 6, replace=False).tolist()),
                 list(range(100, 112))]:
        mon = _split(cube, cuts, **kw)
        _same(mon.alerts, whole.alerts)
        assert _state(mon) == _state(whole)
    assert set(np.unique(whole.alerts.alert)) >= {0, 2, 3, 255}
    assert whole.alerts.magnitude.dtype == np.float32 and _columns(whole)["z"].dtype == precision


@pytest.mark.parametrize("sustained", [False, True])
@pytest.mark.parametrize("persistence", [1, 3, 6])
def test_the_events_are_those_of_ewmacd(persistence, sustained):
    cube = _cube(ny=20, nx=20, seed=7)
    kw = dict(train_end=2008, sigmas=1.0, persistence=persistence, xbar_sustained=sustained)
    alerts = _split(cube, [50, 80], precision="float64", **kw).alerts
    res = zeit.ewmacd(cube, **kw)
    flags = res.flags.sel(time=slice("2008", None)).values
    negative = flags < 0
    episodes = negative[0].astype(int) + (negative[1:] & ~negative[:-1]).sum(axis=0)

    alert, brk = alerts.alert.values, res.break_time.values
    modelled = np.isfinite(res.sigma.values) & (res.sigma.values > 0)
    np.testing.assert_array_equal(alert == 255, ~modelled)

    none = modelled & (episodes == 0) & (alert != 1)
    assert none.sum() > 5 and np.all(alert[none] == 0) and np.isnan(brk[none]).all()

    one = modelled & (episodes == 1) & (alert != 1)
    assert one.sum() > 30
    date = np.full(alert.shape, np.nan)
    have = alerts.alert_date.notnull().values
    date[have] = fractional_years(alerts.alert_date.values[have])
    np.testing.assert_array_equal(date[one], brk[one])
    np.testing.assert_array_equal(alerts.magnitude.values[one], res.severity.values[one])
    np.testing.assert_array_equal(alert[one] == 3, np.isfinite(res.recovery_time.values[one]))
    assert np.all(np.isin(alert[one], (2, 3)))
    assert (alert[one] == 2).any() and (alert[one] == 3).any()


# ---------------------------------------------------------------------------
# Date by date, by hand
# ---------------------------------------------------------------------------

def _stable(cut=(), cloud=()):
    """A quiet stable pixel and its dates, with 30 standard deviations taken at the dates of `cut`
    and `cloud`, indices after the 4 training years."""
    dates = _dates()
    rng = np.random.default_rng(9)
    v = 500 + 120 * np.sin(2 * np.pi * dates.dayofyear.to_numpy() / 365) + rng.normal(0, 10, len(dates))
    first = int(np.sum(dates.year < 2009))
    v[[first + i for i in (*cut, *cloud)]] -= 300
    return pd.Series(v, index=dates), first


def test_a_clearcut_beyond_the_screen_is_confirmed():
    s, first = _stable(cut=range(20, 56))
    mon = zeit.monitor(s.iloc[:first + 20], train_end=2009)
    assert mon.params["xbar_sustained"] is True and int(mon.alerts.alert) == 0
    seen = []
    for k in range(first + 20, first + 24):
        a = mon.update(s.iloc[k:k + 1])
        seen.append((int(a.alert), int(a.n_anomalies), bool(a.new)))
        assert pd.Timestamp(a.alert_date.values) == s.index[first + 20]
        assert pd.Timestamp(a.last_observation.values) == s.index[k]
    assert seen == [(1, 1, False), (1, 2, False), (2, 0, True), (2, 0, False)]
    assert pd.Timestamp(a.confirm_date.values) == s.index[first + 22]
    assert float(a.magnitude) < -5
    # screened out, it is never alerted
    off = zeit.monitor(s.iloc[:first + 20], train_end=2009, xbar_sustained=False)
    assert int(off.update(s.iloc[first + 20:]).alert) == 0


def test_an_isolated_cloud_is_provisional_and_then_nothing():
    s, first = _stable(cloud=[20])
    mon = zeit.monitor(s.iloc[:first + 20], train_end=2009)
    a = mon.update(s.iloc[first + 20:first + 21])
    assert (int(a.alert), int(a.n_anomalies), bool(a.new)) == (1, 1, False)
    assert np.isnat(a.confirm_date.values) and np.isnan(float(a.magnitude))
    for k in range(first + 21, first + 26):
        a = mon.update(s.iloc[k:k + 1])
        assert (int(a.alert), int(a.n_anomalies), bool(a.new)) == (0, 0, False)
        assert np.isnat(a.alert_date.values)


def _story():
    """Four stable training years (500 +- 10) and twelve monitoring dates: two normal, four of a
    loss, three back to normal, three of a second loss. lmbda=1: each flag is its own date's."""
    days = [pd.Timestamp(y, m, 15) for y in range(2005, 2010) for m in range(1, 13)]
    dates = pd.DatetimeIndex(days)
    values = 500 + 10 * (-1.0) ** np.arange(len(days))
    values[48:] = 500
    values[[50, 51, 52, 53, 57, 58, 59]] = 400
    return pd.Series(values, index=dates)


def test_a_loss_its_recovery_and_a_second_loss_date_by_date():
    s = _story()
    d = s.index[48:]
    nat, nan = pd.NaT, np.nan
    #        alert, alert_date, confirm_date, new, n_anomalies, magnitude
    want = [(0, nat, nat, False, 0, nan),
            (0, nat, nat, False, 0, nan),
            (1, d[2], nat, False, 1, nan),
            (1, d[2], nat, False, 2, nan),
            (2, d[2], d[4], True, 0, -3),
            (2, d[2], d[4], False, 0, -3),
            (2, d[2], d[4], False, 0, -3),
            (2, d[2], d[4], False, 0, -3),
            (3, d[2], d[4], False, 0, -3),
            (1, d[9], nat, False, 1, nan),
            (1, d[9], nat, False, 2, nan),
            (2, d[9], d[11], True, 0, -3)]
    mon = zeit.monitor(s.iloc[:48], train_end=2009, lmbda=1.0)
    assert int(mon.alerts.alert) == 0 and pd.isna(mon.alerts.alert_date.values)
    assert pd.Timestamp(mon.alerts.last_observation.values) == s.index[47]
    for k, (alert, date, confirm, new, n, magnitude) in enumerate(want):
        a = mon.update(s.iloc[48 + k:49 + k])
        got = (int(a.alert), pd.Timestamp(a.alert_date.values), pd.Timestamp(a.confirm_date.values), bool(a.new),
               int(a.n_anomalies), float(a.magnitude))
        for g, w in zip(got, (alert, date, confirm, new, n, magnitude)):
            assert (pd.isna(g) and pd.isna(w)) or g == w, (k, got)
        assert pd.Timestamp(a.last_observation.values) == d[k] == mon.last_date
    # all at once: the creation is the first update
    a = zeit.monitor(s, train_end=2009, lmbda=1.0).alerts
    assert int(a.alert) == 2 and bool(a.new) and pd.Timestamp(a.confirm_date.values) == d[11]
    _same(a, mon.alerts)


def test_new_is_what_this_update_confirmed():
    s = _story()
    mon = zeit.monitor(s.iloc[:50], train_end=2009, lmbda=1.0)
    a = mon.update(s.iloc[50:55])
    assert int(a.alert) == 2 and bool(a.new)
    assert bool(mon.alerts.new)  # alerts are those of the latest update
    # without a new date nothing is new, but what the latest update found is not forgotten
    assert not bool(mon.update(s.iloc[50:55]).new) and bool(mon.alerts.new)
    assert not bool(mon.update(s.iloc[55:56]).new) and not bool(mon.alerts.new)


def test_new_when_the_confirmed_loss_is_over_and_another_is_pending():
    s = _story()
    a = zeit.monitor(s.iloc[:48], train_end=2009, lmbda=1.0).update(s.iloc[48:58])
    assert int(a.alert) == 1 and bool(a.new) and pd.isna(a.confirm_date.values)


# ---------------------------------------------------------------------------
# Direction, mask, pixel, dask
# ---------------------------------------------------------------------------

def test_a_gain_index_is_the_loss_of_its_negative():
    cube = _cube()
    kw = dict(train_end=2008, sigmas=1.0)
    loss = zeit.monitor(cube, **kw).alerts
    gain = _split(-cube, [50, 80], direction="gain", **kw).alerts
    xr.testing.assert_equal(gain.drop_vars(["magnitude", "new"]), loss.drop_vars(["magnitude", "new"]))
    np.testing.assert_array_equal(gain.magnitude.values, -loss.magnitude.values)
    assert np.nanmin(gain.magnitude.values) > 0 and gain.attrs["direction"] == "gain"


def test_low_is_of_the_values_as_given():
    cube = -_cube()  # an index that rises with the loss, all negative
    kw = dict(train_end=2008, sigmas=1.0)
    low = -560.0
    got = _split(cube, [50, 80], direction="gain", low=low, **kw).alerts
    want = zeit.monitor(-cube.where(cube > low), **kw).alerts
    np.testing.assert_array_equal(got.magnitude.values, -want.magnitude.values)
    for name in ("alert",) + DATE_MAPS + ("n_anomalies",):
        np.testing.assert_array_equal(got[name].values, want[name].values, err_msg=name)
    assert not got.alert.equals(zeit.monitor(cube, direction="gain", **kw).alerts.alert)


@pytest.mark.parametrize("kind", ["bool", "int", "numpy"])
def test_the_mask(kind):
    cube = _cube()
    mask = np.random.default_rng(3).random((12, 15)) < 0.4
    given = xr.DataArray(mask, dims=("y", "x"), coords={"y": cube.y, "x": cube.x})
    given = {"bool": given, "int": given.astype(np.uint8), "numpy": mask}[kind]
    kw = dict(train_end=2008, sigmas=1.5)
    mon = _split(cube, [50, 80], mask=given, **kw)
    a, full = mon.alerts, zeit.monitor(cube, **kw).alerts
    assert _columns(mon)["z"].shape == (mask.sum(),)
    assert np.all(a.alert.values[~mask] == 255) and np.isnat(a.last_observation.values[~mask]).all()
    assert np.isnan(a.magnitude.values[~mask]).all() and not a.n_anomalies.values[~mask].any()
    for name in ("alert",) + DATE_MAPS + ("n_anomalies", "magnitude"):
        np.testing.assert_array_equal(a[name].values[mask], full[name].values[mask], err_msg=name)


def test_mask_errors():
    cube = _cube()
    good = xr.DataArray(np.ones((12, 15), bool), dims=("y", "x"), coords={"y": cube.y, "x": cube.x})
    for mask, message in ((np.ones((12, 14), bool), "shape"), (good.isel(x=slice(1, None)), "grid"),
                          (good.assign_coords(x=good.x + 30), "x coordinates"),
                          (np.full((12, 15), 2), "boolean"), (~good, "no pixel")):
        with pytest.raises(ValueError, match=message):
            zeit.monitor(cube, train_end=2008, mask=mask)


def test_one_pixel():
    cube = _cube()
    px = cube.isel(y=3, x=4, drop=True)
    s = pd.Series(px.values, index=px.time.values)
    kw = dict(train_end=2008, sigmas=1.0)
    want = zeit.monitor(cube, **kw).alerts.isel(y=3, x=4)
    frame = pd.DataFrame({"ndvi": s, "other": s * 0})
    results = []
    mon = zeit.monitor(s.iloc[:60], **kw)
    results.append(mon.update(s.iloc[60:]))
    mon = zeit.monitor(frame.iloc[:60], band="ndvi", **kw)
    results.append(mon.update(frame.iloc[60:], band="ndvi"))
    mon = zeit.monitor(s.values[:60], dates=s.index[:60], **kw)
    results.append(mon.update(s.values[60:], dates=s.index[60:]))
    for a in results:
        assert a.alert.dims == ()
        for name in ("alert",) + DATE_MAPS + ("n_anomalies", "magnitude"):
            np.testing.assert_array_equal(a[name].values, want[name].values, err_msg=name)
    assert "1 x 1 pixels" in repr(mon)
    with pytest.raises(ValueError, match="band="):
        zeit.monitor(frame, **kw)


def test_dask_is_the_memory():
    cube = _cube()
    mask = np.ones((12, 15), bool)
    mask[:, :5] = False  # the first blocks of x lie outside the mask
    kw = dict(train_end=2008, sigmas=1.5, mask=mask)
    memory = _split(cube, [50, 80], **kw)
    lazy = cube.chunk({"time": 30, "y": 5, "x": 5})
    mon = _split(lazy, [50, 80], **kw)
    _same(mon.alerts, memory.alerts, but=())
    assert _state(mon) == _state(memory)
    mon = zeit.monitor(cube, chunks={"y": 7, "x": 4}, **kw)
    assert _state(mon) == _state(memory)


def test_integers_with_nodata():
    cube = _cube()
    ints = cube.round().fillna(-9999).astype(np.int16).rio.write_nodata(-9999)
    a = zeit.monitor(ints, train_end=2008).alerts
    b = zeit.monitor(cube.round(), train_end=2008).alerts
    xr.testing.assert_equal(a, b)


# ---------------------------------------------------------------------------
# Dates, grid and errors
# ---------------------------------------------------------------------------

def test_dates_already_used_change_nothing(caplog):
    cube = _cube()
    mon = zeit.monitor(cube.isel(time=slice(0, 70)), train_end=2008, sigmas=1.0)
    before, state = mon.alerts, _state(mon)
    assert before.new.any()
    with caplog.at_level(logging.INFO, logger="zeit"):
        a = mon.update(cube.isel(time=[60, 69]))  # 60 has no clear pixel
    assert "2 of the 2 dates already used" in caplog.text
    assert _state(mon) == state and not a.new.any()
    _same(a, before)
    _same(mon.update(cube.isel(time=slice(0, 0))), before)
    # used and new together: the new ones alone
    mon.update(cube.isel(time=slice(65, 75)))
    assert _state(mon) == _state(zeit.monitor(cube.isel(time=slice(0, 75)), train_end=2008, sigmas=1.0))


def test_a_cloudy_date_is_used():
    cube = _cube()
    mon = zeit.monitor(cube.isel(time=slice(0, 60)), train_end=2008)
    before = mon.alerts
    a = mon.update(cube.isel(time=[60]))
    assert mon.last_date == pd.Timestamp(cube.time.values[60]) and len(mon.dates) == 61
    for name in a.data_vars:
        if name != "new":
            xr.testing.assert_equal(a[name], before[name])
    mon.update(cube.isel(time=[60]))
    assert len(mon.dates) == 61


def test_late_images():
    cube = _cube()
    mon = zeit.monitor(cube.isel(time=np.r_[0:60, 61:70]), train_end=2008)
    state = _state(mon)
    late = str(pd.Timestamp(cube.time.values[60]).date())
    with pytest.raises(ValueError, match=late):
        mon.update(cube.isel(time=[60, 75]))
    assert _state(mon) == state
    with pytest.raises(ValueError, match="late"):
        mon.update(cube.isel(time=[75]), late="keep")
    with pytest.warns(UserWarning, match=late):
        a = mon.update(cube.isel(time=[60]), late="skip")
    assert _state(mon) == state and not a.new.any()
    with pytest.warns(UserWarning, match=late):
        mon.update(cube.isel(time=[60, 75]), late="skip")
    assert _state(mon) == _state(zeit.monitor(cube.isel(time=np.r_[0:60, 61:70, 75]), train_end=2008))


def test_two_images_of_a_day():
    """One observation: the mean of the clear ones, after ``low``."""
    cube = _cube()
    kw = dict(train_end=2008, sigmas=1.0, low=0.0, precision="float64")
    want = zeit.monitor(cube, **kw)
    again, other, cloudy = [30, 49, 60, 70, 100], [31, 80], [32, 90]
    hours = np.timedelta64(3, "h")
    a = cube.isel(time=again).assign_coords(time=cube.time.values[again] + hours)
    up = cube.copy()  # two images whose mean is the one, and one that is a cloud or below low
    up[other] = cube[other] + 8
    down = cube.isel(time=other).assign_coords(time=cube.time.values[other] + hours) - 8
    c = xr.full_like(cube.isel(time=cloudy), np.nan).assign_coords(time=cube.time.values[cloudy] + hours)
    c[1] = -5.0
    twice = xr.concat([up, a, down, c], "time").sortby("time")
    assert twice.sizes["time"] == cube.sizes["time"] + 9
    mon = zeit.monitor(twice, **kw)
    assert mon.dates.equals(want.dates)
    for name in want.alerts.data_vars:
        x, y = mon.alerts[name].values, want.alerts[name].values
        same = np.isclose(x, y, equal_nan=True) if name == "magnitude" else (x == y) | (pd.isna(x) & pd.isna(y))
        assert same.mean() > 0.99, name  # (v + 8 + v - 8) / 2 is v but for the last bit
    # in updates: a day in one update is one observation, and a day used takes no more
    part = _split(twice, [int((twice.time < cube.time[50]).sum()), int((twice.time < cube.time[72]).sum())], **kw)
    assert _state(part) == _state(mon)
    part.update(a)
    assert _state(part) == _state(mon)


def test_another_grid_is_an_error_and_changes_nothing():
    cube = _cube()
    mon = zeit.monitor(cube.isel(time=slice(0, 60)), train_end=2008)
    state = _state(mon)
    new = cube.isel(time=slice(60, 70))
    shifted = new.assign_coords(x=new.x + 30).rio.write_transform(from_origin(500015, 8000015, 30, 30))
    for other, message in ((new.isel(x=slice(1, None)), "shape"), (shifted, "x coordinates"),
                           (new.rio.write_crs("EPSG:32721"), "CRS")):
        with pytest.raises(ValueError, match=message):
            mon.update(other)
        assert _state(mon) == state


def test_a_grid_known_by_its_transform_alone():
    cube = _cube().drop_vars(["y", "x"]).rio.write_transform(from_origin(499985, 8000015, 30, 30))
    mon = zeit.monitor(cube.isel(time=slice(0, 60)), train_end=2008)
    with pytest.raises(ValueError, match="transform"):
        mon.update(cube.isel(time=[60]).rio.write_transform(from_origin(500015, 8000015, 30, 30)))
    mon.update(cube.isel(time=[60]))


def test_dates_before_train_end_after_a_training_only_start():
    cube = _cube()
    mon = zeit.monitor(cube.sel(time=slice(None, "2007")), train_end=2009)
    assert not mon.alerts.new.any() and set(np.unique(mon.alerts.alert)) == {0, 255}
    state = _state(mon)
    with pytest.raises(ValueError, match="train_end"):  # as the core: the model is trained at the start
        mon.update(cube.sel(time="2008"))
    assert _state(mon) == state
    a = mon.update(cube.sel(time=slice("2009", None)))
    assert mon._monitor_start > 0 and (a.alert.values != 0).any()


def test_parameters_and_their_errors():
    cube = _cube()
    mon = zeit.monitor(cube, train_end=2008, low=0.0)
    assert mon.method == "ewmacd" and mon.params["train_start"] == 2005 and mon.params["low"] == 0.0
    mon.params["low"] = 1.0
    assert mon.params["low"] == 0.0
    assert mon.alerts.attrs["last_date"] == str(mon.last_date.date())
    assert repr(mon).startswith("<zeit.Monitor ewmacd: 12 x 15 pixels (179 monitored), 112 dates to 2012-")
    with pytest.raises(NotImplementedError, match="sccd"):
        zeit.monitor(cube, method="sccd", train_end=2008)
    for kw, message in ((dict(method="bfast"), "method"), (dict(direction="up"), "direction"),
                        (dict(precision="float16"), "precision"), (dict(lmbda=0.0), "lmbda"),
                        (dict(order=0), "order"), (dict(train_end=2005), "must come after"),
                        (dict(train_start=1999, train_end=2001), "no date in the training")):
        with pytest.raises(ValueError, match=message):
            zeit.monitor(cube, **{"train_end": 2008, **kw})


def test_save_raster_and_back(tmp_path):
    cube = _cube()
    mask = np.ones((12, 15), bool)
    mask[0] = False
    a = zeit.monitor(cube, train_end=2008, sigmas=1.0, mask=mask).alerts
    assert a.rio.crs.to_epsg() == 32720
    np.testing.assert_array_equal(a.x, cube.x)
    folder = zeit.save_raster(a, tmp_path / "alerts")
    nodata = dict(alert=255, magnitude=np.nan, alert_date=np.nan, confirm_date=np.nan, last_observation=np.nan)
    for name in a.data_vars:
        with rasterio.open(folder / f"{name}.tif") as src:
            assert src.crs.to_epsg() == 32720 and src.transform == from_origin(499985, 8000015, 30, 30), name
            if name in nodata:
                np.testing.assert_equal(src.nodata, nodata[name])
            values = src.read(1)
        if name in DATE_MAPS:
            have = ~np.isnat(a[name].values)
            np.testing.assert_array_equal(np.isnan(values), ~have)
            np.testing.assert_allclose(values[have], fractional_years(a[name].values[have]))
        else:
            np.testing.assert_array_equal(values, a[name].values.astype(values.dtype), err_msg=name)
    back = zeit.load_raster(folder / "alert.tif")
    assert back.rio.nodata == 255 and back.dtype == np.uint8
    assert zeit.save_raster(a, tmp_path / "stack.tif").is_file()
