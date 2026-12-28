"""zeit.monitor(method="cusum"): the maps are those of a reference written pixel by pixel in plain
loops, any split of the dates gives the same state bit for bit, and the folder, the tiles, the log
and the command line take it as the other methods."""

import json
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.special import ndtri, stdtr

import zeit
from zeit import _monitor_cusum, cli

from test_monitor import _cube, _same, _split, _state

KW = dict(method="cusum", train_end=2008, slack=0.5, limit=5.0)
MAPS = ("alert", "alert_date", "confirm_date", "last_observation", "new", "n_anomalies", "magnitude")


def _day(date):
    return 0 if date is None or pd.isna(date) else int(np.datetime64(date, "D").astype(np.int64))


def _reference(dates, values, *, train_end, slack, limit, order=2, clip=6.0, direction="loss", low=None,
               precision="float32", since=0, **_):
    """The maps of one pixel after all of ``dates``; ``new``: confirmed after the day ``since``."""
    real = np.float32 if precision == "float32" else np.float64
    days: dict = {}
    for date, v in zip(dates, values):
        if low is not None and not v > low:
            v = np.nan
        days.setdefault(date.normalize(), []).append(v)
    series = []
    for date in sorted(days):
        clear = [v for v in days[date] if np.isfinite(v)]
        if clear:
            v = sum(clear) / len(clear)
            series.append((date, -v if direction == "gain" else v))

    def row(date):
        angle = date.dayofyear * 2 * np.pi / 365
        return np.array([1.0] + [np.sin((k + 1) * angle) for k in range(order)]
                        + [np.cos((k + 1) * angle) for k in range(order)])

    none = dict(alert=255, alert_date=0, confirm_date=0, last_observation=0, new=False, n_anomalies=0,
                magnitude=np.nan)
    training = [(d, v) for d, v in series if d.year < train_end]
    p = 1 + 2 * order
    if len(training) < p + 5:
        return none
    x = np.array([row(d) for d, _ in training])
    y = np.array([v for _, v in training])
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    n = len(y)
    sd = real(np.sqrt(sum((y - x @ beta) ** 2) / (n - p)))
    inverse = np.linalg.inv(x.T @ x).astype(real).astype(np.float64)
    beta = beta.astype(real).astype(np.float64)

    s, run, start, total, last = real(0), 0, 0, real(0), _day(training[-1][0])
    lost = confirmed = over = 0
    lost_by = np.nan
    for date, v in series:
        if date.year < train_end:
            continue
        a, day = row(date), _day(date)
        r = v - a @ beta
        t = -r / (float(sd) * np.sqrt(1 + a @ inverse @ a))
        z = -ndtri(max(stdtr(n - p, -abs(t)), 1e-300)) * np.sign(t)
        z = min(max(z, -clip), clip)
        rising = real(max(0.0, float(s) + z - slack))
        last = day
        if confirmed and not over:  # open
            s = min(rising, real(limit))
            if s == 0:
                over = day
            continue
        s = rising
        if s == 0:
            run, start, total = 0, 0, real(0)
            continue
        start = start or day
        run += 1
        total = real(float(total) + r)
        if s > limit:
            lost, confirmed, over, lost_by = start, day, 0, real(float(total) / run)
            s = real(limit)
            run, start, total = 0, 0, real(0)

    is_open = confirmed > 0 and not over
    pending = not is_open and float(s) > limit / 2
    magnitude = np.float32(float(total) / run if pending else lost_by)
    return dict(alert=1 if pending else 2 if is_open else 3 if confirmed else 0,
                alert_date=start if pending else lost, confirm_date=0 if pending else confirmed,
                last_observation=last, new=confirmed > since, n_anomalies=run if pending else 0,
                magnitude=-magnitude if direction == "gain" else magnitude)


def _repeated(cube):
    """The cube with second images on some days: clear ones, clouds, and one day seen twice."""
    at = [20, 45, 52, 60, 75, 90, 100]
    more = cube.isel(time=at) + 40
    more[1] = np.nan
    more = more.assign_coords(time=cube.time.values[at] + np.timedelta64(3, "h"))
    return xr.concat([cube, more], "time").sortby("time").rio.write_crs("EPSG:32720")


def _compare(alerts, cube, since=0, **kw):
    dates = pd.DatetimeIndex(cube.time.values)
    got = {name: alerts[name].values for name in MAPS}
    for name in ("alert_date", "confirm_date", "last_observation"):
        days = got[name].astype("datetime64[D]").astype(np.int64)
        got[name] = np.where(np.isnat(got[name]), 0, days)
    seen = set()
    for j in range(cube.sizes["y"]):
        for i in range(cube.sizes["x"]):
            want = _reference(dates, cube.values[:, j, i], since=since, **kw)
            seen.add(want["alert"])
            for name in MAPS[:-1]:
                assert got[name][j, i] == want[name], (name, j, i, got[name][j, i], want[name])
            np.testing.assert_allclose(got["magnitude"][j, i], want["magnitude"], rtol=1e-4, err_msg=f"{j} {i}")
    return seen


@pytest.mark.parametrize("precision, order, direction", [("float32", 2, "loss"), ("float64", 2, "loss"),
                                                         ("float32", 1, "gain"), ("float64", 1, "loss")])
def test_the_maps_are_those_of_the_reference(precision, order, direction):
    cube = _repeated(_cube(noise=30.0))
    cube[:, 1, :3] = cube[:, 1, :3].where(cube.time.dt.year != 2006)  # fewer training dates
    cube[cube.time.dt.year.values < 2008, 2, 0] = np.nan  # no training date
    cube = -cube if direction == "gain" else cube
    kw = dict(KW, precision=precision, order=order, direction=direction)
    mon = zeit.monitor(cube, **kw)
    seen = _compare(mon.alerts, cube, **kw)
    assert seen >= {0, 1, 2, 3, 255}
    assert mon.alerts.magnitude.dtype == np.float32 and mon.alerts.attrs["algorithm"] == "CUSUM"
    lost = mon.alerts.magnitude.values[mon.alerts.alert.values == 2]
    assert np.all(lost > 0) if direction == "gain" else np.median(lost) < 0
    # in two parts: new is what the second one confirmed
    cut = int((cube.time.dt.year.values < 2010).sum())
    mon = zeit.monitor(cube.isel(time=slice(0, cut)), **kw)
    since = _day(mon.last_date)
    _compare(mon.update(cube.isel(time=slice(cut, None))), cube, since=since, **kw)


def test_low_and_a_model_with_too_few_dates():
    cube = _cube(ny=3, nx=4)
    training = np.flatnonzero(cube.time.dt.year.values < 2008)
    cube[training, 1, :] = np.nan
    cube[training[:10], 1, :] = 500 + 10 * np.arange(10.0)[:, None]  # p + 5: enough
    cube[training, 2, :] = np.nan
    cube[training[:9], 2, :] = 500 + 10 * np.arange(9.0)[:, None]  # one short
    alerts = zeit.monitor(cube, low=420.0, **KW).alerts
    _compare(alerts, cube, low=420.0, **KW)
    assert np.all(alerts.alert.values[2] == 255) and np.any(alerts.alert.values[1] != 255)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_any_split_gives_the_same_state(precision, monkeypatch):
    cube = _cube()
    kw = dict(KW, precision=precision)
    whole = zeit.monitor(cube, n_jobs=1, **kw)
    assert set(np.unique(whole.alerts.alert)) >= {0, 2, 3, 255}
    rng = np.random.default_rng(4)
    # 60: the date without a clear pixel, alone and among others
    for cuts in [[42, 43], [60, 61], [43, 50, 70], sorted(rng.choice(np.arange(43, 112), 6, replace=False).tolist()),
                 list(range(55, 112))]:
        mon = _split(cube, cuts, **kw)
        _same(mon.alerts, whole.alerts)
        assert _state(mon) == _state(whole)
    monkeypatch.setattr(_monitor_cusum, "CHUNK", 7)  # several parts on several threads
    assert _state(_split(cube.chunk({"time": 30, "y": 5, "x": 5}), [50, 80], n_jobs=4, **kw)) == _state(whole)


def test_memory_folder_and_at(tmp_path):
    cube = _cube()
    memory = _split(cube, [60, 80, 100], **KW)
    zeit.monitor(cube.isel(time=slice(0, 60)), path=tmp_path, keep=3, **KW)
    for a, b in ((60, 80), (80, 100), (100, 112)):
        folder = zeit.open_monitor(tmp_path)
        folder.update(cube.isel(time=slice(a, b)))
    again = zeit.open_monitor(tmp_path)
    assert again.method == "cusum" and again.params == memory.params and again.params["clip"] == 6.0
    _same(again.alerts.compute(), memory.alerts, but=())
    assert _state(again) == _state(memory) == _state(folder)
    assert json.loads((tmp_path / "current.json").read_text())["format_version"] == 4

    back = zeit.open_monitor(tmp_path, at=cube.time.values[99])
    assert back.last_date == cube.time.values[99]
    back.update(cube.isel(time=slice(100, None)))
    assert _state(back) == _state(memory)

    memory.save(tmp_path / "saved")
    assert _state(zeit.open_monitor(tmp_path / "saved")) == _state(memory)


def _story():
    """Four training years and two of monitoring, a date a month: a loss of 100 in three of them
    (standard deviation of the noise: 10), then another, a year apart."""
    days = [pd.Timestamp(y, m, 15) for y in range(2005, 2011) for m in range(1, 13)]
    dates = pd.DatetimeIndex(days)
    values = 500 + np.random.default_rng(1).normal(0, 10, len(days))
    values[48:] = 500
    values[[50, 51, 52, 53, 62, 63, 64]] = 400
    return pd.Series(values, index=dates)


def test_a_loss_that_recovers_and_falls_again():
    s = _story()
    d = s.index[48:]
    kw = dict(method="cusum", train_end=2009, order=1, slack=2.0, limit=8.0)
    mon = zeit.monitor(s.iloc[:48], **kw)
    assert int(mon.alerts.alert) == 0 and pd.Timestamp(mon.alerts.last_observation.values) == s.index[47]
    seen, held = [], []
    for k in range(48, len(s)):
        a = mon.update(s.iloc[k:k + 1])
        seen.append((int(a.alert), bool(a.new), int(a.n_anomalies)))
        held.append(float(_columns_of(mon)["s"][0]))
    # z is clipped at 6, so each date of the loss adds 4: at limit / 2 after one (not yet above it), at the limit
    # after two, and above it, confirmed, after three
    assert seen[:5] == [(0, False, 0), (0, False, 0), (0, False, 0), (1, False, 2), (2, True, 0)], seen
    assert max(held) == 8.0  # held at the limit while the loss is open
    alerts = [alert for alert, _, _ in seen]
    first = alerts.index(2)
    back = alerts.index(3)
    second = alerts.index(2, back)
    assert first < back < second and alerts[second:].count(2) >= 1
    assert sum(new for _, new, _ in seen) == 2
    a = zeit.monitor(s.iloc[:48], **kw).update(s.iloc[48:48 + back + 1])
    assert pd.Timestamp(a.alert_date.values) == d[2] and pd.Timestamp(a.confirm_date.values) == d[first]
    a = mon.alerts
    assert pd.Timestamp(a.alert_date.values) == d[14] and float(a.magnitude) < -80
    _compare_pixel(mon, s, kw)


def _columns_of(mon):
    return mon._store.load(mon._blocks["r00_c00"]["state"])


def _compare_pixel(mon, s, kw):
    want = _reference(s.index, s.values, **kw)
    assert int(mon.alerts.alert) == want["alert"] and _day(mon.alerts.alert_date.values) == want["alert_date"]
    assert _day(mon.alerts.confirm_date.values) == want["confirm_date"]


def test_new_when_the_loss_was_confirmed_and_is_over_in_the_same_update():
    s = _story()
    s.iloc[62:] = 500.0  # the first loss alone
    kw = dict(method="cusum", train_end=2009, order=1, slack=2.0, limit=8.0)
    a = zeit.monitor(s.iloc[:48], **kw).update(s.iloc[48:60])
    assert int(a.alert) == 3 and bool(a.new)
    # recovered, and another loss that is still short of the limit
    confirmed, back = a.confirm_date.values, int(np.flatnonzero(s.index == a.confirm_date.values)[0])
    s.iloc[62:64] = 400.0
    a = zeit.monitor(s.iloc[:48], **kw).update(s.iloc[48:64])
    assert back < 62 and int(a.alert) == 1 and bool(a.new) and int(a.n_anomalies) == 2
    assert pd.isna(a.confirm_date.values) and pd.Timestamp(a.alert_date.values) == s.index[62] != confirmed
    assert float(a.magnitude) < -80


def test_parameters_and_their_errors(tmp_path):
    cube = _cube()
    for kw in (dict(), dict(slack=1), dict(limit=8)):
        with pytest.raises(TypeError, match="no default.*slack=1, limit=8, order=1.*slack=2, limit=13"):
            zeit.monitor(cube, method="cusum", train_end=2008, **kw)
    with pytest.raises(TypeError, match="method='cusum' needs train_end"):
        zeit.monitor(cube, method="cusum", slack=1, limit=8)
    for kw, message in ((dict(slack=-1), "slack must"), (dict(slack=np.nan), "slack must"),
                        (dict(limit=0), "limit must"), (dict(limit=np.inf), "limit must"),
                        (dict(clip=0.5), "clip must be above"), (dict(slack=7), "clip must be above"),
                        (dict(order=0), "order"), (dict(train_end=2005), "must come after")):
        with pytest.raises(ValueError, match=message):
            zeit.monitor(cube, **{**KW, **kw}, path=tmp_path / "never")
    for kw, name in ((dict(lmbda=0.5), "lmbda"), (dict(sigmas=3.0), "sigmas"), (dict(persistence=2), "persistence"),
                     (dict(xbar_train=2.0), "xbar_train"), (dict(rounding=False), "rounding")):
        with pytest.raises(ValueError, match=f"{name}: only with method='ewmacd', not with method='cusum'"):
            zeit.monitor(cube, **KW, **kw)
    with pytest.raises(ValueError, match="qa, conse: only with method='sccd', not with method='cusum'"):
        zeit.monitor(cube, qa="fmask", conse=6, **KW)
    for method, kw in (("ewmacd", dict(train_end=2008)), ("sccd", dict())):
        with pytest.raises(ValueError, match=f"slack, limit, clip: only with method='cusum', not with method='{method}'"):
            zeit.monitor(cube, method=method, slack=1, limit=8, clip=6, **kw)
    assert not (tmp_path / "never").exists()

    mon = zeit.monitor(cube.isel(time=slice(0, 60)), **KW)
    with pytest.raises(ValueError, match="qa.*only with method='sccd', not with method='cusum'"):
        mon.update(cube.isel(time=[61]), qa=np.zeros((12, 15)))
    early = zeit.monitor(cube.sel(time=slice(None, "2007")), **{**KW, "train_end": 2009})
    with pytest.raises(ValueError, match="train_end"):  # the model is trained at the start
        early.update(cube.sel(time="2008"))
    assert repr(mon).startswith("<zeit.Monitor cusum: 12 x 15 pixels (179 monitored)")


def test_the_alert_log(tmp_path):
    cube = _cube()
    mon = zeit.monitor(cube.isel(time=slice(0, 60)), **KW)
    log = zeit.AlertLog(tmp_path / "log.parquet")
    log.add(mon.alerts)
    added = 0
    for a in range(60, 112, 4):
        added += log.add(mon.update(cube.isel(time=slice(a, a + 4))))
    assert added > 0 and len(log) >= added
    assert len(log.events(min_area_ha=0)) > 0


def test_many_tiles(tmp_path):
    cube = _cube()
    images = {"a": cube, "b": cube.assign_coords(x=cube.x + 450.0).rio.write_crs("EPSG:32720")}
    root = tmp_path / "states"
    res = zeit.start_monitors({k: v.isel(time=slice(0, 60)) for k, v in images.items()}, root, verbose=False, **KW)
    assert res.ok and res.done == ["a", "b"]
    res = zeit.update_monitors(root, images, log=tmp_path / "logs", alerts=tmp_path / "alerts", verbose=False)
    assert res.ok and res.done == ["a", "b"]
    want = zeit.monitor(cube, **KW)
    assert _state(zeit.open_monitor(root / "a")) == _state(want)
    assert len(zeit.AlertLog(tmp_path / "logs" / "a.parquet")) > 0


def test_the_command_line(tmp_path, monkeypatch, capsys):
    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["zeit", *map(str, argv)])
        cli.main()

    cube = _cube()
    zeit.save_raster(cube.isel(time=slice(0, 60)), tmp_path / "history.tif")
    zeit.save_raster(cube.isel(time=slice(60, None)), tmp_path / "new.tif")
    state = tmp_path / "state"
    start = ["monitor", "start", tmp_path / "history.tif", state, "--method", "cusum", "--train-end", 2008, "--jobs", 2]
    for more, message in (([], "needs slack= and limit="), (["--lmbda", 0.5], "--lmbda: only with --method ewmacd"),
                          (["--conse", 5], "--conse: only with --method sccd")):
        with pytest.raises(SystemExit) as stop:
            run(*start, *more)
        assert stop.value.code == 1 and message in capsys.readouterr().out
    with pytest.raises(SystemExit):
        run("monitor", "start", tmp_path / "history.tif", state, "--train-end", 2008, "--slack", 1)
    assert "--slack: only with --method cusum, not with --method ewmacd" in capsys.readouterr().out
    assert not state.exists()

    run(*start, "--slack", 0.5, "--limit", 5, "--clip", 4, "--order", 1)
    assert "with 60 dates" in capsys.readouterr().out
    run("monitor", "update", state, tmp_path / "new.tif", "--jobs", 2)
    assert "52 new dates used, of 52 given" in capsys.readouterr().out
    want = zeit.monitor(zeit.load_raster(tmp_path / "history.tif"), **{**KW, "clip": 4, "order": 1})
    want.update(zeit.load_raster(tmp_path / "new.tif"))
    assert _state(zeit.open_monitor(state)) == _state(want)
    run("monitor", "status", state)
    out = capsys.readouterr().out
    assert "Method:     cusum, direction loss, float32" in out
    assert "training 2005-2007, order 1, slack 0.5, limit 5, clip 4" in out
