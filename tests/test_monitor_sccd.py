"""zeit.monitor(method="sccd"): the breaks are those of zeit.sccd(causal=True), any split of the
dates gives the same bytes, in memory and in a folder, and the rules of the maps, of the dates and
of the parameters."""

import datetime
import json
import logging
from pathlib import Path

import dask
import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr

import zeit
from zeit import _monitor, _monitor_store

PYXCCD = Path(__file__).parent / "data" / "sccd_pyxccd.npz"
BANDS = ["blue", "green", "red", "nir", "swir1", "swir2"]
DATE_MAPS = ("alert_date", "confirm_date", "last_observation")
W = 2 * np.pi / 365.25
#: what a loss of vegetation adds to each band
LOSS = np.array([150.0, 200.0, 700.0, -900.0, 1000.0, 900.0])


@pytest.fixture(autouse=True)
def small_blocks(monkeypatch):
    monkeypatch.setattr(_monitor, "BLOCK", 5)
    with dask.config.set(num_workers=2):
        yield


def _values(n_dates, steps, seed=0, noise=30.0):
    """(dates, bands): a season, noise and, from each date of ``steps`` to the next, the loss or
    nothing (the first step is a loss, the second its recovery, and so on)."""
    dates = pd.date_range("2000-01-01", periods=n_dates, freq="16D")
    t = np.array([d.toordinal() for d in dates], float)
    rng = np.random.default_rng(seed)
    lost = np.zeros(n_dates)
    for i, at in enumerate(steps):
        lost[at:] = (i + 1) % 2
    values = (500 + 300 * np.arange(6)[None] + 200 * np.sin(W * t)[:, None]
              + rng.normal(0, noise, (n_dates, 6)) + lost[:, None] * LOSS)
    return dates, values


def _cube(ny=8, nx=11, n_dates=150, seed=1):
    """Pixels with losses, recoveries and second losses, clouds and empty dates; with its Fmask."""
    rng = np.random.default_rng(seed)
    data = np.zeros((n_dates, 6, ny, nx))
    for y in range(ny):
        for x in range(nx):
            first = int(rng.integers(45, 110))
            steps = [first, first + int(rng.integers(40, 60)), first + int(rng.integers(80, 100))]
            data[:, :, y, x] = _values(n_dates, steps[:int(rng.integers(0, 4))], seed=seed * 1000 + y * nx + x)[1]
    qa = np.where(rng.random((n_dates, ny, nx)) < 0.08, 4, 0)
    data[np.broadcast_to((rng.random((n_dates, ny, nx)) < 0.02)[:, None], data.shape)] = np.nan
    data[:, :, 0, 0] = np.nan  # a pixel without an observation
    data[60] = np.nan  # a date without one
    dates = pd.date_range("2000-01-01", periods=n_dates, freq="16D")
    cube = xr.DataArray(data, dims=("time", "band", "y", "x"),
                        coords={"time": dates, "band": BANDS, "y": 8000000 - 30.0 * np.arange(ny),
                                "x": 500000 + 30.0 * np.arange(nx)})
    return cube.rio.write_crs("EPSG:32720"), qa


def _frame(values, dates):
    return pd.DataFrame(values, index=dates, columns=BANDS)


def _mask(shape=(8, 11)):
    mask = np.random.default_rng(3).random(shape) < 0.6
    mask[0:5, 0:5] = True  # a block wholly inside
    mask[5:, 10:] = False  # and one outside
    return mask


def _state(mon):
    """The bytes of every part of every block."""
    out = {}
    for key, entry in sorted(mon._blocks.items()):
        for kind in ("model", "state", "queue"):
            for name, column in mon._store.load(entry[kind]).items():
                out[key, kind, name] = (column.dtype.str, column.shape, column.tobytes())
        out[key, "modelled"] = entry["modelled"]
    return out, mon.dates.tolist()


def _same(a, b, but=("new",)):
    xr.testing.assert_identical(a.drop_vars(list(but)).compute(), b.drop_vars(list(but)).compute())


def _split(cube, qa, cuts, **kw):
    mon = zeit.monitor(cube.isel(time=slice(0, cuts[0])), method="sccd", qa=qa[:cuts[0]], **kw)
    for a, b in zip(cuts, list(cuts[1:]) + [cube.sizes["time"]]):
        mon.update(cube.isel(time=slice(a, b)), qa=qa[a:b])
    return mon


def _files(path):
    return {f.relative_to(path).as_posix(): f.read_bytes() for f in sorted(path.rglob("*"))
            if f.is_file() and f.name != "lock"}


# ---------------------------------------------------------------------------
# Against the batch, and splits
# ---------------------------------------------------------------------------

def _against_batch(cube, qa, **kw):
    """The maps of a monitor made of two parts and the segments of zeit.sccd(causal=True) over the
    whole series; returns how many pixels were compared."""
    monkey = cube.sizes["time"] * 2 // 3
    mon = _split(cube, qa, [monkey], precision="float64", **kw)
    a = mon.alerts
    batch = zeit.sccd(cube, qa=qa, causal=True, max_segments=12, conse=6,
                      prob_threshold=mon.params["prob_threshold"], outlier_prob=mon.params["outlier_prob"])
    alert, mode = a.alert.values, a["mode"].values
    np.testing.assert_array_equal(mode[alert != 255] == 1, batch.nrt_mode.values[alert != 255] == 1)

    t_break = batch.t_break.values
    breaks = (~np.isnat(t_break)).sum(axis=0)
    last = np.where(np.isnat(t_break), np.iinfo(np.int64).min, t_break.astype(np.int64)).argmax(axis=0)[None]
    date = np.take_along_axis(t_break, last, 0)[0]
    magnitude = np.take_along_axis(batch.magnitude.values, last[:, None], 0)[0]
    red, nir, swir1 = magnitude[2], magnitude[3], magnitude[4]
    loss = (breaks > 0) & ~((red < 0) & (nir > 0) & (swir1 < 0))

    # a later break is never the one before the first model, which is no alert
    surely = loss & (breaks > 1) & (alert != 255)
    assert np.isin(alert[surely], (1, 2)).all()
    seen = loss & (alert == 2)
    np.testing.assert_array_equal(a.alert_date.values[seen], date[seen])
    np.testing.assert_array_equal(a.magnitude.values[:, seen], magnitude[:, seen])
    pending = alert == 1
    np.testing.assert_array_equal(a.n_anomalies.values[pending], batch.n_anomalies.values[pending])
    np.testing.assert_array_equal(a.alert_date.values[pending], batch.anomaly_start.values[pending])
    np.testing.assert_array_equal(a.magnitude.values[:, pending], batch.anomaly_magnitude.values[:, pending])
    return int(seen.sum())


@pytest.mark.parametrize("probability", [0.99, 0.999999])
def test_the_breaks_of_the_batch_on_real_series(probability):
    d = np.load(PYXCCD)
    dates = pd.DatetimeIndex([datetime.date.fromordinal(int(x)) for x in d["dates"]])
    values = d["values"].astype(float).transpose(2, 1, 0).reshape(len(dates), 6, 16, 24)
    cube = xr.DataArray(values, dims=("time", "band", "y", "x"), coords={"time": dates, "band": BANDS})
    qa = d["qa"].T.reshape(len(dates), 16, 24)
    compared = _against_batch(cube, qa, prob_threshold=probability)
    assert compared > (20 if probability == 0.99 else 5)


def test_the_breaks_of_the_batch_on_cuts():
    cube, qa = _cube(ny=10, nx=10, n_dates=170)
    assert _against_batch(cube, qa) > 10


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_any_split_memory_folder_dask_and_threads(tmp_path, precision):
    cube, qa = _cube()
    kw = dict(mask=_mask(), precision=precision)
    whole = zeit.monitor(cube, method="sccd", qa=qa, n_jobs=1, **kw)
    a = whole.alerts
    assert set(np.unique(a.alert)) >= {0, 2, 3, 255} and set(np.unique(a["mode"])) == {0, 1, 255}
    assert a.magnitude.dims == ("band", "y", "x") and a.magnitude.dtype == np.float32
    assert whole._store.load(whole._blocks["r00_c00"]["model"])["filter"].dtype == precision
    rng = np.random.default_rng(4)
    random = sorted(rng.choice(np.arange(40, 150), 6, replace=False).tolist())
    lazy = cube.chunk({"time": 40, "y": 4, "x": 6})
    for k, (cuts, data, path, jobs) in enumerate([([60, 61, 62], cube, None, 4), (random, lazy, None, 1),
                                                  (list(range(140, 150)), cube, tmp_path / "a", 1),
                                                  ([1, 61, 100], lazy, tmp_path / "b", 4)]):
        mon = _split(data, qa, cuts, path=path, n_jobs=jobs, **kw)
        assert _state(mon) == _state(whole), k
        _same(mon.alerts, a)
        assert (mon.alerts.alert.chunks is not None) == (path is not None)
    assert not (tmp_path / "a/state/r01_c02-000001.arrow").exists()  # no block outside the mask
    # the blocks of 5 are what one block of everything gives
    _monitor.BLOCK = 512
    _same(zeit.monitor(cube, method="sccd", qa=qa, **kw).alerts, a, but=())
    np.testing.assert_array_equal(whole.alerts.alert.values[~_mask()], 255)


# ---------------------------------------------------------------------------
# The maps, date by date
# ---------------------------------------------------------------------------

def _story():
    """A loss at date 80, its recovery at 150 and a second loss at 220."""
    dates, values = _values(250, [80, 150, 220])
    return _frame(values, dates)


def test_a_loss_its_recovery_and_a_second_loss():
    s = _story()
    mon = zeit.monitor(s.iloc[:80], method="sccd")
    a = mon.alerts
    assert int(a.alert) == 0 and int(a["mode"]) == 1 and pd.isna(a.alert_date.values) and not bool(a.new)
    assert np.isnan(a.magnitude.values).all() and list(a.band.values) == BANDS
    for k in range(80, 85):
        a = mon.update(s.iloc[k:k + 1])
        assert (int(a.alert), int(a.n_anomalies), bool(a.new)) == (1, k - 79, False)
        assert pd.Timestamp(a.alert_date.values) == s.index[80] and pd.isna(a.confirm_date.values)
        assert a.magnitude.values[3] < -700 and a.magnitude.values[2] > 500
    a = mon.update(s.iloc[85:86])
    assert (int(a.alert), int(a.n_anomalies), bool(a.new), int(a["mode"])) == (2, 0, True, 0)
    assert pd.Timestamp(a.alert_date.values) == s.index[80] and pd.Timestamp(a.confirm_date.values) == s.index[85]
    assert a.magnitude.values[3] < -700
    a = mon.update(s.iloc[86:150])
    assert (int(a.alert), bool(a.new), int(a["mode"])) == (2, False, 1)
    a = mon.update(s.iloc[150:153])  # the gain is not what is watched: no provisional
    assert (int(a.alert), int(a.n_anomalies)) == (2, 0)
    a = mon.update(s.iloc[153:220])
    assert (int(a.alert), bool(a.new), int(a["mode"])) == (3, False, 1)
    assert pd.Timestamp(a.alert_date.values) == s.index[80] and a.magnitude.values[3] < -700
    a = mon.update(s.iloc[220:222])
    assert (int(a.alert), int(a.n_anomalies)) == (1, 2) and pd.Timestamp(a.alert_date.values) == s.index[220]
    a = mon.update(s.iloc[222:])
    assert int(a.alert) == 2 and pd.Timestamp(a.alert_date.values) == s.index[220]
    assert pd.Timestamp(a.last_observation.values) == s.index[-1] == mon.last_date
    all_at_once = zeit.monitor(s, method="sccd").alerts
    assert bool(all_at_once.new)  # the creation is the first update
    _same(all_at_once, a)


def test_train_end_and_gain():
    s = _story()
    # the first loss is before train_end: no alert of it, nor provisional
    year = int(s.index[100].year)
    mon = zeit.monitor(s.iloc[:83], method="sccd", train_end=year)
    assert int(mon.alerts.alert) == 0 and int(mon.alerts.n_anomalies) == 0
    a = mon.update(s.iloc[83:150])
    assert int(a.alert) == 0 and not bool(a.new) and pd.isna(a.alert_date.values)
    a = mon.update(s.iloc[150:])
    assert int(a.alert) == 2 and pd.Timestamp(a.alert_date.values) == s.index[220]
    assert a.attrs["train_end"] == year
    gain = zeit.monitor(s.iloc[:80], method="sccd", direction="gain")
    a = gain.update(s.iloc[80:150])
    assert int(a.alert) == 0 and int(a.n_anomalies) == 0
    a = gain.update(s.iloc[150:153])
    assert (int(a.alert), int(a.n_anomalies)) == (1, 3) and a.magnitude.values[3] > 700
    a = gain.update(s.iloc[153:220])
    assert int(a.alert) == 2 and pd.Timestamp(a.alert_date.values) == s.index[150]


def test_the_rule_of_the_bands(caplog):
    s = _story()
    landsat = s.set_axis(["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"], axis=1)
    other = s.set_axis(["a", "b", "c", "d", "e", "f"], axis=1)
    sentinel = s[["nir", "swir1", "red"]].set_axis(["B8A", "B11", "B04"], axis=1)
    for frame, rule in ((s, [2, 3, 4]), (landsat, None), (other, [2, 3, 4]), (sentinel, [2, 0, 1]),
                        (s[["blue", "green", "red", "nir"]], None)):
        with caplog.at_level(logging.WARNING, logger="zeit"):
            mon = zeit.monitor(frame.iloc[:80], method="sccd")
        assert mon.params["rule"] == rule, list(frame.columns)
    assert "every break is an alert" in caplog.text
    # without the rule the recovery is an alert too
    a = zeit.monitor(s[["blue", "green", "red", "nir"]].iloc[:220], method="sccd").alerts
    assert int(a.alert) == 2 and pd.Timestamp(a.alert_date.values) == s.index[150]
    with pytest.raises(ValueError, match="gain"):
        zeit.monitor(s[["blue", "nir"]], method="sccd", direction="gain")


# ---------------------------------------------------------------------------
# What is written, and the dates
# ---------------------------------------------------------------------------

@pytest.fixture
def counted(monkeypatch):
    seen = {"read": [], "write": []}
    read, write = _monitor_store.Folder._read, _monitor_store.Folder._write

    def _read(self, ref):
        seen["read"].append(ref["file"])
        return read(self, ref)

    def _write(self, name, data, checkpoint=None):
        seen["write"].append(name)
        return write(self, name, data, checkpoint)

    monkeypatch.setattr(_monitor_store.Folder, "_read", _read)
    monkeypatch.setattr(_monitor_store.Folder, "_write", _write)
    return seen


def test_clouds_no_observation_used_and_late_dates(tmp_path, counted):
    cube, qa = _cube()
    mon = zeit.monitor(cube.isel(time=slice(0, 100)), method="sccd", qa=qa[:100], path=tmp_path)
    mon = zeit.open_monitor(tmp_path)
    before = mon.alerts.compute()
    assert not any("model/" in f or "queue/" in f for f in counted["read"])  # the maps read the state alone

    # no observation: nothing of a block is read or written
    counted["read"].clear(), counted["write"].clear()
    mon.update(cube.isel(time=[100]) * np.nan, qa=qa[[100]])
    mon.update(cube.isel(time=[101]), qa=np.full((1, 8, 11), 255))
    assert not counted["read"] and not counted["write"] and len(mon.dates) == 102

    # clouds are counted: the state alone is written
    counted["write"].clear()
    a = mon.update(cube.isel(time=[102]), qa=np.full((1, 8, 11), 4))
    assert counted["write"] and {f.split("/")[0] for f in counted["write"]} == {"state"}
    for name in ("alert",) + DATE_MAPS + ("mode",):
        np.testing.assert_array_equal(a[name].values, before[name].values)

    # a date used again changes nothing
    files = _files(tmp_path)
    assert not mon.update(cube.isel(time=[99, 102]), qa=qa[[99, 102]]).new.any()
    assert _files(tmp_path) == files

    mon.update(cube.isel(time=[104]), qa=qa[[104]])
    files = _files(tmp_path)
    with pytest.raises(ValueError, match="older"):
        mon.update(cube.isel(time=[103, 105]), qa=qa[[103, 105]])
    with pytest.warns(UserWarning, match="left out"):
        mon.update(cube.isel(time=[103]), qa=qa[[103]], late="skip")
    assert _files(tmp_path) == files


def test_a_block_without_an_observation_at_the_start(tmp_path):
    cube, qa = _cube()
    cube = cube.copy()
    cube[:90, :, :5, :5] = np.nan  # no queue row in that block
    memory = _split(cube, qa, [90])
    mon = zeit.monitor(cube.isel(time=slice(0, 90)), method="sccd", qa=qa[:90], path=tmp_path)
    assert mon._store.load(mon._blocks["r00_c00"]["queue"])["value"].shape == (6, 0)
    assert mon._blocks["r00_c00"]["modelled"] == 0 and np.all(mon.alerts.alert.values[:5, :5] == 255)
    mon = zeit.open_monitor(tmp_path)
    mon.update(cube.isel(time=slice(90, None)), qa=qa[90:])
    assert _state(mon) == _state(memory)
    assert mon._blocks["r00_c00"]["modelled"] > 0  # a pixel may get its model later


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def test_two_images_of_a_day():
    cube, qa = _cube()
    hours = np.timedelta64(3, "h")
    want = zeit.monitor(cube, method="sccd", qa=qa, precision="float64")
    up, qa_up = cube.copy(), qa.copy()
    up[[30, 120]] = cube[[30, 120]] + 8
    down = cube.isel(time=[30, 120]) - 8
    down = down.assign_coords(time=cube.time.values[[30, 120]] + hours)
    cloud = (cube.isel(time=[50, 90]) * 0 + 5000).assign_coords(time=cube.time.values[[50, 90]] + hours)
    twice = xr.concat([up, down, cloud], "time")
    codes = np.concatenate([qa_up, qa[[30, 120]], np.full((2, 8, 11), 4)])
    order = np.argsort(twice.time.values, kind="stable")
    twice, codes = twice.isel(time=order), codes[order]
    mon = zeit.monitor(twice, method="sccd", qa=codes, precision="float64")
    assert mon.dates.equals(want.dates)
    for name in ("alert", "alert_date", "confirm_date"):
        x, y = mon.alerts[name].values, want.alerts[name].values
        assert (((x == y) | (pd.isna(x) & pd.isna(y))).mean() > 0.99), name  # but for the last bit of a mean
    # a day with a cloud on every image keeps the lowest code
    day = np.full((2, 6, 8, 11), 100.0)
    values, codes = _sccd_join(day.transpose(2, 3, 1, 0).reshape(88, 6, 2), np.tile([4, 2], (88, 1)))
    assert np.all(codes == 2) and np.all(values == 100)


def _sccd_join(values, qa):
    from zeit._monitor_sccd import _join_days

    return _join_days(values, qa, np.array([0, 0]), dict(valid_min=0.0, valid_max=10000.0))


def test_one_date_one_pixel_nodata_and_scale():
    cube, qa = _cube()
    ints = cube.round().fillna(-9999).astype(np.int16).rio.write_nodata(-9999)
    want = zeit.monitor(cube.round(), method="sccd", qa=qa)
    mon = zeit.monitor(ints.isel(time=slice(0, 100)), method="sccd", qa=qa[:100])
    mon.update(ints.isel(time=slice(100, 149)), qa=qa[100:149])
    mon.update(ints.isel(time=149), qa=qa[149])  # one image, its date a scalar
    assert _state(mon) == _state(want)
    unit = zeit.monitor((cube.round() / 10000).isel(time=slice(0, 100)), method="sccd", qa=qa[:100], scale=1)
    assert unit.params["to_10000"] == 10000.0
    with pytest.raises(ValueError, match="scale="):
        unit.update(cube.round().isel(time=slice(100, None)), qa=qa[100:])
    a = unit.update(cube.round().isel(time=slice(100, None)) / 10000, qa=qa[100:], scale=1)
    np.testing.assert_array_equal(a.alert.values, want.alerts.alert.values)

    s = _story()
    want = zeit.monitor(s, method="sccd").alerts
    frame = s.assign(fmask=0)
    mon = zeit.monitor(frame.iloc[:100], method="sccd", qa="fmask")
    for part in (frame.iloc[100:101], frame.iloc[101:]):
        a = mon.update(part, qa="fmask")
    assert a.alert.dims == () and a.magnitude.dims == ("band",) and "1 x 1 pixels" in repr(mon)
    _same(a, want)
    array = xr.DataArray(s.values, dims=("time", "band"), coords={"time": s.index, "band": BANDS})
    mon = zeit.monitor(array.isel(time=slice(0, 100)), method="sccd")
    mon.update(array.isel(time=100))
    _same(mon.update(array.isel(time=slice(101, None))), want)


def test_errors_of_the_parameters_and_of_the_bands(tmp_path):
    s = _story().iloc[:100]
    for kw, name in ((dict(train_start=2000), "train_start"), (dict(order=3), "order"), (dict(sigmas=3.0), "sigmas"),
                     (dict(persistence=2), "persistence"), (dict(lmbda=0.5), "lmbda"), (dict(low=0.0), "low"),
                     (dict(band="red"), "band"), (dict(rounding=False), "rounding"),
                     (dict(xbar_sustained=False), "xbar_sustained")):
        with pytest.raises(ValueError, match=f"{name}.*only with method='ewmacd'"):
            zeit.monitor(s, method="sccd", **kw)
    for kw, name in ((dict(qa="red"), "qa"), (dict(conse=6), "conse"), (dict(scale=1), "scale"),
                     (dict(max_queue=10), "max_queue"), (dict(prob_threshold=0.99), "prob_threshold")):
        with pytest.raises(ValueError, match=f"{name}.*only with method='sccd'"):
            zeit.monitor(s["red"], train_end=2003, **kw)
    with pytest.raises(TypeError, match="train_end"):
        zeit.monitor(s["red"])
    for kw, message in ((dict(conse=0), "conse"), (dict(prob_threshold=1.0), "prob_threshold"),
                        (dict(max_queue=-1), "max_queue"), (dict(detection_bands=["x"]), "detection_bands")):
        with pytest.raises(ValueError, match=message):
            zeit.monitor(s, method="sccd", path=tmp_path / "never", **kw)
    assert not (tmp_path / "never").exists()
    ewmacd = zeit.monitor(s["red"], train_end=2003)
    with pytest.raises(ValueError, match="qa.*only with method='sccd'"):
        ewmacd.update(s["red"], qa=np.zeros(100))

    mon = zeit.monitor(s, method="sccd")
    assert mon.method == "sccd" and mon.params["outlier_prob"] == 1 - (1 - 0.999999) / 10
    assert zeit.monitor(s, method="sccd", prob_threshold=0.99).params["outlier_prob"] == 0.99999
    state = _state(mon)
    new = _story().iloc[100:]
    for data, kw, message in ((new[BANDS[::-1]], {}, "same order"), (new[BANDS[:5]], {}, "bands"),
                              (new.assign(fmask=0), {}, "bands"), (new, dict(band="red"), "band")):
        with pytest.raises(ValueError, match=message):
            mon.update(data, **kw)
        assert _state(mon) == state
    mon.update(new[BANDS[::-1]], bands=BANDS)  # chosen in the order of the monitor


# ---------------------------------------------------------------------------
# The folder
# ---------------------------------------------------------------------------

def test_save_open_at_and_the_files(tmp_path):
    cube, qa = _cube()
    mon = _split(cube.isel(time=slice(0, 100)), qa[:100], [90])
    before = mon.alerts
    mon.save(tmp_path / "s", compression="zstd")
    _same(zeit.open_monitor(tmp_path / "s").alerts, before, but=())
    mon.save(tmp_path / "t", keep=2)  # from a folder to another
    path = tmp_path / "t"
    (path / "queue/r09_c09-000000.arrow").write_text("an orphan of this format")
    mon = zeit.open_monitor(path)
    for a, b in ((100, 101), (101, 120), (120, 130)):
        mon.update(cube.isel(time=slice(a, b)), qa=qa[a:b])
    used = {"current.json"}
    store = _monitor_store.Folder(path)
    for manifest in store.lineage(store.current(), 2):
        assert manifest["format_version"] == 3 and manifest["method"] == "sccd"
        used |= {f"manifest-{manifest['generation']:06d}.json", manifest["grid"]["file"]}
        used |= {b[kind]["file"] for b in manifest["blocks"].values() for kind in ("model", "state", "queue")}
    assert set(_files(path)) == used
    assert json.loads((path / "current.json").read_text())["format_version"] == 3

    back = zeit.open_monitor(path, at=cube.time.values[125])
    assert back.last_date == cube.time.values[119]
    back.update(cube.isel(time=slice(120, None)), qa=qa[120:])
    want = zeit.monitor(cube, method="sccd", qa=qa)
    assert _state(back) == _state(want) == _state(zeit.open_monitor(path))

    a = back.alerts
    folder = zeit.save_raster(a, tmp_path / "alerts")
    for name in a.data_vars:
        with rasterio.open(folder / f"{name}.tif") as src:
            assert src.crs.to_epsg() == 32720 and src.count == (6 if name == "magnitude" else 1), name
            if name in ("alert", "mode"):
                assert src.nodata == 255
                np.testing.assert_array_equal(src.read(1), a[name].values)
            elif name == "magnitude":
                np.testing.assert_array_equal(src.read(), a[name].values)
    # netCDF-3 (scipy, without netCDF4) has no unsigned byte, which the 255 of alert and mode needs
    a.drop_vars(["alert", "mode"]).compute().to_netcdf(tmp_path / "a.nc")
    with xr.open_dataset(tmp_path / "a.nc") as read:
        assert read.attrs["algorithm"] == "S-CCD" and read.attrs["threshold"] > 0
        assert read.magnitude.shape == (6, 8, 11) and list(read.attrs["rule"]) == [2, 3, 4]

    ewmacd = zeit.monitor(cube.sel(band="red", drop=True), train_end=2003, path=tmp_path / "e")
    assert json.loads((tmp_path / "e/current.json").read_text())["format_version"] == 1
    assert not (tmp_path / "e/queue").exists() and ewmacd.alerts.attrs["algorithm"] == "EWMACD"


def test_a_monitor_with_qa_needs_it_at_every_update():
    f = np.load(Path(__file__).parent / "data" / "sccd_pyxccd.npz")
    time = [np.datetime64("1970-01-01") + np.timedelta64(int(d) - 719163, "D") for d in f["dates"]]
    cube = xr.DataArray(f["values"][:4].transpose(2, 1, 0)[:, :, None].astype(float), dims=("time", "band", "y", "x"),
                        coords={"time": np.array(time, "datetime64[ns]"),
                                "band": ["blue", "green", "red", "nir", "swir1", "swir2"]})
    qa = f["qa"][:4].T[:, None]
    mon = zeit.monitor(cube[:60], method="sccd", qa=qa[:60])
    with pytest.raises(ValueError, match="qa="):
        mon.update(cube[60:])
    mon.update(cube[60:], qa=qa[60:])
    assert mon.dates.size == 125 and mon.params["masked_by_qa"]
