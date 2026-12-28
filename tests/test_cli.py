"""The zeit command line: each subcommand of the cube functions writes what the Python
function returns (read from a GeoTIFF, lazily, and written in one pass)."""

import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from rasterio.transform import from_origin

import zeit
from zeit import cli

from test_monitor_sccd import _cube as sccd_cube

# joblib (the saved classifier) sets array shapes, which NumPy 2.5 deprecates
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning:joblib")

TR = from_origin(500000.0, 9000000.0, 30.0, 30.0)
H, W = 12, 15


def grid(values, dims, **coords):
    h, w = values.shape[-2:]
    coords.update(y=TR.f - 30.0 * (np.arange(h) + 0.5), x=TR.c + 30.0 * (np.arange(w) + 0.5))
    return xr.DataArray(values, dims=dims, coords=coords, name="ndvi").rio.write_crs("EPSG:32722")


def ndvi_series(seed=0):
    """Three years of monthly NDVI: a crop cycle, forest and bare soil in strips."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2019-01-01", periods=36, freq="MS") + pd.DateOffset(days=14)
    steps = np.arange(36)
    kinds = [0.45 + 0.35 * np.sin(2 * np.pi * steps / 12), np.full(36, 0.85), np.full(36, 0.15)]
    truth = np.zeros((H, W), dtype=int)
    truth[:, 5:10] = 1
    truth[:, 10:] = 2
    v = np.stack([kinds[k] for k in truth.ravel()], axis=1).reshape(36, H, W) + rng.normal(0, 0.02, (36, H, W))
    return grid(v.astype(np.float32), ("time", "y", "x"), time=dates), truth


def run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["zeit", *map(str, argv)])
    cli.main()


def same_as(tmp_path, written, result):
    """The raster the command wrote holds what save_raster writes of ``result``."""
    expected = tmp_path / "expected.tif"
    if isinstance(result, xr.Dataset):
        result = result[[v for v in result.data_vars if {"y", "x"} <= set(result[v].dims)]]
    elif result.dtype == bool:
        result = result.astype("uint8")
    zeit.save_raster(result, expected)
    a = zeit.load_raster(written, masked=True)
    b = zeit.load_raster(expected, masked=True)
    assert a.shape == b.shape
    np.testing.assert_allclose(a.values, b.values, rtol=1e-6, equal_nan=True)
    return a


@pytest.fixture
def series_tif(tmp_path):
    da, truth = ndvi_series()
    path = tmp_path / "ndvi.tif"
    zeit.save_raster(da, path)
    return path, da, truth


def test_phenology(monkeypatch, tmp_path, series_tif):
    path, da, _ = series_tif
    run(monkeypatch, "phenology", path, tmp_path / "out", "--curve", "elmore")
    same_as(tmp_path, tmp_path / "out" / "phenology.tif", zeit.phenology(da, curve="elmore"))


def test_smooth_with_weights(monkeypatch, tmp_path, series_tif):
    path, da, _ = series_tif
    weights = xr.ones_like(da).where(da.time.dt.month != 6, 0.0)
    zeit.save_raster(weights, tmp_path / "weights.tif")
    run(monkeypatch, "smooth", path, tmp_path / "out", "--lmbda", 5, "--weights", tmp_path / "weights.tif",
        "--prefix", "wh")
    out = same_as(tmp_path, tmp_path / "out" / "wh.tif", zeit.smooth(da, lmbda=5, weights=weights))
    assert (out.time.values == da.time.values).all()


def test_tmask(monkeypatch, tmp_path):
    rng = np.random.default_rng(0)
    dates = pd.date_range("2018-01-01", periods=40, freq="16D")
    doy = dates.dayofyear.to_numpy()
    v = np.empty((40, 2, 4, 5), dtype=np.float32)
    v[:, 0] = (800 + 150 * np.sin(2 * np.pi * doy / 365.25))[:, None, None] + rng.normal(0, 20, (40, 4, 5))
    v[:, 1] = (1500 + 200 * np.cos(2 * np.pi * doy / 365.25))[:, None, None] + rng.normal(0, 20, (40, 4, 5))
    v[5, 0] += 3000
    cube = grid(v, ("time", "band", "y", "x"), time=dates, band=["green", "swir1"])
    zeit.save_raster(cube, tmp_path / "landsat.tif")
    run(monkeypatch, "tmask", tmp_path / "landsat.tif", tmp_path / "out")
    out = same_as(tmp_path, tmp_path / "out" / "tmask.tif", zeit.tmask(cube))
    assert (out.values[5] == 0).all() and out.values.mean() > 0.9


def test_twdtw_from_a_csv_of_patterns(monkeypatch, tmp_path, series_tif):
    path, da, truth = series_tif
    first = da.isel(time=slice(0, 12))
    rows = []
    for name, col in (("crop", 2), ("forest", 7), ("bare", 12)):
        for when, value in zip(first.time.values, first.isel(y=0, x=col).values):
            rows.append({"pattern": name, "date": str(when)[:10], "ndvi": float(value)})
    pd.DataFrame(rows).to_csv(tmp_path / "patterns.csv", index=False)
    run(monkeypatch, "twdtw", path, tmp_path / "out", "--patterns", tmp_path / "patterns.csv")
    patterns = cli.read_patterns(tmp_path / "patterns.csv")
    assert list(patterns) == ["crop", "forest", "bare"] and len(patterns["crop"]) == 12
    out = same_as(tmp_path, tmp_path / "out" / "twdtw.tif", zeit.twdtw(da, patterns))
    assert (out.values[0] == truth + 1).all()   # the label band


def test_snic_with_polygons(monkeypatch, tmp_path, series_tif):
    gpd = pytest.importorskip("geopandas")
    path, da, _ = series_tif
    run(monkeypatch, "snic", path, tmp_path / "out", "--spacing", 4, "--polygons")
    same_as(tmp_path, tmp_path / "out" / "snic.tif", zeit.snic(da, spacing=4))
    polygons = gpd.read_file(tmp_path / "out" / "snic.gpkg")
    assert len(polygons) > 1 and polygons.crs == "EPSG:32722"


def test_classify_trains_saves_and_reuses_a_model(monkeypatch, tmp_path, series_tif):
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("joblib")
    path, da, truth = series_tif
    cells = [(r, c) for r in (1, 6, 10) for c in (1, 3, 6, 8, 11, 13)]
    names = np.array(["crop", "forest", "bare"])
    points = gpd.GeoDataFrame({"class": [names[truth[r, c]] for r, c in cells]},
                              geometry=gpd.points_from_xy([float(da.x[c]) for _, c in cells],
                                                          [float(da.y[r]) for r, _ in cells]), crs="EPSG:32722")
    points.to_file(tmp_path / "samples.gpkg")
    model = tmp_path / "rf.joblib"
    run(monkeypatch, "classify", path, tmp_path / "out", "--samples", tmp_path / "samples.gpkg", "--model", model)
    assert model.exists()
    rf = zeit.train_classifier(da, points)
    out = same_as(tmp_path, tmp_path / "out" / "classes.tif", zeit.classify(da, rf))
    run(monkeypatch, "classify", path, tmp_path / "again", "--model", model, "--probability")
    again = zeit.load_raster(tmp_path / "again" / "classes.tif")
    assert again.shape[0] == 4 and (again.values[0] == out.values[0]).all()   # label + 3 probabilities
    with pytest.raises(SystemExit):
        run(monkeypatch, "classify", path, tmp_path / "none")


def test_som_writes_the_map_and_the_prototypes(monkeypatch, tmp_path, series_tif):
    path, da, truth = series_tif
    run(monkeypatch, "som", path, tmp_path / "out", "--x", 3, "--y", 1, "--sample", 0)
    result = zeit.som(da, x=3, y=1, sample=None)
    same_as(tmp_path, tmp_path / "out" / "som.tif", result)
    table = pd.read_csv(tmp_path / "out" / "som_prototypes.csv")
    assert list(table.columns[:4]) == ["neuron", "i", "j", "n_pixels"] and len(table) == 3
    assert table.columns[4] == "2019-01-15" and table.shape[1] == 4 + 36
    np.testing.assert_allclose(table.iloc[:, 4:].values, result.prototypes.values)


def test_a_failure_exits_with_an_error(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit):
        run(monkeypatch, "smooth", tmp_path / "missing.tif", tmp_path / "out")
    assert "Error running smooth" in capsys.readouterr().out


def test_fields_with_polygons(monkeypatch, tmp_path):
    gpd = pytest.importorskip("geopandas")
    rng = np.random.default_rng(3)
    levels = np.array([[1500, 3000, 2200], [3500, 1800, 2800]], dtype=float)
    img = levels[np.repeat(np.arange(2), 20)[:, None], np.repeat(np.arange(3), 20)[None, :]]
    img = (img + rng.normal(0, 40, img.shape)).astype(np.uint16)
    da = xr.DataArray(img, dims=("y", "x"), name="swir",
                      coords={"y": TR.f - 30.0 * (np.arange(40) + 0.5), "x": TR.c + 30.0 * (np.arange(60) + 0.5)}
                      ).rio.write_crs("EPSG:32722")
    zeit.save_raster(da, tmp_path / "swir.tif")
    opts = dict(realizations=20, markers=60, min_distance=4, marker_radius=2, min_size=10, random_state=0, n_jobs=2)
    run(monkeypatch, "fields", tmp_path / "swir.tif", tmp_path / "out", "--realizations", 20, "--markers", 60,
        "--min-distance", 4, "--marker-radius", 2, "--min-size", 10, "--random-state", 0, "--jobs", 2,
        "--mask-threshold", 1000, "--polygons")
    expected = zeit.fields(da, mask_threshold=1000, **opts)
    out = same_as(tmp_path, tmp_path / "out" / "fields.tif", expected)
    assert out.shape[0] == 3 and (out.values[0] == expected["labels"].values).all()
    polygons = gpd.read_file(tmp_path / "out" / "fields.gpkg")
    assert polygons.crs == "EPSG:32722" and len(polygons) > 1
    ref = zeit.fields_to_polygons(expected)
    assert sorted(polygons["field"]) == sorted(ref["field"])
    np.testing.assert_allclose(polygons["area_ha"].sum(), ref["area_ha"].sum())

    # --marker-density and --mask-quantile
    opts2 = {k: v for k, v in opts.items() if k != "markers"}
    run(monkeypatch, "fields", tmp_path / "swir.tif", tmp_path / "out2", "--realizations", 20,
        "--marker-density", 25000, "--min-distance", 4, "--marker-radius", 2, "--min-size", 10,
        "--random-state", 0, "--jobs", 2, "--mask-quantile", 20)
    expected2 = zeit.fields(da, marker_density=25000, mask_quantile=20, **opts2)
    out2 = same_as(tmp_path, tmp_path / "out2" / "fields.tif", expected2)
    assert expected2.attrs["markers"] == 60 and (out2.values[0] == expected2["labels"].values).all()


# ---------------------------------------------------------------------------
# zeit monitor
# ---------------------------------------------------------------------------

def monitored_series(first="2019-01-01", periods=60):
    """NDVI every 30 days with a clearing of the first 6 columns from 2023-03 on."""
    rng = np.random.default_rng(0)
    dates = pd.date_range(first, periods=periods, freq="30D")
    season = 0.6 + 0.1 * np.sin(2 * np.pi * dates.dayofyear.to_numpy() / 365)
    v = season[:, None, None] + rng.normal(0, 0.02, (periods, H, W))
    v[dates >= "2023-03-01", :, :6] -= 0.4
    return grid(v.astype(np.float32), ("time", "y", "x"), time=dates)


def test_monitor_commands(monkeypatch, tmp_path, capsys):
    da = monitored_series()
    cut = int((da.time < np.datetime64("2023-01-01")).sum())
    zeit.save_raster(da.isel(time=slice(0, cut)), tmp_path / "history.tif")
    zeit.save_raster(da.isel(time=slice(cut, cut + 8)), tmp_path / "new.tif")
    zeit.save_raster(da.isel(time=slice(cut + 8, cut + 9)), tmp_path / "one.tif")
    mask = xr.ones_like(da.isel(time=0, drop=True), dtype=np.uint8)
    mask[0] = 0
    zeit.save_raster(mask, tmp_path / "mask.tif")
    state = tmp_path / "state"

    start = ("monitor", "start", tmp_path / "history.tif", state, "--train-end", 2023, "--jobs", 2,
             "--mask", tmp_path / "mask.tif", "--keep", 3, "--compression", "zstd")
    run(monkeypatch, *start)
    out = capsys.readouterr().out
    assert f"with {cut} dates" in out and "New alerts:  0 pixels (0.00 ha)" in out
    want = zeit.monitor(da.isel(time=slice(0, cut)), train_end=2023, mask=mask)

    run(monkeypatch, "monitor", "update", state, tmp_path / "new.tif", "--jobs", 2, "--alerts", tmp_path / "alerts")
    out = capsys.readouterr().out
    alerts = want.update(da.isel(time=slice(cut, cut + 8)))
    n = int((alerts.alert == 2).sum())
    assert n > 0 and "8 new dates used, of 8 given" in out
    assert f"Confirmed:   {n} pixels ({n * 0.09:,.2f} ha)" in out
    np.testing.assert_array_equal(zeit.load_raster(tmp_path / "alerts" / "alert.tif", masked=False).values.squeeze(),
                                  alerts.alert.values)

    run(monkeypatch, "monitor", "update", state, tmp_path / "one.tif", "--jobs", 2, "--alerts",
        tmp_path / "all.tif")
    assert "1 new dates used, of 1 given" in capsys.readouterr().out
    assert zeit.load_raster(tmp_path / "all.tif").sizes["band"] == len(want.alerts.data_vars)

    run(monkeypatch, "monitor", "status", state)
    out = capsys.readouterr().out
    assert "anomalies beyond it enter the chart if they last" in out
    assert zeit.open_monitor(state).params["xbar_sustained"] is True
    run(monkeypatch, "monitor", "start", tmp_path / "history.tif", tmp_path / "off", "--train-end", 2023, "--jobs", 2,
        "--no-xbar-sustained")
    capsys.readouterr()
    run(monkeypatch, "monitor", "status", tmp_path / "off")
    assert "xbar_monitor 20; anomalies beyond it are left out" in capsys.readouterr().out
    run(monkeypatch, "monitor", "status", state)
    out = capsys.readouterr().out
    assert "direction loss" in out and "training 2019-2022" in out and "EPSG:32722, cells of 30 x 30" in out
    assert f"{(H - 1) * W} pixels with a model, of {(H - 1) * W} in the mask" in out
    last = str(da.time.values[cut + 8])[:10]
    assert f"Last date:  {last} ({cut + 9} dates)" in out and f"3: to {last}, {cut + 9} dates (current)" in out
    assert f"1: to {str(da.time.values[cut - 1])[:10]}, {cut} dates" in out

    # errors come out as messages
    for argv, message in ((start, "already has a monitor"),
                          (("monitor", "update", state, tmp_path / "history.tif"), None),
                          (("monitor", "status", tmp_path / "nothing"), "no monitor")):
        if message is None:  # nothing new: the dates were used already
            run(monkeypatch, *argv)
            assert "0 new dates used" in capsys.readouterr().out
            continue
        with pytest.raises(SystemExit) as stop:
            run(monkeypatch, *argv)
        assert stop.value.code == 1 and message in capsys.readouterr().out

    # a late image: refused, left out, or taken again from an earlier generation
    late = (da.isel(time=[cut + 8]) + 0).assign_coords(time=[da.time.values[cut + 8] - np.timedelta64(1, "D")])
    zeit.save_raster(late.rio.write_crs("EPSG:32722"), tmp_path / "late.tif")
    with pytest.raises(SystemExit):
        run(monkeypatch, "monitor", "update", state, tmp_path / "late.tif")
    assert "older than the last one used" in capsys.readouterr().out
    run(monkeypatch, "monitor", "update", state, tmp_path / "late.tif", "--late", "skip")
    out = capsys.readouterr().out
    assert "Warning: zeit.monitor: left out" in out and "0 new dates used" in out
    run(monkeypatch, "monitor", "update", state, tmp_path / "late.tif", "--at", str(da.time.values[cut + 7])[:10])
    assert "1 new dates used" in capsys.readouterr().out

    # another grid
    zeit.save_raster(da.isel(time=slice(cut + 9, cut + 10), x=slice(0, 10)), tmp_path / "small.tif")
    with pytest.raises(SystemExit):
        run(monkeypatch, "monitor", "update", state, tmp_path / "small.tif")
    assert "another grid" in capsys.readouterr().out


def _fails(monkeypatch, capsys, message, *argv):
    with pytest.raises(SystemExit) as stop:
        run(monkeypatch, *argv)
    out = capsys.readouterr().out
    assert stop.value.code == 1 and message in out, out


def test_monitor_alert_log_and_events(monkeypatch, tmp_path, capsys):
    import geopandas as gpd

    da = monitored_series()
    cut = int((da.time < np.datetime64("2023-01-01")).sum())
    clean = da.copy()  # the same without the clearing
    clean.values[:, :, :6] += 0.4 * (da.time.values >= np.datetime64("2023-03-01"))[:, None, None]
    parts = dict(history=da.isel(time=slice(0, cut)), first=da.isel(time=slice(cut, cut + 2)),
                 second=da.isel(time=slice(cut + 2, cut + 8)), clean=clean.isel(time=slice(cut + 2, cut + 8)),
                 third=da.isel(time=slice(cut + 8, cut + 9)), small=da.isel(time=slice(cut + 9, cut + 10), x=slice(0, 9)))
    for name, part in parts.items():
        zeit.save_raster(part, tmp_path / f"{name}.tif")
    state, log = tmp_path / "state", tmp_path / "log.parquet"
    run(monkeypatch, "monitor", "start", tmp_path / "history.tif", state, "--train-end", 2023, "--jobs", 2,
        "--keep", 9)

    def update(name, *more):
        run(monkeypatch, "monitor", "update", state, tmp_path / f"{name}.tif", "--jobs", 2, "--log", log, *more)
        return capsys.readouterr().out

    assert "0 new losses, 0 in all" in update("first")

    # the run stops between the state and the log: the next one records what it missed
    original, calls = zeit.AlertLog.add, []

    def crash(self, alerts):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("crash")
        return original(self, alerts)

    with monkeypatch.context() as m:
        m.setattr(zeit.AlertLog, "add", crash)
        with pytest.raises(SystemExit):
            update("second")
    capsys.readouterr()
    assert len(zeit.AlertLog(log)) == 0 and len(zeit.open_monitor(state).dates) == cut + 8
    n = int(zeit.open_monitor(state).alerts.new.sum())
    assert n >= H * 6  # the clearing, and a false alert or two
    assert f"{n} new losses, {n} in all" in update("second")  # the dates were used: nothing but the log
    out, more = update("third"), int(zeit.open_monitor(state).alerts.new.sum())
    total = n + more
    assert f"{more} new losses, {total} in all" in out

    # --at: an update that fails, or takes nothing, leaves the log; one that does not, rewinds it
    at = ("--at", str(da.time.values[cut + 1])[:10])
    before = log.read_bytes()
    _fails(monkeypatch, capsys, "another grid", "monitor", "update", state, tmp_path / "small.tif", "--log", log, *at)
    assert f"0 new losses, {total} in all, 0 taken out" in update("first", *at) and log.read_bytes() == before
    out, left = update("clean", *at), int(zeit.open_monitor(state).alerts.new.sum())
    assert left < n and f"{left} new losses, {left} in all, {total} taken out" in out
    assert len(zeit.AlertLog(log)) == left

    # a log of another grid fails before the state advances
    other = zeit.AlertLog(tmp_path / "other.parquet")
    alerts = zeit.open_monitor(state).alerts.compute()
    other.add(alerts.rio.write_crs("EPSG:32721"))
    manifest = (state / "current.json").read_bytes()
    _fails(monkeypatch, capsys, "another CRS", "monitor", "update", state, tmp_path / "third.tif", "--log", other.path)
    assert (state / "current.json").read_bytes() == manifest
    _fails(monkeypatch, capsys, "is a folder", "monitor", "update", state, tmp_path / "third.tif", "--log", tmp_path)

    # events
    good = tmp_path / "logs" / "good.parquet"
    good.parent.mkdir()
    reference = zeit.AlertLog(good)
    mon = zeit.monitor(parts["history"], train_end=2023)
    reference.add(mon.update(da.isel(time=slice(cut, cut + 8))))
    want = reference.events(min_area_ha=0)
    assert len(want) and want.pixels.sum() == n
    for suffix in ("gpkg", "geojson", "shp", "parquet"):
        out = tmp_path / f"events.{suffix}"
        for _ in range(2):  # the second replaces the first
            run(monkeypatch, "monitor", "events", good, out, "--min-area", 0)
            said = capsys.readouterr().out
        day = want.confirmed[0].date()
        assert (f"{len(want)} events, {want.area_ha.sum():,.2f} ha, confirmed from {day} to "
                f"{want.updated.max().date()}") in said
        got = gpd.read_parquet(out) if suffix == "parquet" else gpd.read_file(out)
        assert got.id.tolist() == want.id.tolist() and got.pixels.tolist() == want.pixels.tolist()
        assert str(got.confirmed[0])[:10] == str(day)
        assert got.crs.to_epsg() == (4326 if suffix == "geojson" else 32722)
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".events")]
    run(monkeypatch, "monitor", "events", good.parent, log, tmp_path / "both.gpkg")  # a folder and a file
    assert "1 events, " in capsys.readouterr().out  # the default --min-area: the clearing alone

    # no event: the columns where the format holds them
    empty = tmp_path / "empty.gpkg"
    run(monkeypatch, "monitor", "events", good, empty, "--min-area", 1000)
    assert "0 events" in capsys.readouterr().out
    assert len(gpd.read_file(empty)) == 0 and list(gpd.read_file(empty).columns) == list(want.columns)
    run(monkeypatch, "monitor", "events", good, tmp_path / "empty.geojson", "--min-area", 1000)
    assert "was not written" in capsys.readouterr().out and not (tmp_path / "empty.geojson").exists()

    for argv, message in (((good, tmp_path / "events.csv"), "must end in"),
                          ((good, log), "is a log of alerts"),
                          ((good.parent, good.parent / "e.parquet"), "read as a log"),
                          ((tmp_path / "none.parquet", empty), "no log of alerts")):
        _fails(monkeypatch, capsys, message, "monitor", "events", *argv)


def test_monitor_keeps_dask_within_jobs(monkeypatch, tmp_path, capsys):
    import dask

    from zeit._monitor import Monitor

    seen = []
    original = Monitor.alerts.fget
    monkeypatch.setattr(Monitor, "alerts",
                        property(lambda mon: seen.append(dask.config.get("num_workers")) or original(mon)))
    zeit.save_raster(monitored_series(periods=40), tmp_path / "history.tif")
    run(monkeypatch, "monitor", "start", tmp_path / "history.tif", tmp_path / "state", "--train-end", 2022,
        "--jobs", 3)
    assert seen == [3]
    run(monkeypatch, "monitor")
    assert "start" in capsys.readouterr().out


@pytest.mark.parametrize("tiles", [False, True])
def test_monitor_commands_of_sccd(monkeypatch, tmp_path, capsys, tiles):
    cube, qa = sccd_cube(seed=1)
    codes = xr.DataArray(qa[:, None].astype(float), dims=cube.dims,
                         coords={"time": cube.time, "band": ["fmask"], "y": cube.y, "x": cube.x})
    full = xr.concat([cube.round(), codes], dim="band").rio.write_crs("EPSG:32720")
    history, new = tmp_path / "history.tif", tmp_path / "new.tif"
    state, images, updates = tmp_path / "state", history, new
    if tiles:
        images, updates = tmp_path / "history", tmp_path / "new"
        images.mkdir()
        updates.mkdir()
        history, new = images / "t1.tif", updates / "t1.tif"
    zeit.save_raster(full.isel(time=slice(0, 100)), history)
    zeit.save_raster(full.isel(time=slice(100, None)), new)
    many = ["--tiles"] if tiles else []
    monitor = state / "t1" if tiles else state

    start = ["monitor", "start", images, state, "--method", "sccd", "--qa", "fmask", "--jobs", 2, *many]
    for wrong, message in ((["--order", 3], "--order: only with --method ewmacd"),
                           (["--no-xbar-sustained"], "--xbar-sustained: only with --method ewmacd")):
        with pytest.raises(SystemExit) as stop:
            run(monkeypatch, *start, *wrong)
        assert stop.value.code == 1 and message in capsys.readouterr().out
    with pytest.raises(SystemExit) as stop:
        run(monkeypatch, "monitor", "start", images, state, "--qa", "fmask", "--train-end", 2003, *many)
    assert stop.value.code == 1 and "--qa: only with --method sccd" in capsys.readouterr().out
    with pytest.raises(SystemExit) as stop:
        run(monkeypatch, "monitor", "start", images, state, *many)
    assert stop.value.code == 1 and "needs train_end" in capsys.readouterr().out
    assert not state.exists()

    run(monkeypatch, *start, "--train-end", 2003, "--conse", 5, "--bands", "blue", "green", "red", "nir", "swir1",
        "swir2", "--valid-range", 0, 10000, "--prob-threshold", 0.999999)
    out = capsys.readouterr().out
    options = dict(method="sccd", qa="fmask", train_end=2003, conse=5)
    want = zeit.monitor(full.isel(time=slice(0, 100)), **options)
    if not tiles:
        waiting = int((want.alerts["mode"] == 0).sum())
        assert "with 100 dates" in out and f"Waiting:     {waiting} pixels" in out
    params = zeit.open_monitor(monitor).params
    assert params["conse"] == 5 and params["n_bands"] == 6 and params["prob_threshold"] == 0.999999

    run(monkeypatch, "monitor", "update", state, updates, "--qa", "fmask", "--jobs", 2, "--alerts",
        tmp_path / "alerts", *many)
    out = capsys.readouterr().out
    alerts = want.update(full.isel(time=slice(100, None)), qa="fmask")
    got = zeit.open_monitor(monitor).alerts.compute()
    np.testing.assert_array_equal(got.alert.values, alerts.alert.values)
    np.testing.assert_array_equal(got.magnitude.values, alerts.magnitude.values)
    if not tiles:
        assert "50 new dates used, of 50 given" in out and "Waiting:" in out
        # one image, and every map in one file
        one = full.isel(time=[-1]).assign_coords(time=[full.time.values[-1] + np.timedelta64(16, "D")])
        zeit.save_raster(one.rio.write_crs("EPSG:32720"), tmp_path / "one.tif")
        run(monkeypatch, "monitor", "update", state, tmp_path / "one.tif", "--qa", "fmask", "--jobs", 2, "--alerts",
            tmp_path / "all.tif")
        assert "1 new dates used, of 1 given" in capsys.readouterr().out
        alerts = want.update(one, qa="fmask")
        assert zeit.load_raster(tmp_path / "all.tif").sizes["band"] == len(alerts.data_vars) + 5

    run(monkeypatch, "monitor", "status", monitor)
    out = capsys.readouterr().out
    waiting = int((alerts["mode"] == 0).sum())
    assert "Method:     sccd, direction loss, float32" in out and "prob_threshold 0.999999," in out
    assert "conse 5," in out and "max_queue 300, alerts from 2003" in out
    assert "Bands:      blue, green, red, nir, swir1, swir2, masked by qa" in out
    assert f"Waiting:    {waiting} pixels" in out and f"({150 if tiles else 151} dates)" in out
    if tiles:
        run_status = ["monitor", "status", state]
        with pytest.raises(SystemExit) as stop:
            run(monkeypatch, *run_status)
        assert stop.value.code == 0 and "1 tiles" in capsys.readouterr().out
