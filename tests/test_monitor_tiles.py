"""zeit.start_monitors and zeit.update_monitors: many tiles give what each tile gives alone, a run
again changes nothing and catches up, one tile that fails stops no other, and the parts of a job
array, the masks, the mosaics, the status and the commands."""

import json
import sys

import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr

import zeit
from zeit import cli
from zeit._monitor_tiles import _open, monitors_status

from test_monitor import _cube, _same
from test_monitor_sccd import _cube as _sccd_cube

TILES = ("a", "b", "c")
TILES_SORTED = sorted(TILES)
KW = dict(train_end=2008, sigmas=1.5)
CUT = 60  # the dates of the history


def _tile(name, crs="EPSG:32720"):
    """20 x 24 pixels, side by side eastwards."""
    i = TILES.index(name)
    cube = _cube(ny=20, nx=24, seed=2 + i)
    return cube.assign_coords(x=cube.x + 720.0 * i).rio.write_crs(crs)


def _save(cube, path, a=None, b=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    return zeit.save_raster(cube.isel(time=slice(a, b)), path)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """history/<tile>.tif, new/<tile>/ of two files and masks/<tile>.tif."""
    base = tmp_path_factory.mktemp("tiles")
    for name in TILES:
        cube = _tile(name)
        _save(cube, base / "history" / f"{name}.tif", 0, CUT)
        _save(cube, base / "new" / name / "one.tif", CUT, 80)
        _save(cube, base / "new" / name / "two.tif", 80, 90)
        mask = xr.ones_like(cube.isel(time=0, drop=True), dtype=np.uint8)
        mask[:5] = 0
        (base / "masks").mkdir(exist_ok=True)
        zeit.save_raster(mask, base / "masks" / f"{name}.tif")
    return base


def _alone(data, name, **kw):
    """What the tile gives by itself, in memory."""
    mon = zeit.monitor(zeit.load_raster(data / "history" / f"{name}.tif"), **{**KW, **kw})
    mon.update(zeit.load_raster(data / "new" / name / "one.tif"))
    mon.update(zeit.load_raster(data / "new" / name / "two.tif"))
    return mon


def _equal(root, name, want):
    got = zeit.open_monitor(root / name)
    assert got.dates.equals(want.dates)
    _same(got.alerts.compute(), want.alerts)


def _generations(root):
    return {name: json.loads((root / name / "current.json").read_text())["generation"] for name in TILES}


def test_many_tiles_are_each_tile_alone(data, tmp_path, capsys):
    root = tmp_path / "states"
    (root / "a" / "state").mkdir(parents=True)  # what a killed training leaves: started again
    (root / "a" / "state" / "r00_c00-000001.arrow").write_bytes(b"half")
    res = zeit.start_monitors(data / "history", root, alerts=tmp_path / "alerts", n_jobs=2, **KW)
    assert res.ok and res.done == list(TILES) and not res.kept
    assert "[1/3] a: 60 dates, to " in capsys.readouterr().out
    res = zeit.update_monitors(root, data / "new", alerts=tmp_path / "alerts", n_jobs=2)
    assert res.ok and res.done == list(TILES) and not res.unchanged and not res.no_images
    out = capsys.readouterr().out
    assert "[3/3] c: 30 new dates, to " in out and "3 tiles: 3 with new dates" in out
    for name in TILES:
        want = _alone(data, name)
        _equal(root, name, want)
        assert res.last_dates[name] == want.last_date
        np.testing.assert_array_equal(
            zeit.load_raster(tmp_path / "alerts" / name / "alert.tif", masked=False).values.squeeze(),
            want.alerts.alert.values)

    # again: nothing changes
    before = _generations(root)
    res = zeit.update_monitors(root, data / "new", alerts=tmp_path / "alerts", verbose=False, n_jobs=2)
    assert res.ok and res.unchanged == list(TILES) and not res.done and _generations(root) == before
    assert capsys.readouterr().out == ""
    res = zeit.start_monitors(data / "history", root, **KW)
    assert res.kept == list(TILES) and not res.done and _generations(root) == before
    res = zeit.start_monitors(data / "history", root, overwrite=True, verbose=False, **KW)
    assert res.done == list(TILES) and len(zeit.open_monitor(root / "a").dates) == CUT


def test_a_tile_that_fails_stops_no_other_and_catches_up(data, tmp_path):
    root, new = tmp_path / "states", tmp_path / "new"
    zeit.start_monitors(data / "history", root, verbose=False, **KW)
    cube = {name: _tile(name) for name in TILES}
    for name in TILES:
        _save(cube[name], new / name / "d1.tif", CUT, 70)
    (new / "b" / "d1.tif").write_bytes(b"not a raster")
    res = zeit.update_monitors(root, new, verbose=False)
    assert not res.ok and list(res.failed) == ["b"] and res.done == ["a", "c"]
    table = monitors_status(root).set_index("tile")
    assert table.error.notna().tolist() == [False, True, False]
    assert table.days_behind["b"] > 0 and table.days_behind["a"] == 0 and table.dates["b"] == CUT
    assert (table.size_mb > 0).all() and table.monitored["a"] > 0

    # the image replaced, and more arrived meanwhile: the next run takes all that was missed
    _save(cube["b"], new / "b" / "d1.tif", CUT, 70)
    for name in TILES:
        _save(cube[name], new / name / "d2.tif", 70, 90)
    res = zeit.update_monitors(root, new, verbose=False)
    assert res.ok and res.done == list(TILES)
    for name in TILES:
        _equal(root, name, _alone(data, name))
    assert monitors_status(root).error.isna().all()

    # a damaged manifest is a row of the table, and a failure of its tile
    generation = _generations(root)["c"]
    (root / "c" / f"manifest-{generation:06d}.json").write_text("{")
    table = monitors_status(root).set_index("tile")
    assert "damaged" in table.error["c"] and table.dates.isna()["c"] and table.error.notna().sum() == 1
    assert list(zeit.update_monitors(root, new, verbose=False).failed) == ["c"]


def test_the_parts_of_a_job_array(data, tmp_path, monkeypatch, capsys):
    root = tmp_path / "states"
    parts = [zeit.start_monitors(data / "history", root, shard=f"{i}/2", verbose=False, **KW) for i in (0, 1)]
    assert [p.done for p in parts] == [["a", "c"], ["b"]]
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "9")
    for name, value in dict(ID=1, MIN=0, MAX=1, COUNT=2).items():
        monkeypatch.setenv(f"SLURM_ARRAY_TASK_{name}", str(value))
    res = zeit.update_monitors(root, data / "new")
    assert res.done == ["b"] and "Part 1/2 (Slurm job 9_1): 1 of 3 tiles" in capsys.readouterr().out
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    assert zeit.update_monitors(root, data / "new", verbose=False).done == ["a", "c"]
    for name in TILES:
        _equal(root, name, _alone(data, name))
    # a smaller array later takes every tile: no split is kept
    for name, value in dict(ID=0, MIN=0, MAX=0, COUNT=1).items():
        monkeypatch.setenv(f"SLURM_ARRAY_TASK_{name}", str(value))
    assert zeit.update_monitors(root, data / "new", verbose=False).unchanged == TILES_SORTED
    # tasks 0 and 2 submitted alone would leave part 1 out
    for name, value in dict(ID=2, MIN=0, MAX=2, COUNT=2).items():
        monkeypatch.setenv(f"SLURM_ARRAY_TASK_{name}", str(value))
    with pytest.raises(ValueError, match="gaps"):
        zeit.update_monitors(root, data / "new", verbose=False)


def test_the_maps_lost_by_a_start_are_written_by_the_next(data, tmp_path, monkeypatch):
    import zeit._monitor_tiles as tiles

    root, alerts = tmp_path / "states", tmp_path / "alerts"

    def full(*args):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(tiles, "_save_alerts", full)
        assert set(zeit.start_monitors(data / "history", root, alerts=alerts, verbose=False, **KW).failed) == set(TILES)
    res = zeit.start_monitors(data / "history", root, alerts=alerts, verbose=False, **KW)
    assert res.kept == TILES_SORTED and res.ok
    assert all((alerts / name / "alert.tif").exists() for name in TILES) and (alerts / "alert.vrt").exists()


def test_folders_of_images_masks_and_missing_ones(data, tmp_path, capsys):
    history = tmp_path / "history"
    for name in TILES:  # a mix: a folder of two files and single files
        if name == "a":
            _save(_tile(name), history / name / "x.tif", 30, CUT)
            _save(_tile(name), history / name / "y.tif", 0, 30)
        else:
            _save(_tile(name), history / f"{name}.tif", 0, CUT)
    (history / ".hidden.tif").write_text("not a tile")
    masks = tmp_path / "masks"
    masks.mkdir()
    (masks / "a.tif").write_bytes((data / "masks/a.tif").read_bytes())
    root = tmp_path / "states"
    res = zeit.start_monitors(history, root, mask=masks, verbose=False, **KW)
    assert res.done == ["a"] and list(res.failed) == ["b", "c"] and "no mask" in res.failed["b"]
    assert not (root / "b" / "current.json").exists()
    none = zeit.start_monitors(history, tmp_path / "none", mask=tmp_path, verbose=False, **KW)  # no mask at all
    table = monitors_status(tmp_path / "none")
    assert list(none.failed) == list(TILES) and table.error.notna().all() and table.dates.isna().all()
    assert monitors_status(root).tile.tolist() == ["a", "b", "c"]  # the failed starts are rows too
    for name in ("b", "c"):
        (masks / f"{name}.tif").write_bytes((data / f"masks/{name}.tif").read_bytes())
    res = zeit.start_monitors(history, root, mask=masks, verbose=False, **KW)
    assert res.kept == ["a"] and res.done == ["b", "c"] and res.ok
    for name in TILES:
        mask = zeit.load_raster(data / "masks" / f"{name}.tif")
        want = zeit.monitor(zeit.load_raster(data / "history" / f"{name}.tif"), mask=mask, **KW)
        _equal(root, name, want)

    # a dict, a monitor without images and images without a monitor
    one = data / "new" / "a" / "one.tif"
    res = zeit.update_monitors(root, {"a": one, "z": one})
    assert res.done == ["a"] and res.no_images == ["b", "c"] and res.without_monitor == ["z"] and res.ok
    assert "Warning: images without a monitor" in capsys.readouterr().out

    _save(_tile("b"), history / "b" / "x.tif", 0, CUT)
    with pytest.raises(ValueError, match="both a file and a folder"):
        zeit.start_monitors(history, root, **KW)
    with pytest.raises(TypeError):
        zeit.start_monitors(data / "history", root, train_ends=2008)


def test_one_file_per_date(data, tmp_path):
    root = tmp_path / "states"
    zeit.start_monitors({"a": data / "history" / "a.tif"}, root, verbose=False, **KW)
    cube = _tile("a")
    _save(cube, tmp_path / "new" / "a" / "one_date.tif", CUT, CUT + 1)  # the date in its band name
    for t in range(CUT + 1, CUT + 4):  # the date in the file name alone
        day = str(cube.time.values[t])[:10]
        zeit.save_raster(cube.isel(time=t, drop=True), tmp_path / "new" / "a" / f"ndvi_{day}.tif")
    assert zeit.update_monitors(root, tmp_path / "new", verbose=False).done == ["a"]
    want = zeit.monitor(zeit.load_raster(data / "history" / "a.tif"), **KW)
    want.update(cube.isel(time=slice(CUT, CUT + 4)))
    _equal(root, "a", want)
    zeit.save_raster(cube.isel(time=0, drop=True), tmp_path / "new" / "a" / "undated.tif")
    assert "no date" in zeit.update_monitors(root, tmp_path / "new", verbose=False).failed["a"]


@pytest.mark.parametrize("two", [False, True])
def test_the_mosaics(data, tmp_path, two):
    history, alerts = tmp_path / "history", tmp_path / "alerts"
    crs = {"a": "EPSG:32720", "b": "EPSG:32720", "c": "EPSG:32721" if two else "EPSG:32720"}
    for name in TILES:
        _save(_tile(name, crs[name]), history / f"{name}.tif", 0, 90)
    zeit.start_monitors(history, tmp_path / "states", alerts=alerts, verbose=False, **KW)
    names = sorted(p.name for p in alerts.glob("*.vrt"))
    assert "alert.vrt" in names if not two else {"alert_EPSG32720.vrt", "alert_EPSG32721.vrt"} <= set(names)
    assert len(names) == 7 * (2 if two else 1) and not [p for p in alerts.iterdir() if p.name.startswith(".")]
    path = alerts / ("alert_EPSG32720.vrt" if two else "alert.vrt")
    assert 'relativeToVRT="1">a/alert.tif<' in path.read_text()
    tiles = ("a", "b") if two else TILES
    for variable in ("alert", "magnitude"):
        with rasterio.open(path.with_name(path.name.replace("alert", variable, 1))) as src:
            got = src.read(1)
        want = []
        for name in tiles:
            with rasterio.open(alerts / name / f"{variable}.tif") as src:
                want.append(src.read(1))
        np.testing.assert_array_equal(got, np.hstack(want))


def test_the_commands(data, tmp_path, monkeypatch, capsys):
    root, alerts = tmp_path / "states", tmp_path / "alerts"

    def run(*argv, code=0):
        monkeypatch.setattr(sys, "argv", ["zeit", "monitor", *map(str, argv)])
        if code:
            with pytest.raises(SystemExit) as stop:
                cli.main()
            assert stop.value.code == code
        else:
            try:
                cli.main()
            except SystemExit as stop:
                assert stop.code == 0
        return capsys.readouterr().out

    start = ("start", data / "history", root, "--train-end", 2008, "--sigmas", 1.5, "--jobs", 2, "--tiles")
    out = run(*start, "--mask", data / "masks")
    assert "3 tiles: 3 created" in out
    out = run("update", root, data / "new", "--tiles", "--jobs", 2, "--alerts", alerts)
    assert "[1/3] a: 30 new dates" in out and (alerts / "alert.vrt").exists()
    mask = zeit.load_raster(data / "masks" / "c.tif")
    _equal(root, "c", _alone(data, "c", mask=mask))
    assert "Monitor in " in run("status", root / "a")
    out = run("status", root)
    assert "3 tiles" in out and "Failed: 0" in out and "Behind" not in out
    assert "Part 0/3 (--shard): 1 of 3 tiles" in run("update", root, data / "new", "--shard", "0/3")
    assert "--at opens one monitor" in run("update", root, data / "new", "--tiles", "--at", "2010-01-01", code=1)

    new = tmp_path / "new"
    _save(_tile("a"), new / "a.tif", 90, 100)
    (new / "b.tif").write_text("broken")
    out = run("update", root, new, "--tiles", code=1)
    assert "b: FAILED" in out and "c: no images" in out
    out = run("status", root, code=3)
    assert "Behind the newest date: 2" in out and "Failed: 1" in out and "    b: " in out


def test_the_alert_logs(data, tmp_path, monkeypatch, capsys):
    root, logs, new = tmp_path / "states", tmp_path / "logs", data / "new"
    zeit.start_monitors(data / "history", root, verbose=False, **KW)
    want = {}
    for name in TILES:
        mon = zeit.monitor(zeit.load_raster(data / "history" / f"{name}.tif"), **KW)
        want[name] = zeit.AlertLog()
        want[name].add(mon.alerts)
        want[name].add(mon.update(xr.concat([zeit.load_raster(new / name / f"{part}.tif") for part in ("one", "two")],
                                            dim="time")))
    assert all(len(log) for log in want.values())

    # the log of b is not written after its update, and c has one of another grid
    logs.mkdir()
    other = zeit.AlertLog(logs / "c.parquet")
    other.add(zeit.open_monitor(root / "c").alerts.compute().rio.write_crs("EPSG:32721"))
    original, calls = zeit.AlertLog.add, []

    def crash(self, alerts):
        calls.append(self.path.stem)
        if self.path.stem == "b" and calls.count("b") == 2:  # the one after the update
            raise OSError("crash")
        return original(self, alerts)

    generation = _generations(root)["c"]
    with monkeypatch.context() as m:
        m.setattr(zeit.AlertLog, "add", crash)
        res = zeit.update_monitors(root, new, log=logs, verbose=False)
    assert list(res.failed) == ["b", "c"] and res.done == ["a"] and "crash" in res.failed["b"]
    assert "another CRS" in res.failed["c"] and _generations(root)["c"] == generation
    missed = len(want["b"]) - len(zeit.AlertLog(logs / "b.parquet"))
    assert len(zeit.open_monitor(root / "b").dates) == 90 and missed > 0

    # b has no new image now, and gets what it missed all the same
    other.path.unlink()
    res = zeit.update_monitors(root, {"a": new / "a" / "one.tif", "c": _open(new / "c", 512)}, log=logs, verbose=False)
    assert res.ok and res.no_images == ["b"] and res.done == ["c"] and res.unchanged == ["a"]
    for name in TILES:
        got = zeit.AlertLog(logs / f"{name}.parquet")
        assert len(got) == len(want[name])
        pd.testing.assert_frame_equal(pd.DataFrame(got.events(min_area_ha=0)),
                                      pd.DataFrame(want[name].events(min_area_ha=0)))

    # the commands
    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["zeit", "monitor", *map(str, argv)])
        cli.main()
        return capsys.readouterr().out

    run("update", root, new, "--tiles", "--log", tmp_path / "again", "--jobs", 2)
    assert sorted(p.name for p in (tmp_path / "again").iterdir()) == [f"{name}.parquet" for name in TILES]
    out = run("events", logs, tmp_path / "events.gpkg", "--min-area", 0, "--days", 60)
    whole = zeit.alert_events([want[name] for name in TILES], days=60, min_area_ha=0)
    assert out.startswith(f"{len(whole)} events, ")


# ---------------------------------------------------------------------------
# S-CCD: tiles of several bands
# ---------------------------------------------------------------------------

SCCD = dict(method="sccd", qa="fmask", train_end=2003)
FIRST, SECOND = 100, 125  # the dates of the history, and of the first update
MAPS = ("alert", "alert_date", "confirm_date", "last_observation", "n_anomalies", "magnitude", "mode")


def _bands(i):
    """Tile i of six bands and the Fmask codes as a band, whole numbers, side by side eastwards."""
    cube, qa = _sccd_cube(seed=1 + i)
    cube = cube.round()
    codes = xr.DataArray(qa[:, None].astype(float), dims=cube.dims,
                         coords={"time": cube.time, "band": ["fmask"], "y": cube.y, "x": cube.x})
    full = xr.concat([cube, codes], dim="band").assign_coords(x=cube.x + 330.0 * i)
    return full.rio.write_crs("EPSG:32720")


def _save_bands(cube, path, a=None, b=None):
    """NoData 0: the value of clear land in the Fmask band."""
    path.parent.mkdir(parents=True, exist_ok=True)
    zeit.save_raster(cube.isel(time=slice(a, b)).fillna(0).astype(np.int16), path, nodata=0)


def _save_dates(cube, folder, a, b):
    """A file of two dates, named ``date_band`` in its bands, then one file per date, the date in
    its name alone and the bands named ``blue``, ...: all of a folder."""
    _save_bands(cube, folder / "first.tif", a, min(a + 2, b))
    for t in range(a + 2, b):
        day = str(cube.time.values[t])[:10]
        one = cube.isel(time=t, drop=True).fillna(0).astype(np.int16)
        zeit.save_raster(one, folder / f"sr_{day}.tif", nodata=0)


@pytest.fixture(scope="module")
def sccd_data(tmp_path_factory):
    """history/a.tif and history/b/ (a file per date); the two updates likewise."""
    base = tmp_path_factory.mktemp("sccd_tiles")
    for part, (a, b) in dict(history=(0, FIRST), new1=(FIRST, SECOND), new2=(SECOND, 150)).items():
        _save_bands(_bands(0), base / part / "a.tif", a, b)
        _save_dates(_bands(1), base / part / "b", a, b)
    return base


def _direct(i):
    mon = zeit.monitor(_bands(i).isel(time=slice(0, FIRST)), **SCCD)
    mon.update(_bands(i).isel(time=slice(FIRST, SECOND)), qa="fmask")
    mon.update(_bands(i).isel(time=slice(SECOND, None)), qa="fmask")
    return mon


def _same_maps(got, want):
    for name in MAPS:
        np.testing.assert_array_equal(got[name].values, want[name].values, err_msg=name)


def test_sccd_tiles_are_each_tile_alone(sccd_data, tmp_path, capsys):
    root, alerts = tmp_path / "states", tmp_path / "alerts"
    res = zeit.start_monitors(sccd_data / "history", root, alerts=alerts, n_jobs=2, **SCCD)
    assert res.ok and res.done == ["a", "b"], res.failed
    for part in ("new1", "new2"):
        res = zeit.update_monitors(root, sccd_data / part, alerts=alerts, qa="fmask", n_jobs=2)
        assert res.ok and res.done == ["a", "b"], res.failed
    want = {name: _direct(i) for i, name in enumerate(("a", "b"))}
    for name, mon in want.items():
        got = zeit.open_monitor(root / name)
        assert got.dates.equals(mon.dates)
        _same_maps(got.alerts.compute(), mon.alerts)
    assert want["a"].alerts.alert.isin([1, 2, 3]).any()

    # the files of the alerts and their mosaics: six bands of magnitude, and mode
    for name in MAPS:
        with rasterio.open(alerts / f"{name}.vrt") as src:
            assert src.count == (6 if name == "magnitude" else 1)
            if name == "magnitude":
                assert list(src.descriptions) == ["blue", "green", "red", "nir", "swir1", "swir2"]
            mosaic = src.read()
        parts = []
        for tile in ("a", "b"):
            with rasterio.open(alerts / tile / f"{name}.tif") as src:
                parts.append(src.read())
        np.testing.assert_array_equal(mosaic, np.concatenate(parts, axis=2), err_msg=name)
    np.testing.assert_array_equal(
        zeit.load_raster(alerts / "mode.vrt", masked=False).values.squeeze(),
        np.hstack([want[n].alerts["mode"].values for n in ("a", "b")]))

    table = monitors_status(root)
    assert table.method.tolist() == ["sccd", "sccd"] and (table.dates == 150).all()
    size = sum(f.stat().st_size for f in (root / "a").rglob("*") if f.is_file()) / 1e6
    assert list((root / "a" / "queue").iterdir()) and table.size_mb[0] == pytest.approx(size)

    before = {n: (root / n / "current.json").read_text() for n in ("a", "b")}
    res = zeit.update_monitors(root, sccd_data / "new2", alerts=alerts, qa="fmask", verbose=False)
    assert res.unchanged == ["a", "b"] and zeit.start_monitors(sccd_data / "history", root, **SCCD).kept == ["a", "b"]
    assert before == {n: (root / n / "current.json").read_text() for n in ("a", "b")}


def test_sccd_tiles_that_fail(sccd_data, tmp_path):
    root = tmp_path / "states"
    zeit.start_monitors(sccd_data / "history", root, verbose=False, **SCCD)
    new = tmp_path / "new"
    _save_bands(_bands(0), new / "a.tif", FIRST, SECOND)
    _save_dates(_bands(1), new / "b", FIRST, FIRST + 3)
    other = _bands(1).isel(band=[1, 0, 2, 3, 4, 5, 6])
    _save_bands(other, new / "b" / "other.tif", FIRST + 3, FIRST + 4)
    res = zeit.update_monitors(root, new, qa="fmask", verbose=False)
    assert res.done == ["a"] and list(res.failed) == ["b"]
    assert "in the same order" in res.failed["b"] and ".tif has the bands" in res.failed["b"]
    res = zeit.update_monitors(root, sccd_data / "new1", verbose=False)  # without qa: an error per tile
    assert list(res.failed) == ["a", "b"] and "the Fmask codes with qa=" in res.failed["a"]
    res = zeit.update_monitors(root, sccd_data / "new1", band="red", qa="fmask", verbose=False)
    assert list(res.failed) == ["a", "b"] and "only with method='ewmacd'" in res.failed["a"]


@pytest.mark.parametrize("options, error, message", [
    (dict(method="sccd", qa=np.zeros(3)), ValueError, "name of a band"),
    (dict(method="sccd", order=3), ValueError, "order: only with method='ewmacd'"),
    (dict(train_end=2008, qa="fmask"), ValueError, "qa: only with method='sccd'"),
    (dict(), TypeError, "needs train_end"),
    (dict(method="ccdc"), ValueError, "method must be"),
    (dict(train_end=2008, lmbda=2.0), ValueError, "lambda|lmbda"),
])
def test_wrong_options_before_any_tile(data, tmp_path, options, error, message):
    with pytest.raises(error, match=message):
        zeit.start_monitors(data / "history", tmp_path / "states", **options)
    assert not (tmp_path / "states").exists()


def test_the_qa_of_an_update_is_a_name(data, tmp_path):
    with pytest.raises(ValueError, match="name of a band"):
        zeit.update_monitors(tmp_path, data / "new", qa=np.zeros(3))


@pytest.mark.parametrize("nodata", [0, -9999])
def test_the_nodata_of_a_folder_of_bands(tmp_path, nodata):
    from zeit._monitor_tiles import _open

    cube = _bands(0).isel(time=slice(0, 3)).fillna(nodata)
    for t in range(3):
        day = str(cube.time.values[t])[:10]
        zeit.save_raster(cube.isel(time=t, drop=True).astype(np.int16), tmp_path / f"{day}.tif", nodata=nodata)
    got = _open(tmp_path, 512, "fmask")
    codes = got.sel(band="fmask").values
    want = _bands(0).isel(time=slice(0, 3)).sel(band="fmask").values
    np.testing.assert_array_equal(codes, want)  # the 0 of clear land is not NoData
    np.testing.assert_array_equal(np.isnan(got.values[:, :6]), np.isnan(_bands(0).values[:3, :6]))
