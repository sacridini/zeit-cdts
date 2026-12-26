"""zeit.start_monitors and zeit.update_monitors: many tiles give what each tile gives alone, a run
again changes nothing and catches up, one tile that fails stops no other, and the parts of a job
array, the masks, the mosaics, the status and the commands."""

import json
import sys

import numpy as np
import pytest
import rasterio
import xarray as xr

import zeit
from zeit import cli
from zeit._monitor_tiles import monitors_status

from test_monitor import _cube, _same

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
