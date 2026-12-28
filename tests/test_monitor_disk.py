"""zeit.monitor in a folder: the same bytes as in memory, generations that survive a killed
process, the lock of the folder, and blocks without new data left alone."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import dask
import numpy as np
import pytest

import zeit
from zeit import _monitor, _monitor_store

from test_monitor import _cube, _same, _state

ROOT = str(Path(zeit.__file__).parents[1])
KW = dict(train_end=2008, sigmas=1.5)


@pytest.fixture(autouse=True)
def small_blocks(monkeypatch):
    """12 x 15 pixels in blocks of 5: 3 x 3 blocks, the last row smaller."""
    monkeypatch.setattr(_monitor, "BLOCK", 5)
    with dask.config.set(num_workers=4):
        yield


def _part(cube, a, b=None):
    return cube.isel(time=slice(a, b))


def _files(path):
    """Every file of a folder and its bytes, the lock aside."""
    return {str(f.relative_to(path)).replace(os.sep, "/"): f.read_bytes() for f in sorted(path.rglob("*"))
            if f.is_file() and f.name != "lock"}


def _mask():
    mask = np.random.default_rng(3).random((12, 15)) < 0.6
    mask[5:10, 10:] = False  # a block outside the mask
    mask[0:5, 0:5] = True    # and one wholly inside
    return mask


def _equal(disk, memory):
    a, b = disk.alerts, memory.alerts
    assert a.alert.chunks is not None and b.alert.chunks is None
    _same(a.compute(), b, but=())
    assert _state(disk) == _state(memory)


# ---------------------------------------------------------------------------
# Disk is memory
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_jobs", [1, 8])
@pytest.mark.parametrize("dask_input", [False, True])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_the_folder_is_the_memory(tmp_path, n_jobs, dask_input, precision):
    cube = _cube()
    if dask_input:
        cube = cube.chunk({"time": 25, "y": 7, "x": 4})
    kw = dict(KW, mask=_mask(), precision=precision, n_jobs=n_jobs)
    memory = zeit.monitor(_part(cube, 0, 50), **kw)
    disk = zeit.monitor(_part(cube, 0, 50), path=tmp_path / "state", **kw)
    assert disk.path == tmp_path / "state" and str(disk.path) in repr(disk)
    _equal(disk, memory)
    for a, b in ((50, 51), (51, 70), (70, 71), (71, 112)):
        disk = zeit.open_monitor(tmp_path / "state", n_jobs=n_jobs)
        want = memory.update(_part(cube, a, b))
        got = disk.update(_part(cube, a, b))
        _same(got.compute(), want, but=())
        _equal(disk, memory)
    assert not (tmp_path / "state/state/r01_c02-000001.arrow").exists()  # no block outside the mask
    assert disk.params == memory.params and disk.dates.equals(memory.dates)
    # the blocks of 5 are what one block of everything gives
    _monitor.BLOCK = 512
    _same(memory.alerts, zeit.monitor(cube, **kw).alerts)


@pytest.mark.parametrize("persistence", [1, 3])
@pytest.mark.parametrize("sustained", [False, True])
def test_the_folder_is_the_memory_with_and_without_sustained_anomalies(tmp_path, sustained, persistence):
    cube = _cube()
    cut = cube.time.dt.year.values >= 2010
    cube[dict(time=cut, y=slice(0, 6))] -= 1500  # far beyond the screen
    kw = dict(train_end=2008, sigmas=1.5, persistence=persistence, xbar_sustained=sustained)
    memory = zeit.monitor(_part(cube, 0, 50), **kw)
    zeit.monitor(_part(cube, 0, 50), path=tmp_path, **kw)
    for a, b in ((50, 72), (72, 73), (73, 74), (74, None)):
        mon = zeit.open_monitor(tmp_path)
        assert mon.params["xbar_sustained"] is sustained
        mon.update(_part(cube, a, b))
        memory.update(_part(cube, a, b))
        _equal(mon, memory)
    # the cut pixels are seen to the end with the option, and not at all after the cut without it
    seen = memory.alerts.last_observation.values[1:6] >= np.datetime64("2012-01-01")
    assert seen.all() if sustained else not seen.any()


def test_save_and_go_on(tmp_path):
    cube = _cube()
    mon = zeit.monitor(_part(cube, 0, 60), **KW)
    mon.update(_part(cube, 60, 70))
    before = mon.alerts
    mon.save(tmp_path / "a", compression="zstd")
    assert mon.path == tmp_path / "a"
    _same(mon.alerts.compute(), before, but=())  # new included
    _same(zeit.open_monitor(tmp_path / "a").alerts.compute(), before, but=())
    mon.save(tmp_path / "b", compression=None, keep=3)  # from a folder to another
    mon.update(_part(cube, 70))
    want = zeit.monitor(cube, **KW)
    assert _state(mon) == _state(want) and _state(zeit.open_monitor(tmp_path / "b")) == _state(want)
    assert zeit.open_monitor(tmp_path / "a").dates.size == 70
    folder = zeit.save_raster(mon.alerts, tmp_path / "alerts")
    assert zeit.load_raster(folder / "alert.tif").rio.crs.to_epsg() == 32720


def test_overwrite_and_folders_that_are_taken(tmp_path):
    cube = _cube()
    mon = zeit.monitor(_part(cube, 0, 60), path=tmp_path / "s", **KW)
    with pytest.raises(ValueError, match="already has a monitor"):
        zeit.monitor(cube, path=tmp_path / "s", **KW)
    with pytest.raises(ValueError, match="already has a monitor"):
        mon.save(tmp_path / "s")
    other = zeit.monitor(cube, train_end=2009)
    other.save(tmp_path / "s", overwrite=True)
    assert zeit.open_monitor(tmp_path / "s").params["train_end"] == 2009
    assert not list((tmp_path / "s").rglob("*-000001.*"))  # nothing of the old one stays
    (tmp_path / "s/model/notes.txt").write_text("mine")
    with pytest.raises(ValueError, match="other things"):
        other.save(tmp_path / "s", overwrite=True)
    (tmp_path / "t").mkdir()
    (tmp_path / "t/photo.tif").write_text("mine")
    for kw in ({}, {"overwrite": True}):
        with pytest.raises(ValueError, match="other things"):
            other.save(tmp_path / "t", **kw)
    assert [f.name for f in (tmp_path / "t").iterdir()] == ["photo.tif"]
    for kw, message in ((dict(keep=0), "keep"), (dict(compression="gzip"), "compression")):
        with pytest.raises(ValueError, match=message):
            other.save(tmp_path / "u", **kw)
    with pytest.raises(ValueError, match="no monitor"):
        zeit.open_monitor(tmp_path / "nothing")
    assert not (tmp_path / "nothing").exists()


def test_keep_compression_and_overwrite_of_a_new_monitor(tmp_path):
    cube = _cube()
    mon = zeit.monitor(_part(cube, 0, 60), path=tmp_path / "s", keep=3, compression="zstd", **KW)
    for a, b in ((60, 61), (61, 62), (62, 63)):
        mon.update(_part(cube, a, b))
    assert [g[0] for g in mon._generations()] == [4, 3, 2]
    assert [g[2] for g in mon._generations()] == [63, 62, 61]
    assert (mon._store.keep, mon._store.compression) == (3, "zstd")
    with pytest.raises(ValueError) as error:  # both ways to replace it
        zeit.monitor(cube, path=tmp_path / "s", **KW)
    assert "zeit.monitor(path=)" in str(error.value) and "Monitor.save" in str(error.value)
    new = zeit.monitor(cube, path=tmp_path / "s", overwrite=True, compression=None, keep=1, **KW)
    again = zeit.open_monitor(tmp_path / "s")
    assert (again._store.keep, again._store.compression, len(again._generations())) == (1, None, 1)
    assert _state(again) == _state(new) == _state(zeit.monitor(cube, **KW))
    assert not list((tmp_path / "s").rglob("*-000001.*"))


def test_the_options_of_a_folder_need_one(tmp_path):
    cube = _cube()
    for kw, name in ((dict(keep=3), "keep"), (dict(compression="zstd"), "compression"),
                     (dict(compression=None), "compression"), (dict(overwrite=True), "overwrite")):
        with pytest.raises(ValueError, match=f"{name}.*only with path="):
            zeit.monitor(cube, **kw, **KW)
    for kw, message in ((dict(keep=0), "keep"), (dict(compression="gzip"), "compression")):
        with pytest.raises(ValueError, match=message):
            zeit.monitor(cube, path=tmp_path / "u", **kw, **KW)
    assert not (tmp_path / "u").exists()
    assert zeit.monitor(cube, keep=2, compression="lz4", overwrite=False, **KW).path is None


def test_a_grid_and_a_band_of_another_kind(tmp_path):
    cube = _cube().assign_coords(band="ndvi")
    cube.attrs["scale_factor"] = 0.001
    zeit.monitor(_part(cube, 0, 60), path=tmp_path / "s", **KW)
    mon = zeit.open_monitor(tmp_path / "s")
    before = _files(tmp_path / "s")
    new = _part(cube, 60, 70)
    for other, message in ((new.assign_coords(band="nbr"), "band"), (new.assign_attrs(scale_factor=1.0), "scale_factor"),
                           (new.assign_coords(x=new.x + 30), "x coordinates"),
                           (new.rio.write_crs("EPSG:32721"), "CRS")):
        with pytest.raises(ValueError, match=message):
            mon.update(other)
    assert _files(tmp_path / "s") == before
    mon.update(_part(cube, 60, 65).drop_vars("band"))  # an unknown name is not another one
    mon.update(_part(cube, 65, 70))


def test_one_pixel_in_a_folder(tmp_path):
    px = _cube().isel(y=3, x=4, drop=True).to_series()
    zeit.monitor(px.iloc[:60], path=tmp_path / "p", **KW)
    mon = zeit.open_monitor(tmp_path / "p")
    a = mon.update(px.iloc[60:]).compute()
    _same(a, zeit.monitor(px, **KW).alerts)
    assert a.alert.dims == ()


# ---------------------------------------------------------------------------
# Only what has new data
# ---------------------------------------------------------------------------

@pytest.fixture
def counted(monkeypatch):
    """The files the folder reads and writes."""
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


def test_a_block_without_new_data_is_not_touched(tmp_path, counted):
    cube = _cube()
    zeit.monitor(_part(cube, 0, 61), path=tmp_path / "s", **KW)
    mon = zeit.open_monitor(tmp_path / "s")
    new = _part(cube, 61, 63).copy()
    new[:, :10, :] = np.nan
    new[:, 10:, 5:] = -1.0  # not above low either
    memory = zeit.monitor(_part(cube, 0, 61), low=0.0, **KW)
    mon = zeit.monitor(_part(cube, 0, 61), low=0.0, path=tmp_path / "low", **KW)
    counted["read"].clear(), counted["write"].clear()
    mon.update(new)
    assert counted["write"] == ["state/r02_c00-000002.arrow"]
    assert sorted(counted["read"]) == ["model/r02_c00-000001.arrow", "state/r02_c00-000001.arrow"]
    manifests = [json.loads((tmp_path / f"low/manifest-{n:06d}.json").read_text()) for n in (1, 2)]
    same = [k for k, b in manifests[1]["blocks"].items() if b["state"] == manifests[0]["blocks"][k]["state"]]
    assert len(same) == 8 and "r02_c00" not in same
    memory.update(new)
    assert _state(mon) == _state(memory)


def test_monitor_start_when_every_block_is_skipped(tmp_path, counted):
    cube = _cube()
    kw = dict(train_end=2009, sigmas=1.5)
    history, after = cube.sel(time=slice(None, "2008")), cube.sel(time=slice("2009", None))
    memory = zeit.monitor(history, **kw)
    mon = zeit.monitor(history, path=tmp_path / "s", **kw)
    cloudy = _part(after, 0, 2) * np.nan
    counted["read"].clear(), counted["write"].clear()
    for m in (memory, mon):
        m.update(cloudy)
    assert not counted["read"] and not counted["write"]
    assert mon._monitor_start == memory._monitor_start > 0
    for m in (memory, mon):
        m.update(_part(after, 2))
    _equal(mon, memory)
    early = zeit.monitor(cube.sel(time=slice(None, "2007")), path=tmp_path / "t", **kw)
    with pytest.raises(ValueError, match="train_end"):  # even with no block to reach the core
        early.update(cube.sel(time="2008") * np.nan)


def test_the_same_update_again_changes_no_file(tmp_path):
    cube = _cube()
    mon = zeit.monitor(_part(cube, 0, 60), path=tmp_path / "s", **KW)
    mon.update(_part(cube, 60, 70))
    before, alerts = _files(tmp_path / "s"), mon.alerts.compute()
    for again in (mon, zeit.open_monitor(tmp_path / "s")):
        a = again.update(_part(cube, 60, 70)).compute()
        assert not a.new.any() and _files(tmp_path / "s") == before
        _same(again.alerts.compute(), alerts, but=())


def test_generations_and_a_late_image(tmp_path):
    cube = _cube()
    path = tmp_path / "s"
    zeit.monitor(_part(cube, 0, 60), path=path, **KW)
    mon = zeit.open_monitor(path)
    old = None
    for dates in (np.r_[60:70], np.r_[70:72, 73:80], np.r_[80:90]):
        mon.update(cube.isel(time=dates))
        old = old if old is not None else mon.alerts
    assert sorted(f.name for f in path.glob("manifest-*")) == ["manifest-000003.json", "manifest-000004.json"]
    with pytest.raises(ValueError, match="removed"):  # the files of the first update are gone
        old.compute()
    with pytest.raises(ValueError, match=r"3 \(to .*4 \(to "):
        zeit.open_monitor(path, at=cube.time.values[69])
    back = zeit.open_monitor(path, at=cube.time.values[79])
    assert back.last_date == mon.dates[-11]
    with pytest.raises(ValueError, match="older"):
        back.update(cube.isel(time=[72, 90]))


def test_at_takes_a_late_image_again(tmp_path):
    cube = _cube()
    path = tmp_path / "s"
    zeit.monitor(_part(cube, 0, 60), path=path, **KW)
    mon = zeit.open_monitor(path)
    mon.update(_part(cube, 60, 70))
    mon.update(_part(cube, 71, 80))  # the image 70 did not arrive
    stale = zeit.open_monitor(path)
    back = zeit.open_monitor(path, at=cube.time.values[70])
    assert back.last_date == cube.time.values[69]
    back.update(_part(cube, 70, 80))
    assert _state(back) == _state(zeit.monitor(_part(cube, 0, 80), **KW))
    assert _state(zeit.open_monitor(path)) == _state(back)
    manifest = json.loads((path / "manifest-000004.json").read_text())
    assert manifest["parent"] == 2 and not (path / "manifest-000003.json").exists()
    with pytest.raises(ValueError, match="another process"):
        stale.update(_part(cube, 80, 85))
    with pytest.raises(ValueError, match="another process"):
        mon.update(_part(cube, 80, 85))


def test_damaged_files_and_a_format_of_the_future(tmp_path):
    cube = _cube()
    path = tmp_path / "s"
    zeit.monitor(_part(cube, 0, 60), path=path, **KW)
    mon = zeit.open_monitor(path)
    file = path / "state/r00_c00-000001.arrow"
    data = file.read_bytes()
    for damaged in (data[:-7], data[:100] + bytes([data[100] ^ 1]) + data[101:]):
        file.write_bytes(damaged)
        with pytest.raises(ValueError, match=r"r00_c00-000001.arrow is damaged"):
            mon.update(_part(cube, 61, 63))
        with pytest.raises(ValueError, match=r"r00_c00-000001.arrow is damaged"):
            mon.alerts.compute()
    assert not (path / "manifest-000002.json").exists()
    file.write_bytes(data)
    mon.update(_part(cube, 61, 63))

    latest = f"manifest-{_monitor_store.Folder(path).current():06d}.json"
    for name, match in (("grid-000001.npz", "grid"), (latest, "manifest")):
        data = (path / name).read_bytes()
        (path / name).write_bytes(data.replace(b'"keep": 2', b'"keep": 3') if match == "manifest" else data[:-1])
        with pytest.raises(ValueError, match=f"{match}.*damaged"):
            zeit.open_monitor(path)
        (path / name).write_bytes(data)
    for name in (latest, "current.json"):
        data = (path / name).read_bytes()
        (path / name).write_bytes(data.replace(b'"format_version": 1', b'"format_version": 2'))
        with pytest.raises(ValueError, match="format_version 2"):
            zeit.open_monitor(path)
        (path / name).write_bytes(data)


def test_keep_and_strangers(tmp_path):
    cube = _cube()
    path = tmp_path / "s"
    zeit.monitor(_part(cube, 0, 50), **KW).save(path, keep=1)
    (path / "readme.txt").write_text("mine")
    (path / "state/other.arrow").write_text("mine")
    (path / "state/r09_c09-000000.arrow").write_text("an orphan of this format")
    (tmp_path / "manifest-000009.json").write_text("outside the folder")
    mon = zeit.open_monitor(path)
    for a in (50, 60, 70):
        mon.update(_part(cube, a, a + 10))
    assert [f.name for f in path.glob("manifest-*")] == ["manifest-000004.json"]
    assert len(list((path / "state").glob("r*-000004.arrow"))) == 9 and len(list((path / "state").iterdir())) == 10
    assert (path / "readme.txt").read_text() == (path / "state/other.arrow").read_text() == "mine"
    assert (tmp_path / "manifest-000009.json").exists()


def test_an_error_in_a_block_leaves_the_generation(tmp_path, monkeypatch):
    cube = _cube()
    mon = zeit.monitor(_part(cube, 0, 60), path=tmp_path / "s", **KW)
    state = _state(mon)
    advance, calls = _monitor._advance, []

    def broken(*args):
        calls.append(1)
        if len(calls) == 4:
            raise RuntimeError("boom")
        return advance(*args)

    monkeypatch.setattr(_monitor, "_advance", broken)
    with pytest.raises(RuntimeError, match="boom"):
        mon.update(_part(cube, 61, 70))
    assert _state(mon) == state == _state(zeit.open_monitor(tmp_path / "s"))
    monkeypatch.setattr(_monitor, "_advance", advance)
    mon.update(_part(cube, 61, 70))


# ---------------------------------------------------------------------------
# A process that dies, and the lock
# ---------------------------------------------------------------------------

def _run(code, *args, wait=True):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([ROOT, str(Path(__file__).parent)]), RAYON_NUM_THREADS="2")
    command = [sys.executable, "-c", textwrap.dedent(code), *map(str, args)]
    if not wait:
        return subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    return subprocess.run(command, env=env, capture_output=True, text=True, timeout=600)


CRASH = """
    import os, sys
    from zeit import _monitor, _monitor_store
    import zeit
    from test_monitor import _cube
    path, point, after = sys.argv[1], sys.argv[2], int(sys.argv[3])
    _monitor.BLOCK = 5
    seen = []
    def die(name):
        if name == point:
            seen.append(name)
            if len(seen) > after:
                os._exit(3)
    _monitor_store._checkpoint = die
    zeit.open_monitor(path, n_jobs=1).update(_cube().isel(time=slice(60, 80)))
"""


@pytest.mark.parametrize("point, after, swapped", [
    ("block-partial", 0, False), ("block-partial", 4, False), ("block-written", 3, False),
    ("before-manifest", 0, False), ("before-current", 0, False), ("gc", 0, True), ("gc", 5, True)])
def test_a_killed_process_leaves_a_whole_generation(tmp_path, point, after, swapped):
    cube = _cube()
    path = tmp_path / "s"
    mon = zeit.monitor(_part(cube, 0, 50), path=path, **KW)
    mon.update(_part(cube, 50, 60))  # two generations: the next commit has files to remove
    old = _state(mon)
    new = _state(zeit.monitor(_part(cube, 0, 80), **KW))
    died = _run(CRASH, path, point, after)
    assert died.returncode == 3, died.stderr
    found = zeit.open_monitor(path)
    assert _state(found) == (new if swapped else old)
    found.alerts.compute()
    found.update(_part(cube, 60, 80))
    assert _state(found) == new
    found.update(_part(cube, 80, 90))  # the next commit removes the orphans
    used = {"current.json", "lock"}
    for manifest in _monitor_store.Folder(path).lineage(_monitor_store.Folder(path).current(), 2):
        used |= {f"manifest-{manifest['generation']:06d}.json", manifest["grid"]["file"]}
        used |= {b[kind]["file"] for b in manifest["blocks"].values() for kind in ("model", "state")}
    assert set(_files(path)) | {"lock"} == used


def test_a_killed_training_leaves_room_for_another(tmp_path):
    code = CRASH.replace("zeit.open_monitor(path, n_jobs=1).update(_cube().isel(time=slice(60, 80)))",
                         "zeit.monitor(_cube(), train_end=2008, sigmas=1.5, path=path, n_jobs=1)")
    for point in ("block-partial", "before-current"):
        assert _run(code, tmp_path / point, point, 0).returncode == 3
        with pytest.raises(ValueError, match="no monitor"):
            zeit.open_monitor(tmp_path / point)
        mon = zeit.monitor(_cube(), path=tmp_path / point, **KW)
        assert _state(mon) == _state(zeit.monitor(_cube(), **KW))
        assert len(list((tmp_path / point).glob("manifest-*"))) == 1


def test_the_lock_of_the_folder(tmp_path):
    cube = _cube()
    path = tmp_path / "s"
    mon = zeit.monitor(_part(cube, 0, 60), path=path, **KW)
    owner = _run("""
        import sys, time
        from zeit._monitor_store import Folder
        with Folder(sys.argv[1]).lock():
            print("locked", flush=True)
            sys.stdin.readline()
    """, path, wait=False)
    try:
        assert owner.stdout.readline().strip() == "locked"
        with pytest.raises(RuntimeError, match="another process"):
            mon.update(_part(cube, 60, 70))
        with pytest.raises(RuntimeError, match="another process"):
            zeit.monitor(cube, **KW).save(path, overwrite=True)
    finally:
        owner.kill()  # without releasing it
        owner.wait()
    mon.update(_part(cube, 60, 70))


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------

PEAK = """
    import os, sys
    import numpy as np, pandas as pd, xarray as xr, dask.array as da
    import zeit
    from zeit import _monitor

    def peak():
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                    (n, ctypes.c_size_t) for n in ("peak", "now", "a", "b", "c", "d", "e", "f")]
            kernel = ctypes.WinDLL("kernel32")
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
            c = Counters(cb=ctypes.sizeof(Counters))
            assert kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb)
            return c.peak
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)

    side, path = int(sys.argv[1]), sys.argv[2]
    _monitor.BLOCK = 128
    dates = pd.date_range("2005-01-01", periods=60, freq="30D")
    season = 500 + 100 * np.sin(2 * np.pi * dates.dayofyear.to_numpy() / 365)

    def block(block_info=None):
        (t0, t1), (y0, y1), (x0, x1) = block_info[None]["array-location"]
        noise = np.random.default_rng(y0 * 100000 + x0 + t0).normal(0, 20, (t1 - t0, y1 - y0, x1 - x0))
        return (season[t0:t1, None, None] + noise).astype(np.float32)

    values = da.map_blocks(block, chunks=((50, 10), (128,) * (side // 128), (128,) * (side // 128)),
                           dtype=np.float32, meta=np.zeros((0, 0, 0), np.float32))
    cube = xr.DataArray(values, dims=("time", "y", "x"), coords={"time": dates})
    mon = zeit.monitor(cube.isel(time=slice(0, 50)), train_end=2009, path=path, n_jobs=2)
    mon.update(cube.isel(time=slice(50, 60)))
    print(peak())
"""


def test_the_peak_of_memory_does_not_grow_with_the_area(tmp_path):
    peaks = []
    for side in (512, 2048):
        done = _run(PEAK, side, tmp_path / str(side))
        assert done.returncode == 0, done.stderr
        peaks.append(int(done.stdout) / 1e6)
    print(f"\npeak of 512 x 512: {peaks[0]:.0f} MB, of 2048 x 2048: {peaks[1]:.0f} MB")
    # the state of the 3,932,160 pixels more would be 330 MB, their values 1.9 GB; the peak itself varies by some 30 MB
    # from one process to another on macOS
    assert peaks[1] - peaks[0] < 100
