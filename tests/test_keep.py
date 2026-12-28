"""The lazy results are computed once: their blocks are written to disk and read from there (zeit/_keep.py)."""
import gc
import os
import pickle
import subprocess
import sys
import threading
from collections import Counter
from pathlib import Path

import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import zeit
from zeit import _cache, _config, _keep

SHAPE, CHUNKS = (3, 50, 70), (3, 32, 32)
BLOCKS = 6


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("ZEIT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("ZEIT_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.delenv(_keep.ENV, raising=False)
    monkeypatch.setattr(_keep, "_swept", set())
    with dask.config.set({"scheduler": None, "pool": None, "num_workers": 4}):
        yield tmp_path


def results(tmp_path) -> Path:
    return tmp_path / "cache" / "results"


def folders(path):
    return sorted(path.glob("*")) if path.exists() else []


class Counted:
    """A lazy array of results which counts the blocks computed, and the reads of its input."""

    def __init__(self):
        self.computed, self.read = Counter(), Counter()
        self._lock = threading.Lock()
        values = np.arange(np.prod(SHAPE), dtype=np.float32).reshape(SHAPE)
        self.expected = np.sqrt(values) * 2

        def count(where, block, block_info=None):
            with self._lock:
                where[block_info[0]["chunk-location"]] += 1
            return block

        source = da.from_array(values, chunks=CHUNKS).map_blocks(
            lambda b, block_info=None: count(self.read, b, block_info), dtype=np.float32, meta=values[:0, :0, :0])
        self.arr = source.map_blocks(
            lambda b, block_info=None: count(self.computed, np.sqrt(b) * 2, block_info), dtype=np.float32,
            meta=values[:0, :0, :0])


def test_each_block_is_computed_once(isolated):
    c = Counted()
    out = _keep.keep(c.arr, "test")
    assert (out.shape, out.dtype, out.chunks) == (c.arr.shape, c.arr.dtype, c.arr.chunks)
    ds = xr.Dataset({n: (("y", "x"), out[i]) for i, n in enumerate("abc")})
    np.testing.assert_array_equal(np.stack(list(ds.compute().data_vars.values())), c.expected)   # three at once
    np.testing.assert_array_equal(out.compute(), c.expected)
    np.testing.assert_array_equal((ds.a + ds.b).values, c.expected[0] + c.expected[1])
    assert len(c.computed) == BLOCKS and set(c.computed.values()) == {1}
    assert set(c.read.values()) == {1}                          # nothing upstream runs for a block on disk
    (folder,) = folders(results(isolated))
    assert len(list(folder.glob("*.npy"))) == BLOCKS and not list(folder.glob("*.tmp"))


@pytest.mark.parametrize("index", [
    (1,), (slice(None), 40), (Ellipsis, slice(5, 60, 7)), (2, slice(30, 35), slice(31, 33)), (0, 49, 69),
    (slice(None, None, -1),), (slice(2, 2),)])
def test_partial_reads(isolated, index):
    c = Counted()
    out = _keep.keep(c.arr, "test")
    np.testing.assert_array_equal(out[index].compute(), c.expected[index])
    np.testing.assert_array_equal(out[index].compute(), c.expected[index])
    assert all(n == 1 for n in c.computed.values())
    blocks = _keep._Kept(c.arr, results(isolated))              # as dask may ask, without its own slicing
    np.testing.assert_array_equal(blocks[index], c.expected[index])


def test_removed_when_no_longer_used(isolated):
    out = _keep.keep(Counted().arr, "test")
    derived = out[0] + 1
    out.compute()
    del out
    gc.collect()
    assert len(folders(results(isolated))) == 1                 # something still reads it
    del derived
    gc.collect()
    assert folders(results(isolated)) == []


_CHILD = """
import os, sys, numpy as np, dask.array as da
from zeit import _keep
out = _keep.keep(da.ones((4, 4), chunks=2) * 2, "test")
out.compute()
print(len(list(_keep.folder().glob("*/*.npy"))), flush=True)
if sys.argv[1] == "kill":
    os._exit(1)
"""


@pytest.mark.parametrize("end", ["exit", "kill"])
def test_nothing_left_after_the_process(isolated, end):
    env = dict(os.environ, PYTHONPATH=str(Path(zeit.__file__).parents[1]))
    ran = subprocess.run([sys.executable, "-c", _CHILD, end], env=env, capture_output=True, text=True, timeout=120)
    assert ran.stdout.split() == ["4"], ran.stderr
    if end == "exit":
        assert folders(results(isolated)) == []
    else:
        assert len(folders(results(isolated))) == 1
        _keep.keep(da.ones((4, 4), chunks=2), "test")           # the next use sweeps
        assert folders(results(isolated)) == []


def _dead_pid() -> int:
    ran = subprocess.Popen([sys.executable, "-c", "pass"])
    ran.wait()
    return ran.pid


def test_sweep_removes_only_its_own(isolated):
    root = results(isolated)
    dead, random, machine = _dead_pid(), "0" * 32, _keep._machine()

    def make(name, *files):
        (root / name).mkdir(parents=True)
        for f in files:
            (root / name / f).write_bytes(b"x")
        return root / name

    stale = make(f"{dead}-{machine}-{random}", "b0_0.npy", "b0_1.npy.tmp")
    alive = make(f"{os.getpid()}-{machine}-{random}", "b0_0.npy")
    elsewhere = make(f"{dead}-{'f' * 8 if machine != 'f' * 8 else 'e' * 8}-{random}", "b0_0.npy")
    mixed = make(f"{dead}-{machine}-{'1' * 32}", "b0.npy", "notes.txt")
    foreign = make("mine", "b0_0.npy")
    (root / "file.npy").write_bytes(b"x")
    _keep.sweep(root)
    assert not stale.exists()
    assert (alive / "b0_0.npy").exists() and (elsewhere / "b0_0.npy").exists() and (foreign / "b0_0.npy").exists()
    assert sorted(p.name for p in mixed.iterdir()) == ["notes.txt"] and (root / "file.npy").exists()


def test_sweep_follows_no_link(isolated):
    root = results(isolated)
    root.mkdir(parents=True)
    target = isolated / "target"
    target.mkdir()
    (target / "b0_0.npy").write_bytes(b"x")
    link = root / f"{_dead_pid()}-{_keep._machine()}-{'2' * 32}"
    if os.name == "nt":
        made = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
        if made.returncode:
            pytest.skip("no junctions here")
    else:
        link.symlink_to(target, target_is_directory=True)
    _keep.sweep(root)
    _keep._remove(link)
    assert (target / "b0_0.npy").exists()
    os.rmdir(link) if os.name == "nt" else link.unlink()


def test_a_failed_write_does_not_break_the_computation(isolated, monkeypatch):
    def full(*a, **k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(np, "save", full)
    c = Counted()
    out = _keep.keep(c.arr, "test")
    np.testing.assert_array_equal(out.compute(), c.expected)
    np.testing.assert_array_equal(out.compute(), c.expected)
    assert set(c.computed.values()) == {2}
    assert not list(results(isolated).glob("*/*"))


def test_not_enough_disk(isolated, monkeypatch):
    monkeypatch.setattr(_keep.shutil, "disk_usage", lambda p: type("U", (), {"free": 1000})())
    c = Counted()
    out = _keep.keep(c.arr, "test")
    np.testing.assert_array_equal(out.compute(), c.expected)
    assert not list(results(isolated).glob("*/*"))


def test_a_folder_of_the_user(isolated, monkeypatch):
    monkeypatch.setenv(_keep.ENV, str(isolated / "other disk"))
    out = _keep.keep(Counted().arr, "test")
    out.compute()
    assert len(list((isolated / "other disk").glob("*/*.npy"))) == BLOCKS
    assert folders(results(isolated)) == []


def test_off_and_not_kept(isolated, monkeypatch):
    arr = Counted().arr
    values = np.ones((3, 3))
    assert _keep.keep(values, "test") is values
    with dask.config.set(scheduler="processes"):
        assert _keep.keep(arr, "test") is arr
    with dask.config.set(scheduler=lambda *a, **k: None):
        assert _keep.keep(arr, "test") is arr
    monkeypatch.setenv(_keep.ENV, "off")
    assert _keep.keep(arr, "test") is arr


def test_setting(isolated, monkeypatch, capsys):
    assert _keep.setting() == ("auto", None) and _keep.folder() == results(isolated)
    _config.run("keep", "off")
    assert _keep.setting() == ("off", "zeit config keep") and _keep.folder() is None
    monkeypatch.setenv(_keep.ENV, "auto")
    assert _keep.setting() == ("auto", _keep.ENV) and _keep.folder() == results(isolated)
    monkeypatch.delenv(_keep.ENV)
    _config.run("keep", str(isolated / "disk"))
    assert _keep.folder() == isolated / "disk"
    from zeit._doctor import _memory as lines

    assert str(isolated / "disk") in lines()[-1] and "zeit config keep" in lines()[-1]
    _config.run("keep", "auto")
    assert _keep.setting() == ("auto", None)
    assert "results" in _cache.CACHES
    capsys.readouterr()


def test_pickled(isolated):
    c = da.ones((4, 4), chunks=2) * 3
    out = _keep.keep(c, "test")
    out.compute()
    blocks = _keep._Kept(c, results(isolated))
    other = pickle.loads(pickle.dumps(blocks))                  # another process computes, keeps nothing
    assert type(other) is _keep._Blocks
    np.testing.assert_array_equal(other[1], np.full(4, 3.0))


def _cube(lazy: bool):
    r = np.random.default_rng(0)
    cube = xr.DataArray((0.5 + r.normal(0, 0.05, (48, 40, 50))).astype("float32"), dims=("time", "y", "x"),
                        coords={"time": pd.date_range("2010-01-01", periods=48, freq="MS"), "y": np.arange(40),
                                "x": np.arange(50)})
    return cube.chunk({"y": 16, "x": 16}) if lazy else cube


FUNCTIONS = {
    "landtrendr": lambda c: zeit.landtrendr(c[::4].assign_coords(time=pd.date_range("2000-01-01", periods=12, freq="YS"))),
    "mann_kendall": zeit.mann_kendall,
    "phenology": zeit.phenology,
    "smooth": zeit.smooth,
    "ewmacd": lambda c: zeit.ewmacd(c, train_end=2011),
    "texture": zeit.texture,
    "lagged_correlation": lambda c: zeit.lagged_correlation(
        c, pd.Series(np.arange(48.0) % 7, index=pd.date_range("2010-01-01", periods=48, freq="MS"))),
}


@pytest.mark.parametrize("name", sorted(FUNCTIONS))
def test_same_values_and_kept(isolated, monkeypatch, name):
    f = FUNCTIONS[name]
    monkeypatch.setenv(_keep.ENV, "off")
    plain = f(_cube(True)).compute()
    assert folders(results(isolated)) == []
    monkeypatch.delenv(_keep.ENV)
    kept = f(_cube(True))
    xr.testing.assert_identical(kept.compute(), plain)
    xr.testing.assert_identical(kept.compute(), plain)
    assert list(results(isolated).glob("*/*.npy"))
    del kept
    gc.collect()
    assert folders(results(isolated)) == []


@pytest.mark.parametrize("name", sorted(FUNCTIONS))
def test_in_memory_nothing_is_kept(isolated, name):
    FUNCTIONS[name](_cube(False))
    assert folders(results(isolated)) == []
