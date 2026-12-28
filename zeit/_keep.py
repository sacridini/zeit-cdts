"""The lazy results of the expensive functions are computed once: ``keep`` writes each block to disk the first
time it is computed, and the next reads of it (saving, another function, a plot) come from there.

The blocks are uncompressed ``.npy`` files, in a folder of each result (``<process>-<machine>-<random>``) under
``cache_root()/results``. The folder is removed when the result is no longer used and when the process ends; the
folders of a process of this machine which was killed are removed the next time a result is kept there.

The setting is, from the first that applies: ``ZEIT_KEEP``; ``zeit config keep``; ``auto``. Its values are
``auto``, ``off``, or a folder (another disk). Nothing is kept with a distributed client or a scheduler of the
user's own, nor when the blocks would take more than half of the free disk; a write which fails only stops the
keeping, the result is computed as without it.
"""
import hashlib
import itertools
import os
import re
import shutil
import socket
import stat
import sys
import threading
import uuid
import weakref
from pathlib import Path
from typing import Any, List, Optional, Set, Tuple

import numpy as np

ENV = "ZEIT_KEEP"
_FOLDER = re.compile(r"^(\d+)-([0-9a-f]{8})-[0-9a-f]{32}$")   # process, machine, random
_FILE = re.compile(r"^b\d+(_\d+)*\.npy(\.tmp)?$")
_SCHEDULERS = (None, "threads", "threading", "sync", "synchronous", "single-threaded")
_swept: Set[Path] = set()


def setting() -> Tuple[str, Optional[str]]:
    """``(value, where it comes from)``: ``"auto"``, ``"off"`` or a folder."""
    value = os.environ.get(ENV, "").strip()
    source: Optional[str] = ENV
    if not value:
        from . import _config

        value, source = _config.keep() or "", "zeit config keep"
    if not value:
        return "auto", None
    return (value.lower() if value.lower() in ("auto", "off") else value), source


def folder() -> Optional[Path]:
    """Where the results are kept, or None when they are not."""
    value = setting()[0]
    if value == "off":
        return None
    if value == "auto":
        from ._cache import cache_dir

        return cache_dir("results")
    return Path(os.path.expanduser(value))


def _local() -> bool:
    """Whether dask computes in this process, with its own schedulers."""
    import dask

    if dask.config.get("scheduler", None) not in _SCHEDULERS:
        return False
    if "distributed" not in sys.modules:
        return True
    try:
        from distributed import get_client

        get_client()
    except (ImportError, ValueError):
        return True
    return False


def keep(arr: Any, what: str) -> Any:
    """``arr``, a lazy dask array of results, with each block written to disk when it is first computed and read
    from there afterwards: the same shape, dtype, chunks and values. Anything else is returned as it is."""
    dask_array = sys.modules.get("dask.array")
    if dask_array is None or not isinstance(arr, dask_array.Array):
        return arr
    root = folder()
    if root is None or not arr.ndim or arr.dtype.hasobject or np.isnan(arr.shape).any() or not _local():
        return arr
    root = Path(os.path.abspath(root))
    if root not in _swept:
        _swept.add(root)
        sweep(root)
    return dask_array.from_array(_Kept(arr, root), chunks=arr.chunks, name=f"zeit-keep-{what}-{uuid.uuid4().hex}",
                                 meta=arr._meta, asarray=False, lock=False, fancy=False)


class _Blocks:
    """What ``dask.array.from_array`` reads: a shape, a dtype and slices, assembled from whole blocks."""

    def __init__(self, arr: Any):
        self._arr = arr
        self.shape, self.dtype, self.ndim = arr.shape, arr.dtype, arr.ndim
        self._edges = [np.cumsum((0,) + tuple(c)) for c in arr.chunks]

    def _compute(self, idx: Tuple[int, ...]) -> np.ndarray:
        # in the thread which asks: the blocks which run at once are those dask runs
        return np.asarray(self._arr.blocks[idx].compute(scheduler="synchronous"))

    _block = _compute

    def __getitem__(self, index: Any) -> np.ndarray:
        index = index if isinstance(index, tuple) else (index,)
        if Ellipsis in index:
            at = index.index(Ellipsis)
            index = index[:at] + (slice(None),) * (self.ndim - len(index) + 1) + index[at + 1:]
        index = index + (slice(None),) * (self.ndim - len(index))
        picked = [np.arange(n)[i] for n, i in zip(self.shape, index)]
        drop = tuple(d for d, p in enumerate(picked) if p.ndim == 0)
        picked = [np.atleast_1d(p) for p in picked]
        which = [np.searchsorted(e, p, side="right") - 1 for e, p in zip(self._edges, picked)]
        wanted = [np.unique(w) for w in which]
        if all(w.size == 1 and p.size == e[w[0] + 1] - e[w[0]] and (np.diff(p) == 1).all()
               for w, p, e in zip(wanted, picked, self._edges)):      # one whole block, as dask asks
            out = self._block(tuple(int(w[0]) for w in wanted))
        else:
            out = np.empty([p.size for p in picked], self.dtype)
            for idx in itertools.product(*[w.tolist() for w in wanted]):
                here = [np.flatnonzero(w == i) for w, i in zip(which, idx)]
                there = [p[h] - e[i] for p, h, e, i in zip(picked, here, self._edges, idx)]
                out[np.ix_(*here)] = self._block(idx)[np.ix_(*there)]
        return out.reshape([n for d, n in enumerate(out.shape) if d not in drop]) if drop else out

    def __reduce__(self):    # another process computes; it has nothing of this one's to read or to remove
        return _Blocks, (self._arr,)


class _Kept(_Blocks):
    def __init__(self, arr: Any, root: Path):
        super().__init__(arr)
        self._path = root / f"{os.getpid()}-{_machine()}-{uuid.uuid4().hex}"
        self._pid = os.getpid()
        self._guard = threading.Lock()
        self._locks: dict = {}
        self._stored: dict = {}       # block -> bytes
        self._stopped = False
        weakref.finalize(self, _remove, self._path, self._pid)

    def _block(self, idx: Tuple[int, ...]) -> np.ndarray:
        with self._guard:
            lock = self._locks.setdefault(idx, threading.Lock())
        with lock:            # two maps of one result computed at once: one computes, the other reads
            file = self._path / f"b{'_'.join(map(str, idx))}.npy"
            if idx in self._stored:
                try:
                    return np.load(file, allow_pickle=False)
                except (OSError, ValueError):     # removed by someone: compute it again
                    self._stored.pop(idx, None)
            block = self._compute(idx)
            self._store(idx, file, block)
            return block

    def _store(self, idx: Tuple[int, ...], file: Path, block: np.ndarray) -> None:
        if self._stopped or os.getpid() != self._pid:     # a forked child reads, it does not write
            return
        tmp = file.with_name(file.name + ".tmp")
        try:
            self._path.mkdir(parents=True, exist_ok=True)
            left = self._arr.nbytes - sum(self._stored.values())
            if left > shutil.disk_usage(self._path).free // 2:
                self._stopped = True
                return
            with open(tmp, "wb") as f:
                np.save(f, block, allow_pickle=False)
            os.replace(tmp, file)           # a killed process never leaves half a block
            self._stored[idx] = block.nbytes
        except (OSError, ValueError):       # full disk, no permission: compute as without keeping
            self._stopped = True
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _machine() -> str:
    # folders on a disk several machines share: a process id says nothing about another's
    return hashlib.sha1(socket.gethostname().encode("utf-8", "replace")).hexdigest()[:8]


def _is_link(path: Any) -> bool:
    """A symbolic link or, on Windows, a junction or any other reparse point."""
    try:
        found = os.lstat(path)
    except OSError:
        return True
    return stat.S_ISLNK(found.st_mode) or bool(getattr(found, "st_file_attributes", 0) & 0x400)


def _remove(path: Path, pid: Optional[int] = None) -> None:
    """The blocks of a result and their folder: only files with the names zeit gives them, no link followed."""
    if pid is not None and os.getpid() != pid:
        return
    if _is_link(path):
        return
    try:
        with os.scandir(path) as entries:
            found: List[str] = [e.path for e in entries if _FILE.match(e.name) and e.is_file(follow_symlinks=False)]
        for name in found:
            os.unlink(name)
        os.rmdir(path)          # stays if something else was put there
    except OSError:
        pass


def sweep(root: Path) -> None:
    """Remove the folders which processes of this machine that no longer exist left in ``root``."""
    import psutil

    try:
        with os.scandir(root) as entries:
            found = [(e.path, _FOLDER.match(e.name)) for e in entries if e.is_dir(follow_symlinks=False)]
    except OSError:
        return
    for path, match in found:
        if match and match.group(2) == _machine() and not psutil.pid_exists(int(match.group(1))):
            _remove(Path(path))

