"""Where the state of ``zeit.monitor`` lives: one set of columns per spatial block, in memory or
in a folder.

A folder holds a monitor as generations::

    current.json                 names the manifest that counts
    manifest-000042.json         parameters, dates and, per block, its files (size and checksum)
    grid-000001.npz              the grid and the mask
    model/r03_c05-000001.arrow   what the training fixed
    state/r03_c05-000042.arrow   a block the generation 42 changed
    queue/r03_c05-000042.arrow   S-CCD: the observations the block's pixels still need
    lock                         held while the folder is written

No file is ever changed: an update writes new blocks and a new manifest, then swaps
``current.json`` in one ``os.replace``. A generation shares with its parent the files of the
blocks it did not change. The last ``keep`` generations of the line are kept.
"""

import contextlib
import json
import os
import re
import shutil
import time
import zlib
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import numpy as np

FORMAT_VERSION = 1
#: The format of an S-CCD monitor, which has a queue per block. A number of its own, so that a zeit
#: that only knows the EWMACD folders says it cannot read it; those are not changed.
SCCD_FORMAT_VERSION = 3
#: The format of a CUSUM monitor, a model and a state of its own, which an older zeit cannot read.
CUSUM_FORMAT_VERSION = 4
FORMAT = "zeit.monitor"
COMPRESSIONS = ("lz4", "zstd", None)

Columns = Dict[str, np.ndarray]

_TOP = re.compile(r"(current\.json(\.part)?|lock|manifest-(\d+)\.json(\.part)?|grid-(\d+)\.npz)")
_BLOCK = re.compile(r"r\d+_c\d+-(\d+)\.arrow")
_SPLIT = ("model", "state", "queue")


def _checkpoint(name: str) -> None:
    """A point of a write where the tests kill the process; nothing otherwise."""


class Memory:
    """Blocks kept as they are: a reference to the columns is the columns."""

    path = None

    def creating(self, overwrite: bool):
        return contextlib.nullcontext(0)

    def writing(self, seen: int):
        return contextlib.nullcontext(0)

    def check_space(self, needed: int) -> None:
        pass

    def commit(self, manifest: None) -> None:
        pass

    def load(self, ref: Columns) -> Columns:
        return ref

    def put(self, key: str, kind: str, columns: Columns, positions: Optional[np.ndarray], generation: int) -> Columns:
        return columns


class Folder:
    """The blocks, manifests and lock of a monitor's folder. A reference to a file is
    ``{"file", "size", "crc32"}``."""

    def __init__(self, path: Any, compression: Optional[str] = "lz4", keep: int = 2) -> None:
        if compression not in COMPRESSIONS:
            raise ValueError(f"compression must be 'lz4', 'zstd' or None, got {compression!r}")
        if int(keep) < 1:
            raise ValueError(f"keep must be at least 1, got {keep!r}")
        self.path = Path(os.path.abspath(os.path.expanduser(os.fspath(path))))
        self.compression = compression
        self.keep = int(keep)

    # -- files ---------------------------------------------------------------

    def _write(self, name: str, data: Any, checkpoint: Optional[str] = None) -> Dict[str, Any]:
        target = self.path / name
        target.parent.mkdir(exist_ok=True)
        view = memoryview(data).cast("B")
        with open(target, "xb") as f:  # a name is never written twice
            if checkpoint:
                f.write(view[:len(view) // 2])
                f.flush()
                _checkpoint(checkpoint)
                view_rest = view[len(view) // 2:]
            else:
                view_rest = view
            f.write(view_rest)
            f.flush()
            os.fsync(f.fileno())
        return {"file": name, "size": len(view), "crc32": zlib.crc32(view)}

    def _read(self, ref: Dict[str, Any]) -> bytes:
        file = self.path / ref["file"]
        try:
            data = file.read_bytes()
        except FileNotFoundError:
            raise ValueError(f"{file} no longer exists: the generation that used it was removed by later updates "
                             "(or the folder is incomplete); open the monitor again") from None
        if len(data) != ref["size"] or zlib.crc32(data) != ref["crc32"]:
            raise ValueError(f"{file} is damaged: truncated or altered ({len(data)} bytes, {ref['size']} expected, "
                             "or another checksum)")
        return data

    def _replace(self, name: str, text: str) -> None:
        part = self.path / (name + ".part")
        with open(part, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(100):
            try:
                os.replace(part, self.path / name)
                break
            except PermissionError:  # Windows: someone is reading it
                if attempt == 99:
                    raise
                time.sleep(0.02)
        _sync_folder(self.path)

    # -- blocks and grid -----------------------------------------------------

    def put(self, key: str, kind: str, columns: Columns, positions: Optional[np.ndarray],
            generation: int) -> Dict[str, Any]:
        import pyarrow as pa

        names, arrays, layout = [], [], []
        for name, column in columns.items():
            rows = [column] if column.ndim == 1 else list(column)
            layout.append([name, None if column.ndim == 1 else len(rows)])
            for i, row in enumerate(rows):
                names.append(name if column.ndim == 1 else f"{name}_{i}")
                arrays.append(pa.array(np.ascontiguousarray(row)))
        if positions is not None:
            names.append("position")
            arrays.append(pa.array(np.ascontiguousarray(positions, dtype=np.uint32)))
        table = pa.table(arrays, names=names).replace_schema_metadata({"layout": json.dumps(layout)})
        sink = pa.BufferOutputStream()
        with pa.ipc.new_file(sink, table.schema,
                             options=pa.ipc.IpcWriteOptions(compression=self.compression)) as writer:
            writer.write_table(table)
        ref = self._write(f"{kind}/{key}-{generation:06d}.arrow", sink.getvalue(), checkpoint="block-partial")
        _checkpoint("block-written")
        return ref

    def load(self, ref: Dict[str, Any]) -> Columns:
        import pyarrow as pa

        table = pa.ipc.open_file(pa.py_buffer(self._read(ref))).read_all()

        def column(name: str) -> np.ndarray:
            return table.column(name).combine_chunks().to_numpy(zero_copy_only=False)

        layout = json.loads(table.schema.metadata[b"layout"])
        return {name: column(name) if rows is None else np.stack([column(f"{name}_{i}") for i in range(rows)])
                for name, rows in layout}

    def put_grid(self, arrays: Dict[str, np.ndarray], generation: int) -> Dict[str, Any]:
        import io

        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        return self._write(f"grid-{generation:06d}.npz", buffer.getvalue())

    def load_grid(self, ref: Dict[str, Any]) -> Dict[str, np.ndarray]:
        import io

        with np.load(io.BytesIO(self._read(ref)), allow_pickle=False) as data:
            return {name: data[name] for name in data.files}

    # -- manifests -----------------------------------------------------------

    def current(self) -> Optional[int]:
        """The generation that counts, None in a folder without a monitor."""
        file = self.path / "current.json"
        for attempt in range(100):
            try:
                text = file.read_text(encoding="utf-8")
                break
            except FileNotFoundError:
                return None
            except PermissionError:  # Windows: being replaced
                if attempt == 99:
                    raise
                time.sleep(0.02)
        try:
            data = json.loads(text)
            assert data["format"] == FORMAT
            version, generation = data["format_version"], int(data["generation"])
        except (ValueError, KeyError, TypeError, AssertionError):
            raise ValueError(f"{file} is not the pointer of a zeit monitor, or is damaged") from None
        _check_version(version, file)
        return generation

    def manifest(self, generation: int) -> Dict[str, Any]:
        file = self.path / f"manifest-{generation:06d}.json"
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
            _check_version(data["format_version"], file)
            stored = data.pop("crc32")
        except FileNotFoundError:
            raise ValueError(f"{file} no longer exists: that generation was removed; open the monitor again") from None
        except (KeyError, TypeError, json.JSONDecodeError, UnicodeDecodeError):
            raise ValueError(f"{file} is damaged: truncated or altered") from None
        if stored != zlib.crc32(_canonical(data)):
            raise ValueError(f"{file} is damaged: its checksum does not match its content")
        return data

    def lineage(self, generation: int, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """The manifest of ``generation`` and those of its parents still in the folder."""
        found = [self.manifest(generation)]
        while (limit is None or len(found) < limit) and found[-1]["parent"] is not None:
            parent = found[-1]["parent"]
            if not (self.path / f"manifest-{parent:06d}.json").exists():
                break
            found.append(self.manifest(parent))
        return found

    def next_generation(self) -> int:
        """Above every number in the folder, orphans of a crash included."""
        highest = 0
        for _, match in self._files():
            if match is not None:
                highest = max([highest] + [int(g) for g in match.groups() if g and g.isdigit()])
        return highest + 1

    def commit(self, manifest: Dict[str, Any]) -> None:
        """Writes the manifest, makes it the current one and removes what no kept one uses."""
        for folder in _SPLIT:
            if (self.path / folder).is_dir():
                _sync_folder(self.path / folder)
        _checkpoint("before-manifest")
        body = json.loads(_canonical(manifest))
        body["crc32"] = zlib.crc32(_canonical(manifest))
        generation = manifest["generation"]
        self._replace(f"manifest-{generation:06d}.json", json.dumps(body))
        _checkpoint("before-current")
        self._replace("current.json", json.dumps(
            {"format": FORMAT, "format_version": manifest["format_version"], "generation": generation}))
        self._collect(generation)

    def _collect(self, generation: int) -> None:
        """Removes the files of this format that the last ``keep`` generations do not use. A file
        that cannot be removed (open, on Windows) stays for the next time."""
        try:
            kept = self.lineage(generation, self.keep)
        except (OSError, ValueError):
            return
        used = {"current.json", "lock"}
        for manifest in kept:
            used.add(f"manifest-{manifest['generation']:06d}.json")
            used.add(manifest["grid"]["file"])
            for block in manifest["blocks"].values():
                used.update(block[kind]["file"] for kind in _SPLIT if kind in block)
        with contextlib.suppress(OSError):  # the generation counts already: nothing here may fail it
            for name, match in list(self._files()):
                if match is not None and name not in used:
                    _checkpoint("gc")
                    with contextlib.suppress(OSError):
                        (self.path / name).unlink()

    # -- the folder ----------------------------------------------------------

    def _files(self) -> Iterator:
        """(name, match of this format's names or None) of the folder and of model/, state/ and queue/."""
        with os.scandir(self.path) as entries:
            entries = list(entries)
        for entry in entries:
            if entry.name in _SPLIT and entry.is_dir():
                with os.scandir(entry.path) as inside:
                    for file in list(inside):
                        match = _BLOCK.fullmatch(file.name) if file.is_file() else None
                        yield f"{entry.name}/{file.name}", match
            else:
                yield entry.name, _TOP.fullmatch(entry.name) if entry.is_file() else None

    @contextlib.contextmanager
    def creating(self, overwrite: bool) -> Iterator[int]:
        """For a new monitor, the folder locked -> its first generation. The folder may hold
        nothing but a monitor's files, and a monitor only with ``overwrite``."""
        if self.path.exists() and not self.path.is_dir():
            raise ValueError(f"{self.path} is a file, not a folder")
        self.path.mkdir(parents=True, exist_ok=True)
        self._refuse(overwrite)
        with self.lock():
            self._refuse(overwrite)
            yield self.next_generation()

    def _refuse(self, overwrite: bool) -> None:
        foreign = sorted(name for name, match in self._files() if match is None)
        if foreign:
            raise ValueError(f"{self.path} holds other things than a monitor ({', '.join(foreign[:5])}"
                             f"{'...' if len(foreign) > 5 else ''}): give it a folder of its own")
        if not overwrite and (self.path / "current.json").exists():
            raise ValueError(f"{self.path} already has a monitor: open it with zeit.open_monitor, or replace it "
                             "with overwrite=True, in zeit.monitor(path=) or in Monitor.save")

    @contextlib.contextmanager
    def writing(self, seen: int) -> Iterator[int]:
        """For an update, the folder locked -> the new generation. ``seen`` is the generation that
        was current when the monitor was read: another one since means its state is old."""
        with self.lock():
            if self.current() != seen:
                raise ValueError(f"the monitor in {self.path} was updated by another process since it was opened; "
                                 "open it again (zeit.open_monitor)")
            yield self.next_generation()

    def check_space(self, needed: int) -> None:
        free = shutil.disk_usage(self.path).free
        if free < needed:
            raise OSError(f"not enough space in {self.path}: {free / 1e9:.2f} GB free, up to "
                          f"{needed / 1e9:.2f} GB may be written")

    @contextlib.contextmanager
    def lock(self) -> Iterator[None]:
        """The operating system's lock on the folder, released when its owner dies. Does not wait."""
        with open(self.path / "lock", "a+b") as f:
            try:
                if os.name == "nt":
                    import msvcrt

                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise RuntimeError(f"{self.path} is being written by another process; try again when it is done") \
                    from None
            try:
                yield
            finally:
                if os.name == "nt":
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def _canonical(data: Dict[str, Any]) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _check_version(version: Any, file: Path) -> None:
    if version not in (FORMAT_VERSION, SCCD_FORMAT_VERSION, CUSUM_FORMAT_VERSION):
        raise ValueError(f"{file} has the format_version {version!r}, and this zeit reads {FORMAT_VERSION}, "
                         f"{SCCD_FORMAT_VERSION} and {CUSUM_FORMAT_VERSION}: "
                         "it was written by another version of zeit; update zeit to open it")


def _sync_folder(path: Path) -> None:
    """The names of a folder, made durable (POSIX; Windows has no such call)."""
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
