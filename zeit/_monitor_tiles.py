"""``zeit.start_monitors`` and ``zeit.update_monitors``: the continuous monitor over many tiles.
Experimental.

``root/<tile>/`` is the state folder of each tile (``zeit.monitor(path=)``). The state records the
dates used and ignores them when they come again, so it is the record of what was done: a run
again goes on and catches up, and no other journal decides anything. Not ``run_tiles``, whose
tiles finish; a monitor never does.

``root/.zeit-monitor/<tile>.json`` keeps what the last attempt on a tile did, for ``status``.
"""

import dataclasses
import inspect
import json
import os
import shutil
import socket
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
import xarray as xr

from ._alert_events import AlertLog
from ._monitor import _MAPS, _check_grid, _check_options, _grid_of, _to_dates, monitor, open_monitor
from ._monitor_store import Folder
from ._time import find_date
from ._tiles._journal import _now, _write_json
from ._tiles._shard import Shard, array_task, parse

RECORDS = ".zeit-monitor"
CHUNK = 512


@dataclasses.dataclass
class TilesResult:
    """What one run of ``start_monitors`` or ``update_monitors`` did, tile by tile."""
    done: List[str] = dataclasses.field(default_factory=list)          # trained, or new dates used
    unchanged: List[str] = dataclasses.field(default_factory=list)     # no new date
    kept: List[str] = dataclasses.field(default_factory=list)          # start: the monitor already there
    no_images: List[str] = dataclasses.field(default_factory=list)     # update: monitors without images
    without_monitor: List[str] = dataclasses.field(default_factory=list)  # update: images without monitors
    failed: Dict[str, str] = dataclasses.field(default_factory=dict)   # tile -> "Type: message"
    last_dates: Dict[str, pd.Timestamp] = dataclasses.field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """No tile failed."""
        return not self.failed


def start_monitors(images: Any, root: Any, *, mask: Any = None, alerts: Any = None, shard: Optional[str] = None,
                   n_jobs: int = -1, verbose: bool = True, **monitor_options: Any) -> TilesResult:
    """Creates one monitor (:func:`zeit.monitor`) per tile, in ``root/<tile>/``. **Experimental.**

    A tile that has its monitor already is kept as it is (unless ``overwrite=True``), so running
    this again creates only what is missing: new tiles, and those that failed or were cut short.
    The tiles are processed one after another, each on all the threads; a tile that fails is
    recorded and the others go on.

    Parameters
    ----------
    images
        The history: a folder where tile ``<name>`` is ``<name>.tif`` (the dates in the band
        names) or a subfolder ``<name>/`` of ``.tif`` files, joined in time; or a dict
        ``{name: anything zeit.monitor takes}``. Files are read lazily, in chunks of 512 x 512.
        The files of a subfolder have one band or several (``2020-01-15_red``, or the date in the
        file name and the bands named ``red``, ...), the same bands in the same order in all. In
        files of several bands, each file's NoData is NaN in every band but ``qa``; in ``qa`` too,
        unless the NoData is an Fmask code (0 to 4: with NoData 0, the 0 of clear land stays).
        A single ``<name>.tif`` is read as ``zeit.load_raster`` reads it: in a floating-point file
        whose NoData is 0, the 0 of its Fmask band is NaN too (no observation), so give such a
        file another NoData.
    root
        The folder of the monitors.
    mask
        A folder with ``<name>.tif`` per tile (1: monitor, 0 or NoData: not), a dict
        ``{name: mask}``, or None. A tile without its mask fails; it is not monitored unmasked.
    alerts
        A folder for the maps of alerts: ``alerts/<tile>/<variable>.tif`` for each tile trained,
        and one mosaic ``alerts/<variable>.vrt`` (``<variable>_EPSG<code>.vrt`` when the tiles
        have several CRS).
    shard
        ``"i/n"``: only part ``i`` (from 0) of ``n`` of the tiles, sorted by name. In a Slurm job
        array the part is the task's (see ``zeit.run_tiles``).
    n_jobs
        As for ``zeit.ewmacd``.
    verbose
        Print one line per tile and a summary.
    **monitor_options
        The options of :func:`zeit.monitor`, the same for every tile: ``method="ewmacd"`` (default;
        ``train_end`` is required), ``"sccd"`` or ``"cusum"`` (``train_end``, ``slack`` and
        ``limit`` are required). ``qa`` is the name of a band of the tiles'
        images (``"fmask"``): an array would not serve every tile.

    Returns
    -------
    TilesResult
        The lists ``done``, ``unchanged``, ``kept``, ``no_images`` and ``without_monitor``, the
        dicts ``failed`` (tile: message) and ``last_dates``, and ``ok`` (nothing failed).

    Examples
    --------
    >>> res = zeit.start_monitors("history", "states", train_end=2025, mask="forest")
    >>> res.ok, res.failed
    """
    return _start(images, root, mask=mask, alerts=alerts, shard=shard, n_jobs=n_jobs, verbose=verbose,
                  chunk=CHUNK, options=monitor_options)


def update_monitors(root: Any, images: Any, *, alerts: Any = None, log: Any = None, late: str = "error",
                    band: Any = None, shard: Optional[str] = None, n_jobs: int = -1, verbose: bool = True,
                    qa: Optional[str] = None, bands: Any = None, scale: Any = None) -> TilesResult:
    """Gives the new images of each tile to its monitor in ``root/<tile>/``. **Experimental.**

    Dates already used are ignored, so ``images`` may keep every image since the training: a run
    again changes nothing, and a tile that failed or was left out takes all it missed the next
    time. The tiles are processed one after another, each on all the threads; a tile that fails
    is recorded and the others go on.

    Parameters
    ----------
    root
        The folder of the monitors, from :func:`zeit.start_monitors`.
    images
        The new images, as for :func:`zeit.start_monitors`. A monitor without images is listed
        in ``no_images``; images without a monitor in ``without_monitor``, with a warning.
    alerts
        As for :func:`zeit.start_monitors`, written for the tiles with new dates.
    log
        A folder of alert logs, one :class:`zeit.AlertLog` per tile, ``<tile>.parquet``: the new
        losses of each update are added to it, for :func:`zeit.alert_events`. Before an update the
        losses of the previous one are added again (nothing changes if they are there), also for
        a tile without images, so what a run that stopped between the state and the log left out
        is recovered. A log that cannot be written is a failure of its tile.
    late, band
        As for :meth:`zeit.Monitor.update`.
    qa, bands, scale
        Monitors of ``method="sccd"`` only, as for :meth:`zeit.Monitor.update`; ``qa`` is the name
        of a band of the images, to be given if the monitors were created with one. The options
        are the same for every tile, so a folder is best of one method (a monitor of the other
        fails, with its message).
    shard
        ``"i/n"``: only part ``i`` of ``n`` of the monitors, sorted by name (in a Slurm job array,
        the task's). Adding tiles changes who takes which, which is harmless: only one process
        writes a tile at a time.
    n_jobs, verbose
        As for :func:`zeit.start_monitors`.

    Returns
    -------
    TilesResult
        As for :func:`zeit.start_monitors`.

    Examples
    --------
    >>> res = zeit.update_monitors("states", "new", alerts="alerts")
    >>> res.done, res.failed
    """
    return _update(root, images, alerts=alerts, log=log, late=late, band=band, shard=shard, n_jobs=n_jobs,
                   verbose=verbose, chunk=CHUNK, qa=qa, bands=bands, scale=scale)


def _start(images: Any, root: Any, *, mask: Any, alerts: Any, shard: Optional[str], n_jobs: int, verbose: bool,
           chunk: int, options: Dict[str, Any]) -> TilesResult:
    options = dict(options)
    if "path" in options:
        raise TypeError("start_monitors: the folder of each tile is root/<tile>, path= is not taken")
    # a wrong option: before any tile
    given = inspect.signature(monitor).bind(None, path=None, n_jobs=n_jobs, **options)
    given.apply_defaults()
    _check_options(given.arguments)
    qa = options.get("qa")
    _check_qa(qa)
    overwrite = options.get("overwrite", False)
    sources = _sources(images)
    if not sources:
        raise ValueError(f"no tile in {images}: give <name>.tif files or <name>/ folders of .tif files")
    if mask is not None and not isinstance(mask, Mapping) and not os.path.isdir(os.path.expanduser(os.fspath(mask))):
        raise ValueError(f"mask={mask!r}: with many tiles, a folder with <name>.tif per tile, or a dict")
    root = _folder(root)
    alerts = None if alerts is None else _folder(alerts)
    result = TilesResult()

    def one(name: str) -> Optional[dict]:
        folder = root / name
        if not overwrite and (folder / "current.json").exists():
            result.kept.append(name)
            if alerts is not None and not (alerts / name / "alert.tif").exists():  # an earlier run failed there
                _save_alerts(open_monitor(folder, n_jobs=n_jobs).alerts.compute(), alerts, name, n_jobs)
            return None
        tile_mask = _mask(mask, name)
        mon = monitor(_open(sources[name], chunk, qa), path=folder, mask=tile_mask, n_jobs=n_jobs, **options)
        result.last_dates[name] = mon.last_date
        maps = mon.alerts.compute()
        if alerts is not None:
            _save_alerts(maps, alerts, name, n_jobs)
        result.done.append(name)
        return dict(last_date=str(mon.last_date.date()), dates_used=len(mon.dates), new=int(maps.new.sum()))

    _run("start", root, sorted(sources), shard, one, result, alerts, n_jobs, verbose)
    return result


def _update(root: Any, images: Any, *, alerts: Any, late: str, band: Any, shard: Optional[str], n_jobs: int,
            verbose: bool, chunk: int, qa: Optional[str] = None, bands: Any = None, scale: Any = None,
            log: Any = None) -> TilesResult:
    if late not in ("error", "skip"):
        raise ValueError(f"late must be 'error' or 'skip', got {late!r}")
    _check_qa(qa)
    root = _folder(root)
    monitors = _monitors(root)
    if not monitors:
        raise ValueError(f"no monitor in the folders of {root}: create them with zeit.start_monitors")
    sources = _sources(images)
    alerts = None if alerts is None else _folder(alerts)
    if log is not None:
        log = _folder(log)
        log.mkdir(parents=True, exist_ok=True)
    result = TilesResult(without_monitor=sorted(set(sources) - set(monitors)))
    if result.without_monitor and verbose:
        print(f"Warning: images without a monitor (see start_monitors): {', '.join(result.without_monitor)}",
              flush=True)

    def one(name: str) -> Optional[dict]:
        if name not in sources and log is None:
            result.no_images.append(name)
            return None
        failed = _record(root, name).get("ok") is False
        mon = open_monitor(root / name, n_jobs=n_jobs)
        record = None
        if log is not None:
            record = AlertLog(log / f"{name}.parquet")
            # the previous update again (idempotent): a run may have stopped between the state and the
            # log. Before the update, so that a log of another grid fails before the state advances
            record.add(mon.alerts)
        if name not in sources:
            result.no_images.append(name)
            return None
        result.last_dates[name] = mon.last_date
        before = len(mon.dates)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mon.update(_open(sources[name], chunk, qa), late=late, band=band, qa=qa, bands=bands, scale=scale)
        for w in caught:  # with the tile's name
            warnings.warn(f"{name}: {w.message}", w.category, stacklevel=2)
        used = len(mon.dates) - before
        result.last_dates[name] = mon.last_date
        new = 0
        # also after a failure and into an empty folder: the state may be ahead of the maps
        if used or (alerts is not None and (failed or not (alerts / name / "alert.tif").exists())):
            maps = mon.alerts.compute()
            new = int(maps.new.sum()) if used else 0
            if record is not None and used:
                record.add(maps)
            if alerts is not None:
                _save_alerts(maps, alerts, name, n_jobs)
        (result.done if used else result.unchanged).append(name)
        return dict(last_date=str(mon.last_date.date()), dates_used=used, new=new)

    _run("update", root, monitors, shard, one, result, alerts, n_jobs, verbose)
    return result


def _part(shard: Optional[str]) -> Optional[Shard]:
    """This process's part. Not that of ``run_tiles``, which keeps the split of its first job
    array: a monitor runs for years, and a smaller array would leave tiles out without a word."""
    if shard:
        return parse(shard)
    task = array_task()
    if task is None:
        return None
    if task.count != (task.last - task.first) // task.step + 1:
        raise ValueError(f"this Slurm array ({task.count} tasks between {task.first} and {task.last}) has gaps, and "
                         "would leave tiles out: submit the whole range again (the tiles that are up to date change "
                         "nothing), or give the part with --shard i/n")
    return Shard((task.task - task.first) // task.step, task.count, f"Slurm job {task.job}_{task.task}",
                 task.first, task.step)


def _run(action: str, root: Path, names: List[str], shard: Optional[str], one: Any, result: TilesResult,
         alerts: Optional[Path], n_jobs: int, verbose: bool) -> None:
    """``one(name)`` of this process's tiles, one after another; records, prints, mosaics."""
    import dask

    from ._threads import resolve

    part = _part(shard)
    if part is not None:
        total = len(names)
        names = [name for i, name in enumerate(names) if part.takes(i)]
        if verbose:
            print(f"Part {part.index}/{part.count} ({part.source}): {len(names)} of {total} tiles", flush=True)
    # dask's own default is every processor: what is computed here stays within n_jobs
    with dask.config.set(scheduler="threads", num_workers=resolve(n_jobs)):
        for i, name in enumerate(names, 1):
            began = time.perf_counter()
            try:
                info = one(name)
            except Exception as e:  # one tile never stops the others
                message = f"{type(e).__name__}: {e}"[-4000:]
                result.failed[name] = message
                _keep_record(root, name, action, time.perf_counter() - began, error=message)
                if verbose:
                    print(f"[{i}/{len(names)}] {name}: FAILED: {message}", flush=True)
                continue
            seconds = time.perf_counter() - began
            if info is None:
                line = "kept the monitor already there" if action == "start" else "no images"
            else:
                _keep_record(root, name, action, seconds, **info)
                count = info["dates_used"]
                dates = f"{count} {'dates' if action == 'start' else 'new dates'}"
                line = (f"{dates}, to {info['last_date']}, {info['new']:,} new alert pixels, {seconds:.1f} s")
            if verbose:
                print(f"[{i}/{len(names)}] {name}: {line}", flush=True)
    if alerts is not None:
        try:
            _mosaics(alerts)
        except Exception as e:  # the tiles are done: the next run builds them
            warnings.warn(f"the mosaics of {alerts} were not built: {type(e).__name__}: {e}", UserWarning, stacklevel=2)
    if verbose:
        print(f"{len(names)} tiles: {len(result.done)} {'created' if action == 'start' else 'with new dates'}, "
              f"{len(result.unchanged)} unchanged, {len(result.kept)} kept, {len(result.no_images)} without images, "
              f"{len(result.failed)} failed", flush=True)


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------

def monitors_status(root: Any) -> pd.DataFrame:
    """One row per tile of ``root``: ``tile``, ``method``, ``last_date``, ``dates``, ``monitored`` pixels,
    ``days_behind`` the newest ``last_date``, ``size_mb``, ``generation`` and ``error`` (of the
    last attempt if it failed, or of reading the monitor). Only the manifests are read."""
    root = _folder(root)
    if not root.is_dir():
        raise ValueError(f"no monitor in {root}: not a folder")
    monitors = set(_monitors(root))
    records = root / RECORDS
    names = set(monitors)
    if records.is_dir():  # tiles whose start failed have a record and no monitor
        names |= {f.stem for f in records.glob("*.json") if _record(root, f.stem).get("ok") is False}
    rows = []
    for name in sorted(names):
        row: Dict[str, Any] = dict(tile=name, method=None, last_date=pd.NaT, dates=None, monitored=None, days_behind=None,
                                   size_mb=_size(root / name) / 1e6, generation=None, error=None)
        record = _record(root, name)
        if record.get("ok") is False:
            row["error"] = record.get("error")
        if name in monitors:
            try:
                folder = Folder(root / name)
                generation = folder.current()
                manifest = folder.manifest(generation)
                row.update(method=manifest["method"], last_date=pd.Timestamp(_to_dates(np.array(manifest["dates"][-1:]))[0]),
                           dates=len(manifest["dates"]), generation=generation,
                           monitored=sum(b["modelled"] for b in manifest["blocks"].values()))
            except Exception as e:  # a damaged tile is a row, not the end of the table
                row["error"] = f"{type(e).__name__}: {e}"[-4000:]
        rows.append(row)
    table = pd.DataFrame(rows, columns=["tile", "method", "last_date", "dates", "monitored", "days_behind", "size_mb",
                                        "generation", "error"])
    table["last_date"] = pd.to_datetime(table["last_date"])
    table["days_behind"] = (table["last_date"].max() - table["last_date"]).dt.days
    return table.astype({c: "Int64" for c in ("dates", "monitored", "days_behind", "generation")})


def describe(root: Any, table: pd.DataFrame, shown: int = 10) -> str:
    """What ``zeit monitor status`` prints for a folder of monitors."""
    lines = [f"Monitors in {_folder(root)}: {len(table)} tiles, {table['size_mb'].sum():,.1f} MB"]
    newest = table["last_date"].max()
    if pd.notna(newest):
        lines.append(f"  Newest date: {newest.date()}, {int((table['days_behind'] == 0).sum())} tiles there, "
                     f"{int(table['dates'].sum()):,} dates and {int(table['monitored'].sum()):,} monitored pixels in all")
    behind = table[table["days_behind"].fillna(0) > 0].sort_values(["days_behind", "tile"], ascending=[False, True])
    if len(behind):
        lines.append(f"  Behind the newest date: {len(behind)}")
        lines += [f"    {r.tile}: {r.days_behind} days (to {r.last_date.date()})"
                  for r in behind.head(shown).itertuples()]
        if len(behind) > shown:
            lines.append(f"    ... and {len(behind) - shown} more")
    failed = table[table["error"].notna()]
    lines.append(f"  Failed: {len(failed)}")
    lines += [f"    {r.tile}: {r.error}" for r in failed.head(shown).itertuples()]
    if len(failed) > shown:
        lines.append(f"    ... and {len(failed) - shown} more")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def _folder(path: Any) -> Path:
    return Path(os.path.abspath(os.path.expanduser(os.fspath(path))))


def _monitors(root: Path) -> List[str]:
    """The names of the folders of ``root`` that hold a monitor."""
    if not root.is_dir():
        return []
    with os.scandir(root) as entries:
        return sorted(e.name for e in entries if not e.name.startswith(".") and e.is_dir()
                      and os.path.exists(os.path.join(e.path, "current.json")))


def _tifs(folder: str) -> List[str]:
    with os.scandir(folder) as entries:
        return sorted(e.path for e in entries if not e.name.startswith(".") and e.name.lower().endswith(".tif")
                      and e.is_file())


def _sources(images: Any) -> Dict[str, Any]:
    """{tile: what is read for it}."""
    if isinstance(images, Mapping):
        for name in images:
            if not isinstance(name, str) or not name or name.startswith(".") or "/" in name or "\\" in name:
                raise ValueError(f"a tile's name is that of a folder, without separators or a leading dot: {name!r}")
        return dict(images)
    folder = os.path.expanduser(os.fspath(images))
    if not os.path.isdir(folder):
        raise ValueError(f"images={images!r}: a folder of tiles, or a dict")
    found: Dict[str, str] = {}
    with os.scandir(folder) as entries:
        entries = sorted(entries, key=lambda e: e.name)
    for entry in entries:
        if entry.name.startswith("."):
            continue
        if entry.is_dir():
            if not _tifs(entry.path):
                continue
            name = entry.name
        elif entry.name.lower().endswith(".tif"):
            name = entry.name[:-4]
        else:
            continue
        if name in found:
            raise ValueError(f"the tile {name!r} is both a file and a folder in {folder}: keep one")
        found[name] = entry.path
    return found


def _check_qa(qa: Any) -> None:
    if qa is not None and not isinstance(qa, str):
        raise ValueError(f"qa= with many tiles is the name of a band of their images (such as 'fmask'), one for all, "
                         f"not {type(qa).__name__}")


def _open(source: Any, chunk: int, qa: Optional[str] = None) -> Any:
    """The images of one tile, lazy. ``qa``: the name of the Fmask band."""
    from ._load import load_raster

    if not isinstance(source, (str, os.PathLike)):
        return source
    path = os.path.expanduser(os.fspath(source))
    chunks = {"time": -1, "band": -1, "y": chunk, "x": chunk}
    if not os.path.isdir(path):
        return load_raster(path, chunks=chunks)
    files = _tifs(path)
    if not files:
        raise FileNotFoundError(f"no .tif file in {path}")
    cubes: List[xr.DataArray] = []
    for file in files:
        cube = load_raster(file, chunks=chunks, masked=False)
        if "band" in cube.dims:
            cube = _masked_bands(cube, qa)
        else:
            cube = load_raster(file, chunks=chunks, masked=True)  # NaN: the files may differ in their NoData
        several = "band" in cube.dims
        if "time" not in cube.coords:
            found = find_date(os.path.splitext(os.path.basename(file))[0])
            if found is None or "time" in cube.dims or cube.ndim != (3 if several else 2):
                raise ValueError(f"{file}: no date in its bands or its name")
            cube = cube.assign_coords(time=found[0])
        if "time" not in cube.dims:
            cube = cube.expand_dims("time")
        if "band" in cube.coords and cube.coords["band"].ndim == 0 and not isinstance(cube.band.values.item(), str):
            cube = cube.drop_vars("band")
        if cubes:
            labels, first = (_band_names(c) for c in (cube, cubes[0]))
            if labels != first:
                raise ValueError(f"{file} has {_said(labels)} and {files[0]} {_said(first)}: give the same bands, "
                                 "in the same order")
            for key in ("scale_factor", "add_offset", "spatial_normalize"):
                if cube.attrs.get(key) != cubes[0].attrs.get(key):
                    raise ValueError(f"{file} and {files[0]} differ in {key}")
            try:
                _check_grid(_grid_of(cubes[0], False), _grid_of(cube, False), file)
            except ValueError as e:
                raise ValueError(str(e).replace("than the training", f"than {files[0]}")) from None
        cubes.append(cube)
    return xr.concat(cubes, dim="time", coords="minimal", compat="override", join="override",
                     combine_attrs="override")


def _masked_bands(cube: xr.DataArray, qa: Optional[str]) -> xr.DataArray:
    """A file of several bands with its NoData as NaN, so that files with different ones can be
    joined. Not in the ``qa`` band when the NoData is an Fmask code: with NoData 0, the 0 of clear
    land is a value (a pixel without data is NaN in the other bands, which is no observation)."""
    nodata = cube.rio.nodata
    if nodata is None or np.isnan(nodata):
        return cube
    keep = cube != nodata
    if qa is not None and nodata in (0, 1, 2, 3, 4) and "band" in cube.coords:
        keep = keep | (cube.band.astype(str) == qa)
    return cube.where(keep).transpose(*cube.dims).rio.write_nodata(np.nan)


def _band_names(cube: xr.DataArray) -> Optional[List[str]]:
    """The names of the bands of a file of several, None of one."""
    return [str(b) for b in cube.band.values] if "band" in cube.dims else None


def _said(names: Optional[List[str]]) -> str:
    return "one band" if names is None else f"the bands {names}"


def _mask(mask: Any, name: str) -> Any:
    """The mask of one tile; a tile without its own fails."""
    if mask is None:
        return None
    if isinstance(mask, Mapping):
        if name not in mask:
            raise ValueError(f"no mask for the tile {name} in mask=")
        value = mask[name]
    else:
        value = os.path.join(os.path.expanduser(os.fspath(mask)), f"{name}.tif")
    if not isinstance(value, (str, os.PathLike)):
        return value
    from ._load import load_raster

    if not os.path.isfile(value):
        raise FileNotFoundError(f"no mask for the tile {name}: {value}")
    return load_raster(value, masked=True, chunks=False).fillna(0)


# ---------------------------------------------------------------------------
# Records and outputs
# ---------------------------------------------------------------------------

def _record(root: Path, name: str) -> dict:
    try:
        data = json.loads((root / RECORDS / f"{name}.json").read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _keep_record(root: Path, name: str, action: str, seconds: float, *, last_date: Optional[str] = None,
                 dates_used: int = 0, new: int = 0, error: Optional[str] = None) -> None:
    data = dict(tile=name, at=_now(), host=socket.gethostname(), action=action, ok=error is None, error=error,
                last_date=last_date, dates_used=dates_used, seconds=round(seconds, 3), new=new)
    try:
        _write_json(root / RECORDS / f"{name}.json", data)
    except Exception as e:  # the state is the record that counts
        warnings.warn(f"{name}: the record of the run was not written: {e}", UserWarning, stacklevel=2)


def _size(folder: Path) -> int:
    """The bytes of a state: the files of the folder and of its model/, state/ and queue/."""
    total = 0
    for place in (folder, folder / "model", folder / "state", folder / "queue"):
        try:
            with os.scandir(place) as entries:
                total += sum(e.stat().st_size for e in entries if e.is_file())
        except OSError:  # not there, or a file removed meanwhile
            pass
    return total


def _replace(source: Any, target: Any) -> None:
    for attempt in range(100):
        try:
            os.replace(source, target)
            return
        except PermissionError:  # Windows: someone is reading it
            if attempt == 99:
                raise
            time.sleep(0.02)


def _temporary(name: str) -> str:
    """A hidden name of this thread alone, without a dot after the first (save_raster takes one for
    an extension)."""
    return "." + f"{name}-{socket.gethostname()}-{os.getpid()}-{threading.get_ident()}".replace(".", "_")


def _save_alerts(maps: xr.Dataset, alerts: Path, name: str, n_jobs: int) -> None:
    """``alerts/<tile>/<variable>.tif``, each file whole for who reads it meanwhile. The maps are
    in memory: their files are written at once, most of the time of an update otherwise."""
    import rasterio

    from ._save import save_raster
    from ._threads import resolve

    part = alerts / _temporary(name)
    try:
        part.mkdir(parents=True)
        with ThreadPoolExecutor(min(resolve(n_jobs), len(maps.data_vars))) as pool:
            list(pool.map(lambda v: save_raster(maps[v], part / f"{v}.tif"), maps.data_vars))
        target = alerts / name
        target.mkdir(exist_ok=True)
        for file in sorted(part.iterdir()):
            with rasterio.open(file) as src:
                floating, has = src.dtypes[0].startswith("float"), src.nodata is not None
            if floating and not has:  # a tile without a gap: its mosaic still has NaN where no tile is
                with rasterio.open(file, "r+") as dst:
                    dst.nodata = np.nan
            _replace(file, target / file.name)
    finally:
        shutil.rmtree(part, ignore_errors=True)


def _mosaics(alerts: Path) -> None:
    """One VRT per variable and CRS over every tile in ``alerts``, with relative paths."""
    import rasterio

    if not alerts.is_dir():
        return
    with os.scandir(alerts) as entries:
        tiles = sorted(e.name for e in entries if not e.name.startswith(".") and e.is_dir())
    found: List[Tuple[str, Dict[Any, List[Path]]]] = []
    for variable in (*_MAPS, "mode"):  # mode: of S-CCD alone
        groups: Dict[Any, List[Path]] = {}
        for tile in tiles:
            file = alerts / tile / f"{variable}.tif"
            if not file.is_file():
                continue
            try:
                with rasterio.open(file) as src:
                    crs = src.crs
            except rasterio.errors.RasterioError as e:
                warnings.warn(f"{file} left out of the mosaic: {e}", UserWarning, stacklevel=2)
                continue
            if crs is not None:
                groups.setdefault(crs.to_wkt(), []).append(file)
        found.append((variable, groups))
    for variable, groups in found:
        if not groups:
            continue
        written = set()
        for i, (wkt, files) in enumerate(sorted(groups.items()), 1):
            suffix = ""
            if len(groups) > 1:
                code = rasterio.crs.CRS.from_wkt(wkt).to_epsg()
                suffix = f"_CRS{i}" if code is None else f"_EPSG{code}"
            written.add(f"{variable}{suffix}.vrt")
            try:
                _vrt(files, alerts / f"{variable}{suffix}.vrt")
            except ValueError as e:  # e.g. magnitude of one band in some tiles and of six in others
                warnings.warn(f"the mosaic {variable}{suffix}.vrt was not built: {e}", UserWarning, stacklevel=2)
        for old in alerts.glob(f"{variable}*.vrt"):  # of another number of CRS
            rest = old.stem[len(variable):]
            if old.name not in written and (not rest or rest.startswith(("_EPSG", "_CRS"))):
                old.unlink(missing_ok=True)


def _vrt(files: List[Path], path: Path) -> None:
    from xml.sax.saxutils import escape

    from ._vrt import build_vrt

    part = path.parent / _temporary(path.name)
    try:
        build_vrt(files, part)  # writes absolute paths
        text = part.read_text(encoding="utf-8")
        for file in files:
            relative = file.relative_to(path.parent).as_posix()
            text = text.replace(f'relativeToVRT="0">{escape(str(file.absolute()))}<',
                                f'relativeToVRT="1">{escape(relative)}<')
        part.write_text(text, encoding="utf-8")
        _replace(part, path)
    finally:
        part.unlink(missing_ok=True)
