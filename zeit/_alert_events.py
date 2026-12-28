"""The alerts of zeit.monitor as events: a log of the confirmed losses, one row per pixel and loss,
and the polygons of those that are neighbours in space and near in time. Experimental.

The events are computed from the whole log each time, so they do not depend on how the dates were
split into updates, and they are carried from one update to the next without a state of their own.
"""

import math
import os
import tempfile
from pathlib import Path
from typing import Any, NamedTuple, Optional

import numpy as np
import pandas as pd
import xarray as xr

from .vector import _area_kind, _area_samples, _interpolate, _nominal_area, _pyproj_crs

__all__ = ["AlertLog", "alert_events"]

_COLUMNS = ("id", "first_date", "last_date", "confirmed", "updated", "pixels", "area_ha")
_KEY = ["col", "row", "alert_date", "confirm_date"]
_META = b"zeit_alert_log"
_SHEET = 2048  # the side of the raster of labels that takes many events: 16 MB of int32


class _Cells(NamedTuple):
    """The grid of a log. Cell (col, row) spans ``x0 + col * dx`` to ``x0 + (col + 1) * dx`` and the same
    in y: rows grow with y, whatever the order of the maps."""
    crs: Optional[str]  # WKT
    dx: float
    dy: float
    x0: float
    y0: float


def _empty_hits() -> pd.DataFrame:
    none = np.array([], dtype=np.int64)
    dates = none.view("datetime64[ns]")
    return pd.DataFrame({"col": none, "row": none, "alert_date": dates, "confirm_date": dates})


def _stack(parts: list) -> pd.DataFrame:
    """The hits of all the parts. Empty ones are left out: pandas warns on their dates."""
    full = [p for p in parts if len(p)]
    return pd.concat(full, ignore_index=True) if full else _empty_hits()


def _same_crs(a: Optional[str], b: Optional[str]) -> bool:
    if a is None or b is None:
        return a is b
    from rasterio.crs import CRS

    return CRS.from_user_input(a) == CRS.from_user_input(b)


def _indices(cells: _Cells, grid: _Cells, x: np.ndarray, y: np.ndarray):
    """(col, row) in ``cells`` of the centres ``x`` and ``y`` of pixels of ``grid``, which must be the
    same grid but for its extent."""
    if not _same_crs(cells.crs, grid.crs):
        raise ValueError("the alerts are in another CRS than the log")
    if not np.allclose((grid.dx, grid.dy), (cells.dx, cells.dy), rtol=1e-6, atol=0):
        raise ValueError(f"the alerts have pixels of {grid.dx:g} x {grid.dy:g} and the log of "
                         f"{cells.dx:g} x {cells.dy:g}")
    out = []
    for centres, origin, step, edge in ((x, cells.x0, cells.dx, grid.x0), (y, cells.y0, cells.dy, grid.y0)):
        at = (np.append(centres, edge + step / 2) - origin) / step - 0.5  # the edge: checked without a pixel too
        whole = np.round(at)
        if np.any(np.abs(at - whole) > 1e-3):
            raise ValueError("the alerts are not aligned with the grid of the log")
        out.append(whole[:-1].astype(np.int64))
    return out


def _axis(values: np.ndarray, stored: Optional[float], name: str) -> float:
    """The size of the pixels along a coordinate of cell centres."""
    if values.size > 1:
        steps = np.diff(values)
        step = (values[-1] - values[0]) / (values.size - 1)
        if step == 0 or not np.allclose(steps, step, rtol=0, atol=1e-3 * abs(step)):
            raise ValueError(f"the {name} coordinates of the alerts are not regularly spaced")
    elif stored is not None:
        step = stored
    else:
        raise ValueError(f"the size of the pixels is unknown: one {name} and no transform")
    return abs(float(step))


def _grid_and_hits(alerts: xr.Dataset, log: Optional[_Cells]):
    """The grid of the alerts of a monitor and the centres and dates of their new losses."""
    names = ["new", "alert", "alert_date", "confirm_date", "last_observation"]
    if not isinstance(alerts, xr.Dataset) or any(n not in alerts for n in names):
        raise TypeError("the alerts are the Dataset of zeit.monitor or Monitor.update")
    maps = alerts[names]
    if set(maps["new"].dims) != {"y", "x"} or not {"x", "y"} <= set(maps.coords):
        raise ValueError(f"the alerts must be (y, x) maps with coordinates, got {maps['new'].dims}")
    crs = _pyproj_crs(maps["new"].rio.crs)
    x, y = (np.asarray(maps[d].values, dtype=np.float64) for d in ("x", "y"))
    stored = maps["new"].rio.transform() if min(x.size, y.size) == 1 else None
    if stored is not None and stored.is_identity:
        stored = None
    # one row or column: the size of its pixels from its transform, or that of the log
    dx = _axis(x, stored.a if stored is not None else None if log is None else log.dx, "x")
    dy = _axis(y, stored.e if stored is not None else None if log is None else log.dy, "y")
    grid = _Cells(None if crs is None else crs.to_wkt(), dx, dy, float(x.min() - dx / 2), float(y.min() - dy / 2))

    # one row of blocks at a time, so that lazy maps of a large tile are never whole in memory
    chunks = maps["new"].chunksizes.get("y", (y.size,))
    parts, start = [], 0
    for size in chunks:
        part = maps.isel(y=slice(start, start + size)).compute().transpose("y", "x")
        start += size
        rows, cols = np.nonzero(part["new"].values)
        if not len(rows):
            continue
        # alert 1 with new: the maps' dates are those of the pending loss, not of the confirmed one
        over = part["alert"].values[rows, cols] == 1
        last = part["last_observation"].values[rows, cols]
        dates = {n: np.where(over, last, part[n].values[rows, cols]).astype("datetime64[ns]")
                 for n in ("alert_date", "confirm_date")}
        parts.append(pd.DataFrame(dict(x=part["x"].values[cols].astype(np.float64),
                                       y=part["y"].values[rows].astype(np.float64), **dates)))
    none = _empty_hits().rename(columns={"col": "x", "row": "y"})
    return grid, pd.concat(parts, ignore_index=True) if parts else none


class AlertLog:
    """The confirmed losses of a monitor, pixel by pixel, from which its events come. **Experimental.**

    Give it the alerts of each update with :meth:`add` and ask for the polygons with :meth:`events`.
    One row is kept per pixel and confirmed loss: the centre of the pixel, ``alert_date`` (the first
    observation of the loss) and ``confirm_date``.

    Parameters
    ----------
    path
        A Parquet file that keeps the log: opened when it exists, written by each :meth:`add` or
        :meth:`rewind` that changes something (to a temporary file that then replaces it, so that a
        crash keeps the old one). None (default): in memory. Only one process writes a file at a time.

    Examples
    --------
    >>> mon = zeit.open_monitor("state/20LKP")
    >>> log = zeit.AlertLog("state/20LKP.parquet")
    >>> log.add(mon.update(new_images))
    >>> log.events(days=120, min_area_ha=1).to_file("events.gpkg")
    """

    def __init__(self, path: Any = None):
        self.path = None if path is None else Path(path)
        self._cells: Optional[_Cells] = None
        self._hits = _empty_hits()
        if self.path is not None and self.path.exists():
            self._read()

    def __len__(self) -> int:
        return len(self._hits)

    def __repr__(self) -> str:
        where = "" if self.path is None else f", in {self.path}"
        return f"<zeit.AlertLog: {len(self)} losses{where}>"

    def add(self, alerts: xr.Dataset) -> int:
        """Records the pixels of ``alerts.new``.

        Adding the same update twice changes nothing. The alerts of another CRS or pixel size, or
        of a grid not aligned with that of the log, are an error; other extents of the same grid
        (tiles) are not.

        Give it the alerts of every update, since ``new`` is True in that update alone. Of two
        losses of a pixel confirmed in one update only the latest is recorded. When the confirmed
        loss is already over and another one is pending (``alert`` 1 with ``new``), the maps do not
        have its dates: ``last_observation`` is recorded as both.

        Parameters
        ----------
        alerts
            What ``Monitor.update`` or ``Monitor.alerts`` returns, of any method (lazy or not).

        Returns
        -------
        int
            The number of rows added.
        """
        grid, found = _grid_and_hits(alerts, self._cells)
        cells = grid if self._cells is None else self._cells
        col, row = _indices(cells, grid, found.x.to_numpy(), found.y.to_numpy())
        new = pd.DataFrame({"col": col, "row": row, "alert_date": found.alert_date,
                            "confirm_date": found.confirm_date})
        hits = _stack([self._hits, new]).drop_duplicates(_KEY, ignore_index=True)
        added = len(hits) - len(self._hits)
        if added or self._cells is None:
            if self.path is not None:
                self._write(cells, hits)
            self._cells, self._hits = cells, hits  # only once the file has it
        return added

    def rewind(self, date: Any) -> int:
        """Takes out the losses confirmed after ``date``, for a monitor that goes back to an earlier
        generation (``zeit.open_monitor(at=)``). **Experimental.**

        What the kept generation confirmed is not after its ``last_date``, and all that the abandoned
        ones confirmed is after it, so give it that date::

            mon = zeit.open_monitor("state/20LKP", at="2026-10-01")
            log.rewind(mon.last_date)
            log.add(mon.update(images))

        It takes the losses of all pixels, so the log must be that of one monitor alone.

        Parameters
        ----------
        date
            The last day kept (the time of day does not count).

        Returns
        -------
        int
            The number of rows taken out.
        """
        day = None
        if not isinstance(date, (int, float, np.number)):  # pandas would take a number as nanoseconds since 1970
            try:
                day = pd.Timestamp(date)
            except (ValueError, TypeError):
                pass
        if day is None or pd.isna(day):
            raise ValueError(f"rewind: {date!r} is not a date")
        later = self._hits.confirm_date.to_numpy().astype("datetime64[D]") > np.datetime64(day.date(), "D")
        removed = int(later.sum())
        if removed:
            hits = self._hits[~later].reset_index(drop=True)
            if self.path is not None:
                self._write(self._cells, hits)
            self._hits = hits
        return removed

    def events(self, *, days: float = 120, min_area_ha: float = 1.0):
        """The events of the log, see :func:`zeit.alert_events`. **Experimental.**"""
        return alert_events(self, days=days, min_area_ha=min_area_ha)

    def _write(self, cells: _Cells, hits: pd.DataFrame) -> None:
        import json

        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.table({"x": cells.x0 + (hits.col.to_numpy() + 0.5) * cells.dx,
                          "y": cells.y0 + (hits.row.to_numpy() + 0.5) * cells.dy,
                          "alert_date": hits.alert_date.to_numpy(), "confirm_date": hits.confirm_date.to_numpy()})
        table = table.replace_schema_metadata({_META: json.dumps(cells._asdict())})
        handle, part = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name, suffix=".part")
        os.close(handle)
        try:
            pq.write_table(table, part)
            os.replace(part, self.path)
        finally:
            if os.path.exists(part):
                os.remove(part)

    def _read(self) -> None:
        import json

        import pyarrow.parquet as pq

        with pq.ParquetFile(self.path) as file:
            table = file.read()
        meta = (table.schema.metadata or {}).get(_META)
        if meta is None:
            raise ValueError(f"{self.path} is not a log of zeit.AlertLog")
        cells = _Cells(**json.loads(meta))
        col, row = _indices(cells, cells, table["x"].to_numpy(), table["y"].to_numpy())
        dates = {n: table[n].to_numpy().astype("datetime64[ns]") for n in ("alert_date", "confirm_date")}
        self._cells, self._hits = cells, pd.DataFrame(dict(col=col, row=row, **dates))


def alert_events(logs: Any, *, days: float = 120, min_area_ha: float = 1.0):
    """The events of one or several logs of alerts, as polygons. **Experimental.**

    Two losses are of one event when their pixels touch (8 directions) or are the same and their
    ``alert_date`` differ by at most ``days``. With the logs of several tiles of one grid, an event on
    the border of two tiles is one, and the losses that two overlapping tiles both have count once.

    The ``id`` of an event is the confirmation date and the pixel centre of its first confirmed
    loss (the north-west one of that date), so it keeps it while it grows, and when two events meet
    the one of the older stays. This holds while what is added is confirmed after what was there; a
    tile added later with older dates can change an ``id``.

    Parameters
    ----------
    logs
        An :class:`zeit.AlertLog` or the path of its file, or a sequence of them.
    days
        The most days between the alerts of two neighbours of one event.
    min_area_ha
        Events smaller than this are left out of the result (not out of the logs).

    Returns
    -------
    geopandas.GeoDataFrame
        In the CRS of the logs, sorted by ``confirmed`` then ``id``: ``id``, ``first_date`` and
        ``last_date`` (of the alerts), ``confirmed`` and ``updated`` (the first and last
        confirmation), ``pixels``, ``area_ha`` (the area of its pixels as ``zeit.pixel_area``
        measures it) and ``geometry`` (the pixels' squares; a MultiPolygon when they touch at
        corners only).
    """
    if not days >= 0:
        raise ValueError(f"days must be 0 or more, got {days}")
    if not min_area_ha >= 0:
        raise ValueError(f"min_area_ha must be 0 or more, got {min_area_ha}")
    cells, hits = _gather(logs)
    if not len(hits):
        return _frame(cells, {name: [] for name in _COLUMNS}, [])
    col, row = hits.col.to_numpy(), hits.row.to_numpy()
    first, confirm = (hits[n].to_numpy().astype("datetime64[ns]") for n in ("alert_date", "confirm_date"))
    label = _components(col, row, first.astype(np.int64) // 1_000_000_000, int(min(days, 1e9) * 86_400))

    found = pd.DataFrame({"label": label, "col": col, "row": row, "first": first, "confirm": confirm})
    events = found.groupby("label").agg(first_date=("first", "min"), last_date=("first", "max"),
                                        confirmed=("confirm", "min"), updated=("confirm", "max"))
    pixels = found[["label", "row", "col"]].drop_duplicates().sort_values("label", kind="stable")
    area = _areas(cells, pixels.col.to_numpy(), pixels.row.to_numpy())
    events["pixels"] = np.bincount(pixels.label, minlength=len(events))
    events["area_ha"] = np.bincount(pixels.label, weights=area, minlength=len(events)) / 1e4

    order = np.lexsort((col, -row, confirm.astype(np.int64), label))
    seed = order[np.r_[True, np.diff(label[order]) != 0]]  # one per label, in the order of the labels
    seeds = pd.DataFrame({"col": col[seed], "row": row[seed], "confirm": confirm[seed], "first": first[seed]})
    # seeds of one pixel and day, far apart in alert_date (tiles that disagree), are numbered
    seeds["turn"] = seeds.sort_values("first", kind="stable").groupby(["col", "row", "confirm"]).cumcount()

    events = events[events.area_ha >= min_area_ha].copy()
    events["id"] = _ids(cells, seeds.iloc[events.index])  # the kept ones: writing text is slow
    pixels = pixels[pixels.label.isin(events.index)]
    events = events.sort_values(["confirmed", "id"])
    geometry = _geometries(cells, pixels, events.index.to_numpy())
    return _frame(cells, {name: events[name].to_numpy() for name in _COLUMNS}, geometry)


def _gather(logs: Any):
    """The grid and the hits of all the logs, in the cells of the first, without repetitions."""
    if isinstance(logs, (AlertLog, str, os.PathLike)):
        logs = [logs]
    cells, parts = None, []
    for log in logs:
        if not isinstance(log, AlertLog):
            if not os.path.exists(log):
                raise FileNotFoundError(f"no log of alerts in {log}")
            log = AlertLog(log)
        if log._cells is None:
            continue
        if cells is None:
            cells = log._cells
        own = log._cells
        col, row = _indices(cells, own, own.x0 + (log._hits.col.to_numpy() + 0.5) * own.dx,
                            own.y0 + (log._hits.row.to_numpy() + 0.5) * own.dy)
        parts.append(log._hits.assign(col=col, row=row))
    hits = _stack(parts)
    return cells, hits.drop_duplicates(_KEY, ignore_index=True) if len(parts) > 1 else hits


def _components(col: np.ndarray, row: np.ndarray, time: np.ndarray, within: int) -> np.ndarray:
    """A label from 0 for each hit: the connected components of the hits of the same or neighbouring
    pixels (8 directions) whose ``time`` differ by at most ``within``."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(col)
    times, rank = np.unique(time, return_inverse=True)
    width = int(col.max() - col.min()) + 3  # a column free on each side: neighbours never wrap
    cell = (row - row.min()) * width + (col - col.min() + 1)
    key = cell * len(times) + rank
    order = np.argsort(key, kind="stable")
    key, cell, time = key[order], cell[order], time[order]

    # in one pixel, sorted by time, the next hit is enough
    near = np.flatnonzero((cell[1:] == cell[:-1]) & (time[1:] - time[:-1] <= within))
    ends = [(near, near + 1)]
    low = np.searchsorted(times, time - within, side="left")
    high = np.searchsorted(times, time + within, side="right")
    for step in (1, width - 1, width, width + 1):  # half of the 8 neighbours: the links go both ways
        base = (cell + step) * len(times)
        start = np.searchsorted(key, base + low)
        count = np.searchsorted(key, base + high) - start
        a = np.repeat(np.arange(n), count)
        b = np.arange(count.sum()) + np.repeat(start - (np.cumsum(count) - count), count)
        ends.append((a, b))
    a, b = (np.concatenate(side) for side in zip(*ends))
    graph = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n))
    labels = np.empty(n, np.int64)
    labels[order] = connected_components(graph, directed=False)[1]
    return labels


def _transform(cells: _Cells):
    """Of the cells as (col, row): y grows with the row."""
    from affine import Affine

    return Affine(cells.dx, 0.0, cells.x0, 0.0, cells.dy, cells.y0)


def _areas(cells: _Cells, col: np.ndarray, row: np.ndarray) -> np.ndarray:
    """The area (m2) of each pixel, as ``zeit.pixel_area`` measures it, over the extent of all."""
    crs, t = _pyproj_crs(cells.crs), _transform(cells)
    if _area_kind(crs) == "geodesic":
        c0, r0 = int(col.min()), int(row.min())
        try:
            sampled = _area_samples(crs, t, c0, r0, int(col.max()) + 1, int(row.max()) + 1)
            return _interpolate(sampled, row - r0, col - c0)
        except Exception:  # noqa: BLE001 - no transformation to the ellipsoid
            pass
    return np.full(len(col), _nominal_area(crs, t))


def _ids(cells: _Cells, seeds: pd.DataFrame) -> np.ndarray:
    """``date_x_y`` of each seed."""
    parts = [pd.Series(pd.DatetimeIndex(seeds.confirm).strftime("%Y%m%d"), dtype=object)]
    for index, origin, step in ((seeds.col, cells.x0, cells.dx), (seeds.row, cells.y0, cells.dy)):
        digits = max(0, math.ceil(-math.log10(step / 1000)))  # decimals enough for degrees
        text = [f"{v:.{digits}f}" for v in origin + (index.to_numpy() + 0.5) * step]
        parts.append(pd.Series([t.rstrip("0").rstrip(".") for t in text] if digits else text, dtype=object))
    turns = pd.Series(["" if t == 0 else f"_{t + 1}" for t in seeds.turn], dtype=object)
    return (parts[0] + "_" + parts[1] + "_" + parts[2] + turns).to_numpy()


def _sheets(widths: np.ndarray, heights: np.ndarray):
    """Packs windows, each with a margin of one cell, into rasters of at most _SHEET x _SHEET, on
    shelves: (events, their left and top cells, height, width) of each. A larger window is alone."""
    big = (widths > _SHEET - 2) | (heights > _SHEET - 2)
    for e in np.flatnonzero(big):
        yield np.array([e]), np.array([0]), np.array([0]), int(heights[e]), int(widths[e])
    order = np.flatnonzero(~big)
    order = order[np.argsort(-heights[order], kind="stable")]
    events, xs, ys, x, y, shelf = [], [], [], 0, 0, 0
    for e, w, h in zip(order.tolist(), (widths[order] + 1).tolist(), (heights[order] + 1).tolist()):
        if x + w > _SHEET:
            x, y, shelf = 0, y + shelf, 0
        if y + h > _SHEET:
            yield np.array(events), np.array(xs), np.array(ys), y, _SHEET
            events, xs, ys, x, y, shelf = [], [], [], 0, 0, 0
        events.append(e), xs.append(x), ys.append(y)
        x, shelf = x + w, max(shelf, h)
    if events:
        yield np.array(events), np.array(xs), np.array(ys), y + shelf, _SHEET


def _geometries(cells: _Cells, pixels: pd.DataFrame, labels: np.ndarray) -> list:
    """The union of the pixel squares of each event of ``labels``, in that order; ``pixels`` holds
    one row per pixel, sorted by label.

    One call of ``shapes`` per event is slow (1 ms each), so the windows of many events are put side
    by side in one raster of labels, and the polygons are built in one go from cell indices."""
    from itertools import chain

    import rasterio
    import shapely
    from rasterio.features import shapes

    label, row, col = (pixels[n].to_numpy() for n in ("label", "row", "col"))
    n = len(labels)
    if not n:
        return []
    starts = np.searchsorted(label, labels, side="left")
    count = np.searchsorted(label, labels, side="right") - starts
    ends = np.cumsum(count)
    begins = ends - count
    taken = np.arange(ends[-1]) + np.repeat(starts - begins, count)  # the pixels of each event, in turn
    row, col = row[taken], col[taken]
    top, bottom = np.maximum.reduceat(row, begins), np.minimum.reduceat(row, begins)
    left, right = np.minimum.reduceat(col, begins), np.maximum.reduceat(col, begins)

    rings, ring_of, owner, at_x, at_y = [], [], [], [], []
    with rasterio.Env():
        for events, xs, ys, height, width in _sheets(right - left + 1, top - bottom + 1):
            sizes = count[events]
            mine = np.arange(sizes.sum()) + np.repeat(begins[events] - (np.cumsum(sizes) - sizes), sizes)
            e = np.repeat(events, sizes)
            sheet = np.zeros((height, width), np.int32)
            sheet[np.repeat(ys, sizes) + top[e] - row[mine], np.repeat(xs, sizes) + col[mine] - left[e]] = e + 1
            place = dict(zip((events + 1).tolist(), zip(xs.tolist(), ys.tolist())))
            for geometry, value in shapes(sheet, mask=sheet > 0, connectivity=4):
                value = int(value)
                x, y = place[value]
                for ring in geometry["coordinates"]:
                    rings.append(ring)
                    ring_of.append(len(owner))
                    at_x.append(x)
                    at_y.append(y)
                owner.append(value - 1)

    ring_of, owner = np.array(ring_of), np.array(owner)
    length = np.fromiter(map(len, rings), np.int64, len(rings))
    xy = np.fromiter(chain.from_iterable(chain.from_iterable(rings)), np.float64, 2 * int(length.sum())).reshape(-1, 2)
    ring = np.repeat(np.arange(len(rings)), length)
    j = xy[:, 0] - np.repeat(at_x, length)  # the corner of the cells within the window of its event
    i = xy[:, 1] - np.repeat(at_y, length)

    # as shapely.geometry.polygon.orient: shells counterclockwise, holes clockwise. The rows go south
    # while y goes north, so the sign of the area here is the opposite of that of the polygon
    first = np.cumsum(length) - length
    cross = np.zeros(len(i))
    cross[:-1] = j[:-1] * i[1:] - j[1:] * i[:-1]
    cross[first + length - 1] = 0
    area = np.add.reduceat(cross, first)
    shell = np.r_[True, ring_of[1:] != ring_of[:-1]]
    turn = (area > 0) == shell
    index = np.arange(len(i))
    index = np.where(np.repeat(turn, length), np.repeat(2 * first + length - 1, length) - index, index)

    event = np.repeat(owner[ring_of], length)
    # from whole cell indices, as the transform of one window gives them
    x = (cells.x0 + left * cells.dx)[event] + j[index] * cells.dx
    y = (cells.y0 + (top + 1) * cells.dy)[event] + i[index] * -cells.dy
    polygons = shapely.polygons(shapely.linearrings(x, y, indices=ring), indices=ring_of)
    order = np.argsort(owner, kind="stable")
    polygons, owner = polygons[order], owner[order]
    parts = np.bincount(owner, minlength=n)
    out = np.empty(n, object)
    one = parts[owner] == 1
    out[owner[one]] = polygons[one]
    several = np.flatnonzero(parts > 1)
    if len(several):
        out[several] = shapely.multipolygons(polygons[~one], indices=np.searchsorted(several, owner[~one]))
    return list(out)


def _frame(cells: Optional[_Cells], columns: dict, geometry: list):
    import geopandas as gpd

    dtypes = dict(id=object, pixels=np.int64, area_ha=np.float64)
    data = {name: np.asarray(columns[name], dtype=dtypes.get(name, "datetime64[ns]")) for name in _COLUMNS}
    return gpd.GeoDataFrame(data, geometry=gpd.GeoSeries(geometry), crs=None if cells is None else cells.crs)
