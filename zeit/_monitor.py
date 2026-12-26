"""``zeit.monitor``: continuous monitoring that goes on from each pixel's saved state. The model
is trained once; every new image is taken alone and gives the map of alerts. Experimental.

The state of the pixels of the mask is a dictionary of columns, one value (or a few rows) per
pixel, in the row-major order of the mask. The functions that compute take and return such
columns and keep nothing, so that a state read block by block from disk can use them as they are.
The engine is ``_core.ewmacd.monitor_*``, in Rust.
"""

import logging
import warnings
from typing import Any, Dict, NamedTuple, Optional, Tuple, Union

import numpy as np
import pandas as pd
import xarray as xr

from ._ewmacd import _check_model, _date_columns, _training_years
from ._load import sorted_by_time
from ._save import _georef_of
from ._series_api import _series_cube
from ._threads import resolve

_log = logging.getLogger(__name__)

ALERTS = ("none", "provisional", "confirmed", "recovered")
NONE, PROVISIONAL, CONFIRMED, RECOVERED = range(4)
NO_MODEL = 255
DIRECTIONS = ("loss", "gain")

Columns = Dict[str, np.ndarray]


class _Grid(NamedTuple):
    """The cells of the monitored data, for checking the new images and labelling the maps."""
    shape: Tuple[int, int]
    y: Optional[np.ndarray]
    x: Optional[np.ndarray]
    crs: Any
    transform: Any
    coords: Dict[str, xr.DataArray]  # y, x and spatial_ref, for the output
    pixel: bool


def monitor(
    data: Any,
    *,
    method: str = "ewmacd",
    train_end: int,
    train_start: Optional[int] = None,
    order: int = 2,
    lmbda: float = 0.3,
    sigmas: float = 3.0,
    persistence: int = 3,
    xbar_train: float = 1.5,
    xbar_monitor: float = 20.0,
    rounding: bool = True,
    low: Optional[float] = None,
    direction: str = "loss",
    mask: Any = None,
    precision: str = "float32",
    dates: Any = None,
    band: Union[str, int, None] = None,
    nodata: Union[float, str, None] = "auto",
    chunks: Any = None,
    n_jobs: int = -1,
) -> "Monitor":
    """Continuous monitoring from a saved state: train once on the history, then give each new
    image to :meth:`Monitor.update`, which returns the map of alerts without reading the past
    again. **Experimental**: the interface and the maps may still change.

    The method is EWMACD (``zeit.ewmacd``: a harmonic model of the training years and an EWMA
    control chart of its residuals), with the same parameters. The model is fitted on the data
    given here, so it holds the whole training period: the updates bring dates of ``train_end``
    on only. After any split of those dates into updates the alerts are the same as those of all
    the dates at once, and the events are those of ``zeit.ewmacd`` (with
    ``precision="float64"``, exactly).

    The dates must be of different days: join the scenes of one overpass first
    (``build_time_series`` does it, ``merge_granules=True``). The state is kept in memory.

    Parameters
    ----------
    data
        The history, one index: as for ``zeit.ewmacd``, or a ``pandas.DataFrame`` with
        ``band=``. It may end before ``train_end`` (nothing monitored yet).
    method
        ``"ewmacd"`` (``"sccd"`` is not implemented yet).
    train_end, train_start, order, lmbda, sigmas, persistence, xbar_train, xbar_monitor, rounding
        As for ``zeit.ewmacd``.
    low
        Values not above it are missing, on the data as given (before ``direction``).
    direction
        ``"loss"``: a loss of vegetation lowers the index (NDVI, NBR). ``"gain"``: it raises it
        (a disturbance index): the sign is changed before the model, and ``magnitude`` comes out
        positive.
    mask
        Boolean (or 0/1) ``(y, x)`` of the pixels to monitor, on the grid of the data; the others
        have no state and are not computed (default: all).
    precision
        ``"float32"`` (compact state) or ``"float64"``.
    dates, band, nodata, chunks, n_jobs
        As for ``zeit.ewmacd``. A dask cube is read block by block of its spatial chunks.

    Returns
    -------
    Monitor
        Its ``alerts`` (and what ``update`` returns) is a ``Dataset`` ``(y, x)``:

        - ``alert``: 0 none, 1 provisional (a loss too short to count yet), 2 confirmed, 3
          recovered (the latest loss is over), 255 no model or outside the mask (NoData);
        - ``alert_date``: the first observation of the latest loss (of the pending one, when
          provisional), NaT without;
        - ``confirm_date``: the observation that confirmed it (NaT while provisional);
        - ``last_observation``: the last clear observation used (NaT without a model);
        - ``new``: a loss was confirmed in this update (the creation counts as the first one).
          With ``alert`` 1, that loss is already over and another one is pending;
        - ``n_anomalies``: the observations of the provisional loss so far, 0 otherwise;
        - ``magnitude``: the most extreme flag of the loss, in multiples of the control limit
          (negative, or positive with ``direction="gain"``); NaN for a provisional loss that is
          still pending and without one.

    Examples
    --------
    >>> ndvi = zeit.load_raster("landsat_ndvi/*.tif")          # the history
    >>> mon = zeit.monitor(ndvi, train_end=2025, mask=forest)  # trained on the years before 2025
    >>> alerts = mon.update(zeit.load_raster("new/*.tif"))     # later, the new images alone
    >>> zeit.save_raster(alerts, "alerts")                     # one GeoTIFF per variable
    >>> alerts.alert.where(alerts.new)                         # what was confirmed now
    """
    from ._embeddings import refuse

    refuse(data, "zeit.monitor")
    if method == "sccd":
        raise NotImplementedError("zeit.monitor: method='sccd' is not implemented yet; use method='ewmacd'")
    if method != "ewmacd":
        raise ValueError(f"method must be 'ewmacd', got {method!r}")
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be 'loss' or 'gain', got {direction!r}")
    if precision not in ("float32", "float64"):
        raise ValueError(f"precision must be 'float32' or 'float64', got {precision!r}")
    _check_model(lmbda, order)

    cube, pixel = _read(data, dates=dates, band=band, nodata=nodata, chunks=chunks)
    times, days = _days(cube)
    if not len(days):
        raise ValueError("no date in the data")
    years, doys = _date_columns(times)
    start, end = _training_years(years, train_start, train_end)
    grid = _grid_of(cube, pixel)
    mask_values = _mask_of(mask, grid)
    params = dict(train_start=start, train_end=end, order=int(order), lmbda=float(lmbda), sigmas=float(sigmas),
                  persistence=int(persistence), xbar_train=float(xbar_train), xbar_monitor=float(xbar_monitor),
                  rounding=bool(rounding), low=None if low is None else float(low), direction=direction,
                  precision=precision)

    model: Columns = {}
    state: Columns = {}
    monitor_start = 0
    total = int(mask_values.sum())
    for values, where in _blocks(cube, mask_values):
        m, s, monitor_start = _train(values, years, doys, days, params, n_jobs)
        _scatter(model, m, where, total)
        _scatter(state, s, where, total)
    return Monitor(method, params, grid, mask_values, model, state, int(monitor_start), days.copy(), n_jobs)


class Monitor:
    """The saved state of :func:`zeit.monitor`, which goes on with new images. Experimental."""

    def __init__(self, method: str, params: Dict[str, Any], grid: _Grid, mask: np.ndarray, model: Columns,
                 state: Columns, monitor_start: int, used: np.ndarray, n_jobs: int) -> None:
        self._method = method
        self._params = params
        self._grid = grid
        self._mask = mask
        self._model = model
        self._state = state
        self._monitor_start = monitor_start
        self._used = used  # the days since 1970-01-01 already taken, sorted
        self._since = 0    # the last date before the latest update: what is confirmed after it is new
        self._n_jobs = n_jobs

    @property
    def method(self) -> str:
        return self._method

    @property
    def params(self) -> Dict[str, Any]:
        return dict(self._params)

    @property
    def dates(self) -> pd.DatetimeIndex:
        """The dates already used, cloudy ones included."""
        return pd.DatetimeIndex(_to_dates(self._used))

    @property
    def last_date(self) -> pd.Timestamp:
        return pd.Timestamp(_to_dates(self._used[-1:])[0])

    @property
    def alerts(self) -> xr.Dataset:
        """The alerts as they are, those of the latest update."""
        columns = _alert_columns(self._model, self._state, self._monitor_start, self._since,
                                 self._params["direction"], self._n_jobs)
        return _to_dataset(columns, self._mask, self._grid, self._attrs())

    def __repr__(self) -> str:
        rows, cols = self._grid.shape
        modelled = int(np.isfinite(self._model["sigma"]).sum())
        return (f"<zeit.Monitor {self._method}: {rows} x {cols} pixels ({modelled} monitored), "
                f"{len(self._used)} dates to {self.last_date.date()}>")

    def update(self, data: Any, *, late: str = "error", dates: Any = None, band: Union[str, int, None] = None,
               nodata: Union[float, str, None] = "auto", chunks: Any = None) -> xr.Dataset:
        """Takes new dates and returns the alerts (see :func:`zeit.monitor`).

        Dates already used (cloudy ones too) are left out, with their count in the log, so
        that running a routine twice changes nothing: with no other date the returned ``new`` is
        False everywhere, and ``alerts`` still has that of the latest update that brought one. A new date older than ``last_date`` cannot
        enter a state that has gone past it: ``late="error"`` (default) raises, ``"skip"`` leaves
        it out with a warning. The data must be on the grid of the training; on any error the
        state is left as it was.
        """
        if late not in ("error", "skip"):
            raise ValueError(f"late must be 'error' or 'skip', got {late!r}")
        cube, pixel = _read(data, dates=dates, band=band, nodata=nodata, chunks=chunks)
        _, days = _days(cube)
        _check_grid(self._grid, _grid_of(cube, pixel))

        used = np.isin(days, self._used)
        older = ~used & (days < self._used[-1])
        if older.any():
            listed = ", ".join(str(d) for d in days[older].astype("datetime64[D]"))
            if late == "error":
                raise ValueError(f"dates older than the last one used ({self.last_date.date()}): {listed}; "
                                 "pass late='skip' to leave them out")
            warnings.warn(f"zeit.monitor: left out the dates older than the last one used "
                          f"({self.last_date.date()}): {listed}", UserWarning, stacklevel=2)
        if used.any():
            _log.info("zeit.monitor: %d of the %d dates already used, ignored", int(used.sum()), len(days))

        take = np.flatnonzero(~used & ~older)
        if not len(take):  # nothing changes, and nothing is new
            alerts = self.alerts
            alerts["new"] = xr.zeros_like(alerts["new"])
            return alerts
        cube, days = cube.isel(time=take), days[take]
        years, doys = _date_columns(pd.DatetimeIndex(cube.time.values))
        state: Columns = {}
        monitor_start = self._monitor_start
        total = int(self._mask.sum())
        for values, where in _blocks(cube, self._mask):
            part, monitor_start = _advance(
                _gather(self._model, where), _gather(self._state, where), self._monitor_start, values,
                years, doys, days, self._params, self._n_jobs)
            _scatter(state, part, where, total)

        # nothing was changed until here
        self._state, self._monitor_start, self._since = state, int(monitor_start), int(self._used[-1])
        self._used = np.concatenate([self._used, days])
        return self.alerts

    def _attrs(self) -> Dict[str, Any]:
        attrs = dict(algorithm="EWMACD", method=self._method, last_date=str(self.last_date.date()))
        attrs.update({k: (int(v) if isinstance(v, bool) else v) for k, v in self._params.items() if v is not None})
        return attrs


# ---------------------------------------------------------------------------
# Computing: columns in, columns out
# ---------------------------------------------------------------------------

def _keywords(params: Dict[str, Any], n_jobs: int) -> Dict[str, Any]:
    # low is applied by _prepare, on the values as given
    return dict(harmonics=params["order"], xbar_train=params["xbar_train"], xbar_monitor=params["xbar_monitor"],
                lmbda=params["lmbda"], sigmas=params["sigmas"], rounding=params["rounding"],
                persistence=max(params["persistence"], 1), n_jobs=resolve(n_jobs))


def _prepare(values: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    """(pixels, dates) as the core takes them: values not above ``low`` missing, then the sign of
    ``direction``."""
    if params["low"] is not None:
        values = np.where(values > params["low"], values, np.nan)
    return -values if params["direction"] == "gain" else values


def _train(values: np.ndarray, years: np.ndarray, doys: np.ndarray, days: np.ndarray, params: Dict[str, Any],
           n_jobs: int) -> Tuple[Columns, Columns, int]:
    from . import _core

    model, state, monitor_start, _ = _core.ewmacd.monitor_start(
        _prepare(values, params), years, doys, days, params["train_start"], params["train_end"],
        precision=params["precision"], **_keywords(params, n_jobs))
    return model, state, monitor_start


def _advance(model: Columns, state: Columns, monitor_start: int, values: np.ndarray, years: np.ndarray,
             doys: np.ndarray, days: np.ndarray, params: Dict[str, Any], n_jobs: int) -> Tuple[Columns, int]:
    from . import _core

    return _core.ewmacd.monitor_update(
        model, state, monitor_start, _prepare(values, params), years, doys, days, params["train_start"],
        params["train_end"], **_keywords(params, n_jobs))


def _alert_columns(model: Columns, state: Columns, monitor_start: int, since: int, direction: str,
                   n_jobs: int) -> Columns:
    """The maps of the pixels of a state; dates as days since 1970-01-01, 0 for none."""
    from . import _core

    e = _core.ewmacd.monitor_events(model, state, monitor_start, n_jobs=resolve(n_jobs))
    modelled = np.isfinite(model["sigma"])
    pending = e["pending_date"] > 0
    latest = e["latest_date"] > 0
    is_open = latest & (e["latest_end"] == 0)

    alert = np.full(modelled.shape, NONE, dtype=np.uint8)
    alert[latest & ~is_open] = RECOVERED
    alert[is_open] = np.where(e["latest_confirm"][is_open] > 0, CONFIRMED, PROVISIONAL)
    alert[pending] = PROVISIONAL
    alert[~modelled] = NO_MODEL

    magnitude = e["latest_severity"].astype(np.float32)
    if direction == "gain":
        magnitude = -magnitude
    magnitude[pending] = np.nan
    return dict(
        alert=alert,
        alert_date=np.where(pending, e["pending_date"], e["latest_date"]),
        confirm_date=np.where(pending, 0, e["latest_confirm"]),
        last_observation=np.where(modelled, e["last_date"], 0),
        new=e["latest_confirm"] > since,
        n_anomalies=np.where(pending, e["n_pending"], 0).astype(np.uint16),
        magnitude=magnitude,
    )


def _scatter(total: Columns, part: Columns, where: np.ndarray, n: int) -> None:
    """Puts the columns of some pixels into those of all ``n`` (the pixels are the last axis)."""
    for name, column in part.items():
        if name not in total:
            total[name] = np.zeros(column.shape[:-1] + (n,), dtype=column.dtype)
        total[name][..., where] = column


def _gather(columns: Columns, where: np.ndarray) -> Columns:
    return {name: np.ascontiguousarray(column[..., where]) for name, column in columns.items()}


def _blocks(cube: xr.DataArray, mask: np.ndarray):
    """(values (pixels, dates), positions of those pixels among the mask's) of each spatial block:
    the whole cube in memory, one dask chunk at a time otherwise. Blocks outside the mask are
    not read."""
    position = (np.cumsum(mask.ravel()) - 1).reshape(mask.shape)
    sizes = cube.chunks[1:] if cube.chunks is not None else ((mask.shape[0],), (mask.shape[1],))
    edges = [np.concatenate([[0], np.cumsum(s)]) for s in sizes]
    for y0, y1 in zip(edges[0][:-1], edges[0][1:]):
        for x0, x1 in zip(edges[1][:-1], edges[1][1:]):
            inside = mask[y0:y1, x0:x1]
            if not inside.any():
                continue
            block = np.asarray(cube.isel(y=slice(y0, y1), x=slice(x0, x1)).values, dtype=np.float64)
            yield np.ascontiguousarray(block[:, inside].T), position[y0:y1, x0:x1][inside]


# ---------------------------------------------------------------------------
# Input and output
# ---------------------------------------------------------------------------

def _read(data: Any, *, dates: Any, band: Any, nodata: Any, chunks: Any) -> Tuple[xr.DataArray, bool]:
    if isinstance(data, pd.DataFrame):
        if band is None:
            if data.shape[1] != 1:
                raise ValueError(f"the DataFrame has the columns {list(data.columns)}; choose one with band=")
            band = data.columns[0]
        if band not in data.columns:
            raise ValueError(f"the DataFrame has no column {band!r}: it has {list(data.columns)}")
        data, band = data[band], None
    cube, pixel = _series_cube(data, dates=dates, band=band, chunks=chunks, nodata=nodata, single_date=True)
    return sorted_by_time(cube), pixel


def _days(cube: xr.DataArray) -> Tuple[pd.DatetimeIndex, np.ndarray]:
    """The dates of the cube and their days since 1970-01-01, one image per day."""
    times = pd.DatetimeIndex(cube.time.values)
    if times.isna().any():
        raise ValueError("the dates have missing values (NaT)")
    days = times.values.astype("datetime64[D]").astype(np.int64)
    repeated = np.unique(days[1:][np.diff(days) == 0])
    if repeated.size:
        listed = ", ".join(str(d) for d in repeated.astype("datetime64[D]"))
        raise ValueError(f"more than one image on {listed}: join the scenes of one overpass first "
                         "(merge_granules, as build_time_series does with merge_granules=True)")
    return times, days


def _grid_of(cube: xr.DataArray, pixel: bool) -> _Grid:
    shape = (cube.sizes["y"], cube.sizes["x"])
    if pixel:
        return _Grid(shape, None, None, None, None, {}, True)
    crs, transform = _georef_of(cube.isel(time=0, drop=True) if cube.sizes["time"] else cube)
    y, x = (np.asarray(cube[d].values) if d in cube.coords else None for d in ("y", "x"))
    coords = {n: cube.coords[n].variable for n in ("y", "x", "spatial_ref") if n in cube.coords}
    return _Grid(shape, y, x, crs, transform, coords, False)


def _same_axis(a: np.ndarray, b: np.ndarray) -> bool:
    """Equal cell centres, within a thousandth of a cell."""
    if a.shape != b.shape:
        return False
    if not np.issubdtype(a.dtype, np.number):
        return bool(np.array_equal(a, b))
    step = np.abs(np.diff(a)).min() if a.size > 1 else 0
    tolerance = 1e-3 * step if step else 1e-9 * max(1.0, float(np.abs(a).max()))
    return bool(np.all(np.abs(a.astype(np.float64) - b.astype(np.float64)) <= tolerance))


def _check_grid(trained: _Grid, new: _Grid, what: str = "the new data") -> None:
    differs = []
    if trained.shape != new.shape:
        differs.append(f"shape {new.shape} instead of {trained.shape}")
    else:
        for name in ("y", "x"):
            a, b = getattr(trained, name), getattr(new, name)
            if a is not None and b is not None and not _same_axis(a, b):
                differs.append(f"{name} coordinates")
    if trained.crs is not None and new.crs is not None:
        from rasterio.crs import CRS

        if CRS.from_user_input(trained.crs) != CRS.from_user_input(new.crs):
            differs.append(f"CRS {new.crs} instead of {trained.crs}")
    if trained.transform is not None and new.transform is not None:
        a, b = tuple(trained.transform)[:6], tuple(new.transform)[:6]
        if not np.allclose(a, b, rtol=0, atol=1e-3 * max(abs(a[0]), abs(a[4]))):
            differs.append(f"transform {b} instead of {a}")
    if differs:
        raise ValueError(f"{what} is on another grid than the training: " + "; ".join(differs))


def _mask_of(mask: Any, grid: _Grid) -> np.ndarray:
    if mask is None:
        return np.ones(grid.shape, dtype=bool)
    if isinstance(mask, xr.DataArray):
        mask = mask.squeeze([d for d in mask.dims if d not in ("y", "x") and mask.sizes[d] == 1], drop=True)
        if set(mask.dims) != {"y", "x"}:
            raise ValueError(f"the mask must be (y, x), got {mask.dims}")
        mask = mask.transpose("y", "x")
        crs, transform = _georef_of(mask)
        y, x = (np.asarray(mask[d].values) if d in mask.coords else None for d in ("y", "x"))
        if not grid.pixel:
            _check_grid(grid, _Grid(mask.shape, y, x, crs, transform, {}, False), "the mask")
    values = np.asarray(mask.values if isinstance(mask, xr.DataArray) else mask)
    if values.shape != grid.shape:
        raise ValueError(f"the mask has the shape {values.shape} and the data {grid.shape}")
    if values.dtype != bool and not np.isin(values, (0, 1)).all():
        raise ValueError("the mask must be boolean, or 0 and 1")
    values = values.astype(bool)
    if not values.any():
        raise ValueError("the mask has no pixel")
    return np.array(values)


def _to_dates(days: np.ndarray) -> np.ndarray:
    """Days since 1970-01-01 as datetime64[ns], NaT for 0."""
    days = np.asarray(days).astype(np.int64)
    out = days.astype("datetime64[D]").astype("datetime64[ns]")
    out[days == 0] = np.datetime64("NaT", "ns")
    return out


def _to_dataset(columns: Columns, mask: np.ndarray, grid: _Grid, attrs: Dict[str, Any]) -> xr.Dataset:
    def full(values: np.ndarray, fill: Any) -> np.ndarray:
        out = np.full(mask.shape, fill, dtype=values.dtype)
        out[mask] = values
        return out

    variables = {
        "alert": full(columns["alert"], NO_MODEL),
        "alert_date": _to_dates(full(columns["alert_date"], 0)),
        "confirm_date": _to_dates(full(columns["confirm_date"], 0)),
        "last_observation": _to_dates(full(columns["last_observation"], 0)),
        "new": full(columns["new"], False),
        "n_anomalies": full(columns["n_anomalies"], 0),
        "magnitude": full(columns["magnitude"], np.nan),
    }
    ds = xr.Dataset({k: (("y", "x"), v) for k, v in variables.items()}, coords=grid.coords, attrs=attrs)
    ds["alert"].attrs.update(flag_values=[0, 1, 2, 3], flag_meanings=" ".join(ALERTS), _FillValue=NO_MODEL)
    if grid.pixel:
        return ds.squeeze(("y", "x"), drop=True)
    if grid.crs is not None:
        ds = ds.rio.write_crs(grid.crs)
    return ds
