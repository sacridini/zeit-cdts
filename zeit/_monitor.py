"""``zeit.monitor``: continuous monitoring that goes on from each pixel's saved state. The model
is trained once; every new image is taken alone and gives the map of alerts. Experimental.

Three methods, EWMACD (here), S-CCD (``_monitor_sccd``) and CUSUM (``_monitor_cusum``): what differs
between them is in one object each (``_Ewmacd``, ``_monitor_sccd.Sccd``, ``_monitor_cusum._Cusum``,
chosen by ``_how``); the generations, the blocks, the threads, the dates and the grid are common.

The state is kept per spatial block of ``BLOCK`` x ``BLOCK`` pixels, in memory or in a folder
(``_monitor_store``): for each block with pixels in the mask, a dictionary of columns, one value
(or a few rows) per pixel of the mask, row by row. The functions that compute take and return
such columns and keep nothing. The engines are ``_core.ewmacd.monitor_*`` and
``_core.sccd.monitor_*``, in Rust; CUSUM is in NumPy.
"""

import json
import logging
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Tuple, Union

import numpy as np
import pandas as pd
import xarray as xr

from ._ewmacd import _check_model, _date_columns, _training_years
from ._load import sorted_by_time
from ._monitor_store import FORMAT, FORMAT_VERSION, Folder, Memory
from ._save import _georef_of
from ._series_api import _series_cube
from ._threads import resolve

_log = logging.getLogger(__name__)

ALERTS = ("none", "provisional", "confirmed", "recovered")
NONE, PROVISIONAL, CONFIRMED, RECOVERED = range(4)
NO_MODEL = 255
DIRECTIONS = ("loss", "gain")
METHODS = ("ewmacd", "sccd", "cusum")
_INDEX = ("ewmacd", "cusum")  # the methods of one index, with a training period
#: The options that not every method takes: name -> (the default of ``monitor``, the methods).
_OPTIONS = {
    "train_start": (None, _INDEX), "order": (2, _INDEX), "lmbda": (0.3, ("ewmacd",)), "sigmas": (None, ("ewmacd",)),
    "persistence": (3, ("ewmacd",)), "xbar_train": (1.5, ("ewmacd",)), "xbar_monitor": (20.0, ("ewmacd",)),
    "xbar_sustained": (True, ("ewmacd",)), "rounding": (True, ("ewmacd",)), "low": (None, _INDEX),
    "band": (None, _INDEX), "slack": (None, ("cusum",)), "limit": (None, ("cusum",)), "clip": (None, ("cusum",)),
    **{name: (None, ("sccd",)) for name in ("qa", "bands", "conse", "prob_threshold", "outlier_prob", "max_angle",
                                            "detection_bands", "tmask_bands", "valid_range", "scale", "max_queue")},
}
SIGMAS, SIGMAS_NORMALIZED = 3.0, 11.0   # the defaults for a plain series (Brooks') and a normalized one (measured)
BLOCK = 512             # the side of the blocks of a new monitor's state
MEMORY = 2 << 30        # the values of the blocks read at once: blocks x pixels x dates x 8 bytes
_MAPS = {"alert": (np.uint8, NO_MODEL), "alert_date": ("datetime64[ns]", np.datetime64("NaT", "ns")),
         "confirm_date": ("datetime64[ns]", np.datetime64("NaT", "ns")),
         "last_observation": ("datetime64[ns]", np.datetime64("NaT", "ns")), "new": (bool, False),
         "n_anomalies": (np.uint16, 0), "magnitude": (np.float32, np.nan)}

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
    train_end: Optional[int] = None,
    train_start: Optional[int] = None,
    order: int = 2,
    lmbda: float = 0.3,
    sigmas: Optional[float] = None,
    persistence: int = 3,
    xbar_train: float = 1.5,
    xbar_monitor: float = 20.0,
    xbar_sustained: bool = True,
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
    path: Any = None,
    keep: int = 2,
    compression: Optional[str] = "lz4",
    overwrite: bool = False,
    qa: Any = None,
    bands: Any = None,
    conse: Optional[int] = None,
    prob_threshold: Optional[float] = None,
    outlier_prob: Optional[float] = None,
    max_angle: Optional[float] = None,
    detection_bands: Any = None,
    tmask_bands: Any = None,
    valid_range: Optional[tuple] = None,
    scale: Union[float, str, None] = None,
    max_queue: Optional[int] = None,
    slack: Optional[float] = None,
    limit: Optional[float] = None,
    clip: Optional[float] = None,
) -> "Monitor":
    """Continuous monitoring from a saved state: give the history once, then each new image to
    :meth:`Monitor.update`, which returns the map of alerts without reading the past again.
    **Experimental**: the interface and the maps may still change.

    Three methods. ``"ewmacd"`` (``zeit.ewmacd``: a harmonic model of the training years and an EWMA
    control chart of its residuals) watches one index. The model is fitted on the data given here,
    so it holds the whole training period: the updates bring dates of ``train_end`` on only. After
    any split of those dates into updates the alerts are the same as those of all the dates at
    once, and the events are those of ``zeit.ewmacd`` with the same ``xbar_sustained`` (with
    ``precision="float64"``, exactly).

    ``"sccd"`` (``zeit.sccd``: a harmonic state-space model of every band, updated by a Kalman
    filter) watches every pixel of the mask on several bands, has no training period, and finds
    the changes of the whole series given. After any split of the dates into updates the state is
    the same, bit for bit. With ``precision="float64"``, and while the queue does not pass
    ``max_queue``, the breaks are those of ``zeit.sccd(causal=True)`` with the same parameters and
    one image per day.

    ``"cusum"`` watches one index, like ``"ewmacd"``: a harmonic model of the training years,
    fitted once by least squares (no outlier screen), and the one-sided cumulative sum of Page
    (1954) of its residuals. Each clear observation of the monitoring gives ``r = value - model``,
    then ``t = -r / (sd * sqrt(1 + x' (X'X)^-1 x))`` (the error of a prediction, so that a model of
    few dates is not overconfident), then the ``z`` of the standard normal with the same
    probability as ``t`` in the Student distribution of ``n - p`` degrees of freedom (positive for
    a loss), limited to ``[-clip, clip]``, and ``S = max(0, S + z - slack)``. A loss is confirmed
    when ``S > limit``: ``alert_date`` is the day ``S`` left 0. While it is open ``S`` is held at
    ``limit``, and it is over when ``S`` is back at 0. After any split of the dates into updates
    the state is the same, bit for bit. A pixel with fewer than ``p + 5`` clear observations in
    the training years (``p = 1 + 2 * order``) has no model.

    The images of one day count as one observation, the mean of the clear ones (HLS has Landsat
    and Sentinel-2 on some days), and must arrive together: a day already used takes no more.
    The state is kept in memory, or in
    a folder (``path=``, or :meth:`Monitor.save`) that :func:`zeit.open_monitor` opens again.

    Parameters
    ----------
    data
        The history. ``"ewmacd"`` and ``"cusum"``: one index, as for ``zeit.ewmacd``, or a ``pandas.DataFrame``
        with ``band=``; it may end before ``train_end`` (nothing monitored yet). ``"sccd"``: the
        bands, as for ``zeit.sccd`` (a ``(time, band, y, x)`` cube, or one pixel as a
        ``pandas.DataFrame`` or ``(time, band)`` DataArray).
    method
        ``"ewmacd"``, ``"sccd"`` or ``"cusum"``. An option of another method is refused.

    **All methods**

    train_end
        ``"ewmacd"`` and ``"cusum"``: required, as for ``zeit.ewmacd``. ``"sccd"``: optional, a
        year; only breaks from 1 January of it on are alerts (all of them without it).
    direction
        ``"loss"``: a loss of vegetation is watched. ``"gain"``: the opposite. ``"ewmacd"`` and
        ``"cusum"``: a loss
        lowers the index (NDVI, NBR), a gain raises it (a disturbance index): the sign is changed
        before the model, and ``magnitude`` comes out positive. ``"sccd"``: a break with red < 0,
        NIR > 0 and SWIR1 < 0 is a gain, any other a loss. The bands are found by their names
        (``red``, ``nir``, ``swir1``, ``B04``, ``B8A``, ``B11``, ...) or, with 6 bands, by the
        order Blue, Green, Red, NIR, SWIR1, SWIR2. When they are not known, ``"loss"`` makes every
        break an alert (with a warning in the log) and ``"gain"`` is an error.
    mask
        Boolean (or 0/1) ``(y, x)`` of the pixels to monitor, on the grid of the data; the others
        have no state and are not computed (default: all).
    precision
        ``"float32"`` (compact state) or ``"float64"``.
    dates, nodata, chunks, n_jobs
        As for ``zeit.ewmacd`` or ``zeit.sccd``. The data is read and computed block by block of
        512 x 512 pixels, several at once on ``n_jobs`` threads.
    path
        A folder for the state (new, empty or of an earlier crash): the creation writes each
        block as it is done and never holds the whole state.
    keep, compression, overwrite
        With ``path``, as in :meth:`Monitor.save`: the generations kept (2), ``"lz4"``,
        ``"zstd"`` or None, and whether to replace the monitor already in the folder.

    **method="ewmacd" and method="cusum"**

    train_start, order, band
        As for ``zeit.ewmacd``.
    low
        Values not above it are missing, on the data as given (before ``direction``).

    **method="cusum" only**

    slack
        What is taken from ``z`` at each observation, 0 or more: departures smaller than about it
        do not add up. Required, with ``limit``: no default serves every data. Measured: ``slack=1,
        limit=8, order=1`` for Sentinel-1 in dB after ``zeit.spatial_normalize``; ``slack=2,
        limit=13`` for the NDVI of HLS, normalized.
    limit
        The ``S`` above which a loss is confirmed, positive. Required.
    clip
        The largest ``|z|`` of one observation (default: 6), above ``slack``: one outlier cannot
        confirm a loss by itself.

    **method="ewmacd" only**

    lmbda, persistence, xbar_train, xbar_monitor, rounding
        As for ``zeit.ewmacd``.
    sigmas
        As for ``zeit.ewmacd``. Default: 11 for a series of ``zeit.spatial_normalize`` (told by its
        attribute), 3 for any other. Normalize first when you can: in two windows of the Chaco no
        threshold on the plain NDVI worked in both dry and wet years, and 11 on the normalized one
        did.
    xbar_sustained
        As for ``zeit.ewmacd``, but True by default here, the only default that differs: an alert
        is for open land that stays open, and a clearcut of a stable forest is often beyond
        ``xbar_monitor`` standard deviations, which would be screened out for as long as it lasts
        and never alerted. With it, such a loss is provisional from its first observation and
        confirmed at the ``persistence``-th, while an isolated cloud that the mask missed is
        provisional only until the next clear observation. Not in Brooks' script nor in Earth
        Engine.

    **method="sccd" only**

    qa, bands, scale
        As for ``zeit.sccd``: the Fmask codes (without them every date is clear), the spectral
        bands to use and the units of the values.
    conse, prob_threshold, outlier_prob, max_angle, detection_bands, tmask_bands, valid_range
        As for ``zeit.sccd``, with other defaults: ``conse=6``, ``prob_threshold=0.999999``,
        ``outlier_prob = 1 - (1 - prob_threshold) / 10`` (at least 0.99999), ``max_angle=30`` and
        ``valid_range=(0, 10000)``. With the paper's 0.99, most forest pixels of a dense series
        have a false break (measured in the Chaco and in Rondonia).
    max_queue
        The most observations a pixel keeps while it waits for a model (300; 0: no limit).

    Returns
    -------
    Monitor
        Its ``alerts`` (and what ``update`` returns) is a ``Dataset`` ``(y, x)``:

        - ``alert``: 0 none, 1 provisional, 2 confirmed, 3 recovered (the latest loss is over),
          255 no model or outside the mask (NoData);
        - ``alert_date``: the first observation of the latest loss (of the pending one, when
          provisional), NaT without;
        - ``confirm_date``: the observation that confirmed it (NaT while provisional);
        - ``last_observation``: the last clear observation used (NaT without a model);
        - ``new``: a loss was confirmed in this update (the creation counts as the first one).
          With ``alert`` 1, that loss is already over and another one is pending;
        - ``n_anomalies``: the observations of the provisional loss so far, 0 otherwise;
        - ``magnitude``: see below.

        With ``"ewmacd"``, provisional is a loss too short to count yet (held anomalies of
        ``xbar_sustained`` included, so ``n_anomalies`` can add up to more than
        ``persistence``), and ``magnitude`` is the most extreme flag of the loss, in multiples of
        the control limit (negative, or positive with ``direction="gain"``); NaN for a
        provisional loss that is still pending and without one.

        With ``"cusum"``, provisional is ``S`` above ``limit / 2`` with no loss open,
        ``n_anomalies`` the observations since ``S`` left 0, and ``magnitude`` the mean residual
        ``r`` from then to the confirmation (or so far), in the units of the index: negative, or
        positive with ``direction="gain"``.

        With ``"sccd"``, provisional is a pixel whose latest observations depart from its model
        in the watched sense, ``magnitude`` is ``(band, y, x)``, the median difference from the
        model in the units of ``zeit.sccd`` (NaN without an alert), and there is also
        ``mode``: 0 waiting for the observations to start a model (after a break a pixel is not
        watched for about a year), 1 monitoring, 255 outside the mask or a failed pixel.

    Examples
    --------
    >>> ndvi = zeit.load_raster("landsat_ndvi/*.tif")          # the history
    >>> mon = zeit.monitor(ndvi, train_end=2025, mask=forest)  # trained on the years before 2025
    >>> alerts = mon.update(zeit.load_raster("new/*.tif"))     # later, the new images alone
    >>> zeit.save_raster(alerts, "alerts")                     # one GeoTIFF per variable
    >>> alerts.alert.where(alerts.new)                         # what was confirmed now

    On disk, from one run to the next:

    >>> zeit.monitor(ndvi, train_end=2025, path="state/20LKP")    # once
    >>> mon = zeit.open_monitor("state/20LKP")                    # every time
    >>> alerts = mon.update(new_images)                           # lazy (dask), one chunk per block

    S-CCD on every pixel of the mask, with no training period:

    >>> mon = zeit.monitor(cube, method="sccd", qa="fmask", train_end=2025)
    >>> alerts = mon.update(new_cube, qa="fmask")

    CUSUM on radar backscatter in dB (the mean of VV and VH), less the median of the forest on each date:

    >>> s1_n = zeit.spatial_normalize(s1, region=max(forest.shape), percentile=50, mask=forest)
    >>> mon = zeit.monitor(s1_n, method="cusum", train_end=2025, order=1, slack=1, limit=8, mask=forest)

    References
    ----------
    Page, E. S. (1954). Continuous inspection schemes. Biometrika 41(1/2), 100-115.
    https://doi.org/10.1093/biomet/41.1-2.100
    """
    options = _check_options(dict(locals()))  # first: the arguments alone
    from ._embeddings import refuse

    refuse(data, "zeit.monitor")
    if path is None:
        given = [name for name, differs in (("keep", keep != 2), ("compression", compression != "lz4"),
                                            ("overwrite", overwrite is not False)) if differs]
        if given:
            raise ValueError(f"{', '.join(given)}: only with path= (a monitor in memory has no folder); "
                             "give path=, or pass them to Monitor.save")
        store: Any = Memory()
    else:
        store = Folder(path, compression, keep)

    how = _how(method)
    source, pixel, names = how.read(data, dates=dates, band=band, nodata=nodata, chunks=chunks, qa=qa, bands=bands,
                                    scale=scale)
    cube = how.cube(source)
    times, days, images = _days(cube)
    if not len(days):
        raise ValueError("no date in the data")
    years, doys = _date_columns(times)
    grid = _grid_of(cube, pixel)
    mask_values = _mask_of(mask, grid)
    given_params = {name: value for name, value in options.items() if name not in ("band", "qa", "bands", "scale")}
    given_params.update(train_end=train_end, direction=direction, precision=precision)
    params = how.setup(source, names, years, _normalization(cube), given_params)

    monitor_start = how.monitor_start(0, years, days, params)
    mon = Monitor(method, params, grid, mask_values, names, days.copy(), monitor_start, n_jobs)

    def train(task: tuple, threads: int) -> tuple:
        key, ys, xs = task
        return how.train(source, ys, xs, mask_values[ys, xs], images, years, doys, days, params, threads)

    mon._fill(store, overwrite, train, how.items(len(images), params))
    return mon


def _check_options(given: Mapping[str, Any]) -> Dict[str, Any]:
    """What :func:`monitor` refuses without the data, from its arguments by name: here so that
    ``start_monitors`` can refuse it before any tile. Returns the options of the methods."""
    method, direction, precision = given["method"], given["direction"], given["precision"]
    if method not in METHODS:
        raise ValueError(f"method must be 'ewmacd', 'sccd' or 'cusum', got {method!r}")
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be 'loss' or 'gain', got {direction!r}")
    if precision not in ("float32", "float64"):
        raise ValueError(f"precision must be 'float32' or 'float64', got {precision!r}")
    wrong: Dict[tuple, list] = {}  # the methods an option is of -> the options given here
    for name, (default, methods) in _OPTIONS.items():
        value = given[name]
        if method not in methods and not (value is default or (np.isscalar(value) and value == default)):
            wrong.setdefault(methods, []).append(name)
    if wrong:
        raise ValueError("; ".join(f"{', '.join(names)}: only with method={' or '.join(map(repr, methods))}, not with "
                                   f"method={method!r}" for methods, names in wrong.items()))
    if method in _INDEX:
        if given["train_end"] is None:
            raise TypeError(f"zeit.monitor: method={method!r} needs train_end=, the first year monitored")
        _check_model(given["lmbda"], given["order"])
    if method == "cusum":
        _check_cusum(given["slack"], given["limit"], given["clip"])
    return {name: given[name] for name in _OPTIONS}


def _check_cusum(slack: Optional[float], limit: Optional[float], clip: Optional[float]) -> None:
    if slack is None or limit is None:
        raise TypeError("zeit.monitor: method='cusum' needs slack= and limit=, there is no default that serves every "
                        "data. Measured: slack=1, limit=8, order=1 for Sentinel-1 in dB, normalized; slack=2, limit=13 "
                        "for the normalized NDVI of HLS")
    if not (np.isfinite(slack) and slack >= 0):
        raise ValueError(f"slack must be 0 or more, got {slack!r}")
    if not (np.isfinite(limit) and limit > 0):
        raise ValueError(f"limit must be positive, got {limit!r}")
    if clip is None:
        from ._monitor_cusum import CLIP

        clip = CLIP
    if not (np.isfinite(clip) and clip > slack):  # otherwise S could never rise
        raise ValueError(f"clip must be above slack ({slack!r}), got {clip!r}")


def _normalization(cube: xr.DataArray) -> Optional[Dict[str, Any]]:
    """The record that ``zeit.spatial_normalize`` leaves on its result, None without one."""
    record = cube.attrs.get("spatial_normalize")
    return None if record is None else json.loads(record)


def open_monitor(path: Any, *, at: Any = None, n_jobs: int = -1) -> "Monitor":
    """Opens the monitor of a folder written by ``zeit.monitor(path=)`` or ``Monitor.save``.
    **Experimental.** Only the manifest and the grid are read; the blocks are read when an update
    or the alerts need them.

    Parameters
    ----------
    path
        The folder.
    at
        A date: opens the latest generation kept whose ``last_date`` is not after it, to take a
        late or reprocessed image again from there. Updating it makes a new generation, a child
        of that one, which becomes the current one.
    n_jobs
        As for ``zeit.ewmacd``.

    Returns
    -------
    Monitor

    Examples
    --------
    >>> mon = zeit.open_monitor("state/20LKP")
    >>> alerts = mon.update(new_images)
    >>> mon = zeit.open_monitor("state/20LKP", at="2026-10-01")   # before a late image
    """
    folder = Folder(path)
    current = folder.current() if folder.path.is_dir() else None
    if current is None:
        raise ValueError(f"no monitor in {folder.path}: create one with zeit.monitor(path=) or Monitor.save")
    if at is None:
        manifest = folder.manifest(current)
    else:
        day = np.datetime64(pd.Timestamp(at), "D").astype(np.int64)
        kept = folder.lineage(current)
        manifest = next((m for m in kept if m["dates"][-1] <= day), None)
        if manifest is None:
            listed = ", ".join(f"{m['generation']} (to {np.datetime64(m['dates'][-1], 'D')})" for m in reversed(kept))
            raise ValueError(f"no generation kept in {folder.path} ends on {pd.Timestamp(at).date()} or before: "
                             f"the generations are {listed}")
    folder = Folder(path, manifest["compression"], manifest["keep"])
    grid, mask = _grid_from_arrays(folder.load_grid(manifest["grid"]))
    params = _how(manifest["method"]).stored(manifest["params"])
    mon = Monitor(manifest["method"], params, grid, mask,
                  (manifest["band"], manifest["scale_factor"], manifest["add_offset"]),
                  np.array(manifest["dates"], dtype=np.int64), manifest["monitor_start"], n_jobs)
    mon._store, mon._blocks, mon._size = folder, manifest["blocks"], manifest["block_size"]
    mon._since, mon._grid_ref = manifest["since"], manifest["grid"]
    mon._generation, mon._current = manifest["generation"], current
    return mon


class Monitor:
    """The saved state of :func:`zeit.monitor`, which goes on with new images. Experimental.

    The same for all methods: :meth:`update` takes new dates and returns the maps of
    ``alerts``, :meth:`save` puts the state in a folder, ``method``, ``params``, ``dates``,
    ``last_date`` and ``path`` say what it holds. What the state is, the parameters and the maps
    of ``"ewmacd"``, ``"sccd"`` and ``"cusum"`` are told in :func:`zeit.monitor`.
    """

    def __init__(self, method: str, params: Dict[str, Any], grid: _Grid, mask: np.ndarray, names: tuple,
                 used: np.ndarray, monitor_start: int, n_jobs: int) -> None:
        self._method = method
        self._how = _how(method)
        self._params = params
        self._grid = grid
        self._coords = _output_coords(grid)
        self._mask = mask
        self._names = names  # (band, scale_factor, add_offset), None where unknown
        self._used = used  # the days since 1970-01-01 already taken, sorted
        self._monitor_start = monitor_start
        self._since = 0    # the last date before the latest update: what is confirmed after it is new
        self._n_jobs = n_jobs
        self._size = BLOCK
        self._store: Any = Memory()
        self._blocks: Dict[str, dict] = {}  # per block: pixels, modelled, and the model's and state's
        self._grid_ref: Any = None
        self._generation = 0  # of the folder: the one loaded, and the current one when it was read
        self._current = 0

    @property
    def method(self) -> str:
        return self._method

    @property
    def params(self) -> Dict[str, Any]:
        return dict(self._params)

    @property
    def path(self) -> Optional[Any]:
        """The folder of the state (``pathlib.Path``), None in memory."""
        return self._store.path

    @property
    def dates(self) -> pd.DatetimeIndex:
        """The dates already used, cloudy ones included."""
        return pd.DatetimeIndex(_to_dates(self._used))

    @property
    def last_date(self) -> pd.Timestamp:
        return pd.Timestamp(_to_dates(self._used[-1:])[0])

    @property
    def alerts(self) -> xr.Dataset:
        """The alerts as they are, those of the latest update. Of a monitor in a folder, lazy
        (dask), one chunk per block, read from the files of its generation."""
        store, ms, since = self._store, self._monitor_start, self._since
        how, params = self._how, self._params
        spec = how.maps(params)
        tasks = _layout(self._mask, self._size)
        blocks, mask = self._blocks, self._mask

        def maps(task: tuple, threads: int) -> Dict[str, np.ndarray]:
            key, ys, xs = task
            columns = how.alert_columns(store.load, blocks[key], ms, since, params, threads)
            return _block_maps(columns, mask[ys, xs], spec)

        if store.path is None:
            full = {name: np.full(lead + mask.shape, fill, dtype=dtype) for name, (dtype, fill, lead) in spec.items()}

            def place(task: tuple, threads: int) -> None:
                for name, values in maps(task, threads).items():
                    full[name][..., task[1], task[2]] = values

            _each(tasks, place, self._n_jobs, self._size, 1)
        else:
            full = _lazy_maps(maps, tasks, mask.shape, self._size, spec)
        return how.dataset(full, self._coords, self._grid.pixel, self._attrs(), self._names)

    def _generations(self) -> List[Tuple[int, pd.Timestamp, int]]:
        """(generation, last date, number of dates) of those kept in the folder, the newest
        first; none for a monitor in memory."""
        if self.path is None:
            return []
        return [(m["generation"], pd.Timestamp(_to_dates(np.array(m["dates"][-1:]))[0]), len(m["dates"]))
                for m in self._store.lineage(self._current, self._store.keep)]

    def __repr__(self) -> str:
        rows, cols = self._grid.shape
        modelled = sum(b["modelled"] for b in self._blocks.values())
        where = "" if self.path is None else f", in {self.path}"
        return (f"<zeit.Monitor {self._method}: {rows} x {cols} pixels ({modelled} monitored), "
                f"{len(self._used)} dates to {self.last_date.date()}{where}>")

    def save(self, path: Any, *, keep: int = 2, compression: Optional[str] = "lz4",
             overwrite: bool = False) -> None:
        """Writes the state into a folder and goes on there: the next updates read and write it.

        Parameters
        ----------
        path
            The folder, new or empty. A folder that holds anything else than a monitor is
            refused.
        keep
            Generations kept: the current one and those before it, for ``open_monitor(at=)``.
        compression
            ``"lz4"``, ``"zstd"`` (smaller, slower; for slow disks) or None.
        overwrite
            Replace the monitor already in the folder.
        """
        source, blocks, parts = self._store, self._blocks, self._how.parts

        def copy(task: tuple, threads: int) -> tuple:
            entry = blocks[task[0]]
            return tuple(source.load(entry[kind]) for kind in parts)

        self._fill(Folder(path, compression, keep), overwrite, copy, 1)

    def update(self, data: Any, *, late: str = "error", dates: Any = None, band: Union[str, int, None] = None,
               nodata: Union[float, str, None] = "auto", chunks: Any = None, qa: Any = None, bands: Any = None,
               scale: Union[float, str, None] = None) -> xr.Dataset:
        """Takes new dates and returns the alerts (see :func:`zeit.monitor`).

        Dates already used (cloudy ones too) are left out, with their count in the log, so
        that running a routine twice changes nothing: with no other date the returned ``new`` is
        False everywhere, and ``alerts`` still has that of the latest update that brought one.

        A new date older than ``last_date`` cannot enter a state that has gone past it:
        ``late="error"`` (default) raises, ``"skip"`` leaves it out with a warning. The data must
        be on the grid of the training, and of its band and scale where both are known; on any
        error the state is left as it was.

        ``band`` is of ``method="ewmacd"`` and ``"cusum"``; ``qa``, ``bands`` and ``scale`` are of ``"sccd"`` and
        as in :func:`zeit.monitor`: give the ``qa`` of the new images each time (an error
        without it, if the monitor was created with one), and the same ``bands`` in the same order and the same units.

        In a folder, a block without new data is neither read nor written: ``"ewmacd"`` and
        ``"cusum"``, without a clear observation; ``"sccd"``, without an observation (cloudy ones are counted, so they
        write the state alone). The new generation counts only once it is complete. Only one
        process writes a folder at a time, and a monitor opened before another one updated it must
        be opened again.
        """
        if late not in ("error", "skip"):
            raise ValueError(f"late must be 'error' or 'skip', got {late!r}")
        how, params = self._how, self._params
        source, pixel, names = how.read(data, dates=dates, band=band, nodata=nodata, chunks=chunks, qa=qa,
                                        bands=bands, scale=scale)
        cube = how.cube(source)
        times, days, images = _days(cube)
        _check_grid(self._grid, _grid_of(cube, pixel))
        how.check_new(self._names, names, source, params)
        trained, new = self._params.get("spatial_normalize"), _normalization(cube)
        if trained != new:
            raise ValueError(f"the new data was normalized with {new} and the training with {trained} (the record "
                             "attrs['spatial_normalize'], None: not normalized): give both the same "
                             "zeit.spatial_normalize, or copy the attribute if an operation dropped it")

        used = np.isin(days, self._used)
        older = ~used & (days < self._used[-1])
        if older.any():
            listed = ", ".join(str(d) for d in days[older].astype("datetime64[D]"))
            if late == "error":
                raise ValueError(f"dates older than the last one used ({self.last_date.date()}): {listed}; "
                                 "pass late='skip' to leave them out, or, for a monitor in a folder, open an earlier "
                                 "generation with zeit.open_monitor(at=) and give it every date since")
            warnings.warn(f"zeit.monitor: left out the dates older than the last one used "
                          f"({self.last_date.date()}): {listed}", UserWarning, stacklevel=2)
        if used.any():
            _log.info("zeit.monitor: %d of the %d dates already used, ignored", int(used.sum()), len(days))

        take = np.flatnonzero(~used & ~older)
        if not len(take):  # nothing changes, and nothing is new
            alerts = self.alerts
            alerts["new"] = xr.zeros_like(alerts["new"])
            return alerts
        source = how.take(source, np.flatnonzero(np.isin(images, take)))
        times, days, images = _days(how.cube(source))
        years, doys = _date_columns(times)
        mask, store = self._mask, self._store
        how.check_years(years, params)
        monitor_start = how.monitor_start(self._monitor_start, years, days, params)
        since = int(self._used[-1])

        with store.writing(self._current) as generation:
            store.check_space(self._space(model=how.writes_model, dates=len(self._used) + len(days)))

            def advance(task: tuple, threads: int) -> Optional[dict]:
                key, ys, xs = task
                entry, inside = self._blocks[key], mask[ys, xs]
                changed = how.advance(store.load, entry, self._monitor_start, source, ys, xs, inside, images, years,
                                      doys, days, params, threads)
                if changed is None:
                    return None
                columns, modelled = changed
                new = dict(entry, **{kind: store.put(key, kind, part, _positions(inside, kind), generation)
                                     for kind, part in columns.items()})
                if modelled is not None:
                    new["modelled"] = modelled
                return new

            tasks = _layout(mask, self._size)
            results = _each(tasks, advance, self._n_jobs, self._size, how.items(len(images), params))
            blocks = dict(self._blocks)
            blocks.update({task[0]: entry for task, entry in zip(tasks, results) if entry is not None})
            every = np.concatenate([self._used, days])
            store.commit(self._manifest(generation, self._generation, blocks, every, monitor_start, since))

        # nothing was changed until here
        self._blocks, self._used, self._monitor_start, self._since = blocks, every, monitor_start, since
        self._generation = self._current = generation
        return self.alerts

    def _fill(self, store: Any, overwrite: bool, make: Any, n_dates: int) -> None:
        """Puts the parts (model, state, ...) that ``make(task, threads)`` gives for each block
        into a new store, and makes it the monitor's."""
        with store.creating(overwrite) as generation:
            store.check_space(self._space(model=True, dates=len(self._used)))
            mask, how = self._mask, self._how

            def one(task: tuple, threads: int) -> dict:
                key, ys, xs = task
                inside = mask[ys, xs]
                parts = dict(zip(how.parts, make(task, threads)))
                entry = dict(pixels=int(inside.sum()), modelled=how.modelled(parts))
                for kind, part in parts.items():
                    entry[kind] = store.put(key, kind, part, _positions(inside, kind), generation)
                return entry

            tasks = _layout(mask, self._size)
            results = _each(tasks, one, self._n_jobs, self._size, n_dates)
            blocks = {task[0]: entry for task, entry in zip(tasks, results)}
            grid_ref = None
            if store.path is not None:
                grid_ref = store.put_grid(_grid_arrays(self._grid, mask), generation)
            previous, self._grid_ref = self._grid_ref, grid_ref
            try:
                store.commit(self._manifest(generation, None, blocks, self._used, self._monitor_start,
                                            self._since, store))
            except BaseException:
                self._grid_ref = previous
                raise
        self._store, self._blocks = store, blocks
        self._generation = self._current = generation

    def _manifest(self, generation: int, parent: Optional[int], blocks: dict, used: np.ndarray,
                  monitor_start: int, since: int, store: Any = None) -> Optional[dict]:
        store = self._store if store is None else store
        if store.path is None:
            return None
        band, scale, offset = self._names
        return dict(format=FORMAT, format_version=self._how.version, zeit_version=_version(), method=self._method,
                    params=self._params, band=band, scale_factor=scale, add_offset=offset,
                    dates=[int(d) for d in used], monitor_start=int(monitor_start), since=int(since),
                    keep=store.keep, compression=store.compression, block_size=self._size,
                    generation=generation, parent=parent, grid=self._grid_ref, blocks=blocks)

    def _space(self, *, model: bool, dates: int) -> int:
        """A generous estimate of the bytes a new generation writes."""
        return self._how.space(self._params, int(self._mask.sum()), model, dates)

    def _attrs(self) -> Dict[str, Any]:
        attrs = dict(algorithm=self._how.algorithm, method=self._method, last_date=str(self.last_date.date()))
        attrs.update(self._how.attrs(self._params))
        return attrs


def _how(method: str) -> Any:
    """What differs between the methods: reading the data, the values of a block, creating and
    advancing its state, the columns of the maps, the disk space and the attributes."""
    if method == "ewmacd":
        return _EWMACD
    if method == "sccd":
        from ._monitor_sccd import SCCD

        return SCCD
    if method == "cusum":
        from ._monitor_cusum import CUSUM

        return CUSUM
    raise ValueError(f"unknown method {method!r}")


# ---------------------------------------------------------------------------
# EWMACD
# ---------------------------------------------------------------------------

class _Ewmacd:
    name, algorithm, version = "ewmacd", "EWMACD", FORMAT_VERSION
    parts = ("model", "state")
    writes_model = False  # an update never changes it

    def read(self, data: Any, *, dates: Any, band: Any, nodata: Any, chunks: Any, qa: Any, bands: Any,
             scale: Any) -> Tuple[xr.DataArray, bool, tuple]:
        given = [n for n, v in (("qa", qa), ("bands", bands), ("scale", scale)) if v is not None]
        if given:
            raise ValueError(f"{', '.join(given)}: only with method='sccd', not with method={self.name!r}")
        return _read(data, dates=dates, band=band, nodata=nodata, chunks=chunks)

    def cube(self, source: xr.DataArray) -> xr.DataArray:
        return source

    def take(self, source: xr.DataArray, images: np.ndarray) -> xr.DataArray:
        return source.isel(time=images)

    def items(self, n_images: int, params: Dict[str, Any]) -> int:
        """Values read per pixel."""
        return n_images

    def setup(self, source: xr.DataArray, names: tuple, years: np.ndarray, normalization: Any,
              given: Dict[str, Any]) -> Dict[str, Any]:
        start, end = _training_years(years, given["train_start"], given["train_end"])
        sigmas = given["sigmas"]
        if sigmas is None:
            sigmas = SIGMAS if normalization is None else SIGMAS_NORMALIZED
        low = given["low"]
        return dict(train_start=start, train_end=end, order=int(given["order"]), lmbda=float(given["lmbda"]),
                    sigmas=float(sigmas), persistence=int(given["persistence"]),
                    xbar_train=float(given["xbar_train"]), xbar_monitor=float(given["xbar_monitor"]),
                    xbar_sustained=bool(given["xbar_sustained"]), rounding=bool(given["rounding"]),
                    low=None if low is None else float(low), direction=given["direction"],
                    precision=given["precision"], spatial_normalize=normalization)

    def stored(self, params: Dict[str, Any]) -> Dict[str, Any]:
        # a folder written before the parameter existed was trained without it
        return {"xbar_sustained": False, **params}

    def check_new(self, trained: tuple, new: tuple, source: Any, params: Dict[str, Any]) -> None:
        for label, was, now in zip(("band", "scale_factor", "add_offset"), trained, new):
            if was is not None and now is not None and was != now:
                raise ValueError(f"the new data has the {label} {now!r} and the training had {was!r}")

    def check_years(self, years: np.ndarray, params: Dict[str, Any]) -> None:
        # as the core says it; here too because a block without data does not reach the core
        early = years[years < params["train_end"]]
        if early.size:
            raise ValueError(f"the new dates must be of years from train_end ({params['train_end']}) on, got "
                             f"{early[0]}: the model is trained at the start")

    def monitor_start(self, before: int, years: np.ndarray, days: np.ndarray, params: Dict[str, Any]) -> int:
        return _monitor_start(before, years, days, params["train_end"])

    def train(self, source: xr.DataArray, ys: slice, xs: slice, inside: np.ndarray, images: np.ndarray,
              years: np.ndarray, doys: np.ndarray, days: np.ndarray, params: Dict[str, Any], threads: int) -> tuple:
        values = _prepare(_values(source, ys, xs, inside, threads), images, params)
        return _train(values, years, doys, days, params, threads)

    def modelled(self, parts: Dict[str, Columns]) -> int:
        return int(np.isfinite(parts["model"]["sigma"]).sum())

    def advance(self, load: Any, entry: dict, monitor_start: int, source: xr.DataArray, ys: slice, xs: slice,
                inside: np.ndarray, images: np.ndarray, years: np.ndarray, doys: np.ndarray, days: np.ndarray,
                params: Dict[str, Any], threads: int) -> Optional[tuple]:
        """The parts of a block that changed and its pixels with a model (None: as before); None
        when the block is left as it is."""
        if not entry["modelled"]:
            return None
        values = _prepare(_values(source, ys, xs, inside, threads), images, params)
        if not np.isfinite(values).any():  # a date left out of the chart writes nothing
            return None
        state = self.next_state(load(entry["model"]), load(entry["state"]), monitor_start, values, years, doys, days,
                                params, threads)
        return {"state": state}, None

    def next_state(self, model: Columns, state: Columns, monitor_start: int, values: np.ndarray, years: np.ndarray,
                   doys: np.ndarray, days: np.ndarray, params: Dict[str, Any], threads: int) -> Columns:
        return _advance(model, state, monitor_start, values, years, doys, days, params, threads)

    def alert_columns(self, load: Any, entry: dict, monitor_start: int, since: int, params: Dict[str, Any],
                      threads: int) -> Columns:
        return _alert_columns(load(entry["model"]), load(entry["state"]), monitor_start, since, params["direction"],
                              threads)

    def maps(self, params: Dict[str, Any]) -> Dict[str, tuple]:
        """name -> (dtype, fill, the dimensions before (y, x))."""
        return {name: (dtype, fill, ()) for name, (dtype, fill) in _MAPS.items()}

    def dataset(self, maps: Dict[str, Any], coords: Dict[str, Any], pixel: bool, attrs: Dict[str, Any],
                names: tuple) -> xr.Dataset:
        return _to_dataset(maps, coords, pixel, attrs)

    def attrs(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (int(v) if isinstance(v, bool) else v) for k, v in params.items() if v is not None}

    def space(self, p: Dict[str, Any], pixels: int, model: bool, dates: int) -> int:
        real = 4 if p["precision"] == "float32" else 8
        rows = max(p["persistence"] - 1, 3)
        held = max(p["persistence"] - 1, 0) if p["xbar_sustained"] else 0
        bytes_ = real * (4 + rows) + 2 * (12 + rows) + 4
        if held:
            bytes_ += held * (real + 2) + 2
        if model:
            bytes_ += real * (3 + 2 * p["order"]) + 4
        return int(1.2 * bytes_ * pixels) + (16 << 20)


_EWMACD = _Ewmacd()


# ---------------------------------------------------------------------------
# Computing: columns in, columns out
# ---------------------------------------------------------------------------

def _keywords(params: Dict[str, Any], threads: int) -> Dict[str, Any]:
    # low is applied by _prepare, on the values as given
    return dict(harmonics=params["order"], xbar_train=params["xbar_train"], xbar_monitor=params["xbar_monitor"],
                xbar_sustained=params["xbar_sustained"], lmbda=params["lmbda"], sigmas=params["sigmas"],
                rounding=params["rounding"],
                persistence=max(params["persistence"], 1), n_jobs=threads)


def _prepare(values: np.ndarray, images: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    """(pixels, days) as the core takes them, from (pixels, images): values not above ``low``
    missing, the mean of the clear images of a day (``images``: the day of each), then the sign
    of ``direction``."""
    if params["low"] is not None:
        values = np.where(values > params["low"], values, np.nan)
    first = np.flatnonzero(np.diff(images, prepend=-1))
    if len(first) < len(images):
        joined = values[:, first]
        for day in np.flatnonzero(np.bincount(images) > 1):
            same = values[:, images == day]
            clear = np.isfinite(same)
            count = clear.sum(axis=1)
            total = np.where(clear, same, 0.0).sum(axis=1)
            joined[:, day] = np.divide(total, count, out=np.full(len(same), np.nan), where=count > 0)
        values = joined
    return -values if params["direction"] == "gain" else values


def _monitor_start(before: int, years: np.ndarray, days: np.ndarray, train_end: int) -> int:
    """The first date from ``train_end`` on (0: none yet), as the core has it; known here because
    an update may reach no block."""
    if before:
        return int(before)
    after = np.flatnonzero(years >= train_end)
    return int(days[after[0]]) if after.size else 0


def _train(values: np.ndarray, years: np.ndarray, doys: np.ndarray, days: np.ndarray, params: Dict[str, Any],
           threads: int) -> Tuple[Columns, Columns]:
    from . import _core

    model, state, _, _ = _core.ewmacd.monitor_start(
        values, years, doys, days, params["train_start"], params["train_end"], precision=params["precision"],
        **_keywords(params, threads))
    return model, state


def _advance(model: Columns, state: Columns, monitor_start: int, values: np.ndarray, years: np.ndarray,
             doys: np.ndarray, days: np.ndarray, params: Dict[str, Any], threads: int) -> Columns:
    from . import _core

    state, _ = _core.ewmacd.monitor_update(
        model, state, monitor_start, values, years, doys, days, params["train_start"], params["train_end"],
        **_keywords(params, threads))
    return state


def _alert_columns(model: Columns, state: Columns, monitor_start: int, since: int, direction: str,
                   threads: int) -> Columns:
    """The maps of the pixels of a state; dates as days since 1970-01-01, 0 for none."""
    from . import _core

    e = _core.ewmacd.monitor_events(model, state, monitor_start, n_jobs=threads)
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


def _block_maps(columns: Columns, inside: np.ndarray, spec: Dict[str, tuple]) -> Dict[str, np.ndarray]:
    """The maps of one block from the columns of its pixels in the mask."""
    out = {}
    for name, (dtype, fill, lead) in spec.items():
        values = columns[name]
        if name.endswith(("_date", "_observation")):
            values = _to_dates(values)
        shape = lead + inside.shape
        if values.shape[-1] == inside.size:
            out[name] = values.reshape(shape)
        else:
            out[name] = np.full(shape, fill, dtype=dtype)
            out[name][..., inside] = values
    return out


# ---------------------------------------------------------------------------
# Blocks and threads
# ---------------------------------------------------------------------------

def _layout(mask: np.ndarray, size: int) -> List[Tuple[str, slice, slice]]:
    """(name, rows, columns) of the blocks that have pixels in the mask."""
    rows, cols = mask.shape
    out = []
    for r in range(0, rows, size):
        for c in range(0, cols, size):
            ys, xs = slice(r, min(r + size, rows)), slice(c, min(c + size, cols))
            if mask[ys, xs].any():
                out.append((f"r{r // size:02d}_c{c // size:02d}", ys, xs))
    return out


def _positions(inside: np.ndarray, kind: str = "state") -> Optional[np.ndarray]:
    """Where the pixels of a block's columns are, None when the whole block is in the mask (and
    for the queue, whose rows are observations)."""
    return None if kind == "queue" or inside.all() else np.flatnonzero(inside)


def _values(cube: xr.DataArray, ys: slice, xs: slice, inside: np.ndarray, threads: int) -> np.ndarray:
    """(pixels of the mask, dates) of one block; only the block is read, its images on ``threads``."""
    block = cube.isel(y=ys, x=xs)
    if block.chunks is None:
        data = block.values
    elif threads > 1:
        data = block.data.compute(scheduler="threads", num_workers=threads)
    else:
        data = block.data.compute(scheduler="synchronous")
    data = np.asarray(data, dtype=np.float64)
    flat = data.reshape(len(data), inside.size)
    return np.ascontiguousarray((flat if inside.all() else flat[:, inside.ravel()]).T)


def _each(tasks: list, function: Any, n_jobs: int, size: int, n_dates: int) -> list:
    """``function(task, threads)`` of every block, in order: several at once, as many as their
    values fit in ``MEMORY``, which share the threads (fewer blocks than threads: each reads and
    computes on several). After an error nothing else starts."""
    threads = resolve(n_jobs)
    workers = min(threads, len(tasks), max(1, MEMORY // (size * size * max(n_dates, 1) * 8)))
    if workers <= 1:
        return [function(task, threads) for task in tasks]
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(function, task, threads // workers) for task in tasks]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return [future.result() for future in futures]


def _lazy_maps(maps: Any, tasks: list, shape: Tuple[int, int], size: int, spec: Dict[str, tuple]) -> Dict[str, Any]:
    """The maps as dask arrays of one chunk per block, the block's files read once for all."""
    import dask
    import dask.array as da

    done = {(ys.start, xs.start): dask.delayed(maps, pure=False)((key, ys, xs), 1) for key, ys, xs in tasks}
    out = {}
    for name, (dtype, fill, lead) in spec.items():
        rows = []
        for r in range(0, shape[0], size):
            row = []
            for c in range(0, shape[1], size):
                cells = (min(size, shape[0] - r), min(size, shape[1] - c))
                if (r, c) in done:
                    row.append(da.from_delayed(done[r, c][name], lead + cells, dtype=dtype))
                else:
                    row.append(da.full(lead + cells, fill, dtype=dtype))
            rows.append(row)
        out[name] = da.block(rows)
    return out


# ---------------------------------------------------------------------------
# Input and output
# ---------------------------------------------------------------------------

def _read(data: Any, *, dates: Any, band: Any, nodata: Any, chunks: Any) -> Tuple[xr.DataArray, bool, tuple]:
    """The cube, True for one pixel, and (band, scale_factor, add_offset), None where unknown."""
    name = band if isinstance(band, str) else None
    if isinstance(data, xr.Dataset) and name is None:
        names = [v for v in data.data_vars if data[v].ndim >= 3]
        name = str(names[0]) if len(names) == 1 else None
    if isinstance(data, pd.DataFrame):
        if band is None:
            if data.shape[1] != 1:
                raise ValueError(f"the DataFrame has the columns {list(data.columns)}; choose one with band=")
            band = data.columns[0]
        name = band if isinstance(band, str) else None
        if band not in data.columns:
            raise ValueError(f"the DataFrame has no column {band!r}: it has {list(data.columns)}")
        data, band = data[band], None
    cube, pixel = _series_cube(data, dates=dates, band=band, chunks=chunks, nodata=nodata, single_date=True)
    if name is None and "band" in cube.coords and cube.coords["band"].ndim == 0:
        value = cube.coords["band"].values.item()
        name = value if isinstance(value, str) else None
    scale, offset = (None if cube.attrs.get(k) is None else float(cube.attrs[k])
                     for k in ("scale_factor", "add_offset"))
    return sorted_by_time(cube), pixel, (None if name is None else str(name), scale, offset)


def _days(cube: xr.DataArray) -> Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """Of the cube, sorted by time: the first time of each of its days, the days since
    1970-01-01, and the position among them of the day of every image."""
    times = pd.DatetimeIndex(cube.time.values)
    if times.isna().any():
        raise ValueError("the dates have missing values (NaT)")
    days, first, images = np.unique(times.values.astype("datetime64[D]").astype(np.int64), return_index=True,
                                    return_inverse=True)
    return times[first], days, images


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
            differs.append(f"CRS {CRS.from_user_input(new.crs).to_string()} instead of "
                           f"{CRS.from_user_input(trained.crs).to_string()}")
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
    days = np.asarray(days)
    out = days.astype(np.int64) * 86_400_000_000_000
    out[days == 0] = np.iinfo(np.int64).min  # NaT
    return out.view("datetime64[ns]")


def _output_coords(grid: _Grid) -> Dict[str, xr.Variable]:
    """The coordinates of the maps, with the CRS, made once."""
    if grid.pixel or grid.crs is None:
        return grid.coords
    template = xr.Dataset({"v": (("y", "x"), np.broadcast_to(np.uint8(0), grid.shape))}, coords=grid.coords)
    template = template.rio.write_crs(grid.crs)
    return {name: template.coords[name].variable for name in template.coords}


def _grid_arrays(grid: _Grid, mask: np.ndarray) -> Dict[str, np.ndarray]:
    """The grid and the mask as the arrays of the folder's grid file."""
    from rasterio.crs import CRS

    def plain(value: Any) -> Any:
        return value.tolist() if isinstance(value, (np.generic, np.ndarray)) else value

    spatial_ref = grid.coords.get("spatial_ref")
    meta = dict(
        shape=list(grid.shape), pixel=grid.pixel,
        crs=None if grid.crs is None else CRS.from_user_input(grid.crs).to_wkt(),
        transform=None if grid.transform is None else list(grid.transform)[:6],
        attrs={n: {k: plain(v) for k, v in c.attrs.items()} for n, c in grid.coords.items()},
        spatial_ref=None if spatial_ref is None else plain(spatial_ref.values))
    arrays = {"mask": np.packbits(mask), "meta": np.array(json.dumps(meta, default=str))}
    for name in ("y", "x"):
        values = getattr(grid, name)
        if values is not None:
            if values.dtype.hasobject:
                raise ValueError(f"the {name} coordinates are objects, which a saved monitor cannot keep")
            arrays[name] = values
    return arrays


def _grid_from_arrays(arrays: Dict[str, np.ndarray]) -> Tuple[_Grid, np.ndarray]:
    meta = json.loads(str(arrays["meta"]))
    shape = tuple(meta["shape"])
    mask = np.unpackbits(arrays["mask"], count=shape[0] * shape[1]).astype(bool).reshape(shape)
    transform = None
    if meta["transform"] is not None:
        from affine import Affine

        transform = Affine(*meta["transform"])
    y, x = arrays.get("y"), arrays.get("x")
    coords = {}
    for name, attrs in meta["attrs"].items():
        if name == "spatial_ref":
            coords[name] = xr.Variable((), meta["spatial_ref"], attrs)
        else:
            coords[name] = xr.Variable((name,), arrays[name], attrs)
    return _Grid(shape, y, x, meta["crs"], transform, coords, meta["pixel"]), mask


def _version() -> str:
    import importlib.metadata

    try:
        return importlib.metadata.version("zeit-cdts")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _to_dataset(maps: Dict[str, Any], coords: Dict[str, Any], pixel: bool, attrs: Dict[str, Any]) -> xr.Dataset:
    ds = xr.Dataset({name: (("y", "x"), maps[name]) for name in _MAPS}, coords=coords, attrs=attrs)
    ds["alert"].attrs.update(flag_values=[0, 1, 2, 3], flag_meanings=" ".join(ALERTS), _FillValue=NO_MODEL)
    return ds.squeeze(("y", "x"), drop=True) if pixel else ds
