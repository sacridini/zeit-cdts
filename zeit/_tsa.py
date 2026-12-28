"""Time series analysis of a cube, per pixel: ``zeit.temporal_metrics`` (statistics over the whole
series or by year, quarter, month, week or day of the year), ``zeit.standardize`` and
``zeit.interpolate`` (linear, moving average, RBF ensemble or robust harmonic fit, to a regular
grid or to any dates), ``zeit.linear_trend`` and ``zeit.cat`` (the linear trend of a series and its
greatest change, with the trend before and after it) and ``zeit.clear_observations`` (the clear
observations in windows of months and the gaps between them), ``zeit.polar_metrics`` (the 39
polar phenology metrics of FORCE: dates, lengths, values, amplitudes, integrals and rates of each
year's season) and ``zeit.screen_noise`` (FORCE's noise filter of the quality masks, ABOVE_NOISE and
BELOW_NOISE).

The statistics and the interpolation are those of FORCE's higher-level TSA module (STM, fold and
interpolation, Frantz 2019, Remote Sensing 11(9):1124), computed by the compiled core (``zeit._core.tsa``). Input and output follow
``zeit.mann_kendall``: a ``(time, y, x)`` cube (in memory or dask), a raster on disk, a numpy
stack with ``dates``, or one pixel's series; in-memory input gives an in-memory result and dask
input stays lazy.
"""

from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd
import xarray as xr

from . import _memory
from ._threads import resolve

_BY = ("year", "quarter", "month", "week", "doy")
# Days before each month in a year of 365 days: February 29th and March 1st share day 60, as in
# FORCE's calendar, so the same calendar day falls on the same day of the year in every year.
_CUM = np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334])


def _periods(times: pd.DatetimeIndex, by: str):
    """The period of each date as an index into ``coord`` (-1 for a missing date), and ``coord``:
    the years from the first to the last, 1-4, 1-12, 1-52 (``min(ceil(doy / 7), 52)``) or 1-365."""
    ok = ~times.isna()
    t = times[ok]
    if by == "year":
        lo, hi = int(t.year.min()), int(t.year.max())
        coord, value = np.arange(lo, hi + 1), np.zeros(len(times), dtype=np.int64)
        value[ok] = t.year - lo
    else:
        doy = _CUM[t.month - 1] + t.day
        number = {"quarter": (t.month - 1) // 3 + 1, "month": t.month, "doy": doy,
                  "week": np.minimum(-(-doy // 7), 52)}[by]
        coord = np.arange(1, {"quarter": 4, "month": 12, "week": 52, "doy": 365}[by] + 1)
        value = np.zeros(len(times), dtype=np.int64)
        value[ok] = np.asarray(number) - 1
    value[~ok] = -1
    return value.astype(np.int32), coord


def _work_dtype(cube: xr.DataArray) -> np.dtype:
    return np.dtype(np.float32) if cube.dtype in (np.float32, np.float16) else np.dtype(np.float64)


def _flat(block: np.ndarray) -> np.ndarray:
    """A ``(time, y, x)`` block as ``(pixels, time)``: float32 stays float32 (the core reads it as it is and works in
    float64), anything else is float64."""
    dtype = np.float32 if block.dtype == np.float32 else np.float64
    return np.ascontiguousarray(block.reshape(block.shape[0], -1).T, dtype=dtype)


def _metrics_block(block, names, ddof, n_jobs, group, n_groups, dtype):
    from . import _core

    t, ny, nx = block.shape
    shape = (len(names),) + ((n_groups,) if group is not None else ()) + (ny, nx)
    if block.size == 0:
        return np.full(shape, np.nan, dtype=dtype)
    values = _flat(block)
    if group is None:
        out = _core.tsa.stm_batch(values, names, ddof, n_jobs)  # (pixels, metrics)
        out = out.T
    else:
        out = _core.tsa.fold_batch(values, group, n_groups, names, ddof, n_jobs)  # (pixels, metrics, groups)
        out = out.transpose(1, 2, 0)
    return np.ascontiguousarray(out, dtype=dtype).reshape(shape)


def temporal_metrics(data: Any, metrics: Sequence[str] = ("min", "p25", "median", "p75", "max", "mean", "std"), *,
                     by: Optional[str] = None, ddof: int = 1, dates: Optional[Sequence[Any]] = None,
                     band: Union[str, int, None] = None, nodata: Union[float, str, None] = "auto",
                     chunks: Any = None, n_jobs: int = -1) -> xr.DataArray:
    """Statistics of each pixel's series, over all of it or by period (FORCE's STM and fold).

    Parameters
    ----------
    data
        A ``(time, y, x)`` cube (in memory or dask), anything ``zeit.load_raster`` reads, a
        ``(time, band, y, x)`` cube or Dataset with ``band``, a numpy ``(time, y, x)`` with
        ``dates``, or one pixel's series (list/1-D array with ``dates``, or a ``pandas.Series``
        indexed by date). Any spacing; NaN marks a missing observation.
    metrics
        ``min``, ``max``, ``range`` (max - min), ``iqr`` (p75 - p25), ``mean``, ``std``,
        ``skew`` (M3 / sigma^3, sigma the population deviation: FORCE's SKW), ``kurtosis``
        (excess, M4 / sigma^4 - 3: FORCE's KRT / 1000), ``count`` (valid observations),
        ``median`` and ``pNN`` for any integer percentile 0-100 (R-7, as
        ``np.nanpercentile``).
    by
        ``None``: the statistics of the whole series. ``"year"``, ``"quarter"``, ``"month"``,
        ``"week"`` or ``"doy"``: those of each period (the dates are needed). The week is
        ``min(ceil(doy / 7), 52)`` and the day of the year counts 365 days, 29 February sharing
        day 60 with 1 March, so that a calendar day is the same day of the year in every year
        (FORCE's calendar). Periods: the years from the first to the last date, 1-4, 1-12, 1-52,
        1-365, all of them, the empty ones NaN (0 for ``count``).
    ddof
        Degrees of freedom of ``std``: the divisor is ``n - ddof`` (1: the sample deviation, as
        FORCE's STD; 0: the population's). A series with ``n <= ddof`` gives NaN; so do ``skew``
        and ``kurtosis`` of a series with fewer than 2 distinct values (FORCE leaves it undefined).
    dates, band, nodata, chunks, n_jobs
        As for ``zeit.mann_kendall``.

    Returns
    -------
    xarray.DataArray
        ``(metric, y, x)``, or ``(metric, <by>, y, x)`` with ``by``, with the names of the
        metrics in ``metric``. Float32 for float32 input, else float64. Pixels without a valid
        observation are NaN (0 for ``count``).

    Examples
    --------
    >>> stm = zeit.temporal_metrics(ndvi, ["p10", "median", "p90"])            # (metric, y, x)
    >>> yearly = zeit.temporal_metrics(ndvi, ["mean", "max"], by="year")       # (metric, year, y, x)
    """
    from ._embeddings import refuse
    from ._series_api import _as_dask, _series_cube
    from .indices import parse_metrics

    refuse(data, "zeit.temporal_metrics")
    if by is not None and by not in _BY:
        raise ValueError(f"by must be None or one of {_BY}, got {by!r}")
    names = parse_metrics(metrics)
    cube, pixel = _series_cube(data, dates=dates, band=band, chunks=chunks, need_dates=by is not None, nodata=nodata)
    group, coord = (None, None) if by is None else _periods(pd.DatetimeIndex(cube.time.values), by)
    n_groups = 0 if coord is None else len(coord)
    threads, dtype, ddof = resolve(n_jobs), _work_dtype(cube), float(ddof)
    lazy = cube.chunks is not None

    if lazy:
        import dask.array as da

        arr, _ = _as_dask(cube)
        new_axis = [0] if by is None else [0, 1]
        chunks_out = ((len(names),),) + (() if by is None else ((n_groups,),)) + arr.chunks[1:]
        out = da.map_blocks(_metrics_block, arr, names, ddof, threads, group, n_groups, dtype,
                            dtype=dtype, drop_axis=[0], new_axis=new_axis, chunks=chunks_out,
                            meta=np.empty((0,) * len(chunks_out), dtype))
    else:
        out = _metrics_block(np.asarray(cube.values), names, ddof, threads, group, n_groups, dtype)

    dims = ("metric",) + (() if by is None else (by,)) + ("y", "x")
    coords = {"metric": names}
    if by is not None:
        coords[by] = coord
    if not pixel:
        for name in ("y", "x", "spatial_ref"):
            if name in cube.coords:
                coords[name] = cube.coords[name]
    result = xr.DataArray(out, dims=dims, coords=coords, name="temporal_metrics",
                          attrs={"algorithm": "temporal_metrics", "by": "none" if by is None else by,
                                 "ddof": int(ddof)})
    if pixel:
        return result.squeeze(("y", "x"), drop=True)
    if cube.rio.crs is not None:
        result = result.rio.write_crs(cube.rio.crs)
    return result


def _along(data: Any, dim: Optional[str]):
    """The series axis of ``data``: the data with that axis renamed ``time`` and stripped of its
    coordinate, and the name and values of the original axis (``(None, None)`` for the usual
    ``time`` axis, left as it is). A ``metric`` axis of length 1 is squeezed; with more, the
    caller must pick one. With ``dim=None`` the axis is ``time``, else the only axis that is not
    ``y``, ``x``, ``band`` or ``metric``."""
    if isinstance(data, xr.Dataset):
        names = [v for v in data.data_vars if data[v].ndim >= 3]
        if len(names) != 1:
            return data, None, None
        data = data[names[0]]
    if not isinstance(data, xr.DataArray):
        if dim not in (None, "time"):
            raise ValueError(f"dim={dim!r} needs an xarray DataArray, got {type(data).__name__}")
        return data, None, None
    if "metric" in data.dims:
        if data.sizes["metric"] != 1:
            raise ValueError(f"the data has {data.sizes['metric']} metrics {list(data.metric.values)}: "
                             "choose one with .sel(metric=...)")
        data = data.isel(metric=0, drop=True)
    if dim is None:
        if "time" in data.dims:
            return data, None, None
        others = [d for d in data.dims if d not in ("y", "x", "band", "metric")]
        if len(others) != 1:
            return data, None, None
        dim = others[0]
    if dim == "time":
        return data, None, None
    if dim not in data.dims:
        raise ValueError(f"dim={dim!r} is not a dimension of the data {data.dims}")
    if "time" in data.dims:
        raise ValueError(f"the data has a 'time' dimension as well as {dim!r}: drop or select one of them")
    coord = np.asarray(data[dim].values) if dim in data.coords else np.arange(data.sizes[dim])
    return data.rename({dim: "time"}).drop_vars("time", errors="ignore"), dim, coord


def _restore(result: xr.DataArray, dim: Optional[str], coord: Any) -> xr.DataArray:
    """``result`` with its ``time`` axis named and labelled as the axis ``_along`` took it from."""
    if dim is None:
        return result
    return result.rename(time=dim).assign_coords({dim: coord})


def _standardize_block(block, method, ddof, n_jobs, dtype):
    from . import _core

    t, ny, nx = block.shape
    if block.size == 0:
        return np.full(block.shape, np.nan, dtype=dtype)
    out = _core.tsa.standardize_batch(_flat(block), method, ddof, n_jobs)  # (pixels, time)
    return np.ascontiguousarray(out.T, dtype=dtype).reshape(t, ny, nx)


def standardize(data: Any, method: str = "normalize", *, ddof: int = 1, dim: Optional[str] = None,
                dates: Optional[Sequence[Any]] = None, band: Union[str, int, None] = None, nodata: Union[float, str, None] = "auto", chunks: Any = None,
                n_jobs: int = -1) -> Any:
    """Standardizes each pixel's series along time (FORCE's STANDARDIZE).

    Parameters
    ----------
    data
        As for ``zeit.temporal_metrics``; the dates are not needed.
    method
        ``"normalize"`` (default): ``(x - mean) / std``, the z-score; ``"center"``:
        ``x - mean``. The mean and the deviation are those of the valid observations.
    ddof
        Degrees of freedom of the deviation (``n - ddof``; 1: the sample's, as FORCE).
    dim
        The axis to standardize along: ``"time"`` (default when it exists) or another axis, e.g.
        ``"year"`` of ``zeit.temporal_metrics(..., by="year")`` (the fold of FORCE's
        ``STANDARDIZE_FOLD``). By default the only axis that is not ``y``, ``x``, ``band`` or
        ``metric``. A ``metric`` axis of length 1 is dropped; with more, choose one with
        ``.sel(metric=...)``.
    dates, band, nodata, chunks, n_jobs
        As for ``zeit.mann_kendall``.

    Returns
    -------
    xarray.DataArray (or pandas.Series for a Series)
        The cube with the same dims, coordinates and georeferencing; missing observations stay
        NaN. A series with fewer than 2 valid observations is left as it is; a constant series
        gives NaN when normalized. Float32 for float32 input, else float64.
    """
    from ._embeddings import refuse
    from ._series_api import _as_dask, _series_cube

    refuse(data, "zeit.standardize")
    if str(method).lower() not in ("normalize", "center"):
        raise ValueError(f"method must be 'normalize' or 'center', got {method!r}")
    method = str(method).lower()
    data, axis, labels = _along(data, dim)
    cube, pixel = _series_cube(data, dates=dates, band=band, chunks=chunks, need_dates=False, nodata=nodata)
    threads, dtype, ddof = resolve(n_jobs), _work_dtype(cube), float(ddof)
    if cube.chunks is not None:
        import dask.array as da

        arr, _ = _as_dask(cube)
        out = da.map_blocks(_standardize_block, arr, method, ddof, threads, dtype, dtype=dtype,
                            meta=np.empty((0, 0, 0), dtype))
    else:
        out = _standardize_block(np.asarray(cube.values), method, ddof, threads, dtype)
    result = cube.copy(data=out)
    result.attrs = {**cube.attrs, "standardization": method}
    if pixel:
        values = np.asarray(result.values).reshape(-1)
        if isinstance(data, pd.Series):
            return pd.Series(values, index=data.index, name=data.name)
        result = result.squeeze(("y", "x"), drop=True)
    return _restore(result, axis, labels)


_METHODS = ("rbf", "linear", "moving", "harmonic")
_DAY_NS = 86400 * 10**9


def _ns(index: pd.DatetimeIndex) -> np.ndarray:
    return np.asarray(index.values.astype("datetime64[ns]").astype(np.int64))


def _interp_block(block, t_in, t_out, kwargs, n_jobs, dtype):
    from . import _core

    t, ny, nx = block.shape
    n_out = len(t_out)
    if block.size == 0 or n_out == 0:
        return np.full((n_out, ny, nx), np.nan, dtype=dtype)
    out = _core.tsa.interp_batch(_flat(block), t_in, t_out, n_jobs=n_jobs, **kwargs)  # (pixels, n_out)
    return np.ascontiguousarray(out.T, dtype=dtype).reshape(n_out, ny, nx)


def interpolate(data: Any, method: str = "rbf", *, step: int = 16, start: Any = None, end: Any = None,
                times: Optional[Sequence[Any]] = None, sigma: Sequence[float] = (8, 16, 32), cutoff: float = 0.95,
                window: float = 16, modes: int = 3, trend: bool = True, fit: Optional[Sequence[Any]] = None,
                period: Optional[float] = None, calendar: str = "standard", dates: Optional[Sequence[Any]] = None,
                band: Union[str, int, None] = None, nodata: Union[float, str, None] = "auto", chunks: Any = None,
                n_jobs: int = -1) -> Any:
    """Interpolates each pixel's series to a regular grid of dates, or to any dates (FORCE's TSI).

    Parameters
    ----------
    data
        As for ``zeit.temporal_metrics``; the dates are needed and must not decrease. NaN marks a
        missing observation (so do the NoData value and, for integer data without one, 0: see
        ``nodata``).
    method
        ``"rbf"`` (default): an ensemble of Gaussian kernels of standard deviations ``sigma``
        (days), each cut where its mass on either side of the date reaches ``cutoff / 2`` and
        weighted by the data it finds around each date (FORCE's RBF, after Rabe's);
        ``"linear"``: straight lines between the valid observations on either side, constant
        beyond the first and last; ``"moving"``: the mean of the valid observations within
        ``window`` days (closed, |t - x| <= ``window``); ``"harmonic"``:
        ``a0 [+ a1 t] + sum_m b_m cos(2 pi m t / period) + c_m sin(...)`` for ``m`` up to ``modes``
        (1-3), fit to the valid observations within ``fit`` by iteratively reweighted least squares
        with the bisquare weights (tuning 4.685, MAD scale: the algorithm of GSL's
        ``gsl_multifit_robust``), and predicted at every new date, also beyond the fit.
    step, start, end
        The regular grid, as FORCE's: from ``start`` (default the first date, at midnight) every
        ``step`` days, ``floor((end - start + 1) / step)`` dates, ``end`` being the last date by
        default. No date is made after ``end``. With ``calendar="force"`` the steps are counted on FORCE's
        calendar (see ``calendar``) and the dates are the ones FORCE writes.
    times
        Any dates for the result, instead of the grid (``step``, ``start`` and ``end`` are then
        not allowed).
    sigma, cutoff
        ``rbf``: the standard deviations in days, increasing, and the share of each kernel's mass
        kept (0-1). A date with no valid observation within the largest kernel is NaN.
    window
        ``moving``: the half-width in days.
    modes, trend, fit, period
        ``harmonic``: the number of harmonics, an offset-and-slope term, the fit window ``(first,
        last)`` as dates (inclusive; default all the series), and the period in days (the default
        365.25, the real year, with the standard calendar and 365 with ``calendar="force"``, as FORCE). A
        pixel with fewer valid observations in ``fit`` than coefficients is NaN. The time is centered
        and scaled inside, which does not change the fit.
    calendar
        ``"standard"`` (default): the days are real days. ``"force"``: FORCE's calendar of 365 days a year, where
        ``ce = year * 365 + doy`` and 29 February shares day 60 with 1 March. The observations, ``start``, ``end``,
        ``times`` and ``fit`` are put on it, the grid is ``ce_min + i * step`` for ``floor((ce_max - ce_min + 1) /
        step)`` steps (``tsa-hl.c``) and each date is the ``ce`` converted back as FORCE does (``ce2date``, which
        never gives a 29 February). Use it to reproduce FORCE's TSI: after a 29 February the real-day grid and
        FORCE's differ by a day (and so do the values). The series is marked ``calendar="force"`` in ``attrs``,
        which ``zeit.polar_metrics`` and ``zeit.polar_coordinates`` read.
    dates, band, nodata, chunks, n_jobs
        As for ``zeit.mann_kendall``.

    Returns
    -------
    xarray.DataArray (or pandas.Series for a Series)
        ``(time, y, x)`` with the new dates, the coordinates and georeferencing of the input and
        ``attrs`` with the method and its parameters. Float32 for float32 input, else float64;
        the values are not rounded.

    Examples
    --------
    >>> tsi = zeit.interpolate(ndvi, "rbf", step=16)                              # FORCE's default grid
    >>> daily = zeit.interpolate(ndvi, "linear", times=pd.date_range("2020", "2021", freq="D"))
    >>> nrt = zeit.interpolate(ndvi, "harmonic", fit=("2018-01-01", "2020-12-31"), end="2022-12-31")
    """
    from ._embeddings import refuse
    from ._series_api import _series_cube

    refuse(data, "zeit.interpolate")
    method = str(method).lower()
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    calendar = _check_calendar(calendar)
    force = calendar == "force"
    cube, pixel = _series_cube(data, dates=dates, band=band, chunks=chunks, need_dates=True, nodata=nodata)
    index = pd.DatetimeIndex(cube.time.values)
    if len(index) == 0 or index.isna().any():
        raise ValueError("interpolate needs a date for every step")

    origin = int(_force_calendar(index[:1])[0]) if force else int(_ns(index)[0])

    def day_of(idx):  # days from the series' first date: real days, or FORCE's ce
        idx = pd.DatetimeIndex(idx)
        return (_force_calendar(idx).astype(np.float64) - origin if force else (_ns(idx) - origin) / _DAY_NS)

    t_all = day_of(index)
    if (np.diff(t_all) < 0).any():
        raise ValueError("interpolate needs dates that do not decrease")

    if times is not None:
        if start is not None or end is not None:
            raise ValueError("pass either times= or start=/end=/step=, not both")
        new = pd.DatetimeIndex(pd.to_datetime(np.asarray(times)))
        if new.isna().any():
            raise ValueError("times has a missing date")
        t_new = day_of(new)
    else:
        step = int(step)
        if step < 1:
            raise ValueError(f"step must be a positive number of days, got {step}")
        first = pd.Timestamp(start) if start is not None else index[0]
        last = pd.Timestamp(end) if end is not None else index[-1]
        first, last = first.tz_localize(None).normalize(), last.tz_localize(None).normalize()
        if force:
            ce_first, ce_last = (int(_force_calendar(pd.DatetimeIndex([x]))[0]) for x in (first, last))
            n = (ce_last - ce_first + 1) // step
        else:
            n = (int((last - first).days) + 1) // step
        if n < 1:
            raise ValueError(f"no date in the grid: start {first.date()}, end {last.date()}, step {step}")
        if force:
            ce_new = ce_first + np.arange(n, dtype=np.int64) * step
            new, t_new = _ce_dates(ce_new), ce_new - origin
        else:
            new = first + pd.to_timedelta(np.arange(n) * step, unit="D")
            t_new = day_of(new)

    t_in, t_out = t_all, np.asarray(t_new, dtype=np.float64)
    params = {"method": method}
    if method == "rbf":
        sig = [float(x) for x in sigma]
        if not sig or any(x <= 0 for x in sig) or any(b < a for a, b in zip(sig, sig[1:])):
            raise ValueError(f"sigma must be positive and increasing, got {tuple(sigma)}")
        if not 0 < cutoff <= 1:
            raise ValueError(f"cutoff must be in (0, 1], got {cutoff}")
        params.update(sigma=sig, cutoff=float(cutoff))
    elif method == "moving":
        if window < 0:
            raise ValueError(f"window must not be negative, got {window}")
        params.update(window=float(window))
    elif method == "harmonic":
        if modes not in (1, 2, 3):
            raise ValueError(f"modes must be 1, 2 or 3, got {modes}")
        period = (365.0 if force else 365.25) if period is None else period
        if period <= 0:
            raise ValueError(f"period must be positive, got {period}")
        lo, hi = -np.inf, np.inf
        if fit is not None:
            if len(fit) != 2:
                raise ValueError("fit must be (first date, last date)")
            f0, f1 = (day_of(pd.DatetimeIndex([pd.Timestamp(x)]))[0] for x in fit)
            lo, hi = f0, f1
            if hi < lo:
                raise ValueError("fit must be (first date, last date), in order")
        params.update(modes=int(modes), trend=bool(trend), fit_lo=float(lo), fit_hi=float(hi), period=float(period))
    attrs = {k: v for k, v in params.items() if k not in ("fit_lo", "fit_hi")}
    attrs["calendar"] = calendar
    if method == "harmonic" and fit is not None:
        attrs["fit"] = [str(pd.Timestamp(x).date()) for x in fit]
    if times is None:
        attrs["step"] = step

    threads, dtype = resolve(n_jobs), _work_dtype(cube)
    if cube.chunks is not None:
        import dask.array as da

        arr = _memory.whole_series(cube.data, per_pixel=len(new))    # the new series may be much the longer
        chunks_out = ((len(new),),) + arr.chunks[1:]
        out = da.map_blocks(_interp_block, arr, t_in, t_out, params, threads, dtype, dtype=dtype, chunks=chunks_out,
                            meta=np.empty((0, 0, 0), dtype))
    else:
        out = _interp_block(np.asarray(cube.values), t_in, t_out, params, threads, dtype)

    coords = {"time": new}
    if not pixel:
        for name in ("y", "x", "spatial_ref"):
            if name in cube.coords:
                coords[name] = cube.coords[name]
    result = xr.DataArray(out, dims=("time", "y", "x"), coords=coords, name=cube.name,
                          attrs={**cube.attrs, "algorithm": "interpolate", **attrs})
    if pixel:
        if isinstance(data, pd.Series):
            return pd.Series(np.asarray(result.values).reshape(-1), index=new, name=data.name)
        return result.squeeze(("y", "x"), drop=True)
    if cube.rio.crs is not None:
        result = result.rio.write_crs(cube.rio.crs)
    return result


def _cso_block(block, t, windows, names, n_jobs, dtype):
    from . import _core

    _, ny, nx = block.shape
    if block.size == 0:
        return np.full((len(names), len(windows), ny, nx), np.nan, dtype=dtype)
    out = _core.tsa.cso_batch(_flat(block), t, windows, names, n_jobs)  # (pixels, metrics, windows)
    return np.ascontiguousarray(out.transpose(1, 2, 0), dtype=dtype).reshape(len(names), len(windows), ny, nx)


def _boolean_as_nan(data: Any) -> Any:
    """A boolean cube (True: a clear observation) as float, NaN where False; other data as it is."""
    if isinstance(data, (list, tuple)):
        arr = np.asarray(data)
        return arr if arr.dtype != bool else np.where(arr, 1.0, np.nan)
    if isinstance(data, np.ndarray) and data.dtype == bool:
        return np.where(data, 1.0, np.nan)
    if isinstance(data, (pd.Series, xr.DataArray)) and data.dtype == bool:
        return data.where(data)
    return data


def clear_observations(data: Any, *, months: int = 1, metrics: Sequence[str] = ("count", "mean", "max"),
                       start: Any = None, end: Any = None, dates: Optional[Sequence[Any]] = None,
                       band: Union[str, int, None] = None, nodata: Union[float, str, None] = "auto",
                       chunks: Any = None, n_jobs: int = -1) -> xr.DataArray:
    """The clear-sky observations of each pixel in windows of months, and the gaps between them
    (FORCE's CSO: NUM, MIN, MAX, RNG, IQR, AVG, STD, SKW, KRT and the quantiles).

    An observation is valid where the value is finite (NaN, and the NoData value, are cloud or
    missing), or True in a boolean cube. In each window the intervals are, in days: from the start
    of the window to the first valid observation, between consecutive valid observations, and from
    the last one to the end of the window (the first day of the next window). Observations on the
    same day make no interval. A window without a valid observation has one interval, as long as
    the window, and a count of 0.

    Parameters
    ----------
    data
        A ``(time, y, x)`` cube (in memory or dask) of any values, whose valid observations are the
        finite ones, or a boolean cube (True: clear); anything ``zeit.load_raster`` reads, a numpy
        ``(time, y, x)`` with ``dates``, or one pixel's series. The dates are needed and must not
        decrease.
    months
        The length of a window in months, 1 to 12.
    metrics
        ``count`` (the valid observations), and of the intervals in days: ``min``, ``max``,
        ``range``, ``iqr``, ``mean``, ``std``, ``skew``, ``kurtosis``, ``median`` and ``pNN``
        (as for ``zeit.temporal_metrics``). ``std`` has ``k - 1`` degrees of freedom for ``k``
        intervals (NaN for one).
    start, end
        The windows begin on the first day of the month of ``start`` (default the first date)
        and go on until the one that holds ``end`` (default the last date), which is included
        whole: observations of that window after ``end``, and of the first before ``start``, are
        counted. FORCE leaves out the last window when it starts in the month of its range's end
        (a range ending in December loses the December window, with 1 month windows); here every
        window is made.
    dates, band, nodata, chunks, n_jobs
        As for ``zeit.mann_kendall``.

    Returns
    -------
    xarray.DataArray
        ``(metric, window, y, x)``, with ``window`` the first day of each window and ``window_end``
        (along ``window``) its end (exclusive). Float32 for float32 input, else float64; the
        values are not rounded.

        Unlike FORCE, which writes int16 and mixes the number of observations ``n`` with the number
        of intervals ``k`` (the standard deviation divides by ``n - 1``, the skewness and kurtosis
        by ``n``, the quantiles are taken over the first ``n`` of the ``k`` intervals and, with
        observations on the same day, read stale memory), every metric but ``count`` is that of the
        same ``k`` intervals. ``count``, ``min``, ``max``, ``range`` and ``mean`` equal FORCE's
        (once truncated); the others differ where ``n != k``. In a window without a valid
        observation FORCE writes 0 for ``std``, ``skew``, ``kurtosis`` and the quantiles; here
        ``std``, ``skew`` and ``kurtosis`` are NaN and the quantiles the length of the window.

    Examples
    --------
    >>> cso = zeit.clear_observations(ndvi, months=3, metrics=["count", "max"])   # (metric, window, y, x)
    >>> longest_gap = zeit.clear_observations(ndvi.notnull(), metrics=["max"])    # a boolean cube works too
    """
    from ._embeddings import refuse
    from ._series_api import _as_dask, _series_cube
    from .indices import parse_metrics

    refuse(data, "zeit.clear_observations")
    if isinstance(months, bool) or int(months) != months or not 1 <= int(months) <= 12:
        raise ValueError(f"months must be an integer from 1 to 12, got {months!r}")
    months = int(months)
    names = parse_metrics(metrics)
    cube, pixel = _series_cube(_boolean_as_nan(data), dates=dates, band=band, chunks=chunks, need_dates=True,
                               nodata=nodata)
    index = pd.DatetimeIndex(cube.time.values)
    if len(index) == 0 or index.isna().any():
        raise ValueError("clear_observations needs a date for every step")
    if (np.diff(_ns(index)) < 0).any():
        raise ValueError("clear_observations needs dates that do not decrease")
    first = pd.Timestamp(start) if start is not None else index[0]
    last = pd.Timestamp(end) if end is not None else index[-1]
    first, last = first.tz_localize(None).normalize(), last.tz_localize(None).normalize()
    if last < first:
        raise ValueError(f"end {last.date()} is before start {first.date()}")
    month0 = first.year * 12 + first.month - 1
    n_windows = (last.year * 12 + last.month - 1 - month0) // months + 1
    bounds = month0 + months * np.arange(n_windows + 1)
    edges = pd.DatetimeIndex([pd.Timestamp(int(b) // 12, int(b) % 12 + 1, 1) for b in bounds])
    t = _ns(index) / _DAY_NS
    windows = np.stack([_ns(edges[:-1]), _ns(edges[1:])], axis=1) / _DAY_NS

    threads, dtype = resolve(n_jobs), _work_dtype(cube)
    if cube.chunks is not None:
        import dask.array as da

        arr, _ = _as_dask(cube)
        chunks_out = ((len(names),), (n_windows,)) + arr.chunks[1:]
        out = da.map_blocks(_cso_block, arr, t, windows, names, threads, dtype, dtype=dtype, drop_axis=[0],
                            new_axis=[0, 1], chunks=chunks_out, meta=np.empty((0,) * 4, dtype))
    else:
        out = _cso_block(np.asarray(cube.values), t, windows, names, threads, dtype)

    coords = {"metric": names, "window": edges[:-1], "window_end": ("window", edges[1:])}
    if not pixel:
        for name in ("y", "x", "spatial_ref"):
            if name in cube.coords:
                coords[name] = cube.coords[name]
    result = xr.DataArray(out, dims=("metric", "window", "y", "x"), coords=coords, name="clear_observations",
                          attrs={"algorithm": "clear_observations", "months": months})
    if pixel:
        return result.squeeze(("y", "x"), drop=True)
    if cube.rio.crs is not None:
        result = result.rio.write_crs(cube.rio.crs)
    return result


_TAILS = ("two", "left", "right")
TREND_NAMES = ["mean", "offset", "slope", "pct_gain", "abs_gain", "rsq", "sig", "rmse", "mae", "maxe", "num", "len"]
CAT_NAMES = (["change", "loss", "change_index"]
             + [f"{part}_{name}" for part in ("total", "before", "after") for name in TREND_NAMES])


def _trend_block(block, conf, tail, n_jobs, dtype):
    from . import _core

    t, ny, nx = block.shape
    if block.size == 0:
        return np.full((len(TREND_NAMES), ny, nx), np.nan, dtype=dtype)
    out = _core.tsa.trend_batch(_flat(block), conf, tail, n_jobs)  # (pixels, 12)
    return np.ascontiguousarray(out.T, dtype=dtype).reshape(len(TREND_NAMES), ny, nx)


def _cat_block(block, penalty, conf, tail, n_jobs, dtype):
    from . import _core

    t, ny, nx = block.shape
    if block.size == 0:
        return np.full((len(CAT_NAMES), ny, nx), np.nan, dtype=dtype)
    out = _core.tsa.cat_batch(_flat(block), penalty, conf, tail, n_jobs)  # (pixels, 39)
    return np.ascontiguousarray(out.T, dtype=dtype).reshape(len(CAT_NAMES), ny, nx)


def _check_trend(conf: float, tail: str) -> str:
    if not 0 < conf < 1:
        raise ValueError(f"conf must be between 0 and 1, got {conf}")
    tail = str(tail).lower()
    if tail not in _TAILS:
        raise ValueError(f"tail must be one of {_TAILS}, got {tail!r}")
    return tail


def _run_block(fn, cube, args, names, dtype):
    """``fn(block, *args, dtype)`` on a (time, y, x) cube, lazily on dask: ``(len(names), y, x)``."""
    from ._series_api import _as_dask

    if cube.chunks is None:
        return fn(np.asarray(cube.values), *args, dtype), False
    import dask.array as da

    arr, _ = _as_dask(cube)
    chunks_out = ((len(names),),) + arr.chunks[1:]
    out = da.map_blocks(fn, arr, *args, dtype, dtype=dtype, drop_axis=[0], new_axis=[0], chunks=chunks_out,
                        meta=np.empty((0, 0, 0), dtype))
    return out, True


def linear_trend(data: Any, *, conf: float = 0.95, tail: str = "two", dim: Optional[str] = None,
                 band: Union[str, int, None] = None, nodata: Union[float, str, None] = "auto", chunks: Any = None,
                 n_jobs: int = -1) -> xr.Dataset:
    """The linear trend of each pixel's series (FORCE's TSA trend: TRY, TRQ, TRM, TRW and TRD).

    A least-squares line on the position of each step along ``dim`` (x = 0, 1, 2... counting the
    missing steps too, so the slope is per step: per year for a yearly series), with a t-test of
    the slope. A pixel with fewer than 3 valid steps is NaN.

    Parameters
    ----------
    data
        A ``(time, y, x)`` cube (in memory or dask), anything ``zeit.load_raster`` reads, a numpy
        ``(time, y, x)``, one pixel's series, or a series along another axis such as the
        ``zeit.temporal_metrics(..., by="year")`` result ``(metric, year, y, x)``. NaN marks a
        missing observation.
    conf
        Confidence level of the test of the slope (0.95: significance level 0.05).
    tail
        ``"two"`` (default), ``"left"`` (is the slope significantly negative?) or ``"right"``.
        The critical value is the exact quantile of Student's t with ``num - 2`` degrees of freedom
        (FORCE iterates Hill's approximation to a tolerance of 1e-4, so ``sig`` can differ from it
        where the t-value is that close to the limit).
    dim
        The axis of the series: ``"time"`` (default when it exists), or another, e.g. ``"year"``.
        By default the only axis that is not ``y``, ``x``, ``band`` or ``metric``. A ``metric`` axis
        of length 1 is dropped; with more, choose one with ``.sel(metric=...)``.
    band, nodata, chunks, n_jobs
        As for ``zeit.mann_kendall``.

    Returns
    -------
    xarray.Dataset
        ``mean``, ``offset`` (the fit at the first step), ``slope`` (per step), ``pct_gain`` (the
        slope times the number of steps as a percentage of the offset, 0 unless the offset is
        positive), ``abs_gain`` (the slope times the steps), ``rsq`` (0-1; FORCE writes it times
        10000), ``sig`` (-1, 0 or 1), ``rmse``, ``mae``, ``maxe`` (the largest absolute residual),
        ``num`` (valid steps) and ``len`` (steps).

    Examples
    --------
    >>> yearly = zeit.temporal_metrics(ndvi, ["mean"], by="year")
    >>> trend = zeit.linear_trend(yearly)                    # slope in NDVI per year
    """
    from ._embeddings import refuse
    from ._series_api import _metrics_dataset, _series_cube

    refuse(data, "zeit.linear_trend")
    tail = _check_trend(conf, tail)
    data, _, _ = _along(data, dim)
    cube, pixel = _series_cube(data, dates=None, band=band, chunks=chunks, need_dates=False, nodata=nodata)
    dtype = _work_dtype(cube)
    out, lazy = _run_block(_trend_block, cube, (float(conf), tail, resolve(n_jobs)), TREND_NAMES, dtype)
    return _metrics_dataset(out, TREND_NAMES, cube, pixel, lazy,
                            dict(algorithm="linear_trend", conf=float(conf), tail=tail))


def cat(data: Any, *, penalty: bool = False, conf: float = 0.95, tail: str = "two", dim: Optional[str] = None,
        band: Union[str, int, None] = None, nodata: Union[float, str, None] = "auto", chunks: Any = None,
        n_jobs: int = -1) -> xr.Dataset:
    """The greatest change of each pixel's series and the trend around it (FORCE's CAT: CAY, CAQ, CAM...).

    The change is the greatest loss between a valid step and the valid one before it (the previous
    value less this one: positive for a loss; a series that only rises keeps its smallest rise). The
    series is then split at that step and the linear trend of ``zeit.linear_trend`` (x the step along
    ``dim``) is fit to the whole series (``total_``), to the steps before the change (``before_``:
    from the first up to two before the change step, as FORCE defines it) and from the change step
    on (``after_``). A part without valid steps is NaN; one with fewer than 3 has only its ``mean``,
    ``num`` and ``len``. ``offset`` is the fit at the first step of the part.

    Parameters
    ----------
    data, conf, tail, dim, band, nodata, chunks, n_jobs
        As for ``zeit.linear_trend``.
    penalty
        Weight each loss by what the series has lost by the next valid step (FORCE's
        ``CHANGE_PENALTY``): the loss times (the value before it less the next value) / 10000, which
        discounts a dip the series recovers from; the 10000 is FORCE's scale of values times 10000,
        so for other scales it only matters through the sign. A loss without a valid step after it
        is not considered. FORCE compares the penalized value of each candidate with the
        *unpenalized* change of the best one so far, mixing two scales; here the penalized values are
        compared with each other, and the winner's unpenalized change is what is returned (as in
        FORCE). The two can pick different steps.

    Returns
    -------
    xarray.Dataset
        ``change`` (the greatest loss), ``loss`` (the change as a percentage of ``total_offset``,
        0 unless that is positive), ``change_time`` (the coordinate of ``dim`` at the change: the
        date, the year, the month..., NaN or NaT when there is none) and the twelve variables of
        ``zeit.linear_trend`` for each part, prefixed ``total_``, ``before_`` and ``after_``. A pixel
        with fewer than 2 valid steps is NaN.

    Examples
    --------
    >>> yearly = zeit.temporal_metrics(ndvi, ["mean"], by="year")
    >>> ch = zeit.cat(yearly)                                # ch.change_time: the year of the greatest loss
    """
    from ._embeddings import refuse
    from ._series_api import _metrics_dataset, _series_cube

    refuse(data, "zeit.cat")
    tail = _check_trend(conf, tail)
    data, axis, labels = _along(data, dim)
    cube, pixel = _series_cube(data, dates=None, band=band, chunks=chunks, need_dates=False, nodata=nodata)
    if axis is None and "time" in cube.coords:
        labels = np.asarray(cube.time.values)
    n = cube.sizes["time"]
    dtype = _work_dtype(cube)
    out, lazy = _run_block(_cat_block, cube, (bool(penalty), float(conf), tail, resolve(n_jobs)), CAT_NAMES, dtype)
    ds = _metrics_dataset(out, CAT_NAMES, cube, pixel, lazy, dict(
        algorithm="cat", penalty=int(bool(penalty)), conf=float(conf), tail=tail))

    if labels is None:
        labels = np.arange(n)
    labels = np.asarray(labels)
    if np.issubdtype(labels.dtype, np.datetime64):
        labels, empty = labels.astype("datetime64[ns]"), np.datetime64("NaT", "ns")
    elif np.issubdtype(labels.dtype, np.number) or np.issubdtype(labels.dtype, np.bool_):
        labels, empty = labels.astype(np.float64), np.nan
    else:
        labels, empty = labels.astype(object), None

    def _take(idx):
        idx = np.asarray(idx, dtype=np.float64)
        ok = np.isfinite(idx)
        picked = labels[np.where(ok, idx, 0).astype(np.int64)]
        return np.where(ok, picked, empty)

    ds["change_time"] = xr.apply_ufunc(_take, ds["change_index"], dask="parallelized",
                                       output_dtypes=[labels.dtype])
    ds = ds.drop_vars("change_index")
    return ds[["change", "loss", "change_time"] + CAT_NAMES[3:]]


POLAR_NAMES = ("DEM", "DLM", "DPS", "DSS", "DMS", "DES", "DEV", "DAV", "DLV", "LTS", "LGS", "LGV", "VEM", "VLM", "VPS",
               "VSS", "VMS", "VES", "VEV", "VAV", "VLV", "VBL", "VGA", "VSA", "VPA", "VGM", "VGV", "DPY", "DPV", "IST",
               "IBL", "IBT", "IGS", "IRR", "IFR", "RAR", "RAF", "RMR", "RMF")


def _polar_block(block, ce, step, names, start, mid, end, adaptive, n_jobs, dtype, ny):
    from . import _core

    _, h, w = block.shape
    if block.size == 0:
        return np.full((len(names), ny, h, w), np.nan, dtype=dtype)
    out = _core.tsa.polar_batch(_flat(block), ce, step, names, start, mid, end, adaptive, n_jobs)  # (pixels, metrics, years)
    return np.ascontiguousarray(out.transpose(1, 2, 0), dtype=dtype).reshape(len(names), ny, h, w)


def polar_metrics(data: Any, metrics: Sequence[str] = ("VSS", "VPS", "VES", "VSA", "RMR", "IGS"), *,
                  start: float = 0.2, mid: float = 0.5, end: float = 0.8, adaptive: bool = True,
                  calendar: Optional[str] = None, dates: Optional[Sequence[Any]] = None, band: Union[str, int, None] = None,
                  nodata: Union[float, str, None] = "auto", chunks: Any = None, n_jobs: int = -1) -> xr.DataArray:
    """The polar phenology metrics of each pixel and year (FORCE's POL: the polarmetrics of Brooks et al. 2020).

    The series is put on a circle (the day of the year the angle, the value the radius, negative values
    counted as 0). The mean of all its points is the long-term mean vector; its opposite, the time of least
    activity, starts the phenological year. Each year's season runs from that start to the next; the values
    are accumulated along it and divided by its total, and the dates where the fraction reaches ``start``,
    ``mid`` and ``end`` are the start, middle and end of the season. With ``adaptive`` each season's own mean
    vector moves its start. Then, per season: the early and late minima (the first and the last step with
    a non-zero fraction), the peak, the mean vectors of the growing season and of its early and late
    parts, the amplitudes, the integrals and the rates of rise and fall. It is a port of FORCE's
    ``polar-hl.c`` (Frantz), which extends Brooks, Lee, Pomara and Hargrove (2020, Forests 11(6):606,
    doi 10.3390/f11060606): the arithmetic that decides a day or an event (the angle in float32, the
    day of the year truncated from it, the accumulation in float32) is FORCE's.

    Parameters
    ----------
    data
        A ``(time, y, x)`` cube of a non-negative index (in memory or dask), anything ``zeit.load_raster``
        reads, a numpy ``(time, y, x)`` with ``dates``, or one pixel's series. The series must be
        regular, a constant step of whole days, covering at least 2 years, as the output of
        ``zeit.interpolate`` (FORCE computes the metrics from its interpolated series, INT_DAY 16): run
        it first. NaN marks a missing step (so does the NoData value): it is filled by linear
        interpolation in time (constant beyond the first and last valid step), as FORCE does; a pixel
        with no valid step is NaN.
    metrics
        Any of the 39 names below, upper or lower case. Only what they need is computed.
    start, mid, end
        The fractions of the season's accumulated value that mark its start, middle and end (FORCE's
        POL_START_THRESHOLD, POL_MID_THRESHOLD, POL_END_THRESHOLD: 0.2, 0.5, 0.8), each in (0, 1).
    adaptive
        Fine-tune the start of each year's season from its own mean vector (FORCE's POL_ADAPTIVE).
    calendar
        ``"standard"``: the steps must be a constant number of real days apart. ``"force"``: they must be a
        constant number of days of FORCE's calendar (365 days a year, 29 February sharing day 60 with 1 March) apart,
        which is what the dates of ``zeit.interpolate(..., calendar="force")`` (FORCE's TSI) are: after a 29 February
        their gap in real days is one more than before. The default (``None``) is the calendar recorded in the
        ``attrs`` of the series by ``zeit.interpolate`` (``"standard"`` when there is none); the attribute is
        lost when the series goes through numpy or a file, then pass ``calendar="force"``. The days of the year of
        the metrics are FORCE's in both.
    dates, band, nodata, chunks, n_jobs
        As for ``zeit.mann_kendall``.

    Returns
    -------
    xarray.DataArray
        ``(metric, year, y, x)``: one band per calendar year from the first date's to the last's,
        float32 for float32 input, else float64, with the metrics unrounded (FORCE writes them as
        truncated 16-bit integers). To truncate them as FORCE does, pass a float64 cube: float32 rounds
        a value such as 4999.99999 to 5000 before the truncation, which then gives 5000, not 4999. A season belongs to the year it ends in when the long-term start of
        the year is before day 182, else to the year after it begins (as FORCE: ``y = s`` if the day of
        the start is before 182, else ``s + 1``), so with ``n`` years there are ``n - 1`` seasons and
        the first or the last year is NaN. ``zeit.linear_trend(out.sel(metric="DSS"))`` is FORCE's TRO
        and ``zeit.cat`` its CAO.

    The metrics (a *date* counts days from 1 January of the band's year, 365 days a year with 29 February
    sharing day 60 with 1 March; the values are in the unit of the data, *data*):

    ====== ======================================================== ==============
    name   meaning                                                  unit
    ====== ======================================================== ==============
    DEM    date of the early minimum (first step of the season      days
           with a non-zero accumulated fraction)
    DLM    date of the late minimum (the step after the last one    days
           with the fraction 1: the start of the next season)
    DPS    date of the peak (first maximum of the growing season)   days
    DSS    date of the start of the season (fraction >= start)      days
    DMS    date of the middle of the season (fraction >= mid)       days
    DES    date of the end of the season (fraction >= end)          days
    DEV    date of the mean vector of the early growing season      days
           (start <= fraction < mid)
    DAV    date of the mean vector of the growing season            days
           (start <= fraction < end)
    DLV    date of the mean vector of the late growing season       days
           (mid <= fraction < end)
    LTS    length of the total season (DLM - DEM)                   days
    LGS    length of the growing season (DES - DSS)                 days
    LGV    length between the early and late mean vectors           days
           (DLV - DEV)
    VEM    value at the early minimum                               data
    VLM    value at the late minimum                                data
    VPS    value at the peak                                        data
    VSS    value at the start of the season                         data
    VMS    value at the middle of the season                        data
    VES    value at the end of the season                           data
    VEV    length of the early mean vector (the mean, not the       data
           sum, of the points of the window)
    VAV    length of the growing season's mean vector               data
    VLV    length of the late mean vector                           data
    VBL    base level, (VEM + VLM) / 2                              data
    VGM    mean value of the growing season                         data
    VGV    standard deviation (n - 1) of the growing season         data
    VGA    green amplitude, peak - (VSS + VES) / 2                  data
    VSA    seasonal amplitude, peak - base level                    data
    VPA    peak amplitude, peak - value at the middle               data
    DPY    start of the phenological year (long-term; the same      days
           every year, negative when it falls before 1 January
           of the band's year)
    DPV    shift of the season's own start from DPY (0 without      days
           ``adaptive``)
    IST    seasonal integral, above the base level                  data * year
    IBL    base integral, under the base level                      data * year
    IBT    total integral of the season                             data * year
    IGS    green integral, above the green level in the growing     data * year
           season
    IRR    rising integral, the sum of the rises                    data * month
    IFR    falling integral, the sum of the falls                   data * month
    RAR    average rate of rise, early growing season               data / month
    RAF    average rate of fall, late growing season                data / month
    RMR    maximum rate of rise, early growing season               data / month
    RMF    maximum rate of fall, late growing season                data / month
    ====== ======================================================== ==============

    Differences from FORCE, all deliberate. The dates count from 1 January of the band's year (FORCE
    from 1 January of the first year of the series), so a linear trend along ``year`` is directly the
    change per year (FORCE subtracts 365 from the slope of a date: its ``in_ce``). What FORCE leaves
    undefined (a ``NaN`` converted to an integer: a season of total 0 or without steps, the mean vector
    or rate of a window without steps, VGM without a step, VGV with fewer than 2) is NaN here, and
    nothing is clipped to 16 bits. FORCE writes garbage for DPV without ``adaptive``; here it is 0. Its
    STANDARDIZE_POL does nothing; use ``zeit.standardize``. The average rates (RAR, RAF) divide the
    sum of the rates by all the steps of the window, rises and falls or not, as FORCE does.

    Examples
    --------
    >>> tsi = zeit.interpolate(ndvi * 10000, "rbf", step=16, calendar="force")   # FORCE's TSI
    >>> pol = zeit.polar_metrics(tsi, ["DSS", "DES", "VPS", "IGS"])  # (metric, year, y, x)
    >>> sos_trend = zeit.linear_trend(pol.sel(metric="DSS"))         # days per year
    """
    from ._embeddings import refuse
    from ._series_api import _as_dask, _series_cube

    refuse(data, "zeit.polar_metrics")
    if isinstance(metrics, str):
        metrics = [metrics]
    names = [str(m).strip().upper() for m in metrics]
    if not names:
        raise ValueError("provide at least one metric")
    unknown = [m for m in names if m not in POLAR_NAMES]
    if unknown:
        raise ValueError(f"unknown polar metrics {unknown}: use some of {', '.join(POLAR_NAMES)}")
    for label, value in (("start", start), ("mid", mid), ("end", end)):
        if not 0 < value < 1:
            raise ValueError(f"{label} must be between 0 and 1, got {value}")
    cube, pixel = _series_cube(data, dates=dates, band=band, chunks=chunks, need_dates=True, nodata=nodata)
    index = pd.DatetimeIndex(cube.time.values)
    if len(index) < 3 or index.isna().any():
        raise ValueError("polar_metrics needs a date for every step and at least 3 steps")
    calendar = _calendar_of(cube, calendar)
    if calendar == "force":
        gaps = np.diff(_force_calendar(index).astype(np.int64))
        ok = gaps[0] > 0 and (gaps == gaps[0]).all()
        step = int(gaps[0])
    else:
        gaps = np.diff(_ns(index))
        ok = gaps[0] > 0 and (gaps == gaps[0]).all() and not gaps[0] % _DAY_NS
        step = int(gaps[0] // _DAY_NS)
    if not ok:
        raise ValueError("polar_metrics needs a regular series, a constant step of whole days (the dates are not "
                         "evenly spaced): interpolate it first with zeit.interpolate(data, step=...)"
                         + ("; calendar='force' counts FORCE's days (29 February is 1 March)" if calendar == "force" else
                            "; a TSI made with calendar='force' needs calendar='force' here"))
    years = index.year.values
    first = int(years[0])
    ny = int(years[-1]) - first + 1
    if ny < 2:
        raise ValueError("polar_metrics needs at least 2 calendar years: a season runs from one start of the "
                         "phenological year to the next")
    doy = _CUM[index.month.values - 1] + index.day.values
    ce = ((years - first) * 365 + doy).astype(np.int64)

    threads, dtype = resolve(n_jobs), _work_dtype(cube)
    args = (ce, step, names, float(start), float(mid), float(end), bool(adaptive), threads, dtype, ny)
    if cube.chunks is not None:
        import dask.array as da

        arr, _ = _as_dask(cube)
        chunks_out = ((len(names),), (ny,)) + arr.chunks[1:]
        out = da.map_blocks(_polar_block, arr, *args, dtype=dtype, drop_axis=[0], new_axis=[0, 1], chunks=chunks_out,
                            meta=np.empty((0,) * 4, dtype))
    else:
        out = _polar_block(np.asarray(cube.values), *args)

    coords = {"metric": names, "year": np.arange(first, first + ny)}
    if not pixel:
        for name in ("y", "x", "spatial_ref"):
            if name in cube.coords:
                coords[name] = cube.coords[name]
    result = xr.DataArray(out, dims=("metric", "year", "y", "x"), coords=coords, name="polar_metrics",
                          attrs={"algorithm": "polar_metrics", "start": float(start), "mid": float(mid),
                                 "end": float(end), "adaptive": int(bool(adaptive)), "step": step,
                                 "calendar": calendar})
    if pixel:
        return result.squeeze(("y", "x"), drop=True)
    if cube.rio.crs is not None:
        result = result.rio.write_crs(cube.rio.crs)
    return result


def _coordinates_block(block, ce, n_jobs):
    from . import _core

    t, h, w = block.shape
    if block.size == 0:
        return np.full((2, t, h, w), np.nan, dtype=np.float32)
    out = _core.tsa.polar_coordinates_batch(_flat(block), ce, n_jobs)  # (pixels, 2, time)
    return np.ascontiguousarray(out.transpose(1, 2, 0)).reshape(2, t, h, w)


def polar_coordinates(tsi: Any, *, calendar: Optional[str] = None, dates: Optional[Sequence[Any]] = None,
                      band: Union[str, int, None] = None, nodata: Union[float, str, None] = "auto", chunks: Any = None,
                      n_jobs: int = -1) -> xr.DataArray:
    """The polar coordinates of each pixel's series (FORCE's PCT: the products PCX and PCY).

    Each step is put on the circle of ``zeit.polar_metrics``: the angle is the day of the year (a calendar of
    365 days, 29 February sharing day 60 with 1 March) as ``r = doy / 365 * 2 pi``, the radius the value, and
    the coordinates are ``x = value * cos(r)`` and ``y = value * sin(r)``. The steps without a value (NaN, or
    the NoData value) are filled first by linear interpolation in time (constant beyond the first and last
    valid step) and negative values count as 0, as in FORCE's ``polar-hl.c``; the series needs neither a
    regular step nor several years. A pixel with no valid step is NaN (FORCE writes 0 there when the pixel is
    not masked out).

    Parameters
    ----------
    tsi
        A ``(time, y, x)`` cube (in memory or dask), anything ``zeit.load_raster`` reads, a numpy
        ``(time, y, x)`` with ``dates``, or one pixel's series; typically the output of ``zeit.interpolate``
        (FORCE's TSI), but any series with dates works. A ``(time, band, y, x)`` cube needs ``band``.
    calendar
        ``"standard"`` or ``"force"``, as for ``zeit.polar_metrics`` (default: the one recorded by
        ``zeit.interpolate``). The angle is the day of the year of FORCE's calendar in both, so the values do not
        change; the argument is checked and recorded in ``attrs``.
    dates, band, nodata, chunks, n_jobs
        As for ``zeit.polar_metrics``.

    Returns
    -------
    xarray.DataArray
        ``(component, time, y, x)`` float32, with ``component = ["x", "y"]``, the ``time`` of the input and its
        coordinates and CRS (the layout of ``zeit.polar_metrics``, ``(metric, year, y, x)``, the dimension that
        names the product first). The values are not rounded: FORCE writes ``(short)`` (truncated), which is
        ``np.trunc(pct).astype("int16")``. ``pct.sel(component="x")`` is PCX and ``"y"`` is PCY.

    Examples
    --------
    >>> tsi = zeit.interpolate(ndvi * 10000, "rbf", step=16, calendar="force")   # FORCE's TSI
    >>> pct = zeit.polar_coordinates(tsi)                             # (component, time, y, x)
    >>> pcx, pcy = pct.sel(component="x"), pct.sel(component="y")
    """
    from ._embeddings import refuse
    from ._series_api import _as_dask, _series_cube

    refuse(tsi, "zeit.polar_coordinates")
    cube, pixel = _series_cube(tsi, dates=dates, band=band, chunks=chunks, need_dates=True, nodata=nodata)
    calendar = _calendar_of(cube, calendar)
    index = pd.DatetimeIndex(cube.time.values)
    if len(index) < 1 or index.isna().any():
        raise ValueError("polar_coordinates needs a date for every step")
    years = index.year.values
    doy = _CUM[index.month.values - 1] + index.day.values
    ce = ((years - int(years.min())) * 365 + doy).astype(np.int64)
    if (np.diff(ce) < 0).any():
        raise ValueError("polar_coordinates needs the dates in increasing order")

    threads = resolve(n_jobs)
    if cube.chunks is not None:
        import dask.array as da

        arr, _ = _as_dask(cube)
        chunks_out = ((2,),) + arr.chunks
        out = da.map_blocks(_coordinates_block, arr, ce, threads, dtype=np.float32, new_axis=[0], chunks=chunks_out,
                            meta=np.empty((0,) * 4, np.float32))
    else:
        out = _coordinates_block(np.asarray(cube.values), ce, threads)

    coords = {"component": ["x", "y"], "time": cube.time.values}
    for name, c in cube.coords.items():  # other labels of the steps (e.g. the sensor of load_force_ard)
        if name != "time" and c.dims == ("time",):
            coords[name] = ("time", c.values)
    if not pixel:
        for name in ("y", "x", "spatial_ref"):
            if name in cube.coords:
                coords[name] = cube.coords[name]
    result = xr.DataArray(out, dims=("component", "time", "y", "x"), coords=coords, name="polar_coordinates",
                          attrs={"algorithm": "polar_coordinates", "calendar": calendar})
    if pixel:
        return result.squeeze(("y", "x"), drop=True)
    if cube.rio.crs is not None:
        result = result.rio.write_crs(cube.rio.crs)
    return result


_NOISE_ARITHMETIC = ("force", "float")
_NODATA = -9999  # FORCE's no-data value of the ARD (int16)


def _force_calendar(index: pd.DatetimeIndex) -> np.ndarray:
    """FORCE's ``ce``: ``year * 365 + doy`` on a calendar without leap days (29 February shares day 60 with
    1 March, 31 December of a leap year is day 365), as int32."""
    doy = _CUM[index.month.values - 1] + index.day.values
    return (index.year.values.astype(np.int64) * 365 + doy).astype(np.int32)


def _ce_dates(ce: np.ndarray) -> pd.DatetimeIndex:
    """The dates FORCE prints for its ``ce`` (``ce2date`` of ``date-cl.c``): year ``floor(ce / 365)`` and the day of
    its non-leap table (a multiple of 365 is 31 December of the year before), so a 29 February never comes out."""
    ce = np.asarray(ce, dtype=np.int64)
    year = ce // 365
    doy = ce - year * 365
    year = np.where(doy == 0, year - 1, year)
    doy = np.where(doy == 0, 365, doy)
    month = np.searchsorted(_CUM, doy, side="left")  # _CUM[month - 1] < doy <= _CUM[month] (365 for December)
    day = doy - _CUM[month - 1]
    return pd.DatetimeIndex(pd.to_datetime({"year": year, "month": month, "day": day}))


_CALENDARS = ("standard", "force")


def _check_calendar(calendar: Any) -> str:
    calendar = str(calendar).lower()
    if calendar not in _CALENDARS:
        raise ValueError(f"calendar must be one of {_CALENDARS}, got {calendar!r}")
    return calendar


def _calendar_of(cube: xr.DataArray, calendar: Optional[str]) -> str:
    """The calendar asked for, else the one ``zeit.interpolate`` recorded in the series, else ``"standard"``."""
    if calendar is None:
        calendar = cube.attrs.get("calendar", "standard")
    return _check_calendar(calendar)


def _as_int16(block: np.ndarray, scale: Optional[float]) -> np.ndarray:
    """The values the filter reads, FORCE's ``short``: times ``scale``, truncated towards zero, NaN as no-data
    (-9999), clipped to the 16 bits."""
    if block.dtype == np.int16 and scale is None:
        return block
    if scale is None and block.dtype.kind in "iu":
        return np.clip(block, -32768, 32767).astype(np.int16)
    x = np.asarray(block, dtype=np.float64)
    if scale is not None:
        x = x * float(scale)
    x = np.where(np.isnan(x), float(_NODATA), x)
    return np.clip(np.trunc(x), -32768, 32767).astype(np.int16)


def _noise_block(dat, valid, ce, scale, above, below, arithmetic, n_jobs):
    return _noise_block_counts(dat, valid, ce, scale, above, below, arithmetic, n_jobs)[0]


def _noise_block_scaled_counts(
    raw,
    valid,
    ce,
    scale_per_date,
    offset_per_date,
    mult,
    above,
    below,
    arithmetic,
    n_jobs,
    *,
    raw_nodata=None,
):
    """Zero-copy noise screening directly on raw ``uint16``/``float32``/``float64`` cubes with per-date scaling.

    Computes ``(raw * scale[t] + offset[t]) * mult`` in IEEE-754 float64 inside Rust's 64-pixel tile loop,
    avoiding a full-cube float64 intermediate allocation.
    """
    from . import _core

    t, ny, nx = raw.shape
    valid = np.asarray(valid, dtype=bool)
    if raw.size == 0:
        return valid.copy(), 0, 0
    s = np.ascontiguousarray(scale_per_date, dtype=np.float64)
    o = np.ascontiguousarray(offset_per_date, dtype=np.float64)
    r2 = np.ascontiguousarray(raw).reshape(t, -1)
    v2 = np.ascontiguousarray(valid).reshape(t, -1)
    ce_i32 = np.ascontiguousarray(ce, dtype=np.int32)
    m = float(mult)
    if raw.dtype == np.uint16:
        rn = 0 if raw_nodata is None else int(raw_nodata)
        mask, removed, restored = _core.tsa.screen_noise_cube_u16(
            r2, v2, ce_i32, s, o, m, rn, above, below, _NODATA, arithmetic, n_jobs
        )
    elif raw.dtype == np.float32:
        has_rn = raw_nodata is not None and np.isfinite(raw_nodata)
        rn = float(raw_nodata) if has_rn else 0.0
        mask, removed, restored = _core.tsa.screen_noise_cube_f32(
            r2, v2, ce_i32, s, o, m, has_rn, rn, above, below, _NODATA, arithmetic, n_jobs
        )
    elif raw.dtype == np.float64:
        has_rn = raw_nodata is not None and np.isfinite(raw_nodata)
        rn = float(raw_nodata) if has_rn else 0.0
        mask, removed, restored = _core.tsa.screen_noise_cube_f64(
            r2, v2, ce_i32, s, o, m, has_rn, rn, above, below, _NODATA, arithmetic, n_jobs
        )
    else:
        if raw.dtype.kind in "iu":
            rn = 0 if raw_nodata is None else raw_nodata
            x = np.where(raw != rn, raw.astype(np.float64) * s[:, None, None] + o[:, None, None], np.nan)
        else:
            bad = ~np.isfinite(raw)
            if raw_nodata is not None and np.isfinite(raw_nodata):
                bad |= raw == raw_nodata
            x = np.where(bad, np.nan, raw.astype(np.float64) * s[:, None, None] + o[:, None, None])
        d = _as_int16(x, m).reshape(t, -1)
        mask, removed, restored = _core.tsa.screen_noise_cube(
            d, v2, ce_i32, above, below, _NODATA, arithmetic, n_jobs
        )
    return mask.reshape(t, ny, nx), int(removed), int(restored)


def _noise_block_counts(dat, valid, ce, scale, above, below, arithmetic, n_jobs):
    """The new mask, and the numbers of observations removed and restored (counted by the core)."""
    from . import _core

    t, ny, nx = dat.shape
    valid = np.asarray(valid, dtype=bool)
    if dat.size == 0:
        return valid.copy(), 0, 0
    if scale is not None and dat.dtype in (np.float32, np.float64):
        s = np.ones(t, dtype=np.float64)
        o = np.zeros(t, dtype=np.float64)
        r2 = np.ascontiguousarray(dat).reshape(t, -1)
        v2 = np.ascontiguousarray(valid).reshape(t, -1)
        ce_i32 = np.ascontiguousarray(ce, dtype=np.int32)
        fn = _core.tsa.screen_noise_cube_f32 if dat.dtype == np.float32 else _core.tsa.screen_noise_cube_f64
        mask, removed, restored = fn(
            r2, v2, ce_i32, s, o, float(scale), False, 0.0, above, below, _NODATA, arithmetic, n_jobs
        )
        return mask.reshape(t, ny, nx), int(removed), int(restored)
    d = _as_int16(dat, scale).reshape(t, -1)
    v = valid.reshape(t, -1)
    mask, removed, restored = _core.tsa.screen_noise_cube(d, v, ce, above, below, _NODATA, arithmetic, n_jobs)
    return mask.reshape(t, ny, nx), int(removed), int(restored)


def _noise_band(cube: xr.DataArray, band: Union[str, int]):
    """The band of a ``(time, band, y, x)`` cube the filter reads, and its name: by position, by name (exact, then
    ignoring case) or by role (``"blue"`` is ``B02`` or ``SR_B2``, as in ``zeit.compute_indices``)."""
    from .indices import BAND_CANDIDATES, resolve_band

    names = [str(b) for b in np.atleast_1d(cube.band.values)]
    if isinstance(band, (int, np.integer)) and not isinstance(band, bool):
        if not -len(names) <= band < len(names):
            raise ValueError(f"band={band} is out of the {len(names)} bands {names}")
        pos = int(band)
    else:
        key = str(band)
        lower = {n.lower(): n for n in names}
        if key in names:
            pos = names.index(key)
        elif key.lower() in lower:
            pos = names.index(lower[key.lower()])
        else:
            try:
                pos = names.index(resolve_band(key.lower(), names)) if key.lower() in BAND_CANDIDATES else None
            except ValueError:
                pos = None
        if pos is None:
            raise ValueError(f"band {band!r} not found among the bands {names}: give a band name, a role "
                             f"({', '.join(BAND_CANDIDATES)}) or a position")
    return cube.isel(band=pos, drop=True), names[pos]


def screen_noise(data: Any, valid: Any, *, above: float = 3.0, below: float = 1.0, band: Union[str, int] = "blue",
                 scale: Optional[float] = None, dates: Optional[Sequence[Any]] = None, arithmetic: str = "force",
                 chunks: Any = None, n_jobs: int = -1) -> xr.DataArray:
    """The noise filter of FORCE's quality screening (``ABOVE_NOISE`` and ``BELOW_NOISE``): removes the outliers
    of a series and restores the observations the quality screening masked that fit it.

    FORCE calls it right after the QAI screening, on the shortest wavelength band it loaded (reflectance times
    10000), and the mask it makes holds for every band and index. FORCE loads only the bands its indices use
    (``remove_unused_bands``, ``index-parse-hl.c``), so that band is the blue one only when an index needs blue
    (``EVI``, the Tasseled Cap, ``BLUE``): with ``INDEX = NDVI`` it is red, with ``INDEX = NIR`` it is NIR. To
    match a FORCE run, pass that band as ``band``. For each pixel, every valid
    observation that has a valid one on each side gets a residual: the distance from the line through those two
    (the first and the last observation are never in the middle). The noise is the root mean square of the
    residuals; while the largest residual is more than ``above`` times the noise (and more than 2 residuals are
    left) the observation behind it is dropped from the series and the noise is computed again. (At the ends
    of the series, the dropped observation may be the first or the last one instead of the middle one: see
    the source, ``quality-hl.c``.) Then every observation that is masked, is not no-data and was not
    removed above is looked at: where its residual against the nearest valid ones is less than ``below``
    times the last noise, it is valid again. So the filter **also returns observations the QAI masked** as
    cloud, shadow, cirrus or snow: the value under the mask must reach it, and **the order is: the mask of the
    QAI, the filter on the raw band, and only then NaN where the mask says so**. A cube already set to
    NaN under the mask (``cube.where(valid)``) restores nothing, as NaN is no-data.

    It is a port of ``screen_noise`` of FORCE 3.11.00 (Frantz, GPL-3.0-or-later); the thresholds 3 and 1 are
    FORCE's, tuned on its reflectance (int16, times 10000), so they mean something on that scale (see
    ``scale``). The filter has no paper of its own.

    Parameters
    ----------
    data
        A ``(time, band, y, x)`` cube (xarray, in memory or dask), or one band ``(time, y, x)``; or a numpy
        array of either shape with ``dates``. Raw values, not yet masked: the filter reads the ones under the
        mask.
    valid
        The mask of the quality screening, boolean ``(time, y, x)``, True where the observation is usable
        (e.g. ``zeit.qa_mask(qai, "force")``).
    above, below
        FORCE's ``ABOVE_NOISE`` and ``BELOW_NOISE`` (3 and 1), not negative. ``above=0`` and ``below=0`` is
        off (the mask is returned as it is). Note that, as FORCE does, ``above=0`` with ``below > 0``
        removes the largest residual again and again, until 2 residuals are left.
    band
        The band the filter reads: a position, a name (``"B02"``, ``"SR_B2"``, ``"BLUE"``) or a role
        (``"blue"``, as in ``zeit.compute_indices``). Ignored for a cube without a band dimension. FORCE reads
        the shortest wavelength band among those its indices use (``"red"`` for ``INDEX = NDVI``).
    scale
        The factor that takes the values to FORCE's scale, reflectance times 10000: ``scale=10000`` for a
        0-1 float cube. The value is then truncated towards zero to int16, as FORCE's ``(short)``, and NaN
        becomes no-data (-9999, never restored). Without ``scale`` the values are read as they are, so
        integers (or floats that already are the scale) pass unchanged.
    dates
        The date of each step if ``data`` has no ``time`` coordinate (or to replace it). They need not be
        distinct, but must not decrease. FORCE counts days in a calendar of 365 days (``ce = year * 365 +
        doy``, 29 February sharing day 60 with 1 March), which is the one used here; two observations on
        the same day of that calendar (Sentinel-2A and 2B, or 29 February and 1 March) fall in the
        special case below.
    arithmetic
        ``"force"`` (default) reproduces FORCE's arithmetic exactly: the values are int16 and the days int,
        so the slope ``(D - E) / (day_D - day_E)`` between the previous (E) and the next (D) valid
        observation is an integer division (truncated towards zero) and the residual of an observation M is
        ``|M - slope * (day_M - day_E) - E|`` in integers; the squares are summed and the noise computed in
        float32. When the two neighbours are on the same day, FORCE takes ``|M - (D - E) / 2|``, a slip
        (it should be the mean ``(D + E) / 2``). ``"float"`` computes the slope in floating point
        and uses ``(D + E) / 2`` for the same day, everything else is equal. The two differ
        where the integer division drops a fraction of a digital number per day (over long gaps) and
        for observations on the same day.
    chunks
        For a cube without dask: the chunks of the lazy result (``None``: in memory). For dask input, the
        chunks it has, with ``time`` in one chunk (the filter reads a whole series).
    n_jobs
        Threads, as for ``zeit.mann_kendall``.

    Returns
    -------
    xarray.DataArray
        The new mask, boolean ``(time, y, x)`` with the coordinates and georeferencing of the input. In memory,
        ``attrs`` has the ``removed`` and ``restored`` counts (totals; the observations the filter took out
        of ``valid`` and put back) and the parameters (``above``, ``below``, ``arithmetic``, ``band``,
        ``scale``); for dask input the result is lazy, without the counts. The first and last dates never
        change; a series of fewer than 3 dates is returned as it is.

    Examples
    --------
    >>> valid = zeit.qa_mask(qai, "force")               # the QAI screening: True = usable
    >>> keep = zeit.screen_noise(ard, valid)             # on the raw blue band (int16, x 10000)
    >>> keep = zeit.screen_noise(ard, valid, band="red")  # as FORCE with INDEX = NDVI (no blue loaded)
    >>> ndvi = ndvi.where(keep)                          # only now NaN where the mask says
    >>> keep = zeit.screen_noise(refl, valid, scale=10000)   # a 0-1 float cube
    """
    from ._embeddings import refuse
    from ._load import load_raster
    from ._time import to_datetime_index

    refuse(data, "zeit.screen_noise")
    arithmetic = str(arithmetic).lower()
    if arithmetic not in _NOISE_ARITHMETIC:
        raise ValueError(f"arithmetic must be one of {_NOISE_ARITHMETIC}, got {arithmetic!r}")
    for label, value in (("above", above), ("below", below)):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{label} must be a finite number, not negative, got {value}")
    if scale is not None and (not np.isfinite(scale) or scale == 0):
        raise ValueError(f"scale must be a non-zero number, got {scale}")
    if isinstance(data, xr.Dataset):
        raise ValueError("screen_noise needs a DataArray or a numpy array, not a Dataset: pick the variable")

    if isinstance(data, np.ndarray) or (hasattr(data, "dask") and not isinstance(data, xr.DataArray)):
        arr = data
        if arr.ndim not in (3, 4):
            raise ValueError(f"data must be (time, y, x) or (time, band, y, x), got {arr.ndim} dimensions")
        if dates is None:
            raise ValueError("a numpy array needs dates=")
        dims = ("time", "y", "x") if arr.ndim == 3 else ("time", "band", "y", "x")
        coords = {"band": np.arange(arr.shape[1])} if arr.ndim == 4 else {}
        data = xr.DataArray(arr, dims=dims, coords=coords)
    elif isinstance(data, xr.DataArray):
        if "time" not in data.dims:
            raise ValueError(f"data has no 'time' dimension (its dims are {data.dims})")
    else:
        data = load_raster(data, dates=dates)
    if "band" in data.dims:
        data, band_name = _noise_band(data, band)
    else:
        band_name = None
    extra = [d for d in data.dims if d not in ("time", "y", "x")]
    if extra:
        raise ValueError(f"expected (time, y, x) once the band is chosen; the data also has {extra}")
    cube = data.transpose("time", "y", "x")

    if dates is not None:
        index = to_datetime_index(dates)
        if len(index) != cube.sizes["time"]:
            raise ValueError(f"{len(index)} dates for {cube.sizes['time']} steps")
        cube = cube.assign_coords(time=index)
    elif "time" not in cube.coords:
        raise ValueError("the time axis has no dates: pass dates=")
    index = pd.DatetimeIndex(cube.time.values)
    if index.isna().any():
        raise ValueError("screen_noise needs a date for every step")
    if (np.diff(_ns(index)) < 0).any():
        raise ValueError("screen_noise needs dates that do not decrease")
    ce = _force_calendar(index)

    if isinstance(valid, xr.DataArray):
        if set(valid.dims) == {"time", "y", "x"}:
            valid = valid.transpose("time", "y", "x")
        valid = valid.data
    elif not hasattr(valid, "shape"):
        valid = np.asarray(valid)
    if tuple(valid.shape) != tuple(cube.shape):
        raise ValueError(f"valid must have the shape of the data (time, y, x) = {tuple(cube.shape)}, "
                         f"got {tuple(valid.shape)}")

    threads = resolve(n_jobs)
    args = (ce, None if scale is None else float(scale), float(above), float(below), arithmetic, threads)
    d = cube.data
    chunks = None if chunks is False else chunks
    lazy = chunks is not None or hasattr(d, "dask") or hasattr(valid, "dask")
    if lazy:
        import dask.array as da

        if isinstance(chunks, str) and chunks == "auto":
            chunks = (-1,) + _memory.block_shape(d.shape[1:], d.shape[0])
        if hasattr(d, "dask"):
            d = d.rechunk(chunks) if chunks is not None else d
        else:
            d = da.from_array(np.asarray(d), chunks=chunks if chunks is not None else (-1, "auto", "auto"))
        d = _memory.whole_series(d)
        v = valid if hasattr(valid, "dask") else da.from_array(np.asarray(valid))
        v = v.rechunk(d.chunks)
        out = da.map_blocks(_noise_block, d, v, *args, dtype=bool, meta=np.empty((0, 0, 0), bool))
    else:
        out, n_removed, n_restored = _noise_block_counts(np.asarray(d), np.asarray(valid), *args)

    attrs = {"algorithm": "screen_noise", "above": float(above), "below": float(below), "arithmetic": arithmetic}
    if band_name is not None:
        attrs["band"] = band_name
    if scale is not None:
        attrs["scale"] = float(scale)
    if not lazy:
        attrs["removed"] = n_removed
        attrs["restored"] = n_restored
    coords = {"time": cube.time.values}
    for name in ("y", "x", "spatial_ref"):
        if name in cube.coords:
            coords[name] = cube.coords[name]
    result = xr.DataArray(out, dims=("time", "y", "x"), coords=coords, name="valid", attrs=attrs)
    if cube.rio.crs is not None:
        result = result.rio.write_crs(cube.rio.crs)
    return result
