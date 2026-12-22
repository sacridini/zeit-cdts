"""Speckle filters of radar backscatter: ``zeit.speckle_filter``.

The filtering is done by the compiled core (``rust/zeit-core/src/speckle.rs``), written from the papers of Quegan and
Yu (2001), Lee (1980) and Lee (1981).
"""

import functools
import json
import warnings
from typing import Any, Optional, Sequence

import numpy as np
import rioxarray  # noqa: F401 - registers the .rio accessor
import xarray as xr

from . import _change as ch
from ._radar import probe_median

METHODS = ("quegan", "lee", "refined_lee")
_LEE_ENL = 4.4
_ORDER = ("time", "band", "y", "x")


def _block(arr: np.ndarray, method: str, window: int, enl: Optional[float], missing: Sequence[float],
           threads: int = 1) -> np.ndarray:
    """``(time, band, y, x)`` -> the filtered series, float32, by the compiled core."""
    from . import _core

    return np.asarray(_core.speckle.apply(ch.kernel_array(arr), method, int(window), enl,
                                          [float(v) for v in missing], int(threads)))


def _at_least(chunks: Sequence[int], size: int) -> tuple:
    """`chunks` with the neighbours joined until each has at least `size` (or there is only one)."""
    out, acc = [], 0
    for c in chunks:
        acc += c
        if acc >= size:
            out.append(acc)
            acc = 0
    if acc:
        if out:
            out[-1] += acc
        else:
            out.append(acc)
    return tuple(out)


def _lazy(arr, method: str, window: int, enl: Optional[float], missing: Sequence[float]):
    """``_block`` over a dask ``(time, band, y, x)`` array, each block with a halo of half a window in y and x."""
    import dask.array as da

    r = window // 2
    work = arr.rechunk({0: -1}) if method == "quegan" else arr
    y, x = _at_least(work.chunks[2], r), _at_least(work.chunks[3], r)
    if (y, x) != work.chunks[2:]:
        work = work.rechunk({2: y, 3: x})
    fn = functools.partial(_block, method=method, window=window, enl=enl, missing=tuple(missing), threads=1)
    depth = {0: 0, 1: 0, 2: r if len(y) > 1 else 0, 3: r if len(x) > 1 else 0}
    meta = np.empty((0, 0, 0, 0), np.float32)
    if depth[2] or depth[3]:
        # boundary="none": no halo beyond the image, so the windows are truncated there only
        out = da.overlap.map_overlap(fn, work, depth=depth, boundary="none", trim=True, dtype=np.float32, meta=meta)
    else:
        out = da.map_blocks(fn, work, dtype=np.float32, meta=meta)
    return out.rechunk(arr.chunks)


def speckle_filter(
    data: Any,
    method: str = "quegan",
    *,
    window: int = 7,
    enl: Optional[float] = None,
    nodata: Any = "auto",
    chunks: Any = None,
    n_jobs: int = -1,
) -> xr.DataArray:
    """Reduce the speckle of radar backscatter (e.g. Sentinel-1 RTC gamma0) in linear power.

    Do not filter the input of :func:`zeit.omnibus`, whose test assumes the original speckle. Filtering helps before
    CCDC, BFAST, LandTrendr or a classification of radar.

    Parameters
    ----------
    data
        A cube ``(time, band, y, x)``, ``(time, y, x)``, ``(band, y, x)`` or ``(y, x)`` of linear backscatter power
        (not dB), or anything ``zeit.load_raster`` reads. Values that are NaN, the nodata value or not positive are
        missing: the windows use the valid pixels only (and are truncated at the border of the image).
    method
        ``"quegan"`` (default), the multitemporal filter of Quegan and Yu (2001): ``J_k = E[I_k] / N * sum_i
        I_i / E[I_i]``, ``E`` the mean of the window of date ``i`` and ``N`` the dates valid at the pixel. It uses the
        other dates and keeps most of the resolution; it needs a time dimension of at least two dates, of one relative
        orbit and pass (a warning if ``sat:relative_orbit`` or ``sat:orbit_state`` vary). ``"lee"``, the filter of Lee
        (1980), and ``"refined_lee"``, his filter of 1981 with windows aligned to the edges, filter each date alone.
    window
        The side of the window in pixels, odd and at least 3 (default 7). ``"refined_lee"`` takes 7 only.
    enl
        The equivalent number of looks of the speckle (see :func:`zeit.estimate_enl`). ``"lee"``: default 4.4.
        ``"refined_lee"``: the default estimates the noise at each pixel from the nine 3 x 3 sub-windows. ``"quegan"``
        does not use it.
    nodata, chunks, n_jobs
        As in :func:`zeit.imad`. A lazy cube stays lazy (the dates of ``"quegan"`` in one chunk) and gives the same
        values as in memory.

    Returns
    -------
    xarray.DataArray
        float32 with the shape, dimensions, coordinates, attributes and CRS of the input, NaN where the input is
        missing. ``attrs["speckle_filter"]`` is a JSON record (the method, window and ENL).

    Examples
    --------
    >>> smooth = zeit.speckle_filter(s1)                        # Quegan and Yu over the series
    >>> smooth = zeit.speckle_filter(s1, "refined_lee")         # each date alone
    """
    from ._threads import resolve

    who = "zeit.speckle_filter"
    if method not in METHODS:
        raise ValueError(f"method= must be one of {METHODS}, got {method!r}")
    if not isinstance(window, (int, np.integer)) or window < 3 or window % 2 == 0:
        raise ValueError(f"window= must be an odd number of pixels of at least 3, got {window!r}")
    if method == "refined_lee" and window != 7:
        raise ValueError(f"method='refined_lee' has a window of 7, got window={window!r}")
    if enl is not None:
        if method == "quegan":
            raise ValueError("method='quegan' does not use enl=")
        if not (np.isfinite(enl) and enl > 0):
            raise ValueError(f"enl= must be positive, got {enl!r}")
        enl = float(enl)
    elif method == "lee":
        enl = _LEE_ENL
    cube = ch.to_cube(data, who, chunks)
    dims = cube.dims
    if not {"y", "x"} <= set(dims) or not set(dims) <= set(_ORDER):
        raise ValueError(f"{who} needs dimensions y and x, and optionally time and band, got {dims}")
    if method == "quegan":
        if "time" not in dims or cube.sizes["time"] < 2:
            raise ValueError(f"{who}: method='quegan' needs a time dimension with at least two dates; use 'lee' or "
                             "'refined_lee' for one date")
        for key in ("sat:relative_orbit", "relative_orbit", "sat:orbit_state", "orbit_state"):
            if key in cube.coords and np.unique(np.asarray(cube.coords[key].values)).size > 1:
                warnings.warn(f"{who}: the series mixes {key} values; the backscatter depends on the viewing "
                              "geometry and the dates are combined. Use one relative orbit and pass.", stacklevel=2)
                break
    if cube.attrs.get("units") == "dB":
        raise ValueError(f"{who} needs linear power, and the data is in dB (attrs['units']): convert with "
                         "zeit.from_db first")
    missing = ch.missing_values(cube, nodata)
    if probe_median(cube, missing) < 0:
        raise ValueError(f"{who} needs linear power: the median of the data is negative, which means dB. Convert "
                         "with zeit.from_db first")

    present = [d for d in _ORDER if d in dims]
    work = cube.transpose(*present)
    absent = tuple(i for i, d in enumerate(_ORDER) if d not in dims)
    index = tuple(None if i in absent else slice(None) for i in range(4))
    back = tuple(0 if i in absent else slice(None) for i in range(4))
    if work.chunks is None:
        out = _block(work.values[index], method, window, enl, missing, resolve(n_jobs))[back]
    else:
        out = _lazy(work.data[index], method, window, enl, missing)[back]

    result = xr.DataArray(out, dims=work.dims, coords=work.coords, name=cube.name).transpose(*dims)
    result.attrs = {k: v for k, v in cube.attrs.items() if k not in ("_FillValue", "nodata", "missing_value")}
    result.attrs["speckle_filter"] = json.dumps({"method": method, "window": int(window), "enl": enl})
    if cube.rio.crs is not None:
        result = result.rio.write_crs(cube.rio.crs)
    if cube.rio.nodata is not None:   # the missing values are NaN now
        result = result.rio.write_nodata(np.nan, encoded=False)
    return result
