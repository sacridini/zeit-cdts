"""Each date compared with its surroundings in space: ``zeit.spatial_normalize``.

The computation is done by the compiled core (``rust/zeit-core/src/spatial_normalize.rs``). The dates are independent
of each other. A lazy cube is computed block by block in y and x, each block reading a margin around it and telling
the core where it lies in the image, so that the nodes and the blocks are those of the whole image.
"""

import functools
import json
import zlib
from typing import Any, NamedTuple, Optional, Tuple, Union

import numpy as np
import rioxarray  # noqa: F401 - registers the .rio accessor
import xarray as xr

from ._monitor import _check_grid, _Grid, _grid_of, _mask_of
from ._save import _georef_of
from ._series_api import _series_cube
from ._threads import resolve
from ._warp import transform_of

METHODS = ("difference", "ratio", "zscore")
MIN_PIXELS = 25     # the fewest clear reference pixels that give a reference (the core's MIN_PIXELS)
MAX_CLASSES = 32
WINDOW_METRES = 3000    # the default window


class _Spec(NamedTuple):
    window: Optional[int]
    region: Optional[int]
    percentile: Optional[float]
    method: str
    min_valid: float
    step: Optional[int]


def _whole(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _spec(window: Any, region: Any, percentile: Any, method: str, min_valid: Any, step: Any) -> _Spec:
    """The parameters checked, with the defaults filled in."""
    if (window is None) == (region is None):
        raise ValueError("give one of window= and region=, both in pixels" + (
            " (the default window of 3 km needs a projected CRS)" if window is None else ""))
    if window is not None and not (_whole(window) and window >= 3 and window % 2 == 1):
        raise ValueError(f"window= must be an odd number of pixels of at least 3, got {window!r}")
    if region is not None and not (_whole(region) and region >= 2):
        raise ValueError(f"region= must be a number of pixels of at least 2, got {region!r}")
    if method not in METHODS:
        raise ValueError(f"method= must be one of {METHODS}, got {method!r}")
    if method == "zscore":
        if region is None:
            raise ValueError("method='zscore' needs region=, not window=")
        if percentile is not None:
            raise ValueError("method='zscore' uses the mean and the standard deviation: leave percentile= None")
    else:
        if percentile is None:
            percentile = 95 if window is not None else 50
        if not 0 <= percentile <= 100:
            raise ValueError(f"percentile= must be 0 to 100, got {percentile!r}")
        percentile = float(percentile)
    if not 0 <= min_valid <= 1:
        raise ValueError(f"min_valid= must be a share, 0 to 1, got {min_valid!r}")
    if step is not None:
        if window is None:
            raise ValueError("step= goes with window=, not with region=")
        if not (_whole(step) and step >= 1):
            raise ValueError(f"step= must be a number of pixels of at least 1, got {step!r}")
    elif window is not None:
        step = max(1, window // 8)
    return _Spec(None if window is None else int(window), None if region is None else int(region), percentile,
                 method, float(min_valid), None if step is None else int(step))


def _default_window(cube: xr.DataArray) -> Optional[int]:
    """The odd number of pixels nearest above ``WINDOW_METRES`` (at least 9), None without a projected CRS."""
    crs = cube.rio.crs
    if crs is None or not crs.is_projected:
        return None
    pixels = WINDOW_METRES / (abs(transform_of(cube).a) * crs.linear_units_factor[1])
    return max(9, round(pixels) | 1)


def _classes_of(classes: Any, grid: _Grid) -> Tuple[np.ndarray, int]:
    """The classes renumbered 1 to K (0: no class), uint8, and K."""
    if isinstance(classes, xr.DataArray):
        classes = classes.squeeze([d for d in classes.dims if d not in ("y", "x") and classes.sizes[d] == 1],
                                  drop=True)
        if set(classes.dims) != {"y", "x"}:
            raise ValueError(f"classes must be (y, x), got {classes.dims}")
        classes = classes.transpose("y", "x")
        crs, transform = _georef_of(classes)
        y, x = (np.asarray(classes[d].values) if d in classes.coords else None for d in ("y", "x"))
        _check_grid(grid, _Grid(classes.shape, y, x, crs, transform, {}, False), "classes")
    values = np.asarray(classes.values if isinstance(classes, xr.DataArray) else classes)
    if values.shape != grid.shape:
        raise ValueError(f"classes has the shape {values.shape} and the data {grid.shape}")
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"classes must be integers, got {values.dtype}")
    positive = values > 0
    found = np.unique(values[positive])
    if not len(found):
        raise ValueError("classes has no pixel with a class (a positive value)")
    if len(found) > MAX_CLASSES:
        raise ValueError(f"classes has {len(found)} classes; at most {MAX_CLASSES}")
    out = np.zeros(grid.shape, dtype=np.uint8)
    out[positive] = np.searchsorted(found, values[positive]) + 1
    return out, len(found)


def _block(arr: np.ndarray, classes: np.ndarray, mask: np.ndarray, n_classes: int, spec: _Spec,
           full: Tuple[int, int], offset: Tuple[int, int], out: Tuple[int, int, int, int], dtype: Any,
           threads: int) -> np.ndarray:
    """``(time, y, x)`` of a part of the image -> the rows and columns ``out`` of the image, normalized."""
    from . import _core

    return _core.spatial_normalize.apply(
        np.ascontiguousarray(arr, dtype=dtype), np.ascontiguousarray(classes), np.ascontiguousarray(mask),
        n_classes, spec.window, spec.region, spec.step or 1, spec.method,
        0.0 if spec.percentile is None else spec.percentile, spec.min_valid, full, offset, out, int(threads))


def _margins(chunks: Tuple[int, ...], size: int, spec: _Spec):
    """For each chunk of an axis of ``size`` pixels: its start and end, and those of the pixels it reads."""
    lo = 0
    for length in chunks:
        hi = lo + length
        if spec.window is not None:
            margin = spec.window // 2 + spec.step
            yield lo, hi, max(lo - margin, 0), min(hi + margin, size)
        else:
            r = spec.region
            yield lo, hi, lo // r * r, min(-(-hi // r) * r, size)
        lo = hi


def _lazy(arr, classes: np.ndarray, mask: np.ndarray, n_classes: int, spec: _Spec, dtype: Any):
    """``_block`` over a dask ``(time, y, x)`` array: its chunks in y and x, each with the margin it needs."""
    import dask.array as da

    ny, nx = arr.shape[1:]
    rows = []
    for y0, y1, top, bottom in _margins(arr.chunks[1], ny, spec):
        row = []
        for x0, x1, left, right in _margins(arr.chunks[2], nx, spec):
            part = arr[:, top:bottom, left:right].rechunk({1: -1, 2: -1})
            fn = functools.partial(
                _block, classes=classes[top:bottom, left:right], mask=mask[top:bottom, left:right],
                n_classes=n_classes, spec=spec, full=(ny, nx), offset=(top, left), out=(y0, y1, x0, x1),
                dtype=dtype, threads=1)
            row.append(da.map_blocks(fn, part, dtype=dtype, chunks=(part.chunks[0], (y1 - y0,), (x1 - x0,)),
                                     meta=np.empty((0, 0, 0), dtype)))
        rows.append(row)
    return da.block(rows)


def spatial_normalize(
    data: Any,
    *,
    window: Optional[int] = None,
    region: Optional[int] = None,
    percentile: Optional[float] = None,
    mask: Any = None,
    classes: Any = None,
    method: str = "difference",
    min_valid: float = 0.01,
    step: Optional[int] = None,
    dates: Any = None,
    band: Union[str, int, None] = None,
    chunks: Any = None,
    nodata: Union[float, str, None] = "auto",
    n_jobs: int = -1,
) -> xr.DataArray:
    """Compare each pixel, on each date, with the forest around it.

    What the whole neighbourhood shares (a drought, a season) disappears from the series and a local change, such as
    a clearing, stays. The idea is that of Hamunyela et al. (2016); this is not their exact method. Each date is
    computed alone: its result does not depend on the other dates of the cube.

    Use it before a detector::

        ndvi_n = zeit.spatial_normalize(ndvi, mask=forest)
        zeit.monitor(ndvi_n, ..., mask=forest)

    It lowers the noise of each pixel, so a threshold counted in sigmas must be raised: in two windows of the Chaco,
    to about 11 to 15 in the EWMACD. ``zeit.monitor`` takes 11 by itself on this result; ``zeit.ewmacd`` keeps 3, so
    pass ``sigmas=11`` there. A clearing larger than the window lowers its own
    reference. Do not use it before :func:`zeit.ccdc` or :func:`zeit.sccd`, which expect reflectance.

    Parameters
    ----------
    data
        One index: a ``(time, y, x)`` cube (in memory or dask), one dated image, anything ``zeit.load_raster`` reads,
        a ``(time, band, y, x)`` cube or Dataset with ``band``, or a numpy ``(time, y, x)`` with ``dates``.
    window
        The reference of a pixel comes from the window of this side, in pixels (odd, at least 3), centred on it and
        truncated at the border of the image. Default, without ``region``: 3 km (101 pixels at 30 m, 301 at 10 m;
        at least 9), which needs a projected CRS.
    region
        The reference comes from square blocks of this side, in pixels (at least 2), from the first row and column of
        the cube; the last ones may be partial.
    percentile
        The reference is this percentile (0 to 100, as ``numpy.nanpercentile``) of the clear reference pixels.
        Default: 95 with ``window``, 50 with ``region``.
    mask
        Boolean (or 0/1) ``(y, x)`` on the grid of the data: the pixels that form the reference, e.g. forest (default:
        all). Every pixel gets a result, those outside the mask too.
    classes
        Integer ``(y, x)`` on the grid of the data, at most 32 classes: the reference of a pixel uses the pixels of
        ``mask`` of its own class. A pixel of class 0 or negative has no result.
    method
        ``"difference"`` (value - reference), ``"ratio"`` (value / reference, missing where the reference is not
        positive) or ``"zscore"`` (with ``region`` only: (value - mean) / population standard deviation of the block,
        missing where it is 0).
    min_valid
        The share of the reference pixels of the window or block that must be clear on the date (0 to 1). There must
        also be at least 25 clear ones, so a ``window`` or ``region`` below 5 gives no result. Otherwise the
        reference is missing.
    step
        With ``window``: the percentile is computed at pixels spaced ``step`` apart (and on the last row and column)
        and interpolated bilinearly between them, using the ones that have a reference. Default:
        ``max(1, window // 8)``. ``step=1`` computes it at every pixel, which is much slower.
    dates, band, chunks, nodata, n_jobs
        As for ``zeit.ewmacd``. A lazy cube stays lazy, computed chunk by chunk, with the same values as in memory.

    Returns
    -------
    xarray.DataArray
        ``(time, y, x)``, float32 for float32 input, else float64, with the coordinates and CRS of the input, NaN
        where the input or the reference is missing. ``attrs["spatial_normalize"]`` is a JSON record of the
        parameters and of a checksum of ``mask`` and ``classes``: ``zeit.monitor`` keeps it and refuses an update
        normalized in another way, or not normalized.

    References
    ----------
    Hamunyela, E., Verbesselt, J., & Herold, M. (2016). Using spatial context to improve early detection of
    deforestation from Landsat time series. Remote Sensing of Environment, 172, 126-138.
    """
    from ._embeddings import refuse

    refuse(data, "zeit.spatial_normalize")
    cube, pixel = _series_cube(data, dates=dates, band=band, chunks=chunks, nodata=nodata, single_date=True)
    if pixel:
        raise ValueError("zeit.spatial_normalize needs images (time, y, x), not the series of one pixel")
    if window is None and region is None and method != "zscore":
        window = _default_window(cube)
    spec = _spec(window, region, percentile, method, min_valid, step)
    grid = _grid_of(cube, False)
    if mask is None:
        reference = np.ones(grid.shape, dtype=bool)
    else:
        try:
            reference = _mask_of(mask, grid)
        except ValueError as e:
            raise ValueError(str(e).replace("than the training", "than the data")) from None
    if classes is None:
        of_class, n_classes = np.ones(grid.shape, dtype=np.uint8), 1
    else:
        try:
            of_class, n_classes = _classes_of(classes, grid)
        except ValueError as e:
            raise ValueError(str(e).replace("than the training", "than the data")) from None

    dtype = np.float32 if cube.dtype == np.float32 else np.float64
    if cube.chunks is None:
        full = grid.shape
        out = _block(cube.values, of_class, reference, n_classes, spec, full, (0, 0), (0, full[0], 0, full[1]),
                     dtype, resolve(n_jobs))
    else:
        out = _lazy(cube.data, of_class, reference, n_classes, spec, dtype)

    result = xr.DataArray(out, dims=cube.dims, coords=cube.coords, name=cube.name)
    dropped = {"_FillValue", "nodata", "missing_value", "add_offset"}
    if spec.method != "difference":   # no unit is left
        dropped |= {"scale_factor", "units"}
    result.attrs = {k: v for k, v in cube.attrs.items() if k not in dropped}
    # the checksum tells apart the references of two masks or maps of classes (None: every pixel, one class)
    checksum = None if mask is None and classes is None else zlib.crc32((of_class * reference).tobytes())
    result.attrs["spatial_normalize"] = json.dumps({**spec._asdict(), "reference_crc32": checksum})
    if cube.rio.crs is not None:
        result = result.rio.write_crs(cube.rio.crs)
    if cube.rio.nodata is not None:   # the missing values are NaN now
        result = result.rio.write_nodata(np.nan, encoded=False)
    return result
