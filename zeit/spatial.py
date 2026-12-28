"""Post-processing of maps and classifications: minimum mapping unit, majority and Bayesian
filters, sits' smoothing of class probabilities, a sieve of small patches and the removal of short
excursions from class series.

Each takes a ``DataArray`` (or a numpy array, or a raster path) and gives back the same
kind, georeferencing and attributes kept.
"""
from typing import Any, Optional

import numpy as np
from scipy import ndimage
from scipy.ndimage import uniform_filter

from ._memory import hold, margin_blocks
from ._nodata import nodata_of
from ._threads import dask_options, resolve


def _as_map(data: Any, what: Optional[str] = None, per_value: int = 0, *, lazy: bool = False):
    """(values, rebuild, da): the values of a map, and a function giving back a result like
    the input (a DataArray with its coordinates, or a numpy array).

    A lazy input, or a raster larger than the memory budget, keeps its dask ``values`` with ``lazy=True``;
    otherwise it is loaded, after ``_memory.need`` says that ``what`` (which takes ``per_value`` bytes a value)
    fits."""
    import os

    import xarray as xr

    read = isinstance(data, (str, os.PathLike))
    if read:
        from ._load import load_raster

        data = load_raster(data)
    if not (lazy and getattr(data, "chunks", None)):
        if what is not None:
            data = hold(data, what, per_value, loaded=read)
        elif getattr(data, "chunks", None):
            data = data.compute(**dask_options())
    if isinstance(data, xr.DataArray):
        template = data

        def rebuild(values, dims=None, keep_attrs=True):
            dims = dims or template.dims
            coords = {c: v for c, v in template.coords.items() if set(v.dims) <= set(dims)}
            out = xr.DataArray(values, dims=dims, coords=coords, name=template.name,
                               attrs=dict(template.attrs) if keep_attrs else {})
            out.name = template.name    # xarray would take a dask array's own
            if "y" in dims and template.rio.crs is not None:
                out = out.rio.write_crs(template.rio.crs)
            return out

        values = data.data if lazy and data.chunks else np.asarray(data.values)
        return values, rebuild, data
    values = data if lazy and getattr(data, "chunks", None) else np.asarray(data)
    return values, (lambda values, dims=None, keep_attrs=True: values), None


def _segments_array(segments: Any) -> np.ndarray:
    """Validate and convert a 2-D segment ID map to contiguous int32."""
    seg_values, _, _ = _as_map(segments, "a map of segments", 8)
    if seg_values.ndim != 2:
        raise ValueError(f"segments must be a 2-D array (y, x), got shape {seg_values.shape}")
    if np.issubdtype(seg_values.dtype, np.integer):
        if seg_values.size:
            info = np.iinfo(np.int32)
            if seg_values.min() < info.min or seg_values.max() > info.max:
                raise ValueError("segment IDs must fit in 32-bit signed integers")
        return np.ascontiguousarray(seg_values, dtype=np.int32)
    if np.issubdtype(seg_values.dtype, np.floating):
        if np.isinf(seg_values).any():
            raise ValueError("segments cannot contain infinite values")
        finite = np.isfinite(seg_values)
        vals = seg_values[finite]
        if vals.size:
            if np.any(np.floor(vals) != vals):
                raise ValueError("segments must contain integer segment IDs")
            info = np.iinfo(np.int32)
            if vals.min() < info.min or vals.max() > info.max:
                raise ValueError("segment IDs must fit in 32-bit signed integers")
        return np.ascontiguousarray(np.where(finite, seg_values, -1), dtype=np.int32)
    raise ValueError(f"segments must be an integer array, got dtype {seg_values.dtype}")


def _prepare_probs_segments(probs: Any, segments: Any, caller: str):
    """Validate 3-D class probabilities (class, y, x) and matching 2-D segments (y, x)."""
    values, rebuild, da = _as_map(probs, f"zeit.{caller}", 12)
    if values.ndim != 3:
        raise ValueError(f"{caller} takes probabilities (class, y, x), got shape {values.shape}")
    if values.shape[0] == 0:
        raise ValueError(f"{caller} requires at least 1 class, got shape {values.shape}")
    finite = values[np.isfinite(values)]
    if finite.size and (finite.max() > 1 or finite.min() < 0):
        raise ValueError("probabilities must be in [0, 1] (divide integer ones by their scale, "
                         "e.g. 10000 for sits')")
    segs = _segments_array(segments)
    if segs.shape != values.shape[1:]:
        raise ValueError(
            f"segments shape {segs.shape} does not match probs spatial shape {values.shape[1:]}"
        )
    return values, rebuild, da, segs


def _validate_smoothness(smoothness: Any, n_classes: int) -> np.ndarray:
    smooth = np.atleast_1d(np.asarray(smoothness, dtype=np.float64))
    if smooth.size == 1:
        smooth = np.repeat(smooth, n_classes)
    if smooth.shape != (n_classes,):
        raise ValueError(f"one smoothness per class: {smooth.size} for {n_classes} classes")
    if not np.all(np.isfinite(smooth) & (smooth > 0)):
        raise ValueError("smoothness must be positive and finite")
    return np.ascontiguousarray(smooth)


def apply_mmu_filter(data: Any, mmu_pixels: int = 11, *, nodata: Any = "auto") -> Any:
    """Minimum Mapping Unit: remove patches smaller than ``mmu_pixels`` pixels.

    A patch is a group of connected (4-neighbour) pixels holding a value (not NoData), whatever
    the value: the islands of a map of disturbances (LandTrendr's year of loss, a magnitude), or
    of any map with NoData around its features. Its pixels become NoData. Reduces
    "salt and pepper" noise.

    data: a map (``DataArray``, numpy array or raster path).
    mmu_pixels: patches with fewer pixels are removed.
    nodata: the value of "no feature": ``"auto"`` (the map's NoData, else ``0``; NaN for
        floats without one), or a number.

    Returns the filtered map, of the input's kind (a path gives a DataArray).
    """
    values, rebuild, da = _as_map(data, "zeit.apply_mmu_filter", 6)
    if values.ndim != 2:
        raise ValueError(f"apply_mmu_filter takes a single map (y, x), got shape {values.shape}")
    if nodata == "auto":
        stored = nodata_of(da) if da is not None else None
        nodata = stored if stored is not None else (np.nan if np.issubdtype(values.dtype, np.floating)
                                                    and np.isnan(values).any() else 0)
    empty = np.isnan(values) if (isinstance(nodata, float) and np.isnan(nodata)) else (values == nodata)
    labeled, num_features = ndimage.label(~empty)
    # a slab at a time: bincount and indexing copy the int32 labels to int64
    flat, step = labeled.reshape(-1), max(1 << 20, num_features + 1)
    sizes = np.zeros(num_features + 1, dtype=np.int64)
    for i in range(0, flat.size, step):
        sizes += np.bincount(flat[i:i + step], minlength=num_features + 1)
    small, remove = sizes < mmu_pixels, np.empty(flat.size, dtype=bool)
    for i in range(0, flat.size, step):
        remove[i:i + step] = small[flat[i:i + step]]
    remove = remove.reshape(labeled.shape) & ~empty
    filtered = np.copy(values)
    filtered[remove] = nodata
    return rebuild(filtered)


def _classes_in(values: np.ndarray, da, nodata: Any):
    """(float values with NaN where missing, the NoData to put back or None)."""
    if nodata == "auto":
        nodata = nodata_of(da) if da is not None and hasattr(da, "rio") else None
    out = values.astype(np.float64)
    if nodata is not None and not (isinstance(nodata, float) and np.isnan(nodata)):
        out[values == nodata] = np.nan
    return out, nodata


def _classes_out(values: np.ndarray, dtype, nodata: Any) -> np.ndarray:
    """The filtered classes back in the input's dtype, NoData where missing. ``values`` (float64, the
    core's result) is written over."""
    missing = np.isnan(values)
    if np.issubdtype(dtype, np.floating):
        out = values.astype(dtype)
        if nodata is not None:
            out[missing] = nodata
        return out
    values[missing] = 0 if nodata is None else nodata
    return values.astype(dtype)


def apply_majority_filter(image: Any, size: int = 3, *, iterations: int = 1, nodata: Any = "auto",
                          n_jobs: int = -1) -> Any:
    """Majority (mode) filter: every pixel takes the most common class of its ``size`` x ``size``
    window (cut at the edges), its own when it is among the most common (else the smallest of
    them), ``iterations`` times or until nothing changes. NoData pixels stay and do not vote.

    image: a class map (``DataArray``, numpy array or raster path). Returns the same kind.
    size: the window, odd (3 = 3 x 3). A lazy map (or a raster larger than the memory budget) is
        filtered block by block, with the same values, and stays lazy.
    iterations: how many times to apply it.
    nodata: ``"auto"`` (the map's NoData, NaN for floats), a number, or ``None``.
    """
    from ._core import postproc

    values, rebuild, da = _as_map(image, lazy=True)
    if values.ndim != 2:
        raise ValueError(f"apply_majority_filter takes a single map (y, x), got shape {values.shape}")

    def run(block: np.ndarray) -> np.ndarray:
        classes, missing = _classes_in(block, da, nodata)
        out = postproc.majority(classes, int(size), int(iterations), resolve(n_jobs))
        return _classes_out(out, block.dtype, missing)

    if not hasattr(values, "dask"):
        return rebuild(run(values))
    postproc.majority(np.zeros((1, 1)), int(size), int(iterations), 1)    # a bad size is refused now
    margin = int(size) // 2 * int(iterations)
    return rebuild(margin_blocks(run, values, margin, dtype=values.dtype, per_pixel=4))


def mmu_sieve(data: Any, min_size: int = 11, *, connectivity: int = 8, nodata: Any = "auto") -> Any:
    """Minimum mapping unit of a class map by a sieve: each patch (pixels of one class connected
    ``connectivity``-wise) of fewer than ``min_size`` pixels is merged, the smallest first, into
    the neighbouring patch with which it shares the longest border (on a tie, the largest), and
    takes its class. Unlike :func:`apply_mmu_filter`, the small patches are not left empty: the
    map stays complete, as with GDAL's sieve.

    data: a class map (``DataArray``, numpy array or raster path).
    min_size: patches with fewer pixels are merged (11 Landsat pixels ~ 1 ha).
    connectivity: 4 or 8 (diagonal pixels in the same patch).
    nodata: ``"auto"`` (the map's NoData, NaN for floats), a number, or ``None``. NoData stays,
        and a patch surrounded by NoData only is kept.

    Returns the map of the input's kind.
    """
    from ._core import postproc

    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")
    values, rebuild, da = _as_map(data, "zeit.mmu_sieve", 16)
    if values.ndim != 2:
        raise ValueError(f"mmu_sieve takes a single map (y, x), got shape {values.shape}")
    classes, nodata = _classes_in(values, da, nodata)
    out = postproc.sieve(classes, int(min_size), connectivity == 8)
    return rebuild(_classes_out(out, values.dtype, nodata))


def smooth_probs(probs: Any, window_size: int = 9, neigh_fraction: float = 0.5,
                 smoothness: Any = 20.0, *, n_jobs: int = -1) -> Any:
    """Bayesian smoothing of class probabilities (Camara et al. 2024, Remote Sensing 16(23):4572,
    the method of sits' ``sits_smooth``): each class's logit, ``log(p / (1 - p))``, is pulled
    towards the mean ``m`` of the highest ``neigh_fraction`` of the logits around it (a
    ``window_size`` window, mirrored at the edges), the more as those logits vary little (their
    sample variance ``s2``) against ``smoothness``: ``w = s2 / (s2 + smoothness)``,
    ``x' = w x + (1 - w) m``. A pixel confident against consistent neighbours keeps its class;
    noise among uncertain pixels goes. Written from the paper; it agrees with bayesEO's
    ``bayes_smooth`` to about 2e-3, with the same class everywhere in the tests. A pixel missing
    (NaN) stays missing and is left out of its neighbours'.

    probs: ``(class, y, x)`` probabilities in [0, 1] (e.g. ``zeit.classify(...,
        probability=True).probability``), a ``DataArray``, numpy array or raster path.
    window_size: the neighbourhood, odd (sits' default 9).
    neigh_fraction: the fraction of the neighbourhood's highest logits that make its mean.
    smoothness: the prior's variance, one number or one per class: higher smooths more.

    Returns the smoothed probabilities, of the input's kind (they no longer sum to one, as
    sits'): the class of each pixel is their ``argmax`` over ``class``.
    """
    from ._core import postproc

    values, rebuild, _ = _as_map(probs, lazy=True)
    lazy = hasattr(values, "dask")
    if values.ndim != 3:
        raise ValueError(f"smooth_probs takes probabilities (class, y, x), got shape {values.shape}")
    if lazy:
        import dask
        import dask.array as da

        low, high = dask.compute(da.nanmin(values), da.nanmax(values), **dask_options())
    else:
        low, high = np.nanmin(values), np.nanmax(values)
    if high > 1 or low < 0:
        raise ValueError("probabilities must be in [0, 1] (divide integer ones by their scale, "
                         "e.g. 10000 for sits')")
    smooth = np.atleast_1d(np.asarray(smoothness, dtype=np.float64))
    if smooth.size == 1:
        smooth = np.repeat(smooth, values.shape[0])
    if smooth.shape != (values.shape[0],):
        raise ValueError(f"one smoothness per class: {smooth.size} for {values.shape[0]} classes")
    if (smooth <= 0).any():
        raise ValueError("smoothness must be positive")
    smooth = np.ascontiguousarray(smooth)

    def run(block: np.ndarray) -> np.ndarray:
        out = postproc.smooth_probs(block.astype(np.float64), int(window_size), smooth, float(neigh_fraction),
                                    resolve(n_jobs))
        return out.astype(block.dtype) if np.issubdtype(block.dtype, np.floating) else out

    if not lazy:
        return rebuild(run(values))
    run(np.zeros((values.shape[0], 1, 1), values.dtype))    # a bad window is refused now
    dtype = values.dtype if np.issubdtype(values.dtype, np.floating) else np.float64
    return rebuild(margin_blocks(run, values, int(window_size) // 2, dtype=dtype,
                                 per_pixel=3 * values.shape[0]))


def _validate_neigh_fraction(neigh_fraction: float) -> float:
    frac = float(neigh_fraction)
    if not (0.0 < frac <= 1.0):
        raise ValueError(f"neigh_fraction must be in (0, 1], got {neigh_fraction}")
    return frac


def smooth_segments(
    probs: Any,
    segments: Any,
    *,
    neigh_fraction: float = 0.5,
    smoothness: Any = 20.0,
    n_jobs: int = -1,
) -> Any:
    """Segment-based Bayesian smoothing of class probabilities (Camara et al. 2024).

    Like :func:`smooth_probs`, each class's logit is shrunk toward the mean of the
    highest ``neigh_fraction`` logits within each segment, weighted by that subset's
    variance against ``smoothness``. Unsegmented pixels (``segments < 0``) or pixels
    with any non-finite probability stay ``NaN``.

    probs: ``(class, y, x)`` probabilities in [0, 1], a ``DataArray``, numpy array or
        raster path.
    segments: ``(y, x)`` integer segment IDs (negative values mark unsegmented pixels),
        a ``DataArray``, numpy array or raster path.
    neigh_fraction: fraction in (0, 1] of each segment's highest logits used.
    smoothness: prior logit variance, one positive number or one per class.
    """
    from ._core import postproc

    values, rebuild, _, segs = _prepare_probs_segments(probs, segments, "smooth_segments")
    smooth = _validate_smoothness(smoothness, values.shape[0])
    frac = _validate_neigh_fraction(neigh_fraction)
    out = postproc.smooth_segments(
        values.astype(np.float64), segs, smooth, frac, resolve(n_jobs)
    )
    if np.issubdtype(values.dtype, np.floating):
        out = out.astype(values.dtype)
    return rebuild(out)


def segment_variance(
    probs: Any,
    segments: Any,
    *,
    neigh_fraction: float = 0.5,
    n_jobs: int = -1,
) -> Any:
    """Per-segment logit variance of class probabilities for the top ``neigh_fraction``
    logits in each segment.

    probs: ``(class, y, x)`` probabilities in [0, 1], a ``DataArray``, numpy array or
        raster path.
    segments: ``(y, x)`` integer segment IDs (negative values mark unsegmented pixels),
        a ``DataArray``, numpy array or raster path.
    neigh_fraction: fraction in (0, 1] of each segment's highest logits used.

    Returns an array or ``DataArray`` of shape ``(class, y, x)`` with the segment logit
    variance at every valid pixel (``0.0`` when fewer than 2 top logits exist, ``NaN``
    for unsegmented or invalid pixels).
    """
    from ._core import postproc

    values, rebuild, _, segs = _prepare_probs_segments(probs, segments, "segment_variance")
    frac = _validate_neigh_fraction(neigh_fraction)
    out = postproc.segment_variance(values.astype(np.float64), segs, frac, resolve(n_jobs))
    if np.issubdtype(values.dtype, np.floating):
        out = out.astype(values.dtype)
    return rebuild(out)


def label_segments(
    probs: Any,
    segments: Any,
    *,
    method: str = "mean",
    n_jobs: int = -1,
) -> Any:
    """Assign a class label, probability, and normalized Shannon entropy to each segment.

    probs: ``(class, y, x)`` probabilities in [0, 1], a ``DataArray``, numpy array or
        raster path.
    segments: ``(y, x)`` integer segment IDs (negative values mark unsegmented pixels),
        a ``DataArray``, numpy array or raster path.
    method: ``"mean"``, ``"median"``, or ``"majority"``.

    Returns an ``xarray.Dataset`` with ``classes`` (``int32``, nodata ``-1``),
    ``probability``, and ``entropy`` when ``probs`` is a ``DataArray`` or raster path,
    or the tuple ``(classes, probability, entropy)`` for plain numpy arrays.
    """
    from ._core import postproc

    if not isinstance(method, str) or method.lower() not in ("mean", "median", "majority"):
        raise ValueError(f"method must be 'mean', 'median', or 'majority', got {method!r}")
    values, _, da, segs = _prepare_probs_segments(probs, segments, "label_segments")
    classes, probability, entropy = postproc.label_segments(
        values.astype(np.float64), segs, method.lower(), resolve(n_jobs)
    )
    if np.issubdtype(values.dtype, np.floating):
        probability = probability.astype(values.dtype)
        entropy = entropy.astype(values.dtype)
    if da is None:
        return classes, probability, entropy

    import xarray as xr

    spatial_dims = da.dims[1:]
    coords = {c: v for c, v in da.coords.items() if set(v.dims) <= set(spatial_dims)}
    ds = xr.Dataset(
        {
            "classes": (spatial_dims, classes),
            "probability": (spatial_dims, probability),
            "entropy": (spatial_dims, entropy),
        },
        coords=coords,
    )
    if da.rio.crs is not None:
        ds = ds.rio.write_crs(da.rio.crs)
    ds["classes"] = ds["classes"].rio.write_nodata(-1, encoded=False)
    return ds


def desawtooth_classes(data: Any, max_length: int = 1, *, nodata: Any = "auto", n_jobs: int = -1) -> Any:
    """Temporal consistency of class series: in each pixel's series, a run of at most
    ``max_length`` dates of one class between two runs of another, the same before and after
    (forest, pasture, forest), takes that class (forest, forest, forest). The runs are those of
    the series given: forest, pasture, crop, pasture, forest with ``max_length=1`` only changes
    the crop. NoData dates stay and do not break a run.

    data: classes ``(time, y, x)`` (a ``DataArray`` with ``time``, a numpy array: time first)
        or one series.
    max_length: the longest excursion removed, in dates.
    nodata: ``"auto"`` (the map's NoData, NaN for floats), a number, or ``None``.

    Returns the series of the input's kind.
    """
    import xarray as xr

    from ._core import postproc

    if isinstance(data, xr.DataArray) and "time" in data.dims and data.dims[0] != "time":
        order = data.dims
        out = desawtooth_classes(data.transpose("time", ...), max_length, nodata=nodata, n_jobs=n_jobs)
        return out.transpose(*order)
    values, rebuild, da = _as_map(data, "zeit.desawtooth_classes", 16)
    if values.ndim == 0:
        raise ValueError("desawtooth_classes takes a series or a cube (time, y, x)")
    classes, nodata = _classes_in(values, da, nodata)
    t = classes.shape[0]
    flat = np.ascontiguousarray(classes.reshape(t, -1).T)
    out = postproc.desawtooth(flat, int(max_length), resolve(n_jobs)).T.reshape(classes.shape)
    return rebuild(_classes_out(out, values.dtype, nodata))


def apply_bayesian_filter(probs: Any, window_size: int = 3) -> Any:
    """Bayesian smoothing of class probabilities: each pixel's probability of a class is
    multiplied by the class's mean probability around it, and the pixel takes the class with
    the highest product. Unlike a majority filter, it weighs the model's confidence.

    probs: ``(class, y, x)`` probabilities or scores (e.g. ``zeit.classify(...,
        probability=True).probability``), a ``DataArray`` or numpy array.

    Returns the winning class per pixel ``(y, x)``: its index (numpy), or, for a DataArray
    whose first dim has coordinates, the class itself. :func:`smooth_probs` is sits' smoothing.
    """
    values, rebuild, da = _as_map(probs, "zeit.apply_bayesian_filter", 12)
    C, Y, X = values.shape
    smoothed_probs = np.zeros_like(values)

    for c in range(C):
        smoothed_probs[c] = uniform_filter(values[c], size=window_size)

    # Bayesian update: P(class|neighbor) is proportional to P(class) * P_neighbor(class)
    updated_probs = values * smoothed_probs
    winner = np.argmax(updated_probs, axis=0)
    if da is None:
        return winner
    first = da.dims[0]
    if first in da.coords:
        winner = np.asarray(da.coords[first].values)[winner]
    return rebuild(winner, dims=da.dims[1:], keep_attrs=False)


def _to_float64_map(values: np.ndarray, da) -> np.ndarray:
    """Convert array to contiguous float64, turning stored DataArray NoData into NaN."""
    arr = np.asarray(values, dtype=np.float64)
    if da is not None and hasattr(da, "rio") and nodata_of(da) is not None:
        nodata = nodata_of(da)
        if not (isinstance(nodata, float) and np.isnan(nodata)):
            arr = np.where(values == nodata, np.nan, arr)
    return np.ascontiguousarray(arr, dtype=np.float64)


def _prepare_sample_mask(mask: Any, shape):
    """Validate and convert an optional 2-D eligibility mask (nonzero/True = eligible) to uint8."""
    if mask is None:
        return None
    m_vals, _, m_da = _as_map(mask)
    if m_vals.ndim != 2:
        raise ValueError(f"mask must be a 2-D array (y, x), got shape {m_vals.shape}")
    if m_vals.shape != shape:
        raise ValueError(f"mask shape {m_vals.shape} does not match spatial shape {shape}")
    if np.issubdtype(m_vals.dtype, np.bool_) or np.issubdtype(m_vals.dtype, np.integer):
        eligible = m_vals != 0
    elif np.issubdtype(m_vals.dtype, np.floating):
        eligible = np.isfinite(m_vals) & (m_vals != 0)
    else:
        raise ValueError(f"mask must be a boolean or numeric array, got dtype {m_vals.dtype}")
    if m_da is not None and hasattr(m_da, "rio") and nodata_of(m_da) is not None:
        nodata = nodata_of(m_da)
        if not (isinstance(nodata, float) and np.isnan(nodata)):
            eligible = eligible & (m_vals != nodata)
    return np.ascontiguousarray(eligible, dtype=np.uint8)


def _validate_sample_args(n: int, window: int, min_value: float, max_value: float, mode: str):
    n_int = int(n)
    window_int = int(window)
    if n_int < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if window_int < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    min_val = float(min_value)
    max_val = float(max_value)
    if np.isnan(min_val) or np.isnan(max_val) or min_val > max_val:
        raise ValueError(
            f"min_value ({min_value}) and max_value ({max_value}) must be non-NaN with min_value <= max_value"
        )
    if not isinstance(mode, str) or mode.lower() not in ("maximum", "minimum", "confidence"):
        raise ValueError(f"mode must be 'maximum', 'minimum', or 'confidence', got {mode!r}")
    return n_int, window_int, min_val, max_val, mode.lower()


def _spatial_coords(da, rows: np.ndarray, cols: np.ndarray) -> dict:
    """Extract 1-D spatial coordinate arrays indexed by (rows, cols) from a DataArray if present."""
    if da is None or da.ndim < 2:
        return {}
    y_dim, x_dim = da.dims[-2], da.dims[-1]
    y_key = "y" if ("y" in da.coords and da.coords["y"].dims == (y_dim,)) else (
        y_dim if (y_dim in da.coords and da.coords[y_dim].dims == (y_dim,)) else None
    )
    x_key = "x" if ("x" in da.coords and da.coords["x"].dims == (x_dim,)) else (
        x_dim if (x_dim in da.coords and da.coords[x_dim].dims == (x_dim,)) else None
    )
    coords = {}
    if x_key is not None and da.coords[x_key].ndim == 1:
        coords["x"] = np.asarray(da.coords[x_key].values)[cols]
    if y_key is not None and da.coords[y_key].ndim == 1:
        coords["y"] = np.asarray(da.coords[y_key].values)[rows]
    return coords


def sample_uncertainty(
    score: Any,
    n: int = 100,
    *,
    window: int = 10,
    min_value: float = float("-inf"),
    max_value: float = float("inf"),
    mask: Any = None,
    mode: str = "maximum",
    n_jobs: int = -1,
) -> dict:
    """Active spatial sampling of a 2-D score map (uncertainty, entropy, DI) with spatial
    non-maximum suppression.

    Selects up to ``n`` finite pixels within ``[min_value, max_value]`` (and nonzero in
    ``mask`` if provided) separated by at least Chebyshev distance ``window`` pixels
    (``max(|r1 - r2|, |c1 - c2|) >= window``).

    score: 2-D ``(y, x)`` numpy array, ``xr.DataArray``, or raster path.
    n: maximum number of samples to return.
    window: minimum Chebyshev pixel spacing (``>= 1``). In ``"confidence"`` mode with
        ``window >= 3``, a 2-D ``window x window`` median filter is applied first.
    min_value, max_value: inclusive bounds on eligible scores.
    mask: optional 2-D mask (bool/int array, ``xr.DataArray``, or path; nonzero/True = eligible).
    mode: ``"maximum"`` (highest scores), ``"minimum"`` (lowest scores), or ``"confidence"``.

    Returns a dict with 1-D arrays ``"row"``, ``"col"``, ``"value"`` (and ``"x"``, ``"y"``
    when ``score`` is a ``DataArray`` or raster path with spatial coordinates).
    """
    from ._core import active_sample

    n_int, window_int, min_val, max_val, mode_str = _validate_sample_args(
        n, window, min_value, max_value, mode
    )
    values, _, da = _as_map(score, "zeit.sample_uncertainty", 8)
    if values.ndim != 2:
        raise ValueError(f"sample_uncertainty takes a 2-D map (y, x), got shape {values.shape}")
    score_f64 = _to_float64_map(values, da)
    mask_u8 = _prepare_sample_mask(mask, values.shape)
    rows, cols, sampled = active_sample.sample_grid(
        score_f64,
        n_int,
        window_int,
        min_val,
        max_val,
        mode_str,
        mask_u8,
        resolve(n_jobs),
    )
    out = {"row": rows, "col": cols, "value": sampled}
    out.update(_spatial_coords(da, rows, cols))
    return out


def sample_confidence(
    probs: Any,
    n: int = 20,
    *,
    window: int = 10,
    min_value: float = 0.5,
    max_value: float = float("inf"),
    mask: Any = None,
    n_jobs: int = -1,
) -> dict:
    """Active per-class high-confidence spatial sampling with median-filter denoising and
    spatial non-maximum suppression.

    probs: 3-D ``(class, y, x)`` probabilities or scores as a numpy array, ``xr.DataArray``,
        or raster path.
    n: maximum number of samples per class.
    window: median filter size (when ``>= 3``) and minimum Chebyshev spacing in pixels.
    min_value, max_value: inclusive bounds on filtered confidence values.
    mask: optional 2-D eligibility mask (bool/int array, ``xr.DataArray``, or path).

    Returns a dict with 1-D arrays ``"class"``, ``"row"``, ``"col"``, ``"value"`` (plus
    ``"x"``, ``"y"`` when ``probs`` is a ``DataArray``/path with spatial coordinates, and
    ``"label"`` when the class dimension has coordinates).
    """
    from ._core import active_sample

    n_int, window_int, min_val, max_val, _ = _validate_sample_args(
        n, window, min_value, max_value, "confidence"
    )
    values, _, da = _as_map(probs, "zeit.sample_confidence", 8)
    if values.ndim != 3:
        raise ValueError(f"sample_confidence takes probabilities (class, y, x), got shape {values.shape}")
    if values.shape[0] == 0:
        raise ValueError(f"sample_confidence requires at least 1 class, got shape {values.shape}")
    probs_f64 = _to_float64_map(values, da)
    mask_u8 = _prepare_sample_mask(mask, values.shape[1:])
    classes, rows, cols, sampled = active_sample.sample_per_class(
        probs_f64,
        n_int,
        window_int,
        min_val,
        max_val,
        "confidence",
        mask_u8,
        resolve(n_jobs),
    )
    out = {"class": classes, "row": rows, "col": cols, "value": sampled}
    out.update(_spatial_coords(da, rows, cols))
    if da is not None:
        first = da.dims[0]
        if first in da.coords and da.coords[first].ndim == 1:
            out["label"] = np.asarray(da.coords[first].values)[classes]
    return out
