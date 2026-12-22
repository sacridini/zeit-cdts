"""Radar backscatter in decibels and back (``zeit.to_db``, ``zeit.from_db``)."""

from typing import Any, Callable, Sequence

import numpy as np
import rioxarray  # noqa: F401 - registers the .rio accessor
import xarray as xr

from ._change import missing_values


def _out_dtype(dtype) -> np.dtype:
    return np.dtype(np.float64) if np.dtype(dtype) == np.float64 else np.dtype(np.float32)


def _values(a: Any, missing: Sequence[float], dtype: np.dtype) -> np.ndarray:
    """A float copy of `a` with the missing (and masked) values as NaN."""
    if isinstance(a, np.ma.MaskedArray):
        a = a.astype(dtype).filled(np.nan)
    a = np.asarray(a)
    out = np.array(a, dtype=dtype)
    for m in missing:
        out[a == m] = np.nan
    return out


def _db(a: Any, missing: Sequence[float], dtype: np.dtype) -> np.ndarray:
    x = _values(a, missing, dtype)
    ok = np.isfinite(x) & (x > 0)
    out = np.full(x.shape, np.nan, dtype=dtype)
    np.log10(x, out=out, where=ok)
    out *= 10
    return out


def _linear(a: Any, missing: Sequence[float], dtype: np.dtype) -> np.ndarray:
    x = _values(a, missing, dtype)
    with np.errstate(over="ignore"):
        out = np.asarray(np.power(dtype.type(10), x / 10), dtype=dtype)
    return np.where(np.isfinite(x) & np.isfinite(out), out, dtype.type(np.nan))


def probe_median(cube: xr.DataArray, missing: Sequence[float] = ()) -> float:
    """The median of a sample of `cube` (NaN if it has no value), to tell dB (negative) from linear power. Of a lazy cube
    only the middle chunk is read: it may come from the network."""
    if cube.chunks is not None:
        middle = {}
        for d, sizes in zip(cube.dims, cube.chunks):
            k = len(sizes) // 2
            start = sum(sizes[:k])
            middle[d] = slice(start, start + sizes[k])
        cube = cube.isel(middle)
    steps = {"time": 8, "y": 64, "x": 64}
    probe = cube.isel({d: slice(None, None, max(1, cube.sizes[d] // n)) for d, n in steps.items() if d in cube.dims})
    values = np.asarray(probe.values, dtype=np.float64)
    values = values[np.isfinite(values) & ~np.isin(values, list(missing))]
    return float(np.median(values)) if values.size else float("nan")


def _convert(data: Any, kernel: Callable, units: str, who: str) -> Any:
    if not isinstance(data, xr.DataArray):
        return kernel(data, (), _out_dtype(np.asarray(data).dtype))
    if data.attrs.get("units") == units:
        raise ValueError(f"{who}: the data is already in {units} (attrs['units'])")
    dtype = _out_dtype(data.dtype)
    declared = data.rio.nodata
    out = xr.apply_ufunc(kernel, data, kwargs={"missing": missing_values(data, "auto"), "dtype": dtype},
                         dask="parallelized", output_dtypes=[dtype], keep_attrs=True)
    out.name = data.name
    out.attrs = {k: v for k, v in data.attrs.items() if k not in ("_FillValue", "nodata", "missing_value")}
    out.attrs["units"] = units
    if declared is not None:   # the missing values are NaN now
        out = out.rio.write_nodata(np.nan, encoded=False)
    return out


def to_db(data: Any) -> Any:
    """Linear backscatter power (e.g. Sentinel-1 RTC gamma0) in decibels, ``10 log10(x)``.

    Parameters
    ----------
    data
        An xarray DataArray (a lazy one stays lazy; coordinates, attributes and CRS are kept) or a numpy array of
        linear power.

    Returns
    -------
    DataArray or numpy.ndarray
        float32 (float64 for float64 input). What is not positive or not finite, and a DataArray's nodata (0 for an
        integer one that declares none), is NaN. A DataArray gets ``attrs["units"] = "dB"``; data already in dB is a
        ValueError.

    Filter, average and take ratios in linear power, not in dB.
    """
    return _convert(data, _db, "dB", "zeit.to_db")


def from_db(data: Any) -> Any:
    """Backscatter in decibels as linear power, ``10 ** (x / 10)``: the inverse of :func:`to_db`.

    Parameters
    ----------
    data
        An xarray DataArray (a lazy one stays lazy; coordinates, attributes and CRS are kept) or a numpy array in dB.

    Returns
    -------
    DataArray or numpy.ndarray
        float32 (float64 for float64 input). What is not finite, and a DataArray's nodata (0 for an integer one that
        declares none), is NaN. A DataArray gets ``attrs["units"] = "linear"``; data already linear (by its
        ``units``) is a ValueError.
    """
    return _convert(data, _linear, "linear", "zeit.from_db")
