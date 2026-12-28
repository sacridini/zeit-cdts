"""``save_raster``: write any map, stack or result of zeit so that GIS software and
``load_raster`` read it back as it was (georeferencing, NoData, band names, dates)."""

import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import rasterio
import rasterio.errors
import rasterio.shutil
import rioxarray  # noqa: F401  (registers the .rio accessor)
import xarray as xr
from rasterio.transform import Affine
from rasterio.windows import Window

from ._load import RASTER_EXTENSIONS, TIME_TAG
from ._nodata import nodata_of
from ._threads import resolve

_XARRAY_EXTENSIONS = (".nc", ".nc4", ".zarr")


def save_raster(
    data: Any,
    path: Union[str, os.PathLike],
    *,
    like: Any = None,
    crs: Any = None,
    transform: Optional[Affine] = None,
    nodata: Optional[float] = None,
    dtype: Any = None,
    band_names: Optional[Sequence[str]] = None,
    compress: str = "deflate",
    driver: Optional[str] = None,
    reference_cube: Any = None,
    categories: Optional[Mapping[int, str]] = None,
    colors: Optional[Mapping[int, Any]] = None,
    compact: bool = False,
) -> Path:
    """Write a map, a stack or a result of zeit.

    Parameters
    ----------
    data
        What to write:

        - a 2-D ``(y, x)``, 3-D ``(band|time, y, x)`` or 4-D ``(time, band, y, x)``
          ``xarray.DataArray``, georeferenced through ``.rio`` or its ``x``/``y``
          coordinates;
        - a numpy or dask array of the same shapes, georeferenced by ``like`` (or
          ``crs`` and ``transform``);
        - an ``xarray.Dataset`` or a ``dict`` of maps, e.g. the result of
          ``extract_events``: ``path`` without an extension becomes a folder with one
          GeoTIFF per variable; a ``.tif`` path one multi-band file named by variable.
    path
        Output file (or folder, see above). The format follows the extension
        (``.tif``, ``.img``, ``.nc``, ``.zarr``...); without one, ``.tif`` is added.
        Missing folders are created.
    like
        A raster (path or DataArray) on the same grid whose CRS and transform
        georeference ``data``, e.g. a numpy result computed from a loaded cube.
    crs, transform
        Coordinate reference system and affine transform; they override those of
        ``data`` and ``like``.
    nodata
        NoData value; overrides the one of ``data``. NaN in floating-point data are
        written as this value. Floats with NaN and no NoData get NaN as NoData.
    dtype
        Data type to write (default: the data's). ``bool`` is written as ``uint8`` and
        64-bit integers as the smallest integer type that holds them. Floats cast to
        integers get ``nodata`` (or the type's maximum) where they are NaN.
    band_names
        Band descriptions. By default: the dates of a ``time`` axis (``1985`` for annual
        series, ``2020-01-15`` otherwise, ``2020-01-15_red`` for a time x band cube), or
        the labels of a ``band`` axis. A time x band cube is written date after date
        (every band of a date together, whatever the order of its dims), its dates
        also in the file's ``ZEIT_TIME`` tag.
    compress
        GeoTIFF compression: ``"deflate"`` (default), ``"lzw"``, ``"zstd"``, ``None``...
    driver
        GDAL driver, when the extension is not enough; ``"COG"`` writes a
        Cloud-Optimised GeoTIFF.
    reference_cube
        Deprecated name of ``like``.
    categories
        The classes of a classified map, ``{value: name}`` (``{1: "forest", 2: "water"}``),
        written as the category names of the first band, as GDAL's ``SetCategoryNames``
        does (for a GeoTIFF, in the ``.aux.xml`` file beside it), where QGIS and Janus read
        them. Values must be non-negative integers; the values without a name get an empty one.
    colors
        The colours of the classes, ``{value: colour}`` with the colour as ``"#RRGGBB"``,
        ``"#RRGGBBAA"`` or an ``(r, g, b)`` / ``(r, g, b, a)`` tuple of 0-255, written as the
        first band's colour table. Needs a ``uint8`` or ``uint16`` map and a GeoTIFF (or COG);
        values without a colour are transparent black. A GeoTIFF palette
        has no per-class alpha: it is kept as 255 (and 0 for the NoData value).
    compact
        For a cube of embeddings (``zeit.load_embeddings``): write it as ``int8``, a quarter of the
        size of the float32 copy, in a GeoTIFF or COG (not with ``dtype=``, ``nodata=`` or ``.nc``/``.zarr``).
        NoData is -128 and the file's ``ZEIT_EMBEDDING_ENCODING`` tag names the encoding;
        ``load_raster`` reads it back as the float32 ``(time, band, y, x)`` cube, with NaN and the
        ``embedding_*`` attributes, and everything that takes a float32 cube takes it. AlphaEarth cubes
        (``aef-int8``) use the product's own curve, ``v = sign(x) * round(sqrt(|x|) * 127.5)`` in
        [-127, 127]: exact for values that came from the product. Any other embeddings (``scaled-int8``)
        get a scale per pixel and date: its dimensions ``q = round(x / 2**(c/8))`` and one more band
        (``scale``) with the code ``c = ceil(8 * log2(max|x| / 127))``, so the error of each value
        is at most ``2**(c/8) / 2``, 0.43% of the pixel's largest value. A pixel-date with a NaN
        dimension is NoData in all of them. Values above about 7.6e6 raise ``ValueError``. Dask cubes are
        encoded block by block.

    Returns
    -------
    pathlib.Path
        The file (or folder) written.

    Notes
    -----
    The dates of a ``time`` axis are also stored in the ``ZEIT_TIME`` metadata tag,
    so ``load_raster`` reads the file back with its ``time`` coordinate; the identity of a
    cube of embeddings (``zeit.load_embeddings``) in ``ZEIT_EMBEDDING``. Large GeoTIFFs
    are tiled, compressed with the predictor that suits the type and become BigTIFF when
    needed; dask arrays are written block by block, never whole in memory.

    Examples
    --------
    >>> ndvi = zeit.load_raster("LT_Stack_NDVI_Rondonia.tif")
    >>> zeit.save_raster(ndvi.sel(time="2020"), "ndvi_2020.tif")
    >>> zeit.save_raster(events, "lt_rondonia")            # dict/Dataset: one file per map
    >>> zeit.save_raster(numpy_map, "map.tif", like=ndvi)  # numpy: georeferenced by like
    >>> zeit.save_raster(classes, "lc.tif", categories={1: "forest", 2: "water"},
    ...                  colors={1: "#2ca02c", 2: "#1f77b4"})
    """
    if reference_cube is not None:
        warnings.warn("save_raster(reference_cube=) is deprecated; use like=", DeprecationWarning, stacklevel=2)
        like = reference_cube if like is None else like
    path = Path(os.path.expanduser(os.fspath(path)))
    options = dict(like=like, crs=crs, transform=transform, nodata=nodata, dtype=dtype,
                   compress=compress, driver=driver)
    extra_tags: Dict[str, str] = {}
    if compact:
        from ._compact import ENCODING_TAG, NODATA, encode_cube

        if isinstance(data, (xr.Dataset, Mapping)) or not isinstance(data, xr.DataArray):
            raise ValueError("compact=True writes one cube of embeddings (a DataArray)")
        if dtype is not None or nodata is not None:
            raise ValueError("compact=True writes int8 with NoData -128: not with dtype= or nodata=")
        ext = path.suffix.lower()
        if ext in _XARRAY_EXTENSIONS or (driver or _driver_for(path.with_suffix(ext or ".tif"))).upper() not in (
                "GTIFF", "COG"):
            raise ValueError("compact=True is written to a GeoTIFF or a COG, not " + (driver or ext))
        data, encoding = encode_cube(data)
        extra_tags = {ENCODING_TAG: encoding}
        options.update(dtype="int8", nodata=NODATA)

    if categories is not None or colors is not None:
        if isinstance(data, (xr.Dataset, Mapping)):
            raise ValueError("categories= and colors= describe one map: save a dict or Dataset layer by layer")
        categories, colors = _check_classes(categories, colors)

    if isinstance(data, (xr.Dataset, Mapping)):
        layers = _layers(data)
        if path.suffix.lower() in _XARRAY_EXTENSIONS:
            return _write_xarray(xr.Dataset({k: _as_dataarray(v) for k, v in layers.items()}), path)
        if path.suffix:
            stacked, names = _stack_layers(layers)
            return _write(stacked, path, band_names=band_names or names, **options)
        path.mkdir(parents=True, exist_ok=True)
        # Prepared first and written together, strip by strip: lazy maps that share a
        # computation (e.g. every metric of extract_events) are computed once.
        _run([_prepare(layer, path / f"{name}.tif", band_names=None, **options) for name, layer in layers.items()])
        return path

    if not path.suffix:
        path = path.with_suffix(".tif")
    if path.suffix.lower() in _XARRAY_EXTENSIONS:
        return _write_xarray(_as_dataarray(data), path)
    job = _prepare(data, path, band_names=band_names, **options)
    job.tags.update(extra_tags)
    job.colors = colors
    if colors and job.profile["dtype"] not in ("uint8", "uint16"):
        raise ValueError(f"colors= needs a uint8 or uint16 map, not {job.profile['dtype']}")
    if colors and job.final_driver.upper() not in ("GTIFF", "COG"):
        raise ValueError("colors= is written for GeoTIFF and COG files")
    _run([job])
    if categories:
        _write_categories(path, categories)
    return path


def _check_classes(categories: Optional[Mapping[int, str]], colors: Optional[Mapping[int, Any]]):
    """The categories as ``{int: str}`` and the colours as ``{int: (r, g, b, a)}``."""
    def value(k: Any) -> int:
        if int(k) != k or k < 0:
            raise ValueError(f"class values are non-negative integers, got {k!r}")
        return int(k)

    cats = {value(k): str(v) for k, v in (categories or {}).items()}
    cols = {}
    for k, c in (colors or {}).items():
        if isinstance(c, str):
            h = c.lstrip("#")
            if len(h) not in (6, 8) or any(ch not in "0123456789abcdefABCDEF" for ch in h):
                raise ValueError(f"a colour is '#RRGGBB', '#RRGGBBAA' or an (r, g, b[, a]) tuple, got {c!r}")
            c = tuple(int(h[i:i + 2], 16) for i in range(0, len(h), 2))
        c = tuple(int(v) for v in c)
        if len(c) == 3:
            c += (255,)
        if len(c) != 4 or not all(0 <= v <= 255 for v in c):
            raise ValueError(f"a colour is (r, g, b[, a]) of 0-255, got {c!r}")
        cols[value(k)] = c
    return cats, cols


def _write_categories(path: Path, categories: Mapping[int, str]) -> None:
    """The category names of band 1 as GDAL stores them for a GeoTIFF: in the PAM ``.aux.xml``
    (index = value, "" for the values without a name)."""
    from xml.sax.saxutils import escape

    names = [categories.get(v, "") for v in range(max(categories) + 1)]
    xml = ['<PAMDataset>', '  <PAMRasterBand band="1">', '    <CategoryNames>']
    xml += [f"      <Category>{escape(n)}</Category>" for n in names]
    xml += ['    </CategoryNames>', '  </PAMRasterBand>', '</PAMDataset>']
    path.with_name(path.name + ".aux.xml").write_text("\n".join(xml) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Datasets and dicts
# ---------------------------------------------------------------------------

def _layers(data: Union[xr.Dataset, Mapping]) -> Dict[str, Any]:
    """The gridded variables of a Dataset or dict, in order."""
    items = data.data_vars.items() if isinstance(data, xr.Dataset) else data.items()
    layers = {}
    for name, value in items:
        if value is None or np.ndim(value) < 2:
            continue
        if isinstance(value, xr.DataArray) and not {"y", "x"} <= set(value.dims):
            continue  # not a map (e.g. the patterns of a twdtw result)
        layers[str(name)] = value
    if not layers:
        raise ValueError("nothing to write: no 2-D or 3-D maps in the data")
    crs = data.rio.crs if isinstance(data, xr.Dataset) else None
    if crs is not None:
        layers = {k: (v.rio.write_crs(crs) if isinstance(v, xr.DataArray) and v.rio.crs is None else v)
                  for k, v in layers.items()}
    return layers


def _stack_layers(layers: Dict[str, Any]) -> Tuple[Any, List[str]]:
    """Maps of a result as one (band, y, x) stack named by variable."""
    arrays, names = [], []
    for name, layer in layers.items():
        if isinstance(layer, xr.DataArray) and layer.dtype.kind == "M":   # dates: decimal years, as alone
            layer = _decimal_years(layer)
        if np.ndim(layer) == 2:
            arrays.append(layer)
            names.append(name)
        else:
            n = layer.shape[0]
            for i in range(n):
                arrays.append(layer[i])
                names.append(f"{name}_{i + 1}")
    shapes = {tuple(np.shape(a)) for a in arrays}
    if len(shapes) > 1:
        raise ValueError(f"the maps have different shapes {sorted(shapes)}; write them to a folder instead")
    common = np.result_type(*[np.asarray(a).dtype if not isinstance(a, xr.DataArray) else a.dtype for a in arrays])
    first = next((a for a in arrays if isinstance(a, xr.DataArray)), None)
    if first is not None:
        maps = [(a if isinstance(a, xr.DataArray) else first.copy(data=np.asarray(a))).astype(common) for a in arrays]
        # each map's own labels: that of its band (the magnitude of S-CCD alerts), which the others do not have
        maps = [m.drop_vars([c for c in m.coords if c not in ("x", "y", "spatial_ref")]) for m in maps]
        stacked = xr.concat(maps, dim="band", coords="minimal", compat="override")
        stacked = stacked.drop_vars("band", errors="ignore")
        if first.rio.crs is not None and stacked.rio.crs is None:
            stacked = stacked.rio.write_crs(first.rio.crs)
    else:
        stacked = np.stack([np.asarray(a).astype(common) for a in arrays])
    return stacked, names


def _as_dataarray(data: Any) -> xr.DataArray:
    if isinstance(data, xr.DataArray):
        return data
    dims = {2: ("y", "x"), 3: ("band", "y", "x"), 4: ("time", "band", "y", "x")}[np.ndim(data)]
    return xr.DataArray(data, dims=dims)


NAME_ATTR = "zeit_name"     # the name of a coordinate renamed in a Zarr store


def _plain_attrs(ds: xr.Dataset) -> xr.Dataset:
    """The dataset with what neither NetCDF nor Zarr can hold as text: attributes (the ``RasterSpec`` that stackstac
    leaves in the cubes of ``build_time_series``, a dict, None) and coordinates of Python objects (the lists of the STAC
    items, such as ``sar:polarizations``). An affine transform is written as its numbers, which rioxarray reads back.
    The input is not changed."""
    def plain(value):
        if isinstance(value, Affine):
            return [float(v) for v in tuple(value)]
        if isinstance(value, (bool, np.bool_)):
            return int(value)
        if isinstance(value, (str, int, float, np.integer, np.floating)):
            return value
        if isinstance(value, np.ndarray) and value.dtype.kind in "iuf":
            return value
        if type(value) in (list, tuple) and value and (all(isinstance(v, str) for v in value) or all(
                isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in value)):
            return list(value)
        return str(value)

    objects = {}
    for name, c in ds.coords.items():
        if c.dtype.kind == "O" and name not in ds.dims and not all(isinstance(v, str) for v in c.values.ravel()):
            text = np.array([str(v) for v in c.values.ravel()], dtype=str).reshape(c.shape)
            objects[name] = (c.dims, text, c.attrs)
    ds = ds.assign_coords(objects) if objects else ds.copy(deep=False)
    ds.attrs = {k: plain(v) for k, v in ds.attrs.items()}
    for name in ds.variables:
        ds[name].attrs = {k: plain(v) for k, v in ds[name].attrs.items()}
    return ds


def _write_xarray(obj: Union[xr.DataArray, xr.Dataset], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    ds = obj.to_dataset(name=obj.name or "data") if isinstance(obj, xr.DataArray) else obj
    ds = _plain_attrs(ds)
    if path.suffix.lower() == ".zarr":
        # a variable is a folder of the store, and Windows has no ":" in names: STAC's "sat:relative_orbit" is written
        # as "sat_relative_orbit", and load_raster gives the name back
        names = {n: str(n).replace(":", "_") for n in ds.coords if ":" in str(n)}
        for old in names:
            ds[old].attrs[NAME_ATTR] = old
        ds = ds.rename(names)
        ds.to_zarr(path, mode="w")
    else:
        encoding = {}
        if not {"netcdf4", "h5netcdf"} & set(xr.backends.list_engines()):
            # scipy writes NetCDF-3, without the 64-bit integers of a date with a time of day: seconds as float64
            encoding = {n: {"dtype": "float64", "units": "seconds since 1970-01-01"}
                        for n, v in ds.variables.items() if v.dtype.kind == "M"}
        ds.to_netcdf(path, encoding=encoding)
    return path


# ---------------------------------------------------------------------------
# One raster
# ---------------------------------------------------------------------------

class _Job:
    """One raster to write: its (band, y, x) array and everything about the file."""

    def __init__(self, array, path, target, profile, names, times, final_driver, compress, tags=None):
        self.array, self.path, self.target, self.profile = array, path, target, profile
        self.names, self.times, self.final_driver, self.compress = names, times, final_driver, compress
        self.tags = tags or {}
        self.colors = None


def _write(data: Any, path: Path, **options) -> Path:
    _run([_prepare(data, path, **options)])
    return path


def _prepare(data: Any, path: Path, *, like: Any, crs: Any, transform: Optional[Affine], nodata: Optional[float],
             dtype: Any, band_names: Optional[Sequence[str]], compress: Optional[str], driver: Optional[str]) -> _Job:
    da = data if isinstance(data, xr.DataArray) else None
    if da is not None:
        da = _spatial_last(da)
        if da.ndim >= 4 and "time" in da.dims[:-2]:
            # date after date, every band of a date together (as Earth Engine, Janus and load_raster read them)
            da = da.transpose("time", ...)
        if da.dtype.kind == "M":  # dates (e.g. CCDC's t_break) are written as decimal years
            da = _decimal_years(da)
    ndim = np.ndim(data)
    if ndim < 2:
        raise ValueError(f"a raster has at least 2 dimensions, got shape {np.shape(data)}")

    # Band names and dates, before the cube is flattened to (band, y, x).
    names, times = _band_labels(da)
    if band_names is not None:
        names = list(band_names)
    array = da.data if da is not None else data
    if ndim == 2:
        array = array[None, ...]
    elif ndim > 3:
        array = array.reshape((int(np.prod(array.shape[:-2])),) + tuple(array.shape[-2:]))
    count, height, width = array.shape
    if names is not None and len(names) != count:
        raise ValueError(f"{len(names)} band names for {count} bands")
    if times is not None and ndim < 3:
        times = None

    crs_, transform_ = _georef(da, like, (height, width))
    crs_ = crs if crs is not None else crs_
    transform_ = transform if transform is not None else transform_
    if transform_ is None:
        warnings.warn(f"{path.name}: no georeferencing (pass like=, or crs= and transform=); "
                      "the raster is written in pixel coordinates.", UserWarning, stacklevel=4)

    if nodata is None and da is not None:
        nodata = nodata_of(da, encoded=True)
    out_dtype, nodata = _out_dtype(array, dtype, nodata)

    path.parent.mkdir(parents=True, exist_ok=True)
    drv = driver or _driver_for(path)
    final_driver = drv
    target = path
    if drv.upper() == "COG":  # COG is a copy-only driver: write a GeoTIFF, then copy it
        drv = "GTiff"
        target = path.with_name(path.stem + ".__tmp__.tif")
    profile = dict(driver=drv, height=height, width=width, count=count, dtype=out_dtype)
    if crs_ is not None:
        profile["crs"] = crs_
    if transform_ is not None:
        profile["transform"] = transform_
    if nodata is not None:
        profile["nodata"] = nodata
    if drv == "GTiff":
        profile.update(_gtiff_options(out_dtype, compress, height, width))
    from ._embeddings import tags_of

    tags = dict(tags_of(da) or {})
    if da is not None and "spatial_normalize" in da.attrs:   # compared by zeit.monitor; load_raster gives it back
        tags["spatial_normalize"] = str(da.attrs["spatial_normalize"])
    return _Job(array, path, target, profile, names, times, final_driver, compress, tags)


def _run(jobs: List[_Job]) -> None:
    """Write the rasters strip by strip; the lazy strips of every raster are computed
    together, so the work they share is done once."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
        files = [rasterio.open(job.target, "w", **job.profile) for job in jobs]
        try:
            for job, dst in zip(jobs, files):
                if job.colors:   # before the pixels: a GeoTIFF's palette cannot change once they are written
                    dst.write_colormap(1, job.colors)
            for window, blocks in _strips([job.array for job in jobs]):
                for job, dst, block in zip(jobs, files, blocks):
                    dst.write(_cast(block, job.profile["dtype"], job.profile.get("nodata")), window=window)
            for job, dst in zip(jobs, files):
                if job.names is not None:
                    for i, name in enumerate(job.names, start=1):
                        dst.set_band_description(i, str(name))
                if job.times is not None:
                    dst.update_tags(**{TIME_TAG: json.dumps([t.isoformat() for t in job.times])})
                if job.tags:
                    dst.update_tags(**job.tags)
        finally:
            for dst in files:
                dst.close()
    for job in jobs:
        if job.final_driver.upper() == "COG":
            rasterio.shutil.copy(job.target, job.path, driver="COG", compress=job.compress or "NONE")
            rasterio.shutil.delete(job.target)


def _is_lazy(array: Any) -> bool:
    return hasattr(array, "chunks") and hasattr(array, "compute") and array.chunks is not None


def _strips(arrays: List[Any]):
    """(window, blocks) pairs: whole arrays, or row strips of the lazy ones (computed in one go)."""
    lazy = [a for a in arrays if _is_lazy(a)]
    if not lazy:
        yield None, [np.asarray(a) for a in arrays]
        return
    import dask

    workers = _workers()
    height, width = lazy[0].shape[-2:]
    row = 0
    for size in lazy[0].chunks[-2]:
        parts = [a[..., row:row + size, :] for a in arrays]
        computed = iter(dask.compute(*[p for p in parts if _is_lazy(p)], **workers))
        blocks = [next(computed) if _is_lazy(p) else np.asarray(p) for p in parts]
        yield Window(0, row, width, size), blocks
        row += size


def _workers() -> Dict[str, int]:
    """zeit's threads as dask's ``num_workers`` (its default is every processor, and each block
    at once takes memory), unless the user configured dask or a distributed client is active."""
    import dask

    if any(dask.config.get(key, None) is not None for key in ("num_workers", "pool", "scheduler")):
        return {}
    if "distributed" in sys.modules:
        try:
            sys.modules["distributed"].get_client()
            return {}
        except ValueError:  # no client
            pass
    return {"num_workers": resolve(-1)}


def _spatial_last(da: xr.DataArray) -> xr.DataArray:
    rename = {d: n for d, n in (("lat", "y"), ("latitude", "y"), ("lon", "x"), ("longitude", "x"))
              if d in da.dims and n not in da.dims}
    if rename:
        da = da.rename(rename)
    if "y" in da.dims and "x" in da.dims:
        da = da.transpose(*[d for d in da.dims if d not in ("y", "x")], "y", "x")
    return da


def _decimal_years(da: xr.DataArray) -> xr.DataArray:
    """Dates as decimal years (2020-07-02 -> ~2020.5); NaT becomes NaN."""
    days_in_year = xr.where(da.dt.is_leap_year, 366.0, 365.0)
    years = da.dt.year + (da.dt.dayofyear - 1) / days_in_year
    return years.where(da.notnull()).astype(np.float64).assign_attrs(units="decimal year")


def _date_label(times: pd.DatetimeIndex) -> List[str]:
    if (times.month == 1).all() and (times.day == 1).all() and (times.normalize() == times).all():
        return [str(t.year) for t in times]
    return [t.strftime("%Y-%m-%d") for t in times]


def _band_labels(da: Optional[xr.DataArray]) -> Tuple[Optional[List[str]], Optional[pd.DatetimeIndex]]:
    """Band descriptions (and the dates of a time axis) of a DataArray: of a time x band cube, time first,
    ``2020-01-15_red`` and each date once (its bands follow it)."""
    if da is None or da.ndim == 2:
        return None, None
    lead = da.dims[:-2]
    has_time = "time" in lead and "time" in da.coords and np.issubdtype(da.time.dtype, np.datetime64)
    times = pd.DatetimeIndex(da.time.values) if has_time else None
    if da.ndim >= 4:
        import itertools
        labels = [_date_label(times) if dim == "time" and times is not None else [str(v) for v in _coord(da, dim)]
                  for dim in lead]
        return ["_".join(parts) for parts in itertools.product(*labels)], times if lead[0] == "time" else None
    if times is not None:
        return _date_label(times), times
    if lead[0] in da.coords:  # labels of the band axis: names, years, vertex numbers...
        return [str(v) for v in da[lead[0]].values], None
    return None, None


def _coord(da: xr.DataArray, dim: str) -> Optional[np.ndarray]:
    return da[dim].values if dim in da.coords else np.arange(1, da.sizes[dim] + 1)


def _georef(da: Optional[xr.DataArray], like: Any, shape: Tuple[int, int]) -> Tuple[Any, Optional[Affine]]:
    crs, transform = None, None
    if da is not None:
        crs, transform = _georef_of(da)
    if like is not None and (crs is None or transform is None):
        if isinstance(like, xr.DataArray):
            ref_crs, ref_transform = _georef_of(like)
            ref_shape = (like.sizes.get("y"), like.sizes.get("x"))
        else:
            with rasterio.open(os.path.expanduser(os.fspath(like))) as src:
                ref_crs, ref_transform, ref_shape = src.crs, src.transform, (src.height, src.width)
        if tuple(ref_shape) != tuple(shape):
            raise ValueError(f"like= is {ref_shape[0]}x{ref_shape[1]} cells, the data {shape[0]}x{shape[1]}")
        crs = crs if crs is not None else ref_crs
        transform = transform if transform is not None else ref_transform
    return crs, transform


def _georef_of(da: xr.DataArray) -> Tuple[Any, Optional[Affine]]:
    crs = da.rio.crs
    if crs is None and da.attrs.get("crs") is not None:  # e.g. stackstac cubes
        crs = da.attrs["crs"]
    transform = None
    if "x" in da.coords and "y" in da.coords and da.sizes.get("x", 0) > 1 and da.sizes.get("y", 0) > 1:
        transform = da.rio.transform(recalc=True)
        # The transform stored with the data is exact; the one recomputed from the cell
        # centres carries float noise. Keep the stored one when both agree (it is stale
        # after a plain .isel, which the recomputed one catches).
        stored = da.rio.transform()
        if np.allclose(tuple(stored)[:6], tuple(transform)[:6], rtol=1e-9, atol=1e-9 * max(abs(transform.a), 1e-12)):
            transform = stored
    elif da.rio.crs is not None or "spatial_ref" in da.coords:
        candidate = da.rio.transform()
        transform = None if candidate == Affine.identity() else candidate
    return crs, transform


def _driver_for(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in (".tif", ".tiff", ""):
        return "GTiff"
    try:
        from rasterio.drivers import driver_from_extension
        return driver_from_extension(path)
    except (ImportError, ValueError):
        if ext in RASTER_EXTENSIONS:
            return "GTiff"
        raise ValueError(f"no GDAL driver for {ext!r}; pass driver=")


def _gtiff_options(dtype: str, compress: Optional[str], height: int, width: int) -> Dict[str, Any]:
    options: Dict[str, Any] = {"BIGTIFF": "IF_SAFER"}
    if compress:
        options["compress"] = compress
        if compress.lower() in ("deflate", "lzw", "zstd"):
            options["predictor"] = 3 if np.dtype(dtype).kind == "f" else 2
    if height > 256 or width > 256:
        options.update(tiled=True, blockxsize=256, blockysize=256)
    return options


def _out_dtype(array: Any, dtype: Any, nodata: Optional[float]) -> Tuple[str, Optional[float]]:
    src = np.dtype(array.dtype)
    if dtype is not None:
        out = np.dtype(dtype)
    elif src == bool:
        out = np.dtype("uint8")
    elif src.kind in "iu" and src.itemsize == 8:
        low, high = (int(v) for v in (np.min(array), np.max(array))) if array.size else (0, 0)
        if nodata is not None and np.isfinite(nodata):
            low, high = min(low, int(nodata)), max(high, int(nodata))
        out = np.result_type(np.min_scalar_type(low), np.min_scalar_type(high))
        if out.itemsize < 1 or out.kind not in "iu":
            out = np.dtype("int64")
    elif src == np.float16:
        out = np.dtype("float32")
    else:
        out = src

    if out.kind == "f":
        if nodata is None and _has_nan(array):
            nodata = float("nan")
    elif src.kind == "f" and nodata is None and _has_nan(array):
        nodata = float(np.iinfo(out).max)
    if nodata is not None and out.kind in "iu" and np.isnan(nodata):
        raise ValueError(f"nodata=NaN cannot be written in an integer raster ({out.name})")
    return out.name, nodata


def _has_nan(array: Any) -> bool:
    if np.dtype(array.dtype).kind != "f":
        return False
    if _is_lazy(array):
        return True  # not computed just to look: NaN as NoData is harmless when there is none
    return bool(np.isnan(array).any())


def _cast(block: np.ndarray, dtype: str, nodata: Optional[float]) -> np.ndarray:
    block = np.asarray(block)
    if block.dtype.kind == "f" and nodata is not None and not np.isnan(nodata):
        block = np.where(np.isnan(block), nodata, block)
    return block.astype(dtype, copy=False)
