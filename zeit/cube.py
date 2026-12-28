import xarray as xr
from pystac_client import Client
import stackstac
import geopandas as gpd

# Known public STAC catalogs
STAC_CATALOGS = {
    "earth_search": "https://earth-search.aws.element84.com/v1",
    "planetary_computer": "https://planetarycomputer.microsoft.com/api/stac/v1",
    "brazil_data_cube": "https://data.inpe.br/bdc/stac/v1/"
}

from typing import Any, List, Mapping, Optional, Sequence, Tuple, Union
import xarray as xr

import concurrent.futures
import json
import math
import re
import threading
import warnings
from collections import Counter
from datetime import timedelta

import numpy as np
import pandas as pd
import rasterio
from rasterio.errors import RasterioIOError
try:  # stackstac internals, for the read-error warning only: without them the cube is read as before
    from stackstac.nodata_reader import NodataReader, exception_matches
    from stackstac.rio_reader import AutoParallelRioReader
except ImportError:  # pragma: no cover - another stackstac layout
    AutoParallelRioReader = None

from . import _bandpass, _qa, _tsa
from .indices import (INDICES, canonical_index, index_array, parse_metrics, refuse_radar_indices, temporal_metrics,
                      DEFAULT_METRICS)

# GDAL settings for many concurrent COG range reads: read the header in one request,
# and time out and retry stalled or failed requests instead of waiting on them forever.
GDAL_ENV = stackstac.rio_reader.LayeredEnv(
    always=dict(
        GDAL_HTTP_MULTIRANGE="YES",
        GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
        GDAL_INGESTED_BYTES_AT_OPEN="65536",
        GDAL_HTTP_TIMEOUT="60",
        GDAL_HTTP_CONNECTTIMEOUT="15",
        GDAL_HTTP_MAX_RETRY="5",
        GDAL_HTTP_RETRY_DELAY="1",
    ),
    open=dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", VSI_CACHE=True),
    read=dict(VSI_CACHE=False),
)

# Read errors that turn an asset into nodata instead of failing the whole cube: missing
# files and corrupted blocks. stackstac matches exception *instances* whose message is a
# regex; access errors (missing credentials, requester-pays buckets) still raise.
ERRORS_AS_NODATA = (
    RasterioIOError("HTTP response code: 404"),
    RasterioIOError(".*IReadBlock failed"),
    RasterioIOError(".*not recognized as( being in)? a supported file format"),
)


class ReadErrorWarning(UserWarning):
    """An asset (or a block of it) could not be read and became nodata (see `ERRORS_AS_NODATA`)."""


#: Files that had a read error turned into nodata in this process: ``{url without its token: message}``.
READ_ERRORS: dict = {}
_READ_ERRORS_LOCK = threading.Lock()


def _report_read_error(url: str, what: str) -> None:
    """Warn, once per file, that ``url`` became nodata, naming the file (its name carries the scene and the band)."""
    key = str(url).split("?")[0]
    with _READ_ERRORS_LOCK:
        first = key not in READ_ERRORS
        READ_ERRORS[key] = what
    if first:
        name = key.rsplit("/", 1)[-1]
        warnings.warn(ReadErrorWarning(
            f"{name}: {what}; read as nodata (scene and band are in the file name; the cube has gaps there). "
            f"URL: {key}"), stacklevel=2)


class _WatchedDataset:
    """A stackstac dataset whose tolerated read errors (`ERRORS_AS_NODATA`) are reported before they become a
    fully masked block."""

    def __init__(self, ds, url, errors):
        self._ds, self._url, self._errors = ds, url, errors

    def read(self, window, **kwargs):
        try:
            return self._ds.read(window=window, **kwargs)
        except Exception as e:
            if not exception_matches(e, self._errors):
                raise
            _report_read_error(self._url, f"a block could not be read ({str(e).strip()[:200]})")
            return np.ma.masked_all((1, int(window.height), int(window.width)), dtype=kwargs["out_dtype"])

    def close(self):
        self._ds.close()


if AutoParallelRioReader is not None:
    class _ZeitReader(AutoParallelRioReader):
        """stackstac's reader, reporting (`ReadErrorWarning`, once per file) what `ERRORS_AS_NODATA` turns into
        nodata.

        stackstac has no callback for it, and its own plain warning does not say which scene it was; the error is
        caught one level down, in the dataset, and answered with the same fully masked block stackstac would
        give."""

        def _open(self):
            ds = super()._open()
            if isinstance(ds, NodataReader):   # the open failed and stackstac already turned it into nodata
                _report_read_error(self.url, "could not be opened")
                return ds
            return _WatchedDataset(ds, self.url, self.errors_as_nodata)
else:  # pragma: no cover
    _ZeitReader = None

# Sentinel-2 L2A reflectance assets (not SCL, AOT, WVP...).
_S2_SPECTRAL = re.compile(r"B(0[1-9]|1[0-2]|8A)")


def _is_planetary_computer(source: str) -> bool:
    return "planetarycomputer" in STAC_CATALOGS.get(source, source)


# HLS v2.0 (Harmonized Landsat Sentinel-2; User Guide, Tables 3, 6-9): the asset of each band
# role in its Landsat (L30) and Sentinel-2 (S30) products. The S30 NIR is the narrow B8A, the
# one adjusted to OLI's band 5; L30's B10/B11 are thermal, S30's B11/B12 are SWIR.
HLS_ROLES = {
    "l30": dict(coastal="B01", blue="B02", green="B03", red="B04", nir="B05", swir1="B06", swir2="B07"),
    "s30": dict(coastal="B01", blue="B02", green="B03", red="B04", nir="B8A", swir1="B11", swir2="B12"),
}
HLS_ANGLES = ("SZA", "SAA", "VZA", "VAA")   # degrees x 100, fill 40000


def _hls_kind(collection_name: str) -> Optional[str]:
    """``"l30"`` or ``"s30"`` for an HLS collection (``hls2-l30``, ``HLSS30.v2.0``...), else None."""
    name = collection_name.lower()
    if "hls" not in name:
        return None
    return "l30" if "l30" in name else "s30" if "s30" in name else None


#: "sentinel-1-rtc", "sentinel1-grd", "S1_GRD", "COPERNICUS/S1_GRD"... (not "sentinel-2", "hls2-s30" or Landsat).
_S1_NAME = re.compile(r"sentinel[-_ ]?1(?![0-9])|(?<![a-z0-9])s1(?![a-z0-9])")


def _is_sentinel1(collection) -> bool:
    """Whether every collection (a name or a list) is a Sentinel-1 one."""
    names = [collection] if isinstance(collection, str) else list(collection)
    return bool(names) and all(_S1_NAME.search(str(c).lower()) for c in names)


def _qa_band_for(collection_name: str, source: str = "") -> Optional[str]:
    if _is_sentinel1(collection_name):   # radar: no QA band (and not Sentinel-2's SCL)
        return None
    if _hls_kind(collection_name):   # before the Sentinel-2 test: "hls2-s30" contains "s2"
        return "Fmask"
    if "sentinel" in collection_name or "s2" in collection_name:
        # Planetary Computer keeps the Sentinel-2 asset names in capitals (B04, SCL).
        return "SCL" if _is_planetary_computer(source) else "scl"
    if "landsat" in collection_name or "l8" in collection_name:
        return "qa_pixel"
    return None


def _stac_band_map(collection_name: str, source: str = "") -> dict:
    """Asset name of each band role (see `zeit.indices`) for the known collections."""
    kind = _hls_kind(collection_name)
    if kind:
        return {k: v for k, v in HLS_ROLES[kind].items() if k != "coastal"}
    if "landsat" in collection_name:
        return dict(blue="blue", green="green", red="red", nir="nir08", swir1="swir16", swir2="swir22")
    if "sentinel-2" in collection_name or "s2" in collection_name:
        if _is_planetary_computer(source):
            return dict(blue="B02", green="B03", red="B04", nir="B08", swir1="B11", swir2="B12")
        return dict(blue="blue", green="green", red="red", nir="nir", swir1="swir16", swir2="swir22")
    return {}


#: The classes of the ``mask=`` option of the STAC builders, in canonical order, and what ``mask=None`` masks
#: (cloud, shadow, cirrus and snow since 3.13.0; water stays). One convention for Zeit: see `zeit._qa`.
MASK_CLASSES = _qa.MASK_CLASSES
DEFAULT_MASK = _qa.DEFAULT_MASK
_LANDSAT_BITS = _qa.LANDSAT_BITS
_FMASK_BITS = _qa.HLS_BITS
_SCL_CLASSES = _qa.SCL_CLASSES


def _normalize_mask(mask) -> Tuple[str, ...]:
    """The ``mask=`` option as a tuple of class names in canonical order (None is the default mask, "none" is
    ``()``): `zeit._qa.normalize_mask`."""
    return _qa.normalize_mask(mask)


def _clear_mask(qa: np.ndarray, qa_band: str, mask: Optional[Tuple[str, ...]] = None) -> np.ndarray:
    """Boolean clear-sky mask from an integer QA array: `zeit._qa.clear` of the product of ``qa_band``.

    ``mask=None`` is the default mask (cloud, shadow, cirrus, snow); a tuple of class names
    (`_normalize_mask`) masks exactly those classes, and the no-data and fill pixels always."""
    return _qa.clear(qa, _qa.product_of_band(qa_band), mask)


def _is_landsat_c2(collection) -> bool:
    """Whether every collection is a Landsat one (not HLS, whose name says Landsat too)."""
    names = [collection] if isinstance(collection, str) else list(collection)
    return all("landsat" in str(c).lower() and not _hls_kind(str(c)) for c in names)


def _check_mask_harmonize(collection, mask, harmonize, fit, apply_cloud_mask):
    """Validate ``mask``, ``harmonize`` and ``fit`` (before anything is read) and return the normalized mask."""
    given = mask is not None
    mask = _normalize_mask(mask)
    if given and apply_cloud_mask is False and mask not in (DEFAULT_MASK, ()):
        raise ValueError("mask= needs the cloud mask: apply_cloud_mask=False contradicts it (leave it out or True)")
    if fit not in ("rma", "ols"):
        raise ValueError(f"fit must be 'rma' or 'ols', not {fit!r}")
    if harmonize is not None:
        if harmonize not in _bandpass.ROY_DIRECTIONS:
            raise ValueError(f"harmonize must be None or one of {sorted(_bandpass.ROY_DIRECTIONS)}, not "
                             f"{harmonize!r}")
        if not _is_landsat_c2(collection):
            raise ValueError("harmonize is for the Landsat Collection 2 (e.g. 'landsat-c2-l2'): HLS has its own "
                             "adjustment (bandpass_adjust) and Sentinel-2 is not Landsat")
    return mask


def _check_buffer(buffer, mask, apply_cloud_mask) -> dict:
    """Validate ``buffer=`` (before anything is read) and return the normalized ``{class: metres}`` dict."""
    buf_map = _qa.normalize_buffer(buffer, mask)
    if buf_map and apply_cloud_mask is False:
        raise ValueError("buffer= cannot be combined with apply_cloud_mask=False")
    return buf_map


def _need_qa_for_buffer(buf_map: Mapping, qa_band: Optional[str], collection) -> None:
    """A non-empty ``buffer=`` needs a known QA band."""
    if buf_map and qa_band is None:
        raise ValueError(f"buffer= needs a known QA band (Sentinel-2's SCL, Landsat's QA_PIXEL, HLS's Fmask): "
                         f"{collection!r} has none")


def _check_noise(noise) -> Optional[Tuple[float, float]]:
    """Validate ``noise=`` (FORCE's ``(above, below)`` thresholds) before any network call."""
    if noise is None:
        return None
    if isinstance(noise, (str, bytes, Mapping)) or not isinstance(noise, Sequence) or len(noise) != 2:
        raise ValueError(f"noise must be None or a 2-tuple (above, below) of finite non-negative numbers, got {noise!r}")
    out = []
    for label, val in zip(("above", "below"), noise):
        if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
            raise ValueError(f"noise {label} threshold must be a finite non-negative number, got {val!r}")
        fval = float(val)
        if not math.isfinite(fval) or fval < 0.0:
            raise ValueError(f"noise {label} threshold must be a finite non-negative number, got {val!r}")
        out.append(fval)
    return (out[0], out[1])


def _noise_attr(noise_pair: Tuple[float, float]) -> str:
    """``attrs["noise"]`` label, e.g. ``"above=3,below=1"``."""
    return f"above={noise_pair[0]:g},below={noise_pair[1]:g}"


def _blue_band_for(collection, source: str = "") -> Optional[str]:
    """Asset name of the collection's blue band (or role ``'blue'`` for multi-collection HLS lists)."""
    if isinstance(collection, (list, tuple)):
        if collection and all(_hls_kind(str(c)) for c in collection):
            return "blue"
        col = str(collection[0]).lower() if collection else ""
    else:
        col = str(collection).lower()
    return _stac_band_map(col, source).get("blue")


def _find_blue_band(bands: Optional[Sequence[str]], collection, source: str = "") -> Optional[str]:
    """Return the blue band already present in ``bands``, else the collection's default blue asset (or None)."""
    expected = _blue_band_for(collection, source)
    if bands:
        if expected is not None:
            for b in bands:
                if str(b) == expected or str(b).lower() == expected.lower():
                    return str(b)
        for b in bands:
            if str(b).lower() in ("blue", "b02", "sr_b2", "sr_b02"):
                return str(b)
    return expected


def _refl_blue_raw(raw_blue: np.ndarray, scale_blue: np.ndarray, offset_blue: np.ndarray) -> np.ndarray:
    """Raw unmasked blue DN ``(time, y, x)`` as float64 reflectance (0 -> NaN, never restored)."""
    s = np.asarray(scale_blue, dtype=np.float64)[:, None, None]
    o = np.asarray(offset_blue, dtype=np.float64)[:, None, None]
    return np.where(raw_blue != 0, raw_blue.astype(np.float64) * s + o, np.nan)


def _apply_noise_scaled_dask(raw_blue, valid_mask, ce: np.ndarray, scale_blue: np.ndarray,
                             offset_blue: np.ndarray, noise_pair: Tuple[float, float]):
    """Lazy zero-copy ``screen_noise`` on raw ``(time, y, x)`` blue DN (x 10000, FORCE arithmetic)."""
    import dask.array as da

    above, below = noise_pair
    b = raw_blue.rechunk({0: -1})
    v = valid_mask.rechunk(b.chunks)
    s = np.asarray(scale_blue, dtype=np.float64)
    o = np.asarray(offset_blue, dtype=np.float64)
    return da.map_blocks(
        lambda r, m: _tsa._noise_block_scaled_counts(r, m, ce, s, o, 10000.0, above, below, "force", 1)[0],
        b, v, dtype=bool, meta=np.empty((0, 0, 0), bool),
    )


def _apply_noise_dask(refl_blue, valid_mask, ce: np.ndarray, noise_pair: Tuple[float, float]):
    """Lazy ``screen_noise`` on ``(time, y, x)`` reflectance (x 10000, FORCE arithmetic)."""
    import dask.array as da

    above, below = noise_pair
    b = refl_blue.rechunk({0: -1})
    v = valid_mask.rechunk(b.chunks)
    return da.map_blocks(
        _tsa._noise_block, b, v, ce, 10000.0, above, below, "force", 1,
        dtype=bool, meta=np.empty((0, 0, 0), bool),
    )


def _clear_mask_dask(qa_dask, qa_band: str, mask, radii: Optional[Mapping] = None):
    """Lazy boolean clear-sky mask ``(time, y, x)`` on a 3D integer dask QA array.

    When ``radii`` has positive pixel radii, uses ``da.overlap.map_overlap`` with
    ``boundary=0`` so clouds at chunk edges dilate cleanly into neighbouring chunks
    without overlapping spectral bands.
    """
    import dask.array as da

    product = _qa.product_of_band(qa_band)
    active = {k: int(v) for k, v in (radii or {}).items() if int(v) > 0}
    if not active:
        return da.map_blocks(_qa.clear, qa_dask, product=product, mask=mask, dtype=bool)
    max_r = max(active.values())
    orig_chunks = qa_dask.chunks
    work = qa_dask
    if any(c < max_r for c in work.chunks[1]) or any(c < max_r for c in work.chunks[2]):
        work = work.rechunk({1: _at_least(work.chunks[1], max_r), 2: _at_least(work.chunks[2], max_r)})
    dy = max_r if len(work.chunks[1]) > 1 else 0
    dx = max_r if len(work.chunks[2]) > 1 else 0
    fn = lambda a: _qa.clear_buffered(a, product, mask, active, n_jobs=1)
    if dy or dx:
        out = da.overlap.map_overlap(fn, work, depth={0: 0, 1: dy, 2: dx}, boundary=0, trim=True, dtype=bool)
    else:
        out = da.map_blocks(fn, work, dtype=bool)
    if work is not qa_dask:
        out = out.rechunk(orig_chunks)
    return out


def _qa_states_buffered(qa: np.ndarray, qa_band: Optional[str], mask=None, radii: Optional[Mapping] = None) -> np.ndarray:
    """``BAP_*`` quality states with optional per-class midpoint-circle buffers.

    Buffered sky classes (cloud, shadow, cirrus) become ``BAP_CLOUD`` so ``cloud_distance`` sees them;
    buffered non-sky classes (snow, water) become ``BAP_NO_DATA``.
    """
    states = _qa_states(qa, qa_band, mask)
    if qa_band is None:
        return states
    active = {k: int(v) for k, v in (radii or {}).items() if int(v) > 0}
    if not active:
        return states
    from ._core import parallax

    product = _qa.product_of_band(qa_band)
    sky = set(_qa.sky_classes(mask))
    qa_arr = np.asarray(qa)
    out = np.array(states, dtype="uint8", copy=True)
    by_group: Dict[Tuple[int, int], np.ndarray] = {}
    for cls, r in active.items():
        target = BAP_CLOUD if cls in sky else BAP_NO_DATA
        hit = np.asarray(_qa.class_mask(qa_arr, product, cls), dtype=bool)
        if not hit.any():
            continue
        key = (target, r)
        if key in by_group:
            by_group[key] |= hit
        else:
            by_group[key] = hit.copy()
    for (target, r), hit in by_group.items():
        dilated = parallax.buffer_cube(np.ascontiguousarray(hit), r, False, 1)
        if target == BAP_CLOUD:
            out = np.where(dilated, BAP_CLOUD, out)
        else:
            out = np.where(dilated & (out == BAP_CLEAR), BAP_NO_DATA, out)
    return out


def _qa_states_dask(qa_dask, qa_band: str, mask, radii: Mapping):
    """Lazy ``BAP_*`` uint8 quality states ``(time, y, x)`` with spatial halo for ``radii``."""
    import dask.array as da

    active = {k: int(v) for k, v in (radii or {}).items() if int(v) > 0}
    max_r = max(active.values())
    orig_chunks = qa_dask.chunks
    work = qa_dask
    if any(c < max_r for c in work.chunks[1]) or any(c < max_r for c in work.chunks[2]):
        work = work.rechunk({1: _at_least(work.chunks[1], max_r), 2: _at_least(work.chunks[2], max_r)})
    dy = max_r if len(work.chunks[1]) > 1 else 0
    dx = max_r if len(work.chunks[2]) > 1 else 0
    fn = lambda a: _qa_states_buffered(a, qa_band, mask, active)
    if dy or dx:
        out = da.overlap.map_overlap(fn, work, depth={0: 0, 1: dy, 2: dx}, boundary=0, trim=True, dtype="uint8")
    else:
        out = da.map_blocks(fn, work, dtype="uint8")
    if work is not qa_dask:
        out = out.rechunk(orig_chunks)
    return out


def _mask_attr(mask) -> str:
    """``attrs["mask"]``: the classes masked, comma separated ("none": only the no-data)."""
    return _qa.mask_label(mask)


def _harmonized_attr(harmonize: str, fit: str) -> str:
    sensors = "OLI -> ETM+" if harmonize == "oli_to_etm" else "ETM+/TM -> OLI"
    return f"{sensors}: Roy et al. (2016), {fit.upper()}"


def _cube_sensors(cube: xr.DataArray) -> List[str]:
    """The sensor (``"OLI"``, ``"ETM"``, ``"TM"``...) of every date of a cube, from its ``platform`` coordinate
    (one per date or one for all), else from the scene ids (``LC08_L2SP_...``)."""
    t = cube.sizes["time"]
    columns = []
    for key in ("platform", "id"):
        if key in cube.coords:
            v = np.atleast_1d(np.asarray(cube.coords[key].values, dtype=object))
            if v.size in (1, t):
                columns.append(np.broadcast_to(v, (t,)))
    out = []
    for i in range(t):
        found = next((s for s in (_bandpass.sensor_of(c[i]) for c in columns) if s is not None), None)
        if found is None:
            raise ValueError(f"harmonize: the sensor of the date {pd.Timestamp(cube.time.values[i]).date()} is "
                             "unknown (no 'platform' coordinate or scene id of a Landsat)")
        out.append(found)
    return out


def _harmonization_lines(cube: xr.DataArray, names: Sequence[str], direction: str, fit: str):
    """``(slope, intercept)`` ``(time, len(names))`` float64 of Roy et al. (2016) for the bands ``names`` of a
    cube: the line of the band's role on the dates of the sensors of ``direction``, identity elsewhere."""
    lines = _bandpass.roy_2016_lines(direction, fit)
    roles = {}
    for role in ("blue", "green", "red", "nir", "swir1", "swir2"):
        for n in _bandpass._NAMES[role]:
            roles.setdefault(n.lower(), role)
    on = np.array([s in _bandpass.ROY_DIRECTIONS[direction] for s in _cube_sensors(cube)])
    slope = np.ones((cube.sizes["time"], len(names)))
    intercept = np.zeros_like(slope)
    for k, name in enumerate(names):
        role = roles.get(str(name).lower())
        if role is not None:
            slope[on, k], intercept[on, k] = lines[role]
    return slope, intercept


def _harmonized_scale_offset(cube, names, scale, offset, harmonize, fit):
    """``scale`` and ``offset`` ``(time, band)`` with the harmonization folded in: the line of Roy et al. applied to
    ``v * scale + offset`` is ``v * (slope * scale) + (slope * offset + intercept)``."""
    if harmonize is None:
        return scale, offset
    slope, intercept = _harmonization_lines(cube, names, harmonize, fit)
    return ((scale * slope).astype(np.float32), (offset * slope + intercept).astype(np.float32))


def _validate_stac_item(item, band):
    """Helper function to test if a STAC item URL is physically readable."""
    try:
        url = item.assets[band].href
        with rasterio.open(url) as src:
            pass # Just opening is enough to test if header exists and is valid
        return item
    except Exception:
        return None

#: The day Landsat 7's scan line corrector failed: its scenes from then on have gaps (stripes) in every band.
SLC_FAILURE = pd.Timestamp("2003-05-31")


def _norm_platform(p) -> str:
    """A platform name as one string: ``"landsat-8"`` for ``"LANDSAT_8"``, ``"Landsat-8"``..."""
    return str(p).strip().lower().replace("_", "-")


def _item_props(item) -> dict:
    return getattr(item, "properties", None) or {}


def _item_time(item) -> Optional[pd.Timestamp]:
    """The acquisition time of a STAC item, UTC and without time zone (None if it has none)."""
    t = getattr(item, "datetime", None) or _item_props(item).get("datetime")
    if t is None:
        return None
    t = pd.Timestamp(t)
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo is not None else t


def _filter_platforms(items, platforms: Optional[Sequence[str]], slc_off: bool):
    """The items of the given platforms (``["landsat-8", "landsat-9"]``; None keeps every platform) and, unless
    ``slc_off``, without Landsat 7 scenes acquired from 2003-05-31 on (its scan line corrector failed).

    The platform is the item's ``platform`` property, as Planetary Computer and Earth Search spell it
    (``landsat-5``, ``landsat-7``, ``landsat-8``, ``landsat-9``); the case and ``_`` / ``-`` do not matter.
    An item without a platform is dropped when ``platforms`` is given."""
    wanted = None if platforms is None else {_norm_platform(p) for p in ([platforms] if isinstance(platforms, str)
                                                                         else platforms)}
    out = []
    for item in items:
        p = _norm_platform(_item_props(item).get("platform", ""))
        if wanted is not None and p not in wanted:
            continue
        if not slc_off and p == "landsat-7":
            t = _item_time(item)
            if t is not None and t >= SLC_FAILURE:
                continue
        out.append(item)
    return out


def _s2_datastrip(item) -> Optional[Tuple[str, str, str]]:
    """``(platform, tile, start of the datastrip)`` of a Sentinel-2 item, the same in every processing of a scene; None if
    the item does not say. An overpass cut into two products of a tile has two starts: each has part of the tile."""
    props = _item_props(item)
    start = re.search(r"_S(\d{8}T\d{6})", str(props.get("s2:datastrip_id") or ""))
    tile = props.get("s2:mgrs_tile") or props.get("grid:code")
    return (_norm_platform(props.get("platform", "")), str(tile), start.group(1)) if start and tile else None


def _s2_datatake(item) -> Optional[str]:
    """The overpass of a Sentinel-2 item (``GS2B_20230728T132239_033387``, without the baseline); None if it does not say."""
    datatake = str(_item_props(item).get("s2:datatake_id") or "")
    return datatake.rsplit("_N", 1)[0] or None


def _datatake(item) -> Optional[str]:
    """The overpass of a Sentinel-1 or Sentinel-2 item; None if it does not say. Sentinel-1's slices of a pass share
    ``s1:datatake_id``, which is kept apart per platform."""
    s2 = _s2_datatake(item)
    if s2 is not None:
        return s2
    props = _item_props(item)
    take = str(props.get("s1:datatake_id") or "")
    return f"{_norm_platform(props.get('platform', ''))}_{take}" if take else None


def _check_orbit(relative_orbit, orbit_state):
    """``relative_orbit`` (1 to 175 or "auto") and ``orbit_state`` of Sentinel-1, validated and normalized."""
    if relative_orbit is not None:
        if isinstance(relative_orbit, str) and relative_orbit.lower() == "auto":
            relative_orbit = "auto"
        elif (isinstance(relative_orbit, (bool, np.bool_)) or not isinstance(relative_orbit, (int, np.integer))
                or not 1 <= relative_orbit <= 175):
            raise ValueError(f"relative_orbit must be an integer from 1 to 175 or 'auto', not {relative_orbit!r}")
        else:
            relative_orbit = int(relative_orbit)
    if orbit_state is not None:
        if not isinstance(orbit_state, str) or orbit_state.lower() not in ("ascending", "descending"):
            raise ValueError(f"orbit_state must be 'ascending' or 'descending', not {orbit_state!r}")
        orbit_state = orbit_state.lower()
    return relative_orbit, orbit_state


def _check_radar(collection, relative_orbit, orbit_state, tiles, dtype):
    """Validate the Sentinel-1 options (before anything is read); return ``relative_orbit`` and ``orbit_state``."""
    s1 = _is_sentinel1(collection)
    if not s1:
        if relative_orbit is not None or orbit_state is not None:
            raise ValueError(f"relative_orbit= and orbit_state= are for Sentinel-1, not {collection!r}")
        return None, None
    relative_orbit, orbit_state = _check_orbit(relative_orbit, orbit_state)
    if np.issubdtype(np.dtype(dtype), np.integer):
        raise ValueError(f"dtype={dtype!r} with Sentinel-1: the RTC backscatter is linear power in float and would be "
                         "truncated to 0; use a float dtype")
    if tiles:
        raise ValueError("tiles= is not available for Sentinel-1 (it has no tiling grid): use bbox or vector_path")
    names = [collection] if isinstance(collection, str) else collection
    if any("grd" in str(c).lower() and "rtc" not in str(c).lower() for c in names):
        warnings.warn(f"{collection!r} is raw GRD: digital numbers in ground range, without radiometric calibration or "
                      "terrain correction. Use 'sentinel-1-rtc' from source='planetary_computer'.", stacklevel=3)
    return relative_orbit, orbit_state


def _orbit_of(item) -> Tuple[Optional[int], Optional[str]]:
    """``(relative orbit, "ascending" or "descending")`` of a Sentinel-1 item."""
    props = _item_props(item)
    orbit, state = props.get("sat:relative_orbit"), props.get("sat:orbit_state")
    return (None if orbit is None else int(orbit), None if state is None else str(state).lower())


def _orbit_label(key) -> str:
    orbit, state = key
    return f"{'unknown' if orbit is None else orbit} {state or 'unknown'}"


def _by_orbit(items) -> dict:
    groups = {}
    for item in items:
        groups.setdefault(_orbit_of(item), []).append(item)
    return groups


def _passes(items) -> int:
    return len({_datatake(i) or i.id for i in items})


def _pick_orbit(items) -> list:
    """The items of the orbit and pass with the most passes (then the most items, then the lowest orbit number)."""
    groups = _by_orbit(items)
    known = sorted(k for k in groups if None not in k)
    if not known:
        raise ValueError("relative_orbit='auto': the items have no sat:relative_orbit and sat:orbit_state")
    best = max(known, key=lambda k: (_passes(groups[k]), len(groups[k]), -k[0]))
    print(f"relative_orbit='auto': orbit {_orbit_label(best)} ({_passes(groups[best])} passes, "
          f"{len(groups[best])} of {len(items)} scenes kept)")
    return groups[best]


def _latest_processing(items):
    """The items without the older processings of the same Sentinel-2 scene, which the catalogs keep beside the new one:
    the highest baseline stays, then the last generated. The order is kept, and other items are left as they are."""
    def rank(item):
        props = _item_props(item)
        try:
            baseline = float(props.get("s2:processing_baseline") or 0)
        except ValueError:
            baseline = 0.0
        return baseline, str(props.get("s2:generation_time") or ""), str(getattr(item, "id", ""))

    best = {}
    for item in items:
        key = _s2_datastrip(item)
        if key is not None and (key not in best or rank(item) > rank(best[key])):
            best[key] = item
    return [i for i in items if _s2_datastrip(i) is None or best[_s2_datastrip(i)] is i]


#: HLS v2.0 ids (``HLS.S30.T33UUV.2023156T101601.v2.0``): the product and the time, which in S30 is the start of the
#: datatake, the same in every tile of it.
_HLS_ID = re.compile(r"^HLS\.(L30|S30)\.T\w{5}\.(\d{7}T\d{6})\.")
_LANDSAT_ID = re.compile(r"^(LC08|LC09|LE07|LT05|LT04)_")
#: Scenes of one path follow each other by seconds, successive orbits by 99 minutes and Landsat 8 and 9 by 50.
_SAME_PASS = timedelta(minutes=20)


def _overpasses(items) -> dict:
    """``{id: key}`` of the items that say which overpass they are part of; an item left out is a date of its own.

    Sentinel-1 and Sentinel-2 by their datatake, HLS S30 by the start of the datatake in its id. Landsat (Collection 2)
    and HLS L30 have no datatake: the scenes of one platform and WRS path (HLS has none) that follow each other within
    20 minutes. Not the UTC day, which changes during a pass over eastern Australia. L30 and S30 are never joined.
    """
    keys, timed = {}, {}
    for item in items:
        name, props = str(item.id), _item_props(item)
        hls = name.upper().startswith(("HLS.L30.", "HLS.S30."))
        platform = _norm_platform(props.get("platform", ""))
        path = props.get("landsat:wrs_path")
        if hls:
            product = name[4:7].upper()
            token = _HLS_ID.match(name)
            if product == "S30" and token:
                keys[item.id] = ("hls-s30", token.group(2))
                continue
            family = (f"hls-{product.lower()}", platform, "")
        else:
            datatake = _datatake(item)
            if datatake is not None:
                keys[item.id] = ("datatake", datatake)
                continue
            scene = _LANDSAT_ID.match(name.upper())
            if path is None and not platform.startswith("landsat-") and scene is None:
                continue
            if not platform and scene:
                platform = f"landsat-{int(scene.group(1)[2:])}"
            family = ("landsat", platform, "" if path is None else str(int(path)))
        time = _item_time(item)
        if time is not None:
            timed.setdefault(family, []).append((time, name, item.id))
    for family, scenes in timed.items():
        start = previous = None
        for time, _, item_id in sorted(scenes):
            if previous is None or time - previous > _SAME_PASS:
                start = time
            previous = time
            keys[item_id] = family + (start,)
    return keys


def _merge_granules(cube: xr.DataArray, items) -> xr.DataArray:
    """One date per overpass (`_overpasses`): the Sentinel-2 granules, Sentinel-1 slices, Landsat scenes of
    neighbouring rows or HLS tiles of the same one become one image, the latest on top (as `zeit.gee` does), filled
    with the others where it has no data. Lazy, chunk by chunk and band by band.

    No data is NaN (float) or 0 (integer), and also the fill values of the QA bands, which would otherwise cover the
    scene below: 1 in Landsat's QA_PIXEL (the fill bit; 0 and 1 are never a valid QA) and 255 in HLS's Fmask. A 0 of
    an Fmask is "clear", so in an integer cube it is fill only where the other bands of the scene are 0 too.

    The coordinates are those of the first granule; ``granules`` lists the ids of all, separated by commas. In a cube
    of digital numbers, only granules of the same scale and offset are joined.
    """
    import dask.array as da

    if "id" not in cube.coords or cube.coords["id"].dims != ("time",):
        return cube
    keys = {str(item_id): key for item_id, key in _overpasses(items).items()}
    ids = [str(v) for v in cube.coords["id"].values]
    integer = np.issubdtype(cube.dtype, np.integer)
    scaled = integer and "scale" in cube.coords
    groups = {}
    for k, name in enumerate(ids):
        overpass = keys.get(name)
        key = (k,) if overpass is None else (overpass, tuple(cube.scale.values[k]) + tuple(cube.offset.values[k]) if scaled else ())
        groups.setdefault(key, []).append(k)
    if len(groups) == len(ids):
        return cube
    bands = [str(b).lower() for b in np.atleast_1d(cube.band.values)]
    pixel_qa = np.array([b == "qa_pixel" for b in bands])
    fmask = np.array([b == "fmask" for b in bands])

    def empty(layer):   # (band, y, x): where the layer has no data
        out = layer == 0 if integer else da.isnan(layer)
        if pixel_qa.any():
            out = out | (pixel_qa[:, None, None] & ((layer == 0) | (layer == 1)))
        if fmask.any():
            qa = fmask[:, None, None]
            if integer:   # 0 is also "clear": fill only where the rest of the scene is 0
                blank = (layer[np.flatnonzero(~fmask)] == 0).all(axis=0)
                out = (out & ~qa) | (qa & ((layer == 255) | ((layer == 0) & blank)))
            else:
                out = out | (qa & (layer == 255))
        return out

    times = cube.time.values
    layers = []
    for members in groups.values():
        first, *rest = sorted(members, key=lambda k: (times[k], ids[k]), reverse=True)
        layer = cube.data[first]
        for k in rest:
            layer = da.where(empty(layer), cube.data[k], layer).rechunk(cube.data.chunks[1:])
        layers.append(layer)
    out = cube.isel(time=[members[0] for members in groups.values()]).copy(data=da.stack(layers))
    print(f"Joined the overlapping granules: {len(ids)} scenes, {len(groups)} overpasses")
    return out.assign_coords(granules=("time", [",".join(ids[k] for k in members) for members in groups.values()]))


def _item_native(item) -> Optional[Tuple[int, Tuple[float, ...]]]:
    """``(epsg, proj:transform)`` of a STAC item, from its properties (or its first asset that has them)."""
    props = _item_props(item)
    sources = [props] + [getattr(a, "extra_fields", None) or {} for a in (getattr(item, "assets", None) or {}).values()]
    for s in sources:
        transform = s.get("proj:transform")
        code = s.get("proj:epsg") or s.get("proj:code")
        if transform is None or code is None:
            continue
        try:
            epsg = int(str(code).split(":")[-1])
        except ValueError:
            continue
        return epsg, tuple(float(v) for v in transform)
    return None


def _told_epsg(item) -> Optional[int]:
    """The EPSG code in the properties of a STAC item, None without one."""
    props = _item_props(item)
    told = str(props.get("proj:epsg") or props.get("proj:code") or "").split(":")[-1]
    return int(told) if told.isdigit() else None


def _utm_zone(epsg: int) -> Optional[int]:
    return epsg % 100 if 32601 <= epsg <= 32660 or 32701 <= epsg <= 32760 else None


def _file_epsg(told: Optional[int], crs) -> Optional[int]:
    """The code of a file from that of its item: HLS files have a CRS without one ("Unknown datum based
    upon..."). The hemisphere of a UTM zone is the file's: Planetary Computer tells 32720 for HLS files whose
    northings are those of 32620."""
    if told is None:
        return crs.to_epsg() if crs else None
    if _utm_zone(told) is not None and crs:
        proj = crs.to_dict()
        if proj.get("proj") in ("tmerc", "etmerc"):
            return (32700 if proj.get("y_0", 0) == 10_000_000 else 32600) + _utm_zone(told)
        if proj.get("proj") == "utm":
            return (32700 if proj.get("south") else 32600) + _utm_zone(told)
        if (crs.to_epsg() or 0) in (32600 + _utm_zone(told), 32700 + _utm_zone(told)):
            return crs.to_epsg()
    return told


def _file_native(items, names: Optional[Sequence[str]], epsg: int) -> Optional[Tuple[int, Tuple[float, ...]]]:
    """``(epsg, transform)`` of the first of the items whose raster opens, from its header: for the
    catalogs that leave ``proj:transform`` out of some items (Planetary Computer's older HLS). The items
    told to be in another CRS than ``epsg`` (a neighbouring UTM zone) are left out."""
    import rasterio

    def same(told):
        return told is None or told == epsg or (_utm_zone(told) is not None and _utm_zone(told) == _utm_zone(epsg))

    for item in [i for i in items if same(_told_epsg(i))][:3]:
        assets = getattr(item, "assets", None) or {}
        for name in names or list(assets):
            href = getattr(assets.get(name), "href", None)
            if not href or not str(href).split("?")[0].lower().endswith((".tif", ".tiff", ".jp2")):
                continue
            try:
                with GDAL_ENV.open, rasterio.open(href) as src:
                    code = _file_epsg(_told_epsg(item), src.crs)
                    if code is not None:
                        return code, tuple(src.transform)[:6]
            except rasterio.errors.RasterioError:
                pass
            break  # one file per item
    return None


def _native_lattice(items, epsg: int, resolution: float,
                    names: Optional[Sequence[str]] = None) -> Optional[Tuple[float, float]]:
    """The offsets ``(x, y)``, in ``[0, resolution)``, of the pixel edges of the items' own grid expressed in
    ``epsg``, or None when the items are not on a grid of ``resolution`` in (a CRS equivalent to) ``epsg``.

    Equivalent CRSs: the same one, or the two hemispheres of one UTM zone (326zz and 327zz differ by a false
    northing of 10,000,000 m, so a scene in one is a pure shift of the other: Planetary Computer keeps the
    Southern Hemisphere's Landsat scenes in the northern zone, with negative northings). Landsat's pixel edges
    are at 15 mod 30 m in x and y of its own zone. When the items disagree the most common lattice wins.
    When no item tells its grid, the header of one of the rasters ``names`` does."""
    offsets = Counter()
    natives = [_item_native(item) for item in items]
    if items and not any(natives):
        natives = [_file_native(items, names, epsg)]
    for native in natives:
        if native is None:
            continue
        code, t = native
        if abs(t[0]) != resolution or abs(t[4]) != resolution or t[1] != 0 or t[3] != 0:
            continue
        if code == epsg:
            shift = 0.0
        elif 32601 <= code <= 32660 and epsg == code + 100:     # north -> south of the same zone
            shift = 10_000_000.0
        elif 32701 <= code <= 32760 and epsg == code - 100:     # south -> north
            shift = -10_000_000.0
        else:
            continue
        offsets[(round(t[2] % resolution, 6), round((t[5] + shift) % resolution, 6))] += 1
    if not offsets:
        return None
    return offsets.most_common(1)[0][0]


def _snap_to_lattice(bounds, lattice: Tuple[float, float], resolution: float) -> Tuple[float, float, float, float]:
    """``(minx, miny, maxx, maxy)`` widened to the pixel edges of a lattice (offsets ``(x, y)`` mod ``resolution``)."""
    lx, ly = lattice
    minx, miny, maxx, maxy = bounds
    # a tolerance of a millionth of a pixel: a bound exactly on an edge must not move a whole pixel
    eps = 1e-6
    return (math.floor((minx - lx) / resolution + eps) * resolution + lx,
            math.floor((miny - ly) / resolution + eps) * resolution + ly,
            math.ceil((maxx - lx) / resolution - eps) * resolution + lx,
            math.ceil((maxy - ly) / resolution - eps) * resolution + ly)


def _parts_with_images(parts: List[Any]) -> List[xr.DataArray]:
    """The cubes that ``parts`` build, without the collections that have no image in the period (a
    few weeks may have Landsat alone); an error when none has."""
    cubes = []
    for build in parts:
        try:
            cubes.append(build())
        except ValueError as e:
            if "No images found" not in str(e):
                raise
            missing = e
    if not cubes:
        raise missing
    return cubes


def build_time_series(
    source: str = "earth_search",
    collection: Union[str, List[str]] = "sentinel-2-l2a", 
    bbox: Optional[List[float]] = None, 
    vector_path: Optional[str] = None,
    tiles: Optional[List[str]] = None,
    start_date: str = "2020-01-01", 
    end_date: str = "2020-12-31", 
    cloud_cover_max: int = 30,
    bands: Optional[List[str]] = None,
    apply_cloud_mask: Optional[bool] = None,
    resolution: Optional[float] = None,
    epsg: int = 4326,
    validate_items: bool = False,
    access_token: Optional[str] = None,
    chunksize: int = 2048,
    dtype: str = "float32",
    platforms: Optional[Sequence[str]] = None,
    slc_off: bool = False,
    align: str = "native",
    mask: Optional[Sequence[str]] = None,
    buffer: Optional[Union[float, Mapping[str, float]]] = None,
    harmonize: Optional[str] = None,
    fit: str = "rma",
    noise: Optional[Tuple[float, float]] = None,
    merge_granules: bool = True,
    relative_orbit: Optional[Union[int, str]] = None,
    orbit_state: Optional[str] = None,
) -> xr.DataArray:
    """
    Builds a lazy Dask-backed xarray DataCube from a STAC catalog.
    
    source: A string from STAC_CATALOGS or a custom STAC API URL.
    collection: The dataset collection ID (e.g., "sentinel-2-l2a", "CBERS4A_WFI_L4_SR"). For
        HLS (Harmonized Landsat Sentinel-2: "hls2-l30", "hls2-s30" on Planetary Computer),
        a list of both builds each and joins them into one series sorted by time (one alone when
        the other has no image in the period).
    bbox: [minx, miny, maxx, maxy] in WGS84 (EPSG:4326).
    vector_path: Path to a shapefile or geojson to derive the bounding box.
    tiles: List of specific MGRS/WRS tiles to fetch (e.g., ["20LKP"]). Not for Sentinel-1, which has no tiling
        grid (an error): use ``bbox`` or ``vector_path``.
    start_date, end_date: YYYY-MM-DD strings.
    cloud_cover_max: Maximum cloud cover percentage for image filtering. Not applied to Sentinel-1 (radar). A
        collection whose items have no ``eo:cloud_cover`` at all (MODIS) is searched again without the filter.
    bands: List of band names to load (e.g., ["red", "green", "blue", "nir"]). For HLS, band
        roles (coastal, blue, green, red, nir, swir1, swir2) are read from each product's
        own asset (nir: L30's B05, S30's B8A) and keep the role's name.
    apply_cloud_mask: Mask the observations the collection's QA band flags (see ``mask``). Default None:
        True when the collection has a known QA band (Sentinel-2's SCL, Landsat's QA_PIXEL, HLS's Fmask),
        otherwise nothing is masked (no warning). Since 3.13.0 the mask is on by default; ``False`` is the
        explicit opt-out (no QA band is loaded, nothing is masked). ``False`` together with a ``mask`` of
        classes is an error. ``True`` on a collection without a known QA band warns.
    resolution: Target spatial resolution in meters (if reprojection is needed).
    validate_items: If True, tests each STAC item's URL before stacking to drop corrupted files.
    access_token: API token for restricted catalogs like Brazil Data Cube (BDC).
    chunksize: Spatial chunk size in pixels. Large chunks (a multiple of the 256 px COG
        blocks) mean fewer requests and fewer blocks re-read at chunk edges.
    dtype: Output data type. Float types (default "float32") hold reflectance (scale and
        offset applied) with NaN as nodata. Integer types (e.g. "uint16") hold the raw
        digital numbers with 0 as nodata, at half the memory, plus per-scene `scale` and
        `offset` coordinates (time, band) to recover reflectance; the cloud mask can't be
        applied in place then: the masked digital numbers are set to 0 (the nodata of an integer
        cube), and the QA band, if there, is masked like the others.
    platforms: Keep only the items of these platforms, e.g. ``["landsat-8", "landsat-9"]``
        (the items' ``platform`` property, spelled ``landsat-5`` ... ``landsat-9`` by Planetary
        Computer and Earth Search). Applied to the items before anything is read.
    slc_off: Landsat 7 scenes acquired after its scan line corrector failed (2003-05-31) have
        stripes of no data in every band. They are dropped (default) unless ``slc_off=True``.
    align: ``"native"`` (default) puts the output grid on the pixel edges of the scenes' own grid
        when the scenes are in the requested ``epsg`` (or in the other hemisphere's twin of that
        UTM zone: Planetary Computer keeps the Southern Hemisphere's Landsat scenes in the northern
        zone, e.g. 32621 for 32721) at the requested ``resolution``, so no pixel is resampled:
        the bounds are widened to that lattice (Landsat's edges are at 15 mod 30 m, not at the
        multiples of 30 m stackstac snaps to) and passed to stackstac. Otherwise (another CRS or
        resolution, no ``bbox``) the grid is the one of ``"resolution"``: the bounds snapped to
        multiples of ``resolution``, as before.
    mask: What the cloud mask removes, a name or names from ``"cloud"``, ``"shadow"``, ``"cirrus"``,
        ``"snow"``, ``"water"`` (an unknown name is an error). Default None (changed in 3.13.0, it kept snow
        before) is ``("cloud", "shadow", "cirrus", "snow")``; water is not masked, add it with
        ``mask=("cloud", "shadow", "cirrus", "snow", "water")``. ``"none"`` (or an empty sequence) removes only
        the pixels without data. The pixels without data always go. Landsat QA_PIXEL: bits 1 and 3 (cloud), 4
        (shadow), 2 (cirrus), 5 (snow), 7 (water), and bit 6 (clear) must be set when ``"cloud"`` is in it;
        Sentinel-2 SCL: classes 8 and 9, 3, 10, 11, 6 (0 to 2 always, 7 unclassified is kept); HLS Fmask: bits 1
        and 2, 3, 0, 4, 5 (bit 0 is reserved in HLS v2.0, so ``"cirrus"`` changes nothing there). LT-GEE's
        ``maskThese`` is ``("cloud", "shadow", "snow")``. ``attrs["mask"]`` lists the classes masked.
    buffer: Optional buffer distance in metres around the masked classes: a single non-negative number applied
        to every class in ``mask``, or a dict mapping class names (``"cloud"``, ``"shadow"``, ``"cirrus"``,
        ``"snow"``, ``"water"``) to metres (each buffered class must be in ``mask``). Distances are converted to
        integer pixel radii with FORCE's midpoint-circle truncation formula (``int(np.float32(m) / np.float32(res))``),
        the same as `zeit.buffer_mask`. For Landsat QA_PIXEL, ``"cloud"`` dilates only bit 3 (not bit 1, which is
        already USGS's dilated cloud). For HLS Fmask, ``"cloud"`` dilates only bit 1 (bit 2, adjacent to cloud or
        shadow, stays masked and sums with ``buffer=``). Default ``None`` (no buffer). ``attrs["buffer"]`` records
        the active buffers.
    harmonize: ``None`` (default), ``"oli_to_etm"`` (Landsat 8 and 9 dates take ETM+'s radiometry) or
        ``"etm_to_oli"`` (Landsat 4, 5 and 7 dates take OLI's), with the lines of Roy et al. (2016,
        Table 2) on the blue, green, red, nir08, swir16 and swir22 bands in reflectance, per scene
        (the sensor comes from the ``platform`` coordinate, else from the scene ids). Only for the
        Landsat Collection 2 and a float dtype; HLS has its own adjustment and Sentinel-2 is not
        Landsat. LT-GEE 0.1 applied ``oli_to_etm`` with RMA to Collection 1; LT-GEE 0.2.0 on
        Collection 2 no longer applies it, which is what None does. ``attrs["harmonized"]`` says what
        was done, and `bandpass_adjust` refuses such a cube.
    fit: ``"rma"`` (default, reduced major axis, as LT-GEE 0.1) or ``"ols"``: the fit of the lines of
        ``harmonize`` in Roy et al. (2016).
    merge_granules: Sentinel-1, Sentinel-2, Landsat Collection 2 and HLS (default True): count each overpass once. Of
        the processings of a Sentinel-2 scene that the catalog keeps, the latest is read, and the images of an overpass
        that overlap (MGRS tiles of Sentinel-2 and HLS, neighbouring WRS rows of Landsat) become one date, as do the
        slices of a Sentinel-1 pass, before the mask. The ``granules`` coordinate lists their ids. HLS L30 and S30 are
        not joined to each other. False keeps every item of the catalog as a date of its own.
    relative_orbit: Sentinel-1 only. A relative orbit number (1 to 175), filtered by the catalog, or ``"auto"``: of
        the items found, the orbit and pass direction with the most passes. Without it, a warning lists the
        combinations when there is more than one, since the backscatter depends on the viewing geometry.
        ``attrs["orbit"]`` (e.g. ``"83 descending"``) is set when the cube holds only one.
    orbit_state: Sentinel-1 only: ``"ascending"`` or ``"descending"``, filtered by the catalog.
    noise: Optional ``(above, below)`` thresholds for FORCE's noise filter (`zeit.screen_noise`), e.g. ``(3, 1)``.
        Runs after QA masking (and ``buffer=``) on raw unmasked blue reflectance × 10000 with ``arithmetic="force"``,
        so coherent observations masked by QA can be restored while unmasked outliers are dropped. Nodata (0 in
        uint16 / NaN in float) is never restored. If no blue band is in ``bands``, the collection's blue asset is
        read over the network and dropped after screening. Note: ``(3, 1)`` are FORCE's starting-point thresholds,
        not separately validated for Sen2Cor or LaSRC. ``attrs["noise"]`` records the thresholds.

    Read errors that `ERRORS_AS_NODATA` tolerates (a missing file, a corrupted block) still become
    nodata, but each file that had one raises a `ReadErrorWarning` naming it (see `READ_ERRORS`).
    """
    if align not in ("native", "resolution"):
        raise ValueError(f"Unknown align {align!r}. Use 'native' or 'resolution'.")
    mask = _check_mask_harmonize(collection, mask, harmonize, fit, apply_cloud_mask)
    buf_map = _check_buffer(buffer, mask, apply_cloud_mask)
    noise_pair = _check_noise(noise)
    asked = apply_cloud_mask is True or (mask != DEFAULT_MASK and mask != ()) or bool(buf_map)
    if apply_cloud_mask is None:
        # On by default where the collection has a QA band; elsewhere nothing is masked, and it warns only if asked.
        first = collection if isinstance(collection, str) else collection[0]
        apply_cloud_mask = bool(_qa_band_for(first.lower(), source)) or asked
    if buf_map:
        first = collection if isinstance(collection, str) else collection[0]
        _need_qa_for_buffer(buf_map, _qa_band_for(first.lower(), source), first)
    noise_blue = None
    if noise_pair is not None:
        noise_blue = _find_blue_band(bands, collection, source)
        if noise_blue is None:
            raise ValueError(
                f"noise= needs a blue band (e.g. 'blue', 'B02', 'SR_B2'): {collection!r} has none"
            )
    relative_orbit, orbit_state = _check_radar(collection, relative_orbit, orbit_state, tiles, dtype)
    radar = _is_sentinel1(collection)
    hls = [_hls_kind(c) for c in ([collection] if isinstance(collection, str) else collection)]
    if all(hls) and len(hls) > 1:
        if bands is None or any(b not in HLS_ROLES["l30"] for b in bands if b != "Fmask"):
            raise ValueError("HLS L30 and S30 together need bands= as roles (coastal, blue, green, red, nir, swir1, "
                             "swir2): the same asset name is another band in each (B05, B11...)")
        if noise_pair is not None:
            added_blue = "blue" not in bands
            added_qa = bool(apply_cloud_mask) and "Fmask" not in bands
            part_bands = list(bands) + (["blue"] if added_blue else []) + (["Fmask"] if added_qa else [])
            parts = [lambda c=c: build_time_series(source=source, collection=c, bbox=bbox, vector_path=vector_path, tiles=tiles,
                                       start_date=start_date, end_date=end_date, cloud_cover_max=cloud_cover_max,
                                       bands=list(part_bands), apply_cloud_mask=False, resolution=resolution,
                                       epsg=epsg, validate_items=validate_items, access_token=access_token,
                                       chunksize=chunksize, dtype=dtype, platforms=platforms, slc_off=slc_off,
                                       align=align, mask=None, buffer=None, noise=None,
                                       merge_granules=merge_granules) for c in collection]
            joined = join_in_time(_parts_with_images(parts))
            integer_output = np.issubdtype(np.dtype(dtype), np.integer)
            joined = _apply_qa_and_noise(
                joined, "Fmask" if apply_cloud_mask else None, mask, buf_map, resolution,
                bool(apply_cloud_mask), noise_pair, "blue", integer_output, dtype,
            )
            drop = [b for b, flag in (("blue", added_blue), ("Fmask", added_qa)) if flag and b in joined.band.values]
            if drop:
                joined = joined.drop_sel(band=drop)
            return joined
        parts = [lambda c=c: build_time_series(source=source, collection=c, bbox=bbox, vector_path=vector_path, tiles=tiles,
                                   start_date=start_date, end_date=end_date, cloud_cover_max=cloud_cover_max,
                                   bands=list(bands), apply_cloud_mask=apply_cloud_mask, resolution=resolution,
                                   epsg=epsg, validate_items=validate_items, access_token=access_token,
                                   chunksize=chunksize, dtype=dtype, platforms=platforms, slc_off=slc_off,
                                   align=align, mask=mask, buffer=buffer,
                                   merge_granules=merge_granules) for c in collection]
        return join_in_time(_parts_with_images(parts))
    renames = {}
    if hls[0] and bands:   # roles -> this product's assets, named back after the roles below
        roles = HLS_ROLES[hls[0]]
        renames = {roles[b]: b for b in bands if b in roles}
        bands = [roles.get(b, b) for b in bands]
        if noise_blue is not None:
            noise_blue = roles.get(noise_blue, noise_blue)
    integer_output = np.issubdtype(np.dtype(dtype), np.integer)
    if integer_output and harmonize is not None:
        raise ValueError("harmonize needs a float dtype (it works on reflectance): use dtype='float32'.")
    
    # 1. Resolve Spatial Boundary
    if vector_path is not None:
        gdf = gpd.read_file(vector_path).to_crs("EPSG:4326")
        bounds = gdf.total_bounds
        bbox = [bounds[0], bounds[1], bounds[2], bounds[3]]
    
    if bbox is None and tiles is None:
        raise ValueError("Must provide either bbox, vector_path, or tiles")
        
    # 2. Connect to STAC API
    stac_url = STAC_CATALOGS.get(source, source)
    try:
        catalog = Client.open(stac_url)
    except Exception as e:
        from ._network import connection_failed, offline_message

        if not connection_failed(e):
            raise
        raise RuntimeError(offline_message(
            f"the STAC catalog {stac_url}", "zeit fetch tiles for the tiles of stac_tiles, or by building the cube "
            "there and saving it with zeit.save_raster")) from e
    
    # 3. Search for items
    query_params = {}
    if cloud_cover_max < 100 and not radar:   # radar scenes have no cloud cover: the filter would drop them all
        query_params["eo:cloud_cover"] = {"lt": cloud_cover_max}
    if relative_orbit is not None and relative_orbit != "auto":
        query_params["sat:relative_orbit"] = {"eq": relative_orbit}
    if orbit_state is not None:
        query_params["sat:orbit_state"] = {"eq": orbit_state}
        
    if tiles:
        # Determine the correct STAC property based on collection name heuristically
        col_name = collection[0].lower() if isinstance(collection, list) else collection.lower()
        if "sentinel" in col_name or "s2" in col_name:
            query_params["s2:mgrs_tile"] = {"in": tiles}
        elif "landsat" in col_name:
            # For Landsat, if it's a single tile (e.g., "215065"), inject into query
            if len(tiles) == 1 and len(tiles[0]) == 6 and tiles[0].isdigit():
                query_params["landsat:wrs_path"] = {"eq": tiles[0][:3]}
                query_params["landsat:wrs_row"]  = {"eq": tiles[0][3:]}
            
    search_kwargs = {
        "collections": [collection] if isinstance(collection, str) else collection,
        "datetime": f"{start_date}/{end_date}",
    }
    if query_params:  # the Planetary Computer refuses an empty query
        search_kwargs["query"] = query_params
    
    if bbox is not None:
        search_kwargs["bbox"] = bbox
        
    search = catalog.search(**search_kwargs)
    items = search.item_collection()
    if len(items) == 0 and "eo:cloud_cover" in query_params:
        # A collection without the property (MODIS) matches no filter on it: search again without.
        rest = {k: v for k, v in query_params.items() if k != "eo:cloud_cover"}
        retry = {k: v for k, v in search_kwargs.items() if k != "query"}
        if rest:
            retry["query"] = rest
        unfiltered = catalog.search(**retry).item_collection()
        if len(unfiltered) and not any("eo:cloud_cover" in _item_props(i) for i in unfiltered):
            items = unfiltered
            print(f"{collection} items have no eo:cloud_cover: cloud_cover_max={cloud_cover_max} is not applied")
    
    # 3.5 Microsoft Planetary Computer SAS Token Signing
    if "planetarycomputer" in stac_url:
        try:
            import planetary_computer
            print("Signing items with Planetary Computer SAS tokens...")
            items = [planetary_computer.sign(item) for item in items]
        except ImportError:
            raise ImportError("Please install 'planetary-computer' via pip to use Microsoft Planetary Computer.")
            
    print(f"Found {len(items)} scenes in {source} for {collection}")
    
    if len(items) == 0:
        raise ValueError("No images found for the given criteria.")
        
    items_list = list(items)

    # 3.4 Platform and Landsat 7 SLC-off filter, on the items, before anything is read
    if platforms is not None or not slc_off:
        found = len(items_list)
        items_list = _filter_platforms(items_list, platforms, slc_off)
        if len(items_list) != found:
            print(f"Kept {len(items_list)} of {found} scenes (platforms={platforms}, slc_off={slc_off})")
        if not items_list:
            raise ValueError("No images found for the given criteria (every scene was dropped by platforms / slc_off).")

    # 3.5 The older processings of the same Sentinel-2 scene
    if merge_granules:
        found = len(items_list)
        items_list = _latest_processing(items_list)
        if len(items_list) != found:
            print(f"Kept {len(items_list)} of {found} scenes: the latest processing of each")

    # Manual post-filtering for Landsat tiles if multiple were provided
    # since STAC query doesn't easily support OR conditions across multiple path/row pairs
    if tiles and "landsat" in col_name:
        filtered_items = []
        for item in items_list:
            path = item.properties.get("landsat:wrs_path", "")
            row = item.properties.get("landsat:wrs_row", "")
            # Some catalogs store them as integers or unpadded strings
            pr = f"{int(path):03d}{int(row):03d}" if path and row else ""
            if pr in tiles:
                filtered_items.append(item)
        
        if filtered_items or len(tiles) > 1: # if we found matches or we were explicitly filtering
            items_list = filtered_items
            print(f"Filtered to {len(items_list)} items matching Landsat tiles: {tiles}")
    
    # 3.6 One Sentinel-1 orbit and pass
    if radar:
        if relative_orbit == "auto":
            items_list = _pick_orbit(items_list)
        else:
            groups = _by_orbit(items_list)
            if len(groups) > 1:
                counts = ", ".join(f"{_orbit_label(k)}: {_passes(v)} passes"
                                   for k, v in sorted(groups.items(), key=lambda kv: _orbit_label(kv[0])))
                warnings.warn(f"The series mixes Sentinel-1 orbits ({counts}). The backscatter depends on the viewing "
                              "geometry: use relative_orbit='auto' or a relative orbit number.", stacklevel=2)

    # 3.7 BDC Token injection
    if access_token:
        print("Injecting access token into asset URLs...")
        for item in items_list:
            for asset_key in item.assets:
                asset = item.assets[asset_key]
                if "?" in asset.href:
                    asset.href = f"{asset.href}&access_token={access_token}"
                else:
                    asset.href = f"{asset.href}?access_token={access_token}"
    
    # 3.8 Add QA band if apply_cloud_mask is requested but not in bands
    col_name = collection[0].lower() if isinstance(collection, list) else collection.lower()
    qa_band = None
    if apply_cloud_mask:
        qa_band = _qa_band_for(col_name, source)
        if qa_band and bands and qa_band not in bands:
            bands = list(bands) + [qa_band]   # not the caller's list
        if qa_band is None:
            warnings.warn(f"apply_cloud_mask: no known QA band for {col_name!r} (Sentinel-2's SCL, Landsat's "
                          "QA_PIXEL and HLS's Fmask are); the cube is not masked", stacklevel=2)
    added_blue = False
    if noise_pair is not None and noise_blue and bands and noise_blue not in bands:
        bands = list(bands) + [noise_blue]
        added_blue = True
            
    # 3.6 Pre-flight Validation
    if validate_items and bands:
        print(f"Iniciando validação de {len(items_list)} cenas para bloquear arquivos corrompidos...")
        valid_items = []
        band_to_check = bands[0]
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            futures = {executor.submit(_validate_stac_item, item, band_to_check): item for item in items_list}
            for future in concurrent.futures.as_completed(futures):
                res = future.result()
                if res is not None:
                    valid_items.append(res)
                    
        removed = len(items_list) - len(valid_items)
        print(f"Cenas íntegras aprovadas: {len(valid_items)} (Removidas/Corrompidas: {removed})")
        items_list = valid_items
        
        if len(items_list) == 0:
            raise ValueError("All scenes were invalid or corrupted after validation.")
        
    # 4. Build DataCube via stackstac
    stack_kwargs = {
        "assets": bands,
        "resolution": resolution,
        "epsg": epsg,
        "chunksize": chunksize,
        "dtype": np.dtype(dtype),
        "xy_coords": "center",     # stackstac's default is the pixel's corner; rioxarray and all of zeit read centres
        "gdal_env": GDAL_ENV,
        "errors_as_nodata": ERRORS_AS_NODATA,
    }
    if _ZeitReader is not None:
        stack_kwargs["reader"] = _ZeitReader
    if integer_output:
        stack_kwargs.update(fill_value=np.dtype(dtype).type(0), rescale=False)
    else:
        # stackstac refuses to rescale into float32 (a scale like 2.75e-05 isn't "safely"
        # castable), so the scale and offset are applied below instead. The NaN fill must
        # also be of the output type to pass its casting check.
        stack_kwargs.update(rescale=False, fill_value=np.dtype(dtype).type(np.nan))
    if bbox is not None:
        stack_kwargs["bounds_latlon"] = bbox
        lattice = None
        if align == "native" and resolution:
            lattice = _native_lattice(items_list, epsg, resolution, stack_kwargs.get("assets"))
        if lattice is not None:
            # The scenes' own pixel edges, not multiples of the resolution: stackstac takes the bounds as given.
            from stackstac.geom_utils import reproject_bounds

            stack_kwargs.pop("bounds_latlon")
            stack_kwargs["bounds"] = _snap_to_lattice(reproject_bounds(tuple(bbox), 4326, epsg), lattice, resolution)
            stack_kwargs["snap_bounds"] = False

    cube = stackstac.stack(items_list, **stack_kwargs)
    if hls[0] and not integer_output:   # HLS's fill values, in case the reader kept them
        # Fmask's fill (255) stays: _clear_mask reads it as not clear.
        fills = [40000 if str(b) in HLS_ANGLES else -1 if str(b) == "Fmask" else -9999 for b in cube.band.values]
        cube = cube.where(cube != xr.DataArray(np.array(fills, dtype=cube.dtype), dims="band",
                                               coords={"band": cube.band.values}))
    scale, offset = _item_scale_offset(cube, items_list)
    if integer_output:
        # Raw digital numbers: carry the per-scene factors so reflectance can be recovered.
        cube = cube.assign_coords(scale=(("time", "band"), scale), offset=(("time", "band"), offset))
    else:
        cube = _rescale(cube, scale, offset)
        if harmonize is not None:
            slope, intercept = _harmonization_lines(cube, [str(b) for b in cube.band.values], harmonize, fit)
            cube = _rescale(cube, slope.astype(np.float32), intercept.astype(np.float32))
            cube.attrs["harmonized"] = _harmonized_attr(harmonize, fit)

    if merge_granules:
        cube = _merge_granules(cube, items_list)

    # 5. Apply Cloud Mask semantics (and optional FORCE noise filter) natively
    cube = _apply_qa_and_noise(
        cube, qa_band, mask, buf_map, resolution, bool(apply_cloud_mask),
        noise_pair, noise_blue, integer_output, dtype,
    )
    if added_blue and noise_blue in cube.band.values:
        cube = cube.drop_sel(band=noise_blue)

    if renames:
        cube = cube.assign_coords(band=[renames.get(str(b), str(b)) for b in cube.band.values])
    if radar:
        orbits = list(_by_orbit(items_list))
        if len(orbits) == 1 and None not in orbits[0]:
            cube.attrs["orbit"] = _orbit_label(orbits[0])
    return cube


def _apply_qa_and_noise(cube: xr.DataArray, qa_band: Optional[str], mask, buf_map: Mapping,
                        resolution: Optional[float], apply_cloud_mask: bool,
                        noise_pair: Optional[Tuple[float, float]], blue_band: Optional[str],
                        integer_output: bool, dtype: str) -> xr.DataArray:
    """Apply QA mask (with optional ``buffer=``) and optional FORCE noise filter on raw unmasked blue."""
    import dask.array as da

    valid_mask = None
    if apply_cloud_mask and qa_band and qa_band in cube.band.values:
        qa = cube.sel(band=qa_band)
        # Nodata QA pixels are NaN in a float cube: map them to 0 (not clear) before the
        # integer cast, which is undefined for NaN.
        qa_int = qa.fillna(0).astype("uint16")
        radii = _qa.buffer_radii_px(buf_map, _pixel_metres(cube, resolution=resolution)) if buf_map else {}
        if radii:
            valid_mask = xr.DataArray(_clear_mask_dask(qa_int.data, qa_band, mask, radii),
                                      dims=qa.dims, coords=qa.coords)
        else:
            # The band name as a keyword: positional, dask would pass it as a 0-d array.
            valid_mask = xr.apply_ufunc(_clear_mask, qa_int,
                                        kwargs={"qa_band": qa_band, "mask": mask},
                                        dask="parallelized", output_dtypes=[bool])

    if noise_pair is not None:
        if blue_band is None or blue_band not in cube.band.values:
            raise ValueError(f"noise= needs blue band {blue_band!r}, not found in cube bands {list(cube.band.values)}")
        b_da = cube.sel(band=blue_band)
        ce = _tsa._force_calendar(pd.DatetimeIndex(cube.time.values))
        if integer_output:
            s_b, o_b = _cube_scale_offset(cube, [blue_band])
            b_raw = b_da.data.rechunk({0: -1}) if hasattr(b_da.data, "dask") else da.from_array(np.asarray(b_da.data), chunks=(-1, "auto", "auto"))
            if valid_mask is None:
                v_data = da.ones(b_raw.shape, dtype=bool, chunks=b_raw.chunks)
            else:
                v_data = valid_mask.data if hasattr(valid_mask.data, "dask") else da.from_array(np.asarray(valid_mask.data), chunks=b_raw.chunks)
            keep_data = _apply_noise_scaled_dask(b_raw, v_data, ce, s_b[:, 0], o_b[:, 0], noise_pair)
        else:
            refl_blue = b_da.data if hasattr(b_da.data, "dask") else da.from_array(np.asarray(b_da.data), chunks=(-1, "auto", "auto"))
            if valid_mask is None:
                v_data = da.ones(refl_blue.shape, dtype=bool, chunks=refl_blue.chunks)
            else:
                v_data = valid_mask.data if hasattr(valid_mask.data, "dask") else da.from_array(np.asarray(valid_mask.data), chunks=refl_blue.chunks)
            keep_data = _apply_noise_dask(refl_blue, v_data, ce, noise_pair)
        keep = xr.DataArray(keep_data, dims=b_da.dims, coords=b_da.coords)
        cube = cube.where(keep, np.dtype(dtype).type(0)) if integer_output else cube.where(keep)
        if valid_mask is not None:
            cube.attrs["mask"] = _mask_attr(mask)
            if buf_map:
                cube.attrs["buffer"] = _qa.buffer_label(buf_map)
        cube.attrs["noise"] = _noise_attr(noise_pair)
        if valid_mask is not None:
            print(f"Applied semantic cloud mask using QA band '{qa_band}' and FORCE noise filter ({_noise_attr(noise_pair)})")
        else:
            print(f"Applied FORCE noise filter ({_noise_attr(noise_pair)})")
    elif valid_mask is not None:
        # Float cubes hold NaN where masked, integer ones 0 (their nodata).
        cube = cube.where(valid_mask, np.dtype(dtype).type(0)) if integer_output else cube.where(valid_mask)
        cube.attrs["mask"] = _mask_attr(mask)
        if buf_map:
            cube.attrs["buffer"] = _qa.buffer_label(buf_map)
        print(f"Applied semantic cloud mask using QA band '{qa_band}'")
    return cube


def join_in_time(cubes: Sequence[xr.DataArray]) -> xr.DataArray:
    """Cubes on one grid with the same bands (one per collection, say) as one series sorted by
    time, with the coordinates they all have. ``granules`` is kept when only some cubes joined any: in the others
    each date lists its own id."""
    first = cubes[0]
    for cube in cubes[1:]:
        for d in ("y", "x"):
            if cube.sizes[d] != first.sizes[d] or (d in cube.coords and not np.allclose(cube[d], first[d])):
                raise ValueError("the cubes are on different grids: put them on one first, e.g. with the same "
                                 "bbox, resolution and epsg in build_time_series, or zeit.load_raster(..., like=)")
        if "band" in first.dims and list(map(str, cube.band.values)) != list(map(str, first.band.values)):
            raise ValueError(f"the cubes have other bands: {list(first.band.values)} and {list(cube.band.values)}")
    if any("granules" in c.coords for c in cubes):
        cubes = [c.assign_coords(granules=("time", c.coords["id"].values))
                 if "granules" not in c.coords and "id" in c.coords and c.coords["id"].dims == ("time",) else c
                 for c in cubes]
    shared = set.intersection(*(set(c.coords) for c in cubes))
    cubes = [c.drop_vars([k for k in c.coords if k not in shared]) for c in cubes]
    out = xr.concat(cubes, "time", coords="minimal", compat="override", combine_attrs="drop_conflicts")
    return out.sortby("time")


def _nanmedian_time(a: np.ndarray, n_threads: int = 4) -> np.ndarray:
    """NaN-aware median along axis 0 of a ``(time, y, x)`` float32 array.

    ``np.sort`` puts NaNs last, so the median is the middle of the ``n`` valid values.
    Rows are sorted in strips on a few threads (``np.sort`` releases the GIL). Matches
    ``np.nanmedian(a, axis=0)``; all-NaN pixels stay NaN.
    """
    t, ny, nx = a.shape
    out = np.full((ny, nx), np.nan, dtype=np.float32)
    if t == 0:
        return out

    def strip(r0):
        r1 = min(ny, r0 + 64)
        s = np.sort(a[:, r0:r1], axis=0)
        n = np.isfinite(s).sum(axis=0)
        lo = np.clip((n - 1) // 2, 0, t - 1)[None]
        hi = np.clip(n // 2, 0, t - 1)[None]
        m = 0.5 * (np.take_along_axis(s, lo, 0)[0] + np.take_along_axis(s, hi, 0)[0])
        m[n == 0] = np.nan
        out[r0:r1] = m

    with concurrent.futures.ThreadPoolExecutor(n_threads) as ex:
        list(ex.map(strip, range(0, ny, 64)))
    return out


def _masked_reflectance(raw, i, clear, scale, offset):
    """Band ``i`` of a raw ``(time, band, y, x)`` block as float32 reflectance.

    NaN where the QA mask says cloud or the band is nodata (0). ``scale`` and ``offset``
    are this band's ``(time,)`` per-scene factors.
    """
    v = raw[:, i]
    out = np.where(clear & (v != 0), v.astype(np.float32), np.float32(np.nan))
    out *= scale[:, None, None]
    out += offset[:, None, None]
    return out


def _clear_count(raw, band_idx, clear) -> np.ndarray:
    """Clear observations of each pixel of a raw block: the QA's clear (``clear``) and a value in every band."""
    ok = (raw[:, band_idx] != 0).all(axis=1)
    return (ok & clear).sum(axis=0)


def _make_noise_ctx(cube, blue_band, noise_pair, harmonize, fit):
    """Per-cube parameters for FORCE noise screening inside a block reducer, or None."""
    if noise_pair is None or blue_band is None:
        return None
    names = list(cube.band.values)
    blue_idx = names.index(blue_band)
    b_scale, b_offset = _harmonized_scale_offset(
        cube, [blue_band], *_cube_scale_offset(cube, [blue_band]), harmonize, fit
    )
    ce = _tsa._force_calendar(pd.DatetimeIndex(cube.time.values))
    return (blue_idx, b_scale[:, 0], b_offset[:, 0], ce, noise_pair[0], noise_pair[1])


def _composite_block(raw, band_idx, qa_idx, qa_band, scale, offset, method, count=False, mask=None, clear=None,
                     noise_ctx=None):
    """Reduce one spatial chunk of raw digital numbers to a composite.

    raw: ``(time, band, y, x)`` integer array, 0 = nodata.
    scale, offset: ``(time, len(band_idx))`` per-scene factors (they differ between
        scenes when a provider changes processing baseline; a harmonization is folded into them).
    mask: the classes the QA band masks (`_clear_mask`); None the default mask.
    clear: optional precomputed ``(time, 1, y, x)`` boolean mask (e.g. from buffered halo).
    noise_ctx: optional ``(blue_idx, b_scale, b_offset, ce, above, below)`` for FORCE noise screening.
    Returns ``(len(band_idx), y, x)`` float32 reflectance; with ``count``, one more layer: the
    pixel's clear observations (`_clear_count`).
    """
    if clear is None:
        clear = _clear_mask(raw[:, qa_idx], qa_band, mask) if qa_idx is not None else True
    else:
        clear = clear[:, 0]
    if noise_ctx is not None:
        if np.ndim(clear) == 0:
            clear = np.full((raw.shape[0],) + raw.shape[2:], bool(clear), dtype=bool)
        blue_idx, b_scale, b_offset, ce, above, below = noise_ctx
        clear = _tsa._noise_block_scaled_counts(
            raw[:, blue_idx], clear, ce, b_scale, b_offset, 10000.0, above, below, "force", 1
        )[0]
    out = _composite_values(raw, band_idx, clear, scale, offset, method)
    if count:
        n = _clear_count(raw, band_idx, clear).astype(np.float32)
        out = np.concatenate([out, n[None]])
    return out


def _composite_values(raw, band_idx, clear, scale, offset, method):
    vals = np.empty((raw.shape[0], len(band_idx)) + raw.shape[2:], dtype=np.float32)
    for k, i in enumerate(band_idx):
        vals[:, k] = _masked_reflectance(raw, i, clear, scale[:, k], offset[:, k])

    med = np.stack([_nanmedian_time(vals[:, k]) for k in range(len(band_idx))])
    if method == "median":
        return med
    # Medoid: the real observation closest (squared distance over bands) to the median.
    dist = np.nansum((vals - med[None]) ** 2, axis=1)
    dist[~np.isfinite(vals).any(axis=1)] = np.inf
    best = np.argmin(dist, axis=0)[None, None]
    medoid = np.take_along_axis(vals, np.broadcast_to(best, (1,) + vals.shape[1:]), 0)[0]
    medoid[:, ~np.isfinite(med).any(axis=0)] = np.nan
    return medoid


def _item_scale_offset(cube: xr.DataArray, items) -> Tuple[np.ndarray, np.ndarray]:
    """Per-scene, per-band scale and offset from each item's ``raster:bands`` metadata.

    Read from the items rather than the cube's coordinates: stackstac drops metadata that
    doesn't line up across bands (Earth Search Sentinel-2, for one). Sentinel-2 items
    without ``raster:bands`` (Planetary Computer) get the L2A factors from their
    processing baseline: reflectance = DN / 10000, minus 0.1 from baseline 04.00 on. Earth Search's
    items list that offset too but have it already applied (``earthsearch:boa_offset_applied``): none. HLS
    items have none either: reflectance is DN / 10000, L30's thermal bands and the angles
    DN / 100 (HLS v2.0 User Guide, Tables 6-8).
    """
    bands = list(cube.band.values)
    scale = np.ones((cube.sizes["time"], len(bands)), dtype=np.float32)
    offset = np.zeros_like(scale)
    by_id = {item.id: item for item in items}
    for i, item_id in enumerate(cube.coords["id"].values):
        item = by_id.get(item_id)
        if item is None:
            continue
        props = getattr(item, "properties", None) or {}
        baseline = props.get("s2:processing_baseline")
        # Earth Search has already taken the BOA offset off its COGs (baseline 04.00 on) but still lists
        # it in raster:bands: applying it again would take 0.1 off every reflectance.
        applied = props.get("earthsearch:boa_offset_applied") is True
        hls = str(item_id).upper().startswith("HLS.")
        for k, band in enumerate(bands):
            asset = item.assets.get(band)
            meta = asset.extra_fields.get("raster:bands") if asset is not None else None
            if isinstance(meta, list) and meta and isinstance(meta[0], dict):
                scale[i, k] = meta[0].get("scale", 1.0)
                offset[i, k] = 0.0 if applied else meta[0].get("offset", 0.0)
            elif hls:   # HLS items carry no raster:bands: reflectance x 10000, thermal and angles x 100
                thermal = ".L30." in str(item_id).upper() and str(band) in ("B10", "B11")
                scale[i, k] = 1.0 if str(band) == "Fmask" else 0.01 if thermal or str(band) in HLS_ANGLES else 1e-4
            elif baseline is not None and _S2_SPECTRAL.fullmatch(str(band)):
                scale[i, k] = 1e-4
                offset[i, k] = -0.1 if float(baseline) >= 4.0 else 0.0
    return scale, offset



def _rescale(cube: xr.DataArray, scale: np.ndarray, offset: np.ndarray) -> xr.DataArray:
    """Apply per-scene ``(time, band)`` scale and offset to a float cube, keeping its dtype."""
    if np.all(scale == 1) and np.all(offset == 0):
        return cube
    dt = cube.dtype
    # Positional (no coords): stackstac time coordinates can hold duplicate timestamps.
    out = cube * xr.DataArray(scale.astype(dt), dims=("time", "band"))         + xr.DataArray(offset.astype(dt), dims=("time", "band"))
    out.attrs = cube.attrs
    return out


def _cube_scale_offset(cube: xr.DataArray, bands: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """The ``scale``/``offset`` coordinates of a raw cube from `build_time_series`."""
    if "scale" not in cube.coords:
        n = (cube.sizes["time"], len(bands))
        return np.ones(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    pick = lambda c: cube.coords[c].sel(band=bands).transpose("time", "band").values.astype(np.float32)
    return pick("scale"), pick("offset")


def _composite_cube(cube, bands, qa_band, method, count=False, mask=None, harmonize=None, fit="rma",
                    buffer_map=None, noise_pair=None, blue_band=None):
    """Lazy composite of a raw integer cube: one dask task per spatial chunk (with ``count``, one more layer:
    the clear observations of each pixel, from the same read)."""
    import dask.array as da

    names = list(cube.band.values)
    band_idx = [names.index(b) for b in bands]
    qa_idx = names.index(qa_band) if qa_band else None
    scale, offset = _harmonized_scale_offset(cube, bands, *_cube_scale_offset(cube, bands), harmonize, fit)
    noise_ctx = _make_noise_ctx(cube, blue_band, noise_pair, harmonize, fit)
    radii = _qa.buffer_radii_px(buffer_map, _pixel_metres(cube)) if (buffer_map and qa_idx is not None) else {}
    # All scenes and bands of a spatial chunk in one block, so every byte is read once.
    raw = cube.data.rechunk({0: -1, 1: -1})
    if radii:
        clear_da = _clear_mask_dask(raw[:, qa_idx], qa_band, mask, radii)[:, None, :, :]
        return da.map_blocks(
            lambda b, c: _composite_block(b, band_idx, qa_idx, qa_band, scale, offset, method, count, mask, c,
                                          noise_ctx=noise_ctx),
            raw, clear_da,
            drop_axis=0, dtype=np.float32, chunks=((len(bands) + int(count),),) + raw.chunks[2:],
        )
    return da.map_blocks(
        _composite_block, raw, band_idx, qa_idx, qa_band, scale, offset, method, count, mask, None, noise_ctx,
        drop_axis=0, dtype=np.float32, chunks=((len(bands) + int(count),),) + raw.chunks[2:],
    )


#: The quality states of the best available pixel composite (zeit-core's bap): no observation (outside the scene, a
#: fill, a defective pixel), a cloud or its shadow (the clear pixels near it score less), a clear observation.
BAP_NO_DATA, BAP_CLOUD, BAP_CLEAR = 0, 1, 2

#: The default weights of the best available pixel's score: its day of the year near the target day, its distance
#: to the nearest cloud or shadow, its sensor, its scene's cloud cover.
BAP_WEIGHTS = dict(doy=0.3, cloud=0.5, sensor=0.1, cover=0.1)

#: The bands a best available pixel composite adds with ``bap_info=True``: the day of the year of each pixel's
#: date, its score and how many clear observations the pixel had.
BAP_INFO_BANDS = ("bap_doy", "bap_score", "bap_clear")


def _qa_states(qa: np.ndarray, qa_band: Optional[str], mask: Optional[Tuple[str, ...]] = None) -> np.ndarray:
    """No data, cloud or clear (BAP_*) of each pixel of an integer QA array.

    Clouds are what scores the pixels near them lower: Sentinel-2's SCL cloud shadow, medium and high cloud
    probability and thin cirrus (3, 8, 9, 10); Landsat QA_PIXEL's dilated cloud, cirrus, cloud and shadow bits (1-4);
    HLS Fmask's cloud, adjacent and shadow bits (1-3). Clear is what `_clear_mask` keeps; the rest (no data, a
    defective pixel, a dark area...) is neither.

    Clear is what `_clear_mask` keeps for the ``mask`` (None: the default mask, `_normalize_mask`) and only the
    cloud classes in it (cloud, shadow, cirrus) make clouds: a pixel masked as snow or water is no observation,
    and does not lower the score of its neighbours.
    """
    if qa_band is None:
        return np.full(qa.shape, BAP_CLEAR, dtype="uint8")
    clear = _clear_mask(qa, qa_band, mask)
    name = qa_band.lower()
    sky = _qa.sky_classes(mask)
    if name == "scl":
        cloud = np.isin(qa, [c for k in sky for c in _SCL_CLASSES[k]])
    elif name == "fmask":
        cloud = ((qa & sum(_FMASK_BITS[k] for k in sky if k != "cirrus")) != 0) & (qa != 255)
    else:
        cloud = ((qa & sum(_LANDSAT_BITS[k] for k in sky)) != 0) & ((qa & 1) == 0)
    states = np.where(clear, BAP_CLEAR, np.where(cloud, BAP_CLOUD, BAP_NO_DATA)).astype("uint8")
    return states


def _sensor_scores(platforms, times) -> np.ndarray:
    """Each scene's sensor score: 0.5 for Landsat 7 after its scan line corrector failed (2003-05-31), else 1."""
    out = np.ones(len(times), dtype="float64")
    slc_off = np.datetime64("2003-05-31")
    for i, (p, t) in enumerate(zip(platforms, times)):
        p = str(p).lower().replace("_", "-")
        if ("landsat-7" in p or p == "le07" or "etm" in p) and np.datetime64(t, "D") >= slc_off:
            out[i] = 0.5
    return out


def _scene_dates(cube: xr.DataArray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Day of the year, sensor score and cover score (1 - eo:cloud_cover / 100) of each scene of a cube."""
    times = pd.DatetimeIndex(cube.time.values)
    doy = times.dayofyear.values.astype("float64")
    t = cube.sizes["time"]
    platforms = cube.coords["platform"].values if "platform" in cube.coords else [""] * t
    platforms = np.broadcast_to(np.asarray(platforms, dtype=object), (t,))
    sensor = _sensor_scores(platforms, cube.time.values)
    if "eo:cloud_cover" in cube.coords:
        cc = np.broadcast_to(np.asarray(cube.coords["eo:cloud_cover"].values, dtype="float64"), (t,))
        cover = np.where(np.isfinite(cc), 1.0 - np.clip(cc, 0, 100) / 100.0, 1.0)
    else:
        cover = np.ones(t)
    return doy, sensor, cover


def _bap_block(raw, band_idx, qa_idx, qa_band, scale, offset, doy, sensor, cover, opts, info, pads, count=False,
               mask=None, states=None, noise_ctx=None):
    """The best available pixel composite of one spatial chunk of raw digital numbers (with `pads` = (top, bottom,
    left, right) rows and columns of its neighbours around it, the margin of the cloud distance).

    raw: ``(time, band, y, x)`` integer array, 0 = nodata. Each pixel takes, of its clear observations (the QA's
    and every band's), the one of the highest score (zeit-core's bap: day of the year, distance to clouds, sensor,
    cover). Returns ``(len(band_idx) [+ 3], y, x)`` float32 reflectance (and the date's day of the year, its score,
    the pixel's clear observations), the margins cut off; with ``count``, one more last layer, the same clear
    observations (the ones that count for the score), for ``clear_count``.
    """
    from ._core import bap

    t = raw.shape[0]
    if states is not None:
        states = np.array(states[:, 0], dtype="uint8", copy=True)
    elif qa_idx is not None:
        states = _qa_states(raw[:, qa_idx], qa_band, mask)
    else:
        states = np.full((t,) + raw.shape[2:], BAP_CLEAR, dtype="uint8")
    # a band without a value: no observation
    empty = (raw[:, band_idx] == 0).any(axis=1)
    if noise_ctx is not None:
        old_clear = (states == BAP_CLEAR) & ~empty
        blue_idx, b_scale, b_offset, ce, above, below = noise_ctx
        new_clear = _tsa._noise_block_scaled_counts(
            raw[:, blue_idx], old_clear, ce, b_scale, b_offset, 10000.0, above, below, "force", 1
        )[0] & ~empty
        states[old_clear & ~new_clear] = BAP_NO_DATA
        states[~old_clear & new_clear] = BAP_CLEAR
    else:
        states[empty & (states == BAP_CLEAR)] = BAP_NO_DATA
    date, score, clear = bap.best_dates(np.ascontiguousarray(states), doy, sensor, cover, **opts, n_jobs=1)
    top, bottom, left, right = pads
    ys = slice(top, raw.shape[2] - bottom)
    xs = slice(left, raw.shape[3] - right)
    date, score, clear = date[ys, xs], score[ys, xs], clear[ys, xs]
    sub = raw[:, :, ys, xs]
    has = date >= 0
    d = np.where(has, date, 0)
    out = np.full((len(band_idx) + (3 if info else 0) + int(count),) + date.shape, np.nan, dtype=np.float32)
    for k, i in enumerate(band_idx):
        v = np.take_along_axis(sub[:, i], d[None], 0)[0].astype(np.float32)
        v = v * scale[d, k] + offset[d, k]
        out[k] = np.where(has, v, np.nan)
    if info:
        out[len(band_idx)] = np.where(has, doy[d], np.nan)
        out[len(band_idx) + 1] = score
        out[len(band_idx) + 2] = clear
    if count:
        out[-1] = clear
    return out


def _bap_opts(target_doy, doy_sigma, cloud_distance, weights) -> dict:
    """zeit._core.bap.best_dates's settings, the cloud distances still in metres (`_bap_cube` makes them pixels)."""
    w = {**BAP_WEIGHTS, **(weights or {})}
    unknown = set(w) - set(BAP_WEIGHTS)
    if unknown:
        raise ValueError(f"Unknown weights {sorted(unknown)}: use {sorted(BAP_WEIGHTS)}.")
    lo, hi = cloud_distance
    if not (0 <= lo < hi):
        raise ValueError(f"cloud_distance {cloud_distance}: (near, far) metres with 0 <= near < far.")
    return dict(target_doy=float(target_doy), doy_sigma=float(doy_sigma), cloud_min=float(lo),
                cloud_max=float(hi), w_doy=w["doy"], w_cloud=w["cloud"], w_sensor=w["sensor"],
                w_cover=w["cover"])


def _at_least(chunks: Tuple[int, ...], size: int) -> Tuple[int, ...]:
    """Chunks of an axis merged so that each is at least `size` long (or the axis is one chunk)."""
    out = []
    for c in chunks:
        if out and (out[-1] < size or c < size):
            out[-1] += c
        else:
            out.append(c)
    if len(out) > 1 and out[-1] < size:
        out[-2] += out.pop()
    return tuple(out)


def _pixel_metres(cube: xr.DataArray, resolution: Optional[float] = None) -> float:
    """A cube's pixel size in metres: its x spacing, in degrees of longitude at its middle latitude when its CRS is
    geographic."""
    if cube.sizes["x"] > 1:
        dx = abs(float(cube.x.values[1] - cube.x.values[0]))
    elif resolution is not None:
        dx = float(resolution)
    else:
        res = cube.attrs.get("resolution", 1.0)
        dx = float(res) if np.isscalar(res) else 1.0
    epsg = int(cube.coords["epsg"]) if "epsg" in cube.coords else None
    if epsg == 4326:
        lat = float(np.mean(cube.y.values))
        return dx * 111_320.0 * np.cos(np.radians(lat))
    return dx


def _bap_cube(cube, bands, qa_band, opts, info, count=False, mask=None, harmonize=None, fit="rma", buffer_map=None,
              noise_pair=None, blue_band=None):
    """Lazy best available pixel composite of a raw integer cube: one dask task per spatial chunk, each with the
    margin of the cloud distance read from its neighbours. `opts`' cloud distances in metres."""
    import dask.array as da

    px = _pixel_metres(cube)
    opts = dict(opts, cloud_min=opts["cloud_min"] / px, cloud_max=opts["cloud_max"] / px)
    names = list(cube.band.values)
    band_idx = [names.index(b) for b in bands]
    qa_idx = names.index(qa_band) if qa_band else None
    scale, offset = _harmonized_scale_offset(cube, bands, *_cube_scale_offset(cube, bands), harmonize, fit)
    noise_ctx = _make_noise_ctx(cube, blue_band, noise_pair, harmonize, fit)
    doy, sensor, cover = _scene_dates(cube)
    radii = _qa.buffer_radii_px(buffer_map, px) if (buffer_map and qa_idx is not None) else {}
    margin = int(np.ceil(opts["cloud_max"])) if opts["w_cloud"] > 0 and qa_idx is not None else 0
    raw = cube.data.rechunk({0: -1, 1: -1})
    if margin:
        raw = raw.rechunk({2: _at_least(raw.chunks[2], margin), 3: _at_least(raw.chunks[3], margin)})
    out_chunks = raw.chunks
    ny, nx = len(out_chunks[2]), len(out_chunks[3])
    # an axis of one chunk has no neighbours to take a margin from
    my, mx = (margin if ny > 1 else 0), (margin if nx > 1 else 0)
    padded = da.overlap.overlap(raw, depth={0: 0, 1: 0, 2: my, 3: mx}, boundary="none") if my or mx else raw
    n_out = len(bands) + (3 if info else 0) + int(count)
    if radii:
        states_da = _qa_states_dask(raw[:, qa_idx], qa_band, mask, radii)
        states_padded = (da.overlap.overlap(states_da, depth={0: 0, 1: my, 2: mx}, boundary="none")
                         if (my or mx) else states_da)[:, None, :, :]

        def block_buf(b, s, block_info=None):
            _, _, iy, ix = block_info[0]["chunk-location"]
            pads = (my if iy > 0 else 0, my if iy < ny - 1 else 0, mx if ix > 0 else 0, mx if ix < nx - 1 else 0)
            return _bap_block(b, band_idx, qa_idx, qa_band, scale, offset, doy, sensor, cover, opts, info, pads, count,
                              mask, states=s, noise_ctx=noise_ctx)

        return da.map_blocks(block_buf, padded, states_padded, drop_axis=0, dtype=np.float32,
                             chunks=((n_out,),) + out_chunks[2:])

    def block(b, block_info=None):
        _, _, iy, ix = block_info[0]["chunk-location"]
        pads = (my if iy > 0 else 0, my if iy < ny - 1 else 0, mx if ix > 0 else 0, mx if ix < nx - 1 else 0)
        return _bap_block(b, band_idx, qa_idx, qa_band, scale, offset, doy, sensor, cover, opts, info, pads, count,
                          mask, noise_ctx=noise_ctx)

    return da.map_blocks(block, padded, drop_axis=0, dtype=np.float32,
                         chunks=((n_out,),) + out_chunks[2:])


def _season_middle(season: Tuple[str, str]) -> float:
    """The day of the year in the middle of a ("MM-DD", "MM-DD") window (one that wraps the new year too)."""
    a = pd.Timestamp(f"2001-{season[0]}").dayofyear
    b = pd.Timestamp(f"2001-{season[1]}").dayofyear
    if b < a:
        b += 365
    m = (a + b) / 2.0
    return m - 365 if m > 365 else m


def _stm_block(raw, layers, band_pos, qa_idx, qa_band, scale, offset, metrics, mask=None, clear=None,
               noise_ctx=None):
    """Spectral temporal metrics of one spatial chunk of raw digital numbers.

    raw: ``(time, band, y, x)`` integer array, 0 = nodata.
    layers: ``(name, source)`` pairs: an index with the asset of each band role it needs
        (``source`` a dict), or a plain band (``source`` its asset name).
    band_pos: asset name -> ``(position in raw, column in scale/offset)``.
    clear: optional precomputed ``(time, 1, y, x)`` boolean mask (e.g. from buffered halo).
    noise_ctx: optional ``(blue_idx, b_scale, b_offset, ce, above, below)`` for FORCE noise screening.
    Returns ``(len(layers) * len(metrics), y, x)`` float32, layer-major.
    """
    if clear is None:
        clear = _clear_mask(raw[:, qa_idx], qa_band, mask) if qa_idx is not None else True
    else:
        clear = clear[:, 0]
    if noise_ctx is not None:
        if np.ndim(clear) == 0:
            clear = np.full((raw.shape[0],) + raw.shape[2:], bool(clear), dtype=bool)
        blue_idx, b_scale, b_offset, ce, above, below = noise_ctx
        clear = _tsa._noise_block_scaled_counts(
            raw[:, blue_idx], clear, ce, b_scale, b_offset, 10000.0, above, below, "force", 1
        )[0]
    cache = {}

    def band(asset):
        if asset not in cache:
            i, k = band_pos[asset]
            cache[asset] = _masked_reflectance(raw, i, clear, scale[:, k], offset[:, k])
        return cache[asset]

    out = []
    for name, source in layers:
        if isinstance(source, dict):
            values = index_array(name, lambda role: band(source[role]))
        else:
            values = band(source)
        out.append(temporal_metrics(values, metrics))
    return np.concatenate(out)


def _stm_cube(cube, layers, assets, qa_band, metrics, mask=None, harmonize=None, fit="rma", buffer_map=None,
              noise_pair=None, blue_band=None):
    """Lazy spectral temporal metrics of a raw integer cube: one dask task per chunk."""
    import dask.array as da

    names = list(cube.band.values)
    band_pos = {a: (names.index(a), k) for k, a in enumerate(assets)}
    qa_idx = names.index(qa_band) if qa_band else None
    scale, offset = _harmonized_scale_offset(cube, assets, *_cube_scale_offset(cube, assets), harmonize, fit)
    noise_ctx = _make_noise_ctx(cube, blue_band, noise_pair, harmonize, fit)
    radii = _qa.buffer_radii_px(buffer_map, _pixel_metres(cube)) if (buffer_map and qa_idx is not None) else {}
    # All scenes and bands of a spatial chunk in one block, so every byte is read once.
    raw = cube.data.rechunk({0: -1, 1: -1})
    n_out = len(layers) * len(metrics)
    if radii:
        clear_da = _clear_mask_dask(raw[:, qa_idx], qa_band, mask, radii)[:, None, :, :]
        return da.map_blocks(
            lambda b, c: _stm_block(b, layers, band_pos, qa_idx, qa_band, scale, offset, metrics, mask, c,
                                    noise_ctx=noise_ctx),
            raw, clear_da,
            drop_axis=0, dtype=np.float32, chunks=((n_out,),) + raw.chunks[2:],
        )
    return da.map_blocks(
        _stm_block, raw, layers, band_pos, qa_idx, qa_band, scale, offset, metrics, mask, None, noise_ctx,
        drop_axis=0, dtype=np.float32, chunks=((n_out,),) + raw.chunks[2:],
    )


def _need_qa_for_mask(asked, qa_band, collection) -> None:
    """A mask asked for with ``mask=`` (``asked``) needs a known QA band."""
    if asked and qa_band is None:
        raise ValueError(f"mask= needs a known QA band (Sentinel-2's SCL, Landsat's QA_PIXEL, HLS's Fmask): "
                         f"{collection!r} has none")


def _extra_attrs(qa_band, mask, harmonize, fit, buffer_map=None, noise_pair=None) -> dict:
    """The ``mask``, ``buffer``, ``harmonized`` and ``noise`` attributes of an annual builder's output."""
    out = {}
    if qa_band is not None:
        out["mask"] = _mask_attr(mask)
        if buffer_map:
            out["buffer"] = _qa.buffer_label(buffer_map)
    if harmonize is not None:
        out["harmonized"] = _harmonized_attr(harmonize, fit)
    if noise_pair is not None:
        out["noise"] = _noise_attr(noise_pair)
    return out


def _refuse_radar(collection, who: str) -> None:
    """The annual builders read raw integers, which would truncate Sentinel-1's linear power."""
    if _is_sentinel1(collection):
        raise ValueError(f"{who} reads raw integer digital numbers and Sentinel-1 backscatter is linear power in float: "
                         "use build_time_series")


def _annual_stack(reduce, out_bands, name, *, source, collection, bbox, vector_path,
                  start_year, end_year, season, load, cloud_cover_max, resolution, epsg,
                  access_token, chunksize, platforms=None, slc_off=False, align="native", counted=False, extra_attrs=None,
                  merge_granules=True):
    """Stack ``reduce(raw_cube) -> (len(out_bands), y, x)`` over each year's season window.

    Each year is read as raw integers (`build_time_series` with ``dtype="uint16"``) on the
    grid every year shares, and the results stacked to ``(time, band, y, x)``. Years
    without scenes are NaN, so the time axis has no gaps. With ``counted``, ``reduce`` returns one
    more layer, the clear observations, which becomes the ``n_clear`` coordinate (time, y, x) of
    int16 (0 in the years without scenes). ``attrs["scenes"]`` is a JSON object, year to the ids of
    the scenes read for it.
    """
    import dask.array as da

    if bbox is None and vector_path is None:
        raise ValueError("Provide bbox or vector_path so every year shares the same grid.")
    if vector_path is not None:
        bbox = list(gpd.read_file(vector_path).to_crs("EPSG:4326").total_bounds)
    wraps = season[1] < season[0]

    years = list(range(start_year, end_year + 1))
    results = {}
    scenes = {}
    template = None
    for year in years:
        try:
            cube = build_time_series(
                source=source, collection=collection, bbox=bbox,
                start_date=f"{year}-{season[0]}",
                end_date=f"{year + 1 if wraps else year}-{season[1]}",
                cloud_cover_max=cloud_cover_max, bands=list(load),
                apply_cloud_mask=False, resolution=resolution, epsg=epsg,
                access_token=access_token, chunksize=chunksize, dtype="uint16",
                platforms=platforms, slc_off=slc_off, align=align, merge_granules=merge_granules,
            )
        except ValueError as e:
            if "No images found" not in str(e):
                raise
            print(f"{year}: no scenes, filled with NaN")
            continue
        results[year] = reduce(cube)
        ids = cube.coords["granules" if "granules" in cube.coords else "id"].values if "id" in cube.coords else []
        scenes[str(year)] = [name for v in np.atleast_1d(ids) for name in str(v).split(",")]
        if template is None:
            template = cube

    if template is None:
        raise ValueError("No images found for any year in the given criteria.")

    first = next(iter(results.values()))
    empty = da.full(first.shape, np.nan, dtype=np.float32, chunks=first.chunks)
    data = da.stack([results.get(y, empty) for y in years])
    n_clear = None
    if counted:   # the last layer of each year: slices of the same graph, read once if computed together
        n_clear = da.where(da.isnan(data[:, -1]), 0.0, data[:, -1]).astype(np.int16)
        data = data[:, :-1]

    out = xr.DataArray(
        data,
        dims=("time", "band", "y", "x"),
        coords={
            "time": pd.to_datetime([f"{y}-01-01" for y in years]),
            "year": ("time", years),
            "band": list(out_bands),
            "x": template.x.values,
            "y": template.y.values,
        },
        attrs={**{k: v for k, v in template.attrs.items() if k in ("crs", "transform", "resolution")},
               "scenes": json.dumps({str(y): scenes.get(str(y), []) for y in years}), **(extra_attrs or {})},
        name=name,
    )
    if n_clear is not None:
        out = out.assign_coords(n_clear=(("time", "y", "x"), n_clear))
    if "epsg" in template.coords:
        out = out.assign_coords(epsg=template.coords["epsg"])
    return out


def build_annual_composites(
    source: str = "planetary_computer",
    collection: str = "landsat-c2-l2",
    bbox: Optional[List[float]] = None,
    vector_path: Optional[str] = None,
    start_year: int = 1985,
    end_year: int = 2024,
    season: Tuple[str, str] = ("06-01", "09-30"),
    bands: Optional[List[str]] = None,
    cloud_cover_max: int = 30,
    method: str = "median",
    apply_cloud_mask: bool = True,
    resolution: Optional[float] = 30,
    epsg: int = 4326,
    access_token: Optional[str] = None,
    chunksize: int = 2048,
    target_doy: Optional[float] = None,
    doy_sigma: float = 30.0,
    cloud_distance: Tuple[float, float] = (30.0, 1500.0),
    weights: Optional[dict] = None,
    bap_info: bool = False,
    platforms: Optional[Sequence[str]] = None,
    slc_off: Optional[bool] = None,
    align: str = "native",
    clear_count: bool = False,
    mask: Optional[Sequence[str]] = None,
    buffer: Optional[Union[float, Mapping[str, float]]] = None,
    harmonize: Optional[str] = None,
    fit: str = "rma",
    noise: Optional[Tuple[float, float]] = None,
    merge_granules: bool = True,
) -> xr.DataArray:
    """
    Builds one cloud-masked composite per year from a STAC catalog: the annual stack
    LandTrendr (and other annual trajectory methods) expects.

    Scenes are read as raw integers and reduced chunk by chunk (mask, per-scene scale and
    offset, then median, medoid or best available pixel), so memory stays bounded by a few
    chunks however many scenes a year has, and every pixel is downloaded once.

    source, collection, bbox, vector_path, cloud_cover_max, resolution, epsg,
    access_token, chunksize: as in `build_time_series`. An area (bbox or vector_path) is
        required so that every year shares the same grid.
    start_year, end_year: Inclusive range of years.
    season: ("MM-DD", "MM-DD") window inside each year. A window that wraps the new year
        (e.g. ("12-01", "02-28")) is labelled with the year it starts in.
    bands: Bands to composite, e.g. ["nir08", "swir22"] for NBR.
    method: "median" (per band), "medoid" (the real observation closest to the
        multi-band median, keeping bands consistent) or "bap" (the best available pixel:
        each pixel's clear observation of the highest score, all its bands from that one
        date; see below).
    apply_cloud_mask: Mask with the collection's QA band (default True; since 3.13.0 it masks cloud, shadow,
        cirrus and snow, not water: see ``mask``). ``False`` is the explicit opt-out, nothing is masked.
        ``False`` together with a ``mask`` of classes is an error.
    platforms: Keep only the scenes of these platforms, e.g. ``["landsat-8", "landsat-9"]``
        (as in `build_time_series`).
    slc_off: Keep the Landsat 7 scenes acquired after its scan line corrector failed
        (2003-05-31), which have stripes of no data. Default None: dropped for "median" and
        "medoid" (False), kept for "bap" (True), whose sensor score already weighs them 0.5, so
        that they fill what the others do not.
    align: ``"native"`` (default) or ``"resolution"``: as in `build_time_series`. The grid is
        on Landsat's own pixel edges only where ``epsg`` is the scenes' UTM zone (or its
        other-hemisphere twin) and ``resolution`` is 30: the default ``epsg=4326`` is not, and
        keeps the old grid.
    clear_count: Add the ``n_clear`` coordinate (below). It comes from the same read as the
        composite and costs a few array operations, but a consumer that computes the composite
        and ``n_clear`` in two separate calls reads the scenes twice; so it is opt-in.
    mask: What the QA band masks: a name or names from "cloud", "shadow", "cirrus", "snow", "water" (as in
        `build_time_series`, which lists the QA bits of each). Default None (changed in 3.13.0, it kept snow
        before) is ``("cloud", "shadow", "cirrus", "snow")``, water stays: add it with ``mask=("cloud", "shadow",
        "cirrus", "snow", "water")``; ``("cloud", "shadow", "snow")`` is LT-GEE's ``maskThese``; ``"none"`` (or an
        empty list) masks only the pixels without data. With ``method="bap"``, a pixel
        masked as snow or water is no observation (and does not lower its neighbours' score); the cloud
        distance comes from the cloud classes in ``mask``. ``attrs["mask"]`` lists the classes masked.
        A mask needs a collection with a known QA band.
    buffer: Optional buffer distance in metres around masked classes, as in `build_time_series` (a number or a
        dict of class names to metres; FORCE's midpoint-circle truncation formula). Halos are read across chunk
        boundaries so buffers are identical regardless of chunking; ``n_clear`` reflects the buffered mask and
        ``method="bap"`` treats buffered sky classes as clouds for ``cloud_distance``. ``attrs["buffer"]`` records
        the active buffers.
    harmonize, fit: ``harmonize="oli_to_etm"`` takes the Landsat 8 and 9 scenes to ETM+'s radiometry
        (``"etm_to_oli"``: Landsat 4, 5 and 7 to OLI's) with the lines of Roy et al. (2016, Table 2) on
        blue, green, red, nir08, swir16 and swir22, in reflectance and per scene, before the composite
        (the chosen scene, the median and the indices all see the adjusted values); ``fit`` is ``"rma"``
        (default, as LT-GEE 0.1 did for Collection 1) or ``"ols"``. The default None is what the
        current LT-GEE (0.2.0, Collection 2) does: no harmonization. Only for the Landsat Collection 2.
        ``attrs["harmonized"]`` says what was done.
    merge_granules: Sentinel-2, Landsat Collection 2 and HLS (default True): count each overpass once. Of the
        processings of a Sentinel-2 scene that the catalog keeps, the latest is read, and the images of an overpass that
        overlap (MGRS tiles, neighbouring WRS rows) become one date.
        False keeps every item of the catalog as a date of its own, as before.
    noise: Optional ``(above, below)`` thresholds for FORCE's noise filter (`zeit.screen_noise`), e.g. ``(3, 1)``,
        as in `build_time_series`. Runs after QA masking (and ``buffer=``) on raw unmasked blue reflectance × 10000;
        coherent masked observations can be restored while unmasked outliers are dropped, and ``n_clear`` reflects
        the post-noise mask. If no blue band is in ``bands``, the collection's blue asset is read over the network
        and excluded from the output. Note: ``(3, 1)`` are FORCE's starting-point thresholds, not separately
        validated for Sen2Cor or LaSRC. ``attrs["noise"]`` records the thresholds.
    target_doy, doy_sigma, cloud_distance, weights, bap_info: the best available pixel's
        score (method="bap"), a weighted sum, after Griffiths et al. (2013) and White et
        al. (2014), of what makes an observation good:

        - ``doy``: its day of the year near ``target_doy`` (default: the middle of the
          season), ``exp(-0.5 (days / doy_sigma)^2)``;
        - ``cloud``: its distance to the nearest cloud or shadow of its scene, 0 at the
          first of ``cloud_distance`` (metres) or nearer, 1 at the second or farther,
          linear between (a scene without clouds scores 1);
        - ``sensor``: 0.5 for Landsat 7 after its scan line corrector failed, else 1;
        - ``cover``: 1 - the scene's cloud cover (``eo:cloud_cover``).

        ``weights`` changes theirs (default ``BAP_WEIGHTS``: doy 0.3, cloud 0.5, sensor
        0.1, cover 0.1), e.g. ``{"sensor": 0}``. Each chunk is read with the margin of
        the cloud distance around it, so the composite is the same whatever the chunks.
        ``bap_info=True`` adds three bands: ``bap_doy`` (each pixel's date as its day of
        the year), ``bap_score`` and ``bap_clear`` (its clear observations).

    Returns a lazy float32 DataArray (time, band, y, x) of reflectance, with ``time`` on
    January 1st of each year and a ``year`` coordinate. Years without scenes are NaN.
    ``attrs["scenes"]`` is a JSON string, ``{"2019": ["LC08_L2SP_...", ...], ...}``: the ids of the
    scenes read for each year (a JSON string because netCDF attributes cannot hold a dict; use
    ``json.loads``). With ``clear_count=True`` the ``n_clear`` coordinate, ``(time, y, x)`` int16,
    holds each pixel's clear observations per year: the QA band's clear (all of them if there is
    no QA band) with a value in every composited band; 0 in years without scenes.
    """
    if method not in ("median", "medoid", "bap"):
        raise ValueError(f"Unknown method {method!r}. Use 'median', 'medoid' or 'bap'.")
    if bbox is None and vector_path is None:
        raise ValueError("Provide bbox or vector_path so every year shares the same grid.")
    if not bands:
        raise ValueError("Provide the bands to composite, e.g. ['nir08', 'swir22'].")

    asked = bool(apply_cloud_mask) and mask is not None and _normalize_mask(mask) != ()
    mask = _check_mask_harmonize(collection, mask, harmonize, fit, apply_cloud_mask)
    buf_map = _check_buffer(buffer, mask, apply_cloud_mask)
    noise_pair = _check_noise(noise)
    qa_band = _qa_band_for(collection.lower(), source) if apply_cloud_mask else None
    _need_qa_for_mask(asked, qa_band, collection)
    _need_qa_for_buffer(buf_map, qa_band, collection)
    blue_band = None
    if noise_pair is not None:
        blue_band = _find_blue_band(bands, collection, source)
        if blue_band is None:
            raise ValueError(
                f"noise= needs a blue band (e.g. 'blue', 'B02', 'SR_B2'): {collection!r} has none"
            )
    _refuse_radar(collection, "build_annual_composites")
    load = list(bands) + ([qa_band] if qa_band and qa_band not in bands else [])
    if blue_band and blue_band not in load:
        load.append(blue_band)
    out_bands = list(bands)
    if method == "bap":
        opts = _bap_opts(_season_middle(season) if target_doy is None else target_doy, doy_sigma,
                         cloud_distance, weights)
        if bap_info:
            out_bands += list(BAP_INFO_BANDS)
        reduce = lambda cube: _bap_cube(cube, bands, qa_band, opts, bap_info, clear_count, mask, harmonize, fit,
                                        buffer_map=buf_map, noise_pair=noise_pair, blue_band=blue_band)
    else:
        reduce = lambda cube: _composite_cube(cube, bands, qa_band, method, clear_count, mask, harmonize, fit,
                                              buffer_map=buf_map, noise_pair=noise_pair, blue_band=blue_band)
    return _annual_stack(
        reduce,
        out_bands, f"{method}_composite",
        source=source, collection=collection, bbox=bbox, vector_path=vector_path,
        start_year=start_year, end_year=end_year, season=season, load=load,
        cloud_cover_max=cloud_cover_max, resolution=resolution, epsg=epsg,
        access_token=access_token, chunksize=chunksize,
        platforms=platforms, slc_off=(method == "bap") if slc_off is None else slc_off, align=align,
        counted=clear_count, extra_attrs=_extra_attrs(qa_band, mask, harmonize, fit, buffer_map=buf_map,
                                                        noise_pair=noise_pair),
        merge_granules=merge_granules,
    )


def build_spectral_temporal_metrics(
    source: str = "planetary_computer",
    collection: str = "landsat-c2-l2",
    bbox: Optional[List[float]] = None,
    vector_path: Optional[str] = None,
    start_year: int = 1985,
    end_year: int = 2024,
    season: Tuple[str, str] = ("01-01", "12-31"),
    indices: Optional[List[str]] = None,
    metrics: Sequence[str] = DEFAULT_METRICS,
    band_map: Optional[dict] = None,
    cloud_cover_max: int = 30,
    apply_cloud_mask: bool = True,
    resolution: Optional[float] = 30,
    epsg: int = 4326,
    access_token: Optional[str] = None,
    chunksize: int = 1024,
    platforms: Optional[Sequence[str]] = None,
    slc_off: bool = False,
    align: str = "native",
    mask: Optional[Sequence[str]] = None,
    buffer: Optional[Union[float, Mapping[str, float]]] = None,
    harmonize: Optional[str] = None,
    fit: str = "rma",
    noise: Optional[Tuple[float, float]] = None,
    merge_granules: bool = True,
) -> xr.DataArray:
    """
    Builds per-year spectral temporal metrics (STMs) from a STAC catalog: statistics such
    as the median and percentiles of each index over every clear observation of a year.

    Each index is computed on every observation first and the statistics taken over time
    afterwards (the median NDVI, not the NDVI of the median bands). As in
    `build_annual_composites`, scenes are read as raw integers and reduced chunk by chunk:
    the raw bands pass through memory once and only the metrics are kept.

    source, collection, bbox, vector_path, start_year, end_year, cloud_cover_max,
    resolution, epsg, access_token: as in `build_annual_composites`.
    season: ("MM-DD", "MM-DD") window inside each year (default: the whole year).
    indices: What to summarize: index names (NDVI, EVI, SAVI, kNDVI, NBR, NDMI, NDWI,
        MNDWI), band roles (blue, green, red, nir, swir1, swir2) or asset names.
    metrics: median, mean, std, min, max, iqr, count, or a percentile such as "p10".
    band_map: Asset name of each band role, e.g. {"nir": "B8A"}. Known for Landsat
        Collection 2 and Sentinel-2 L2A on Planetary Computer and Earth Search.
    apply_cloud_mask: Mask with the collection's QA band (default True; since 3.13.0 it masks cloud, shadow,
        cirrus and snow, not water: see ``mask``). ``False`` is the explicit opt-out, nothing is masked.
        ``False`` together with a ``mask`` of classes is an error.
    mask: What the QA band masks: a name or names from "cloud", "shadow", "cirrus", "snow", "water" (as in
        `build_time_series`, which lists the QA bits of each). Default None (changed in 3.13.0, it kept snow
        before) is ``("cloud", "shadow", "cirrus", "snow")``, water stays: add it with ``mask=("cloud", "shadow",
        "cirrus", "snow", "water")``; ``("cloud", "shadow", "snow")`` is LT-GEE's ``maskThese``; ``"none"`` (or an
        empty list) masks only the pixels without data. ``attrs["mask"]`` lists
        the classes masked. A mask needs a collection with a known QA band.
    buffer: Optional buffer distance in metres around masked classes, as in `build_time_series` (a number or a
        dict of class names to metres; FORCE's midpoint-circle truncation formula). Halos are read across chunk
        boundaries so buffers are identical regardless of chunking. ``attrs["buffer"]`` records the active buffers.
    harmonize, fit: ``harmonize="oli_to_etm"`` takes the Landsat 8 and 9 scenes to ETM+'s radiometry
        (``"etm_to_oli"``: Landsat 4, 5 and 7 to OLI's) with the lines of Roy et al. (2016, Table 2) on
        blue, green, red, nir08, swir16 and swir22, in reflectance and per scene, before the composite
        (every index and metric sees the adjusted values); ``fit`` is ``"rma"``
        (default, as LT-GEE 0.1 did for Collection 1) or ``"ols"``. The default None is what the
        current LT-GEE (0.2.0, Collection 2) does: no harmonization. Only for the Landsat Collection 2.
        ``attrs["harmonized"]`` says what was done.
    merge_granules: Sentinel-2, Landsat Collection 2 and HLS (default True): count each overpass once. Of the
        processings of a Sentinel-2 scene that the catalog keeps, the latest is read, and the images of an overpass that
        overlap (MGRS tiles, neighbouring WRS rows) become one date.
        False keeps every item of the catalog as a date of its own, as before.
    noise: Optional ``(above, below)`` thresholds for FORCE's noise filter (`zeit.screen_noise`), e.g. ``(3, 1)``,
        as in `build_time_series`. Runs after QA masking (and ``buffer=``) on raw unmasked blue reflectance × 10000
        before computing indices and metrics. If no blue band is needed by ``indices``, the collection's blue asset
        is read over the network and excluded from the output. Note: ``(3, 1)`` are FORCE's starting-point
        thresholds, not separately validated for Sen2Cor or LaSRC. ``attrs["noise"]`` records the thresholds.
    chunksize: Spatial chunk size in pixels. Memory per chunk in flight is about
        scenes x chunksize^2 x (2 bytes per band loaded + 4 per band or index used).
    platforms, slc_off, align: as in `build_time_series` (Landsat 7 scenes after 2003-05-31 are
        dropped unless ``slc_off=True``). ``attrs["scenes"]`` lists each year's scenes, as in
        `build_annual_composites`.

    Returns a lazy float32 DataArray (time, band, y, x), one band per index and metric
    named "<index>_<metric>" (e.g. "NDVI_p10"), with ``time`` on January 1st of each year
    and a ``year`` coordinate. Years without scenes are NaN.
    """
    if not indices:
        raise ValueError("Provide the indices to summarize, e.g. ['NDVI', 'NBR'].")
    metrics = parse_metrics(metrics)
    refuse_radar_indices(indices, "build_spectral_temporal_metrics")
    col = collection.lower()
    roles = {**_stac_band_map(col, source), **(band_map or {})}

    layers, assets = [], []
    for item in indices:
        name = canonical_index(item)
        if name is not None:
            missing = [r for r in INDICES[name] if r not in roles]
            if missing:
                raise ValueError(
                    f"{name} needs the {missing[0]} band, which has no default asset name "
                    f"for {collection!r}; pass band_map={{'{missing[0]}': '<asset name>'}}."
                )
            used = {r: roles[r] for r in INDICES[name]}
            layers.append((name, used))
            assets += list(used.values())
        else:
            asset = roles.get(item, item)
            layers.append((item, asset))
            assets.append(asset)
    assets = list(dict.fromkeys(assets))

    asked = bool(apply_cloud_mask) and mask is not None and _normalize_mask(mask) != ()
    mask = _check_mask_harmonize(collection, mask, harmonize, fit, apply_cloud_mask)
    buf_map = _check_buffer(buffer, mask, apply_cloud_mask)
    noise_pair = _check_noise(noise)
    qa_band = _qa_band_for(col, source) if apply_cloud_mask else None
    _need_qa_for_mask(asked, qa_band, collection)
    _need_qa_for_buffer(buf_map, qa_band, collection)
    blue_band = None
    if noise_pair is not None:
        blue_band = _find_blue_band(assets, collection, source) or roles.get("blue")
        if blue_band is None:
            raise ValueError(
                f"noise= needs a blue band (e.g. 'blue', 'B02', 'SR_B2'): {collection!r} has none"
            )
    _refuse_radar(collection, "build_spectral_temporal_metrics")
    load = assets + ([qa_band] if qa_band and qa_band not in assets else [])
    if blue_band and blue_band not in load:
        load.append(blue_band)
    out_bands = [f"{name}_{m}" for name, _ in layers for m in metrics]
    return _annual_stack(
        lambda cube: _stm_cube(cube, layers, assets, qa_band, metrics, mask, harmonize, fit,
                               buffer_map=buf_map, noise_pair=noise_pair, blue_band=blue_band),
        out_bands, "spectral_temporal_metrics",
        source=source, collection=collection, bbox=bbox, vector_path=vector_path,
        start_year=start_year, end_year=end_year, season=season, load=load,
        cloud_cover_max=cloud_cover_max, resolution=resolution, epsg=epsg,
        access_token=access_token, chunksize=chunksize,
        platforms=platforms, slc_off=slc_off, align=align,
        extra_attrs=_extra_attrs(qa_band, mask, harmonize, fit, buffer_map=buf_map, noise_pair=noise_pair),
        merge_granules=merge_granules,
    )
