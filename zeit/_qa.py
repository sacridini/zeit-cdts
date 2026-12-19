"""The QA-mask convention of Zeit: which codes of a quality band keep an observation, in one place.

Every function that masks observations with a quality band (the STAC builders, ``load_raster(qa=)``,
``qa_mask``, the Google Earth Engine downloads) uses this module. By default (since 3.13.0) it masks cloud, shadow,
cirrus and snow (not water); ``mask="none"`` (or an empty sequence) removes only the pixels without data; names from
``MASK_CLASSES`` mask exactly those classes. The algorithms with a QA logic of their own (CCDC and SCCD's Fmask codes,
tmask, FORCE's screening, the ``qc_*`` weights) do not use it. Numpy only: no heavy imports.
"""
from collections.abc import Mapping
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np

#: The classes of the ``mask=`` option, in canonical order, and what ``mask=None`` masks (water stays).
MASK_CLASSES = ("cloud", "shadow", "cirrus", "snow", "water")
DEFAULT_MASK = ("cloud", "shadow", "cirrus", "snow")

#: The products with a mask by classes.
PRODUCTS = ("landsat_c2", "scl", "hls_fmask", "fmask")

# Landsat Collection 2 QA_PIXEL bits of each class (cloud: dilated cloud and cloud; the clear bit 6 must be set too);
# bit 0 (fill) is always removed.
LANDSAT_BITS = dict(cloud=0b1010, shadow=1 << 4, cirrus=1 << 2, snow=1 << 5, water=1 << 7)
LANDSAT_CLEAR_BIT = 1 << 6
# HLS v2.0 Fmask bits of each class (cloud: cloud and adjacent to cloud or shadow; bit 0, cirrus, is reserved).
HLS_BITS = dict(cloud=0b110, shadow=1 << 3, cirrus=1, snow=1 << 4, water=1 << 5)
# Sentinel-2 SCL classes of each mask class; 0 (no data), 1 (saturated) and 2 (dark) are always removed, 7
# (unclassified) is kept, and so is nothing above 11.
SCL_CLASSES = dict(cloud=(8, 9), shadow=(3,), cirrus=(10,), snow=(11,), water=(6,))
# Classic Fmask codes (0 clear land, 1 water, 2 shadow, 3 snow, 4 cloud, 255 fill); no code for cirrus.
FMASK_CODES = dict(cloud=(4,), shadow=(2,), snow=(3,), water=(1,))

_HELP = f"use names from {list(MASK_CLASSES)}, \"default\" or \"none\""


def normalize_mask(mask: Union[None, str, Sequence[str]]) -> Tuple[str, ...]:
    """The ``mask=`` option as a tuple of class names in canonical order.

    ``None`` and ``"default"`` are ``DEFAULT_MASK``; ``"none"`` and an empty sequence are ``()`` (only the pixels
    without data go); a name or a sequence of names of ``MASK_CLASSES`` gives those classes."""
    if mask is None:
        return DEFAULT_MASK
    names = [mask] if isinstance(mask, str) else list(mask)
    given = [str(n).strip().lower() for n in names]
    if given == ["default"]:
        return DEFAULT_MASK
    if given == ["none"]:
        return ()
    unknown = [n for n in given if n not in MASK_CLASSES]
    if unknown:
        raise ValueError(f"Unknown mask {unknown}: {_HELP}.")
    return tuple(c for c in MASK_CLASSES if c in given)


def mask_label(mask: Union[None, str, Sequence[str]]) -> str:
    """``attrs["mask"]``: the classes masked, comma separated, ``"none"`` when only the no-data goes."""
    return ",".join(normalize_mask(mask)) or "none"


def landsat_bits(mask: Union[None, str, Sequence[str]]) -> Tuple[int, bool]:
    """``(bad, needs_clear_bit)`` of Landsat's QA_PIXEL for ``mask``: the bits that must be 0 (fill is always one)
    and whether bit 6 (clear) must be 1 (it is when ``"cloud"`` is masked)."""
    classes = normalize_mask(mask)
    return 1 | sum(b for k, b in LANDSAT_BITS.items() if k in classes), "cloud" in classes


def clear(qa, product: str, mask: Union[None, str, Sequence[str]] = None):
    """The clear observations of integer quality codes ``qa`` (numpy, or xarray and dask by the operators).

    ``product`` is ``"landsat_c2"`` (QA_PIXEL), ``"scl"`` (Sentinel-2), ``"hls_fmask"`` (HLS v2.0 Fmask) or
    ``"fmask"`` (classic Fmask codes). The pixels without data are never clear; ``mask`` is what else is removed
    (`normalize_mask`). ``qa`` must be integer without NaN or negative codes (callers map those to 0 or -1
    themselves)."""
    classes = normalize_mask(mask)
    if product == "landsat_c2":
        bad, needs_clear = landsat_bits(classes)
        ok = (qa & bad) == 0
        return ok & ((qa & LANDSAT_CLEAR_BIT) > 0) if needs_clear else ok
    if product == "scl":
        ok = (qa >= 3) & (qa <= 11)
        for k in classes:
            for c in SCL_CLASSES[k]:
                ok = ok & (qa != c)
        return ok
    if product == "hls_fmask":
        return ((qa & sum(b for k, b in HLS_BITS.items() if k in classes)) == 0) & (qa != 255) & (qa >= 0)
    if product == "fmask":
        ok = (qa >= 0) & (qa <= 4)
        for k in classes:
            for c in FMASK_CODES.get(k, ()):
                ok = ok & (qa != c)
        return ok
    raise ValueError(f"unknown QA product {product!r}: use one of {', '.join(PRODUCTS)}")


def product_of_band(qa_band: str) -> str:
    """The product of a STAC QA asset name: ``scl``, HLS's ``Fmask``, else Landsat's ``qa_pixel``."""
    name = qa_band.lower()
    return "scl" if name == "scl" else "hls_fmask" if name == "fmask" else "landsat_c2"


def sky_classes(mask: Union[None, str, Sequence[str]]) -> Tuple[str, ...]:
    """The cloud-like classes (cloud, shadow, cirrus) of ``mask``: the ones that score the pixels near them lower
    in a best available pixel composite."""
    return tuple(c for c in normalize_mask(mask) if c in ("cloud", "shadow", "cirrus"))


def _is_number(value) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def normalize_buffer(
    buffer: Union[None, float, Mapping],
    mask: Union[None, str, Sequence[str]] = None,
) -> Dict[str, float]:
    """Normalize ``buffer=`` (metres) to a dict ``{class: metres}`` in canonical `MASK_CLASSES` order.

    ``None`` and ``0`` return ``{}``. A positive number applies to every class in ``normalize_mask(mask)``.
    A mapping gives per-class distances in metres; every class with a positive distance must be in
    ``normalize_mask(mask)``. Only entries with distance > 0 are returned.
    """
    if buffer is None:
        return {}
    classes = normalize_mask(mask)
    if _is_number(buffer):
        dist = float(buffer)
        if not np.isfinite(dist) or dist < 0:
            raise ValueError(f"buffer must be a finite non-negative number of metres, got {buffer!r}")
        if dist == 0:
            return {}
        return {c: dist for c in classes}
    if isinstance(buffer, Mapping):
        parsed: Dict[str, float] = {}
        for raw_k, raw_v in buffer.items():
            if not isinstance(raw_k, str):
                raise ValueError(f"Unknown buffer class {raw_k!r}: use names from {list(MASK_CLASSES)}.")
            key = raw_k.strip().lower()
            if key not in MASK_CLASSES:
                raise ValueError(f"Unknown buffer class {raw_k!r}: use names from {list(MASK_CLASSES)}.")
            if not _is_number(raw_v):
                raise ValueError(f"buffer[{key!r}] must be a finite non-negative number of metres, got {raw_v!r}")
            dist = float(raw_v)
            if not np.isfinite(dist) or dist < 0:
                raise ValueError(f"buffer[{key!r}] must be a finite non-negative number of metres, got {raw_v!r}")
            if dist > 0:
                if key not in classes:
                    raise ValueError(
                        f"buffer[{key!r}]={dist:g}m requires {key!r} to be included in mask={list(classes)}."
                    )
                parsed[key] = dist
        return {c: parsed[c] for c in MASK_CLASSES if c in parsed}
    raise ValueError(
        f"buffer must be None, a non-negative number of metres, or a mapping from {list(MASK_CLASSES)} to metres; "
        f"got {type(buffer).__name__}."
    )


def buffer_label(buffer_map: Mapping) -> str:
    """Deterministic string for ``attrs["buffer"]``."""
    return ",".join(f"{k}:{v:g}m" for k, v in buffer_map.items())


def buffer_radii_px(buffer_map: Mapping, resolution_m: float) -> Dict[str, int]:
    """Convert per-class buffer distances in metres to integer pixel radii.

    Uses FORCE's truncation formula (same as ``zeit.buffer_mask`` and Level-2 ``buffer_``):
    ``int(np.float32(dist) / np.float32(resolution_m))``. Only entries with radius > 0 are returned.
    """
    if not _is_number(resolution_m) or not np.isfinite(resolution_m) or float(resolution_m) <= 0:
        raise ValueError(f"resolution_m must be finite and positive, got {resolution_m!r}")
    res32 = np.float32(resolution_m)
    out: Dict[str, int] = {}
    for cls, dist in buffer_map.items():
        r = int(np.float32(dist) / res32)
        if r > 0:
            out[cls] = r
    return out


# Core class bitmasks for dilation (excludes pre-dilated/adjacent bits: Landsat bit 1 and HLS bit 2).
_LANDSAT_CORE_BITS = dict(cloud=1 << 3, cirrus=1 << 2, shadow=1 << 4, snow=1 << 5, water=1 << 7)
_HLS_CORE_BITS = dict(cirrus=1, cloud=1 << 1, shadow=1 << 3, snow=1 << 4, water=1 << 5)


def class_mask(qa, product: str, cls: str):
    """Boolean mask of the core pixels of a single QA class, excluding fill pixels.

    For ``landsat_c2``, ``cloud`` uses only bit 3 (not bit 1 dilated, which is already USGS's buffer).
    For ``hls_fmask``, ``cloud`` uses only bit 1 (not bit 2 adjacent, which stays masked in ``clear()``).
    """
    if cls not in MASK_CLASSES:
        raise ValueError(f"Unknown mask class {cls!r}: use one of {list(MASK_CLASSES)}.")
    if product == "landsat_c2":
        return ((qa & 1) == 0) & ((qa & _LANDSAT_CORE_BITS[cls]) != 0)
    if product == "scl":
        codes = SCL_CLASSES[cls]
        out = qa == codes[0]
        for c in codes[1:]:
            out = out | (qa == c)
        return out
    if product == "hls_fmask":
        return (qa != 255) & (qa >= 0) & ((qa & _HLS_CORE_BITS[cls]) != 0)
    if product == "fmask":
        codes = FMASK_CODES.get(cls, ())
        if not codes:
            return np.zeros(np.shape(qa), dtype=bool)
        out = qa == codes[0]
        for c in codes[1:]:
            out = out | (qa == c)
        return out
    raise ValueError(f"unknown QA product {product!r}: use one of {', '.join(PRODUCTS)}")


def clear_buffered(
    qa: np.ndarray,
    product: str,
    mask: Union[None, str, Sequence[str]] = None,
    radii: Optional[Mapping] = None,
    *,
    n_jobs: int = 1,
) -> np.ndarray:
    """Clear-sky boolean mask with optional per-class midpoint-circle buffers (FORCE's ``buffer_``)."""
    valid = np.array(clear(qa, product, mask), dtype=bool, copy=True)
    active = {k: int(v) for k, v in (radii or {}).items() if int(v) > 0}
    if not active:
        return valid
    from . import _core

    qa_arr = np.asarray(qa)
    if qa_arr.ndim not in (2, 3):
        raise ValueError(f"buffered QA mask needs 2D (y, x) or 3D (time, y, x) array, got {qa_arr.ndim}D")
    threads = int(n_jobs)
    by_radius: Dict[int, np.ndarray] = {}
    for cls, r in active.items():
        hit = np.asarray(class_mask(qa_arr, product, cls), dtype=bool)
        if not hit.any():
            continue
        if r in by_radius:
            by_radius[r] |= hit
        else:
            by_radius[r] = hit.copy()
    for r, hit in by_radius.items():
        if qa_arr.ndim == 2:
            dilated = _core.parallax.buffer_batch(np.ascontiguousarray(hit), r, False, threads)
        else:
            dilated = _core.parallax.buffer_cube(np.ascontiguousarray(hit), r, False, threads)
        valid &= ~dilated
    return valid
