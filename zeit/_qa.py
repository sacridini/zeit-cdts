"""The QA-mask convention of Zeit: which codes of a quality band keep an observation, in one place.

Every function that masks observations with a quality band (the STAC builders, ``load_raster(qa=)``,
``qa_mask``, the Google Earth Engine downloads) uses this module. By default (since 3.13.0) it masks cloud, shadow,
cirrus and snow (not water); ``mask="none"`` (or an empty sequence) removes only the pixels without data; names from
``MASK_CLASSES`` mask exactly those classes. The algorithms with a QA logic of their own (CCDC and SCCD's Fmask codes,
tmask, FORCE's screening, the ``qc_*`` weights) do not use it. Numpy only: no heavy imports.
"""
from typing import Sequence, Tuple, Union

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
