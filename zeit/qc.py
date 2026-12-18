"""Quality bands to observation weights.

Each decoder turns the quality band of a sensor (MODIS MOD13 SummaryQA, MODIS
MOD09 500 m State QA, Sentinel-2 L2A Scene Classification Layer) into a weight per
observation, for the ``weights=`` of ``zeit.smooth`` and ``zeit.phenology``.

Four levels are used: ``wmax`` (good), ``wmid`` (usable, with a warning), ``wmin``
(measures the surface with a known bias, or may be contaminated: clouds, shadows,
snow) and ``0`` (no data: fill values, NoData, NaN and codes outside the valid
range). The classification is Zeit's, made from the product guides cited in each
function.

A numpy array gives a numpy array of the same shape. A ``DataArray`` or a raster
path gives a ``DataArray`` of weights with the input's dims, coordinates and
georeferencing (lazy if the input was). The raster's NoData and NaN get the weight
``0``, even when the NoData value would otherwise be a good code.
"""

from pathlib import Path
from typing import Any, Callable, Tuple

import numpy as np

from . import _qa

__all__ = ["qc_modis_summary", "qc_modis_state", "qc_sentinel2_scl", "qa_mask", "qa_to_fmask", "QA_RULES"]

# Attributes that describe stored codes, not weights.
_NOT_FOR_WEIGHTS = ("scale_factor", "add_offset", "_FillValue", "nodata", "missing_value",
                    "units", "long_name", "valid_range")


def _check_weights(wmin: float, wmid: float, wmax: float) -> Tuple[float, float, float]:
    try:
        ok = 0 <= wmin <= wmid <= wmax
    except TypeError as exc:
        raise TypeError("wmin, wmid and wmax must be numbers") from exc
    if not ok:
        raise ValueError(f"weights must satisfy 0 <= wmin <= wmid <= wmax, got "
                         f"wmin={wmin}, wmid={wmid}, wmax={wmax}")
    return float(wmin), float(wmid), float(wmax)


def _integers(a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Codes as int64 and a mask of the valid ones (finite, whole numbers)."""
    if a.dtype.kind == "f":
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(a) & (a == np.round(a)) & (np.abs(a) < 2.0 ** 62)
        return np.where(ok, a, 0).astype(np.int64), ok
    if a.dtype.kind in "iu":
        ok = np.ones(a.shape, dtype=bool)
        if a.dtype.kind == "u" and a.dtype.itemsize == 8:
            ok = a <= np.iinfo(np.int64).max
        return a.astype(np.int64), ok
    raise TypeError(f"quality codes must be integer or float numbers, got {a.dtype}")


def _nodata_of(da: Any) -> Any:
    for source in (da.attrs, da.encoding):
        for key in ("_FillValue", "nodata"):
            if source.get(key) is not None:
                return source[key]
    try:
        return da.rio.nodata
    except Exception:  # no rio accessor or no georeferencing
        return None


def _apply(source: Any, decode: Callable[..., np.ndarray], *args: float) -> Any:
    """Run ``decode(codes, *args)`` on a numpy array, a DataArray or a raster path."""
    if isinstance(source, (str, Path)):
        from ._load import load_raster

        source = load_raster(str(source), masked=False)

    if hasattr(source, "dims") and hasattr(source, "coords"):
        if source.dtype.kind not in "iuf":
            raise TypeError(f"quality codes must be integer or float numbers, got {source.dtype}")
        nodata = _nodata_of(source)
        if nodata is not None:
            nodata = float(nodata)
            if np.isnan(nodata):
                nodata = None

        def run(values: np.ndarray) -> np.ndarray:
            weights = decode(values, *args)
            if nodata is not None:
                weights = np.where(values.astype(np.float64) == nodata, 0.0, weights)
            return weights

        data = source.data
        if hasattr(data, "map_blocks"):  # dask: stay lazy
            data = data.map_blocks(run, dtype=np.float64)
        else:
            data = run(np.asarray(data))
        # copy keeps the coordinates with their attributes (the CRS lives in spatial_ref)
        out = source.copy(data=data)
        out.attrs = {k: v for k, v in source.attrs.items() if k not in _NOT_FOR_WEIGHTS}
        out.encoding = {k: v for k, v in source.encoding.items()
                        if k in ("grid_mapping", "preferred_chunks")}
        out.name = "weights"
        return out

    if isinstance(source, (bool, np.bool_, str, bytes)):
        raise TypeError(f"quality codes must be numbers, got {type(source).__name__}")
    values = np.asarray(source)
    if values.dtype.kind not in "iuf":
        raise TypeError(f"quality codes must be integer or float numbers, got {values.dtype}")
    weights = decode(values, *args)
    return weights[()] if weights.ndim == 0 else weights


def _summary(values: np.ndarray, wmin: float, wmid: float, wmax: float) -> np.ndarray:
    v, ok = _integers(values)
    table = np.array([wmax, wmid, wmin, wmin])
    weights = table[np.clip(v, 0, 3)]
    return np.where(ok & (v >= 0) & (v <= 3), weights, 0.0)


def _state(values: np.ndarray, wmin: float, wmid: float, wmax: float) -> np.ndarray:
    v, ok = _integers(values)
    # An int16 holding the bits of a uint16 reads as negative: -1 is the fill value.
    v = np.where((v >= -32768) & (v < 0), v & 0xFFFF, v)
    ok = ok & (v >= 0) & (v <= 65535)
    v = np.where(ok, v, 65535)

    def bits(i: int, j: int) -> np.ndarray:
        return (v >> i) & ((1 << (j - i + 1)) - 1)

    cloud, shadow, aerosol = bits(0, 1), bits(2, 2), bits(6, 7)
    cirrus, internal_cloud, fire = bits(8, 9), bits(10, 10), bits(11, 11)
    snow_mod35, adjacent, snow_internal = bits(12, 12), bits(13, 13), bits(15, 15)

    weights = np.full(v.shape, wmax, dtype=np.float64)

    def cap(condition: np.ndarray, value: float) -> None:
        np.copyto(weights, np.minimum(weights, value), where=condition)

    cap((cloud == 1) | (cloud == 2), wmin)
    cap(shadow == 1, wmin)
    cap(internal_cloud == 1, wmin)
    cap(cirrus == 3, wmin)
    cap(cirrus == 2, wmin)
    cap(cirrus == 1, wmid)
    cap(aerosol == 3, wmin)
    cap(aerosol == 0, wmid)
    cap(adjacent == 1, wmid)
    cap((snow_mod35 == 1) | (snow_internal == 1), wmin)
    cap(fire == 1, wmin)
    return np.where(ok & (v != 65535), weights, 0.0)


def _scl(values: np.ndarray, wmin: float, wmid: float, wmax: float) -> np.ndarray:
    v, ok = _integers(values)
    #               0  1     2     3     4     5     6     7     8     9     10    11
    table = np.array([0, 0, wmin, wmin, wmax, wmax, wmid, wmid, wmin, wmin, wmin, wmin])
    return np.where(ok & (v >= 0) & (v <= 11), table[np.clip(v, 0, 11)], 0.0)


def qc_modis_summary(qa: Any, wmin: float = 0.2, wmid: float = 0.5, wmax: float = 1.0) -> Any:
    """Weights from the MOD13 / MYD13 SummaryQA ("pixel reliability") band.

    The layer is an 8-bit signed band with valid range 0 to 3 and fill value -1
    (255 when read as unsigned). Source: MODIS Vegetation Indices (MOD13) C5
    User's Guide, v1.00 (Solano, Didan, Jacobson and Huete), section 5.5.2,
    Table 4. The classification into weights is Zeit's, made from that guide.

    ======  ======================  ======================================
    Code    Meaning (guide)         Weight
    ======  ======================  ======================================
    0       Good data               ``wmax``
    1       Marginal data           ``wmid``
    2       Snow/ice                ``wmin``
    3       Cloudy                  ``wmin``
    -1/255  Fill / not processed    ``0``
    other   Outside the valid 0-3   ``0``
    ======  ======================  ======================================

    Parameters
    ----------
    qa
        SummaryQA values of any shape: a numpy array, a ``DataArray`` or the path
        of a raster. NaN, non-integer values and the raster's NoData get ``0``.
    wmin, wmid, wmax
        Weights for bad, doubtful and good observations, with
        ``0 <= wmin <= wmid <= wmax``.

    Returns
    -------
    A numpy array (numpy input) or a ``DataArray`` with the input's dims, coordinates
    and georeferencing, of float weights.
    """
    args = _check_weights(wmin, wmid, wmax)
    return _apply(qa, _summary, *args)


def qc_modis_state(qa: Any, wmin: float = 0.2, wmid: float = 0.5, wmax: float = 1.0) -> Any:
    """Weights from the MOD09 / MYD09 500 m State QA band (``sur_refl_state_500m``).

    A 16-bit unsigned layer with fill value 65535. Source: MODIS Collection 6.1
    Land Surface Reflectance (MOD09) User Guide, section 3.3, Table 13 (State QA
    description); section 4.1 of the guide says cloud information must come from
    this layer. The classification into weights is Zeit's, made from that guide.
    Bit 0 is the least significant. The final weight is the minimum over all rows.

    ====================================  =============================
    Condition                             Weight
    ====================================  =============================
    Fill value 65535 or invalid code      ``0``
    Bits 0-1 = 01 (cloudy)                ``wmin``
    Bits 0-1 = 10 (mixed)                 ``wmin``
    Bits 0-1 = 11 (not set, clear)        no penalty
    Bit 2 (cloud shadow)                  ``wmin``
    Bit 10 (internal cloud algorithm)     ``wmin``
    Bits 8-9 = 11 (high cirrus)           ``wmin``
    Bits 8-9 = 10 (average cirrus)        ``wmin``
    Bits 8-9 = 01 (small cirrus)          ``wmid``
    Bits 6-7 = 11 (high aerosol)          ``wmin``
    Bits 6-7 = 00 (climatology aerosol)   ``wmid``
    Bits 6-7 = 01 or 10 (low, average)    no penalty
    Bit 13 (adjacent to cloud)            ``wmid``
    Bit 12 or bit 15 (snow/ice)           ``wmin``
    Bit 11 (fire)                         ``wmin``
    None of the above                     ``wmax``
    ====================================  =============================

    Bits 3-5 (land/water) and 14 (salt pan) are not used: they describe the target,
    not the quality of the observation, and masking water is a job for a land-cover
    mask. Signed input that holds the bit pattern of a uint16 (an int16 where -1 is
    the fill value) is read as unsigned.

    Parameters
    ----------
    qa
        State QA values of any shape: a numpy array, a ``DataArray`` or the path of
        a raster. NaN, non-integer values, values outside 0-65535 and the raster's
        NoData get ``0``.
    wmin, wmid, wmax
        Weights for bad, doubtful and good observations, with
        ``0 <= wmin <= wmid <= wmax``.

    Returns
    -------
    A numpy array (numpy input) or a ``DataArray`` with the input's dims, coordinates
    and georeferencing, of float weights.
    """
    args = _check_weights(wmin, wmid, wmax)
    return _apply(qa, _state, *args)


def qc_sentinel2_scl(scl: Any, wmin: float = 0.2, wmid: float = 0.5, wmax: float = 1.0) -> Any:
    """Weights from the Sentinel-2 L2A Scene Classification Layer (SCL).

    Source: ESA/Copernicus SentiWiki, "S2 Processing", Table 3 (SCL classes), and the
    Sen2Cor Configuration and User Manual. The classification into weights is Zeit's,
    made from those guides.

    =====  ==========================  ==========
    Code   Class (ESA)                 Weight
    =====  ==========================  ==========
    0      NO_DATA                     ``0``
    1      SATURATED_OR_DEFECTIVE      ``0``
    2      CAST_SHADOWS                ``wmin``
    3      CLOUD_SHADOWS               ``wmin``
    4      VEGETATION                  ``wmax``
    5      NOT_VEGETATED               ``wmax``
    6      WATER                       ``wmid``
    7      UNCLASSIFIED                ``wmid``
    8      CLOUD_MEDIUM_PROBABILITY    ``wmin``
    9      CLOUD_HIGH_PROBABILITY      ``wmin``
    10     THIN_CIRRUS                 ``wmin``
    11     SNOW or ICE                 ``wmin``
    other  (>= 12, negative, NaN,      ``0``
           non-integer)
    =====  ==========================  ==========

    Parameters
    ----------
    scl
        SCL values of any shape: a numpy array, a ``DataArray`` or the path of a
        raster. NaN, fractional values (as in a bilinearly resampled SCL) and the
        raster's NoData get ``0``.
    wmin, wmid, wmax
        Weights for bad, doubtful and good observations, with
        ``0 <= wmin <= wmid <= wmax``.

    Returns
    -------
    A numpy array (numpy input) or a ``DataArray`` with the input's dims, coordinates
    and georeferencing, of float weights.
    """
    args = _check_weights(wmin, wmid, wmax)
    return _apply(scl, _scl, *args)


#: The rules of ``qa_mask``: the codes (or bits of the codes) of a quality band that keep an observation. The
#: first four mask cloud, shadow, cirrus and snow by default (not water), see ``mask=``.
QA_RULES = {
    "fmask": "Fmask codes: by default 0 clear land and 1 water are usable; 2 shadow, 3 snow, 4 cloud and 255 fill "
             "are not",
    "landsat_c2": "Landsat Collection 2 QA_PIXEL bits: by default fill (0), dilated cloud (1), cirrus (2), cloud (3), "
                  "cloud shadow (4) and snow (5) are not usable, and the clear bit (6) must be set; water (7) is",
    "nonzero": "a generic mask: 0 is masked, anything else is usable",
    "scl": "Sentinel-2 scene classification (SCL): by default 3 cloud shadow, 8 and 9 cloud, 10 cirrus and 11 snow "
           "are not usable, nor 0 to 2; 4 vegetation, 5 bare soil, 6 water and 7 unclassified are",
    "hls_fmask": "HLS v2.0 Fmask bits: by default cloud (1), adjacent to cloud or shadow (2), cloud shadow (3) and "
                 "snow or ice (4) are not usable, nor 255 (fill); water (5) is",
    "force": "FORCE QAI bits, FORCE's default SCREEN_QAI: no data (0), cloud state 1 to 3 (1-2), cloud shadow (3), "
             "snow (4), sub-zero (8) and saturation (9) are not usable; water, aerosol, sun and illumination flags are",
}

# FORCE v3.11.00 default screening of the QAI, src/modules/aux-level/param-aux.c:1011:
#   SCREEN_QAI = NODATA CLOUD_OPAQUE CLOUD_BUFFER CLOUD_CIRRUS CLOUD_SHADOW SNOW SUBZERO SATURATION
# applied per pixel as in src/modules/higher-level/quality-hl.c:42-66 (use_this_pixel): NODATA is bit 0,
# CLOUD_BUFFER, CLOUD_OPAQUE and CLOUD_CIRRUS are the cloud state (bits 1-2) 1, 2 and 3. WATER is not in the list.
_FORCE_SCREEN_MASK = 0x1 | 0x6 | 0x8 | 0x10 | 0x100 | 0x200


#: The names of FORCE's ``SCREEN_QAI`` (enum-cl.c:53-62, ``_TAGGED_ENUM_QAI_``) as (first bit, number of bits, state):
#: the bit positions are ``_QAI_BIT_*`` (enum-cl.h:106-109, read by ``get_qai`` in quality-cl.c:100-240); a flag of
#: 2 bits (cloud, aerosol, illumination) matches one state of the field, as in ``use_this_pixel``
#: (quality-hl.c:44-63), the parsing of the names in param-hl.c:759-776.
FORCE_QAI_FLAGS = {
    "NODATA": (0, 1, 1),
    "CLOUD_BUFFER": (1, 2, 1),
    "CLOUD_OPAQUE": (1, 2, 2),
    "CLOUD_CIRRUS": (1, 2, 3),
    "CLOUD_SHADOW": (3, 1, 1),
    "SNOW": (4, 1, 1),
    "WATER": (5, 1, 1),
    "AOD_INT": (6, 2, 1),
    "AOD_HIGH": (6, 2, 2),
    "AOD_FILL": (6, 2, 3),
    "SUBZERO": (8, 1, 1),
    "SATURATION": (9, 1, 1),
    "SUN_LOW": (10, 1, 1),
    "ILLUMIN_LOW": (11, 2, 1),
    "ILLUMIN_POOR": (11, 2, 2),
    "ILLUMIN_NONE": (11, 2, 3),
    "SLOPED": (13, 1, 1),
    "WVP_NONE": (14, 1, 1),
}

#: FORCE's default ``SCREEN_QAI``, the rule of ``flags=None``.
FORCE_DEFAULT_FLAGS = ("NODATA", "CLOUD_OPAQUE", "CLOUD_BUFFER", "CLOUD_CIRRUS", "CLOUD_SHADOW", "SNOW", "SUBZERO",
                       "SATURATION")


def _normalize_force_flags(flags: Any) -> tuple:
    """The names of ``SCREEN_QAI`` as a tuple of upper-case names: a list or a string split at spaces and commas."""
    if isinstance(flags, str):
        items = flags.replace(",", " ").split()
    else:
        try:
            items = list(flags)
        except TypeError:
            raise ValueError(f"flags must be a list of names or a string, got {flags!r}") from None
    names = []
    for item in items:
        if not isinstance(item, str):
            raise ValueError(f"flags must be names of FORCE's SCREEN_QAI, got {item!r}; "
                             f"use {', '.join(FORCE_QAI_FLAGS)}")
        name = item.strip().upper()
        if name not in FORCE_QAI_FLAGS:
            raise ValueError(f"unknown FORCE QAI flag {item!r}; use {', '.join(FORCE_QAI_FLAGS)}")
        if name not in names:
            names.append(name)
    return tuple(names)


_RULE_PRODUCTS = {"fmask": "fmask", "landsat_c2": "landsat_c2", "scl": "scl", "hls_fmask": "hls_fmask"}


def _usable(c: Any, rule: str, mask: Any = None, flags: Any = None) -> Any:
    """The rule on integer codes ``c`` (numpy or xarray); ``mask`` (see `qa_mask`) for the rules by classes,
    ``flags`` (the normalized names) for ``"force"``."""
    if rule == "nonzero":
        return c != 0
    if rule == "force":
        if flags is None:
            return (c & _FORCE_SCREEN_MASK) == 0
        out = None
        for name in flags:
            shift, nbits, state = FORCE_QAI_FLAGS[name]
            hit = ((c >> shift) & ((1 << nbits) - 1)) == state
            out = hit if out is None else (out | hit)
        return (c >= 0) if out is None else ~out
    return _qa.clear(c, _RULE_PRODUCTS[rule], mask)


def qa_mask(qa: Any, rule: str, mask: Any = None, flags: Any = None) -> Any:
    """The observations a quality band keeps, as a boolean "usable" mask.

    The rules are the ones Janus applies to a quality band. A code counts when it is a
    number of 0 or more (fractions are cut to the whole code); NaN, negative values and
    the raster's NoData are never usable.

    Since 3.13.0 the rules by classes (``"fmask"``, ``"landsat_c2"``, ``"scl"``, ``"hls_fmask"``) follow one
    convention for all of Zeit: by default they mask cloud, shadow, cirrus and snow, not water; ``mask=`` changes
    it (below). ``"nonzero"`` and ``"force"`` have their own logic and take no ``mask``.

    ======================  ================================================================
    ``rule``                Usable
    ======================  ================================================================
    ``"fmask"``             0 (clear land) and 1 (water); 2 shadow, 3 snow, 4 cloud and 255
                            (fill) are masked
    ``"landsat_c2"``        QA_PIXEL with the bits 0 (fill), 1 (dilated cloud), 2 (cirrus), 3
                            (cloud), 4 (cloud shadow) and 5 (snow) clear and the clear bit (6) set
    ``"nonzero"``           any code but 0
    ``"scl"``               Sentinel-2 SCL 4 (vegetation), 5 (bare soil), 6 (water) and 7
                            (unclassified); 0 to 2, 3 shadow, 8 and 9 cloud, 10 cirrus, 11 snow
                            and above are masked
    ``"hls_fmask"``         HLS v2.0 Fmask with the bits 0 (cirrus, reserved), 1 to 4 (cloud,
                            adjacent, shadow, snow or ice) clear, and not 255 (fill)
    ``"force"``             FORCE's QAI (the ``qai`` of ``zeit.level2``) under FORCE's default
                            ``SCREEN_QAI``: bit 0 (no data), bits 1-2 (cloud state 1 buffer, 2
                            opaque, 3 cirrus), 3 (shadow), 4 (snow), 8 (sub-zero) and 9
                            (saturation) clear. Water, aerosol, low sun, illumination, slope and
                            water vapour flags do not mask
    ======================  ================================================================

    Parameters
    ----------
    qa
        The quality band: a numpy array, a ``DataArray`` (lazy if it was) or the path of a
        raster (read with ``masked=True``).
    rule
        One of the rules above (case and ``-`` / ``_`` do not matter).
    mask
        What the classes rules mask: ``None`` or ``"default"`` (``("cloud", "shadow", "cirrus", "snow")``), a
        name or names from ``"cloud"``, ``"shadow"``, ``"cirrus"``, ``"snow"``, ``"water"``, or ``"none"`` (or
        an empty list) to remove only the pixels without data. Add water with ``mask=("cloud", "shadow",
        "cirrus", "snow", "water")``. Cirrus has no code in ``"fmask"``. With ``"nonzero"`` or ``"force"`` an
        explicit ``mask`` is an error.
    flags
        Only with ``"force"``: the flags of FORCE's ``SCREEN_QAI`` that mask, as a list of names or a string
        with the names split by spaces or commas (case does not matter). ``None`` (default) is FORCE's default
        list, ``NODATA CLOUD_OPAQUE CLOUD_BUFFER CLOUD_CIRRUS CLOUD_SHADOW SNOW SUBZERO SATURATION``; an empty
        list masks nothing by the flags (NaN, negative codes and the raster's NoData are still not usable).
        Each name is one test, as in FORCE's ``use_this_pixel``: bit flags ``NODATA`` (bit 0), ``CLOUD_SHADOW``
        (3), ``SNOW`` (4), ``WATER`` (5), ``SUBZERO`` (8), ``SATURATION`` (9), ``SUN_LOW`` (10), ``SLOPED``
        (13), ``WVP_NONE`` (14); and the states of the 2-bit fields cloud (bits 1-2) ``CLOUD_BUFFER`` (state 1),
        ``CLOUD_OPAQUE`` (2), ``CLOUD_CIRRUS`` (3); aerosol (bits 6-7) ``AOD_INT`` (1), ``AOD_HIGH`` (2),
        ``AOD_FILL`` (3); illumination (bits 11-12) ``ILLUMIN_LOW`` (1), ``ILLUMIN_POOR`` (2), ``ILLUMIN_NONE``
        (3). Asking for one state does not mask the other states of its field. An unknown name is an error.

    Returns
    -------
    A boolean numpy array (numpy input) or a boolean ``DataArray`` with the input's dims,
    coordinates and georeferencing.

    Examples
    --------
    >>> usable = zeit.qa_mask(cube.sel(band="fmask"), "fmask")
    >>> clear = cube.sel(band="nir").where(usable)
    """
    key = str(rule).lower().replace("-", "_")
    if key not in QA_RULES:
        raise ValueError(f"unknown QA rule {rule!r}; use one of {', '.join(QA_RULES)}")
    if mask is not None and key in ("nonzero", "force"):
        raise ValueError(f"mask= does not apply to the rule {key!r}, which has its own logic")
    if flags is not None:
        if key != "force":
            raise ValueError(f"flags= only applies to the rule 'force', not {key!r}")
        flags = _normalize_force_flags(flags)
    if mask is not None:
        mask = _qa.normalize_mask(mask)   # the error before anything is read
    if isinstance(qa, (str, Path)):
        from ._load import load_raster

        qa = load_raster(str(qa), masked=True)
    if hasattr(qa, "dims") and hasattr(qa, "coords"):
        if qa.dtype.kind not in "iufb":
            raise TypeError(f"quality codes must be numbers, got {qa.dtype}")
        nodata = _nodata_of(qa)
        if nodata is not None and not np.isnan(float(nodata)):
            qa = qa.where(qa != nodata)
        valid = qa.notnull() & (qa >= 0)
        out = valid & _usable(qa.fillna(0).astype("int64"), key, mask, flags)
        out.attrs = {}
        out.encoding = {}
        out.name = "usable"
        return out
    values = np.asarray(qa)
    if values.dtype.kind not in "iufb":
        raise TypeError(f"quality codes must be numbers, got {values.dtype}")
    with np.errstate(invalid="ignore"):
        valid = ~np.isnan(values) & (values >= 0) if values.dtype.kind == "f" else values >= 0
    codes = np.where(valid, values, 0).astype(np.int64)
    return valid & _usable(codes, key, mask, flags)


def _fmask_codes(values: np.ndarray, rule: str) -> np.ndarray:
    """The Fmask codes of the quality codes ``values`` (numpy) under ``rule``, as uint8."""
    values = np.asarray(values)
    with np.errstate(invalid="ignore"):
        valid = ~np.isnan(values) & (values >= 0) if values.dtype.kind == "f" else values >= 0
    c = np.where(valid, values, 0).astype(np.int64)
    if rule == "fmask":
        out = np.where((c <= 4) | (c == 255), c, 255)
    elif rule == "landsat_c2":
        out = np.select([(c & 1) > 0, (c & 10) > 0, (c & 16) > 0, (c & 32) > 0, (c & 128) > 0], [255, 4, 2, 3, 1], 0)
    elif rule == "scl":
        out = np.select([(c == 4) | (c == 5), c == 6, (c == 2) | (c == 3), c == 11, (c >= 7) & (c <= 10)],
                        [0, 1, 2, 3, 4], 255)
    elif rule == "nonzero":
        out = np.where(c != 0, 0, 4)
    elif rule == "force":
        out = np.select([(c & 1) > 0, (c & 6) > 0, (c & 8) > 0, (c & 16) > 0, (c & 32) > 0], [255, 4, 2, 3, 1], 0)
    else:  # hls_fmask
        out = np.select([c == 255, (c & 6) > 0, (c & 8) > 0, (c & 16) > 0, (c & 32) > 0], [255, 4, 2, 3, 1], 0)
    return np.where(valid, out, 255).astype(np.uint8)


def qa_to_fmask(qa: Any, rule: str) -> Any:
    """The Fmask codes of a quality band: 0 clear, 1 water, 2 shadow, 3 snow, 4 cloud, 255 no data.

    The codes ``qa=`` of ``zeit.ccdc``, ``zeit.sccd`` and the other change-detection functions
    read, from the quality band of a sensor, by the same ``rule`` names as ``zeit.qa_mask``.
    A code counts when it is a number of 0 or more (fractions are cut to the whole code); NaN,
    negative values and the raster's NoData are 255.

    ====================  ======================================================================
    ``rule``              Codes
    ====================  ======================================================================
    ``"fmask"``           as they are (0 to 4 and 255); any other value is 255
    ``"landsat_c2"``      QA_PIXEL: bit 0 (fill) 255; bits 1 and 3 (dilated cloud, cloud) 4; bit 4
                          (cloud shadow) 2; bit 5 (snow) 3; bit 7 (water) 1; else 0. The first that
                          applies, in this order
    ``"scl"``             Sentinel-2 SCL: 4 and 5 are 0; 6 (water) 1; 2 and 3 (shadows) 2; 11 (snow
                          or ice) 3; 7 to 10 (unclassified, clouds, cirrus) 4; 0, 1 and above 11 255
    ``"hls_fmask"``       HLS v2.0 Fmask: 255 255; bits 1 and 2 (cloud, adjacent to cloud) 4; bit 3
                          (shadow) 2; bit 4 (snow or ice) 3; bit 5 (water) 1; else 0
    ``"nonzero"``         any code but 0 is 0 (clear); 0 is 4 (cloud)
    ``"force"``           FORCE's QAI: bit 0 (no data) 255; bits 1-2 (cloud state 1 to 3) 4; bit 3
                          (shadow) 2; bit 4 (snow) 3; bit 5 (water) 1; else 0. The first that
                          applies, in this order
    ====================  ======================================================================

    With ``"force"`` a clear (0) or water (1) code is not always usable in ``qa_mask``: the
    sub-zero and saturation bits have no Fmask code, so they stay 0 or 1 here and are masked there.

    Parameters
    ----------
    qa
        The quality band: a numpy array, a ``DataArray`` (lazy if it was) or the path of a
        raster (read with ``masked=True``).
    rule
        One of the rules above (case and ``-`` / ``_`` do not matter).

    Returns
    -------
    A uint8 numpy array (numpy input) or a uint8 ``DataArray`` named ``fmask`` with the
    input's dims, coordinates and georeferencing.

    Examples
    --------
    >>> qa = zeit.load_raster("landsat/", band=7, masked=True, pixel=(896, 186))
    >>> segments = zeit.ccdc(bands, qa=zeit.qa_to_fmask(qa, "landsat_c2"))
    """
    key = str(rule).lower().replace("-", "_")
    if key not in QA_RULES:
        raise ValueError(f"unknown QA rule {rule!r}; use one of {', '.join(QA_RULES)}")
    if isinstance(qa, (str, Path)):
        from ._load import load_raster

        qa = load_raster(str(qa), masked=True)
    if hasattr(qa, "dims") and hasattr(qa, "coords"):
        import xarray as xr

        if qa.dtype.kind not in "iufb":
            raise TypeError(f"quality codes must be numbers, got {qa.dtype}")
        nodata = _nodata_of(qa)
        if nodata is not None and not np.isnan(float(nodata)):
            qa = qa.where(qa != nodata)
        out = xr.apply_ufunc(_fmask_codes, qa, kwargs={"rule": key}, dask="parallelized", output_dtypes=[np.uint8])
        out.attrs = {}
        out.encoding = {}
        out.name = "fmask"
        return out
    values = np.asarray(qa)
    if values.dtype.kind not in "iufb":
        raise TypeError(f"quality codes must be numbers, got {values.dtype}")
    return _fmask_codes(values, key)
