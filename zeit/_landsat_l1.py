# SPDX-License-Identifier: GPL-3.0-or-later
"""The Landsat Collection 2 Level 1 reader: ``zeit.read_landsat_l1`` (the Landsat side of what ``zeit._level2.Safe`` is for Sentinel-2).

What FORCE 3.11.00's ``force-l2ps`` (David Frantz, GPL-3.0-or-later) does with a Landsat Level 1 folder, written here for the
Landsat of the Collection 2 (TM, ETM+, OLI):

* ``parse_metadata_landsat`` (``meta-ll.c``): the ``*_MTL.txt`` (the ``.json`` and ``.xml`` are not read), the band files, the
  calibration, the tier and the grid. ``ANG.txt`` is read only in FORCE's ACIX builds, and the quality bands are not read.
* ``bounds_level1`` (``read-ll.c``): the pixels with a DN of 0 in any band (but the cirrus) are no data, a DN at the saturation
  value of the sensor (255 or 65535) in a reflective band is saturated.
* ``convert_level1`` (``read-ll.c``): the DN to TOA reflectance times 10000 and the brightness temperature in kelvin times 100,
  both ``int16`` with -9999 as no data and truncated, not rounded.

The Level 2 of Landsat itself (the Fmask, the water vapour, the correction) is not in this module.
"""

import datetime
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

#: The no-data value of FORCE's ``int16`` bricks (``_FORCE_NO_DATA_``).
NODATA = -9999
#: The scale of the TOA reflectance and of the brightness temperature (``convert_level1``).
TOA_SCALE = 10000.0
BT_SCALE = 100.0

# The bands in FORCE's order: (name in FORCE, band of the product). The thermal band is the last one.
_OLI = (("ULTRABLUE", "1"), ("BLUE", "2"), ("GREEN", "3"), ("RED", "4"), ("NIR", "5"), ("CIRRUS", "9"), ("SWIR1", "6"),
        ("SWIR2", "7"), ("TEMP", "10"))
_TM = (("BLUE", "1"), ("GREEN", "2"), ("RED", "3"), ("NIR", "4"), ("SWIR1", "5"), ("SWIR2", "7"), ("TEMP", "6"))
#: ``K1`` and ``K2`` of the thermal band when the MTL has none (``meta-ll.c``), by spacecraft number.
_K_DEFAULT = {7: (666.09, 1282.71), 5: (607.76, 1260.56), 4: (671.62, 1284.30)}
_FLT_MIN = float(np.finfo(np.float32).tiny)


def parse_mtl(text: str) -> List[Tuple[str, str]]:
    """The ``KEY = VALUE`` lines of an ``MTL.txt`` in order, the quotes removed (``GROUP``, ``END_GROUP`` and ``END`` skipped)."""
    out = []
    for line in text.splitlines():
        if "=" not in line:
            continue
        key, value = (s.strip() for s in line.split("=", 1))
        if key in ("GROUP", "END_GROUP"):
            continue
        out.append((key, value.strip().strip('"').strip()))
    return out


def _f32(value: str) -> np.float32:
    return np.float32(float(value))


def _tier(pairs: List[Tuple[str, str]]) -> int:
    """The tier as ``meta-ll.c`` has it: 1 for L1T/L1TP in ``DATA_TYPE`` or ``PRODUCT_TYPE``, else 2; ``COLLECTION_CATEGORY``
    ``T2`` makes it 2 and ``RT`` 3. Taken from the whole file, not in the order of the lines (FORCE lets the later line win)."""
    tier = None
    category = 1
    for key, value in pairs:
        if key in ("DATA_TYPE", "PRODUCT_TYPE", "PROCESSING_LEVEL") and tier is None:
            tier = 1 if "L1T" in value else 2
        elif key == "COLLECTION_CATEGORY":
            category = 3 if "RT" in value else 2 if "T2" in value else 1
    return max(tier or 1, category)


def describe_mtl(text: str) -> Dict[str, Any]:
    """The descriptor of a scene from the text of its ``MTL.txt``: ``product``, ``spacecraft``, ``sensor`` (FORCE's, ``"LND08"``),
    ``datetime`` (UTC), ``doy``, ``wrs``, ``path``, ``row``, ``tier``, ``category``, ``correction``, ``sun_elevation``,
    ``sun_azimuth``, ``dtype_bits``, ``saturation``, the grid (``nrows``, ``ncols``, ``resolution``, ``transform``, ``epsg``)
    and ``bands``: a list, in the order of FORCE, of dicts with ``name``, ``band``, ``file``, ``lmax``, ``lmin``, ``qmax``,
    ``qmin``, ``rmul``, ``radd`` (reflective) and ``k1``, ``k2`` (thermal). ``epsg`` is the northern UTM zone (326xx) in both
    hemispheres, as USGS distributes Landsat (in the south ``y`` is negative); None for another projection. ``LandsatL1``
    replaces it by the CRS of the band files."""
    pairs = parse_mtl(text)
    first: Dict[str, str] = {}
    for k, v in pairs:
        first.setdefault(k, v)

    def need(key: str) -> str:
        if key not in first:
            raise ValueError(f"MTL: no {key}")
        return first[key]

    craft = need("SPACECRAFT_ID")
    m = re.search(r"(\d+)\s*$", craft)
    lid = int(m.group(1)) if m else 0
    if lid not in (4, 5, 7, 8, 9):
        raise ValueError(f"MTL: SPACECRAFT_ID {craft!r} is not Landsat 4, 5, 7, 8 or 9 (the MSS sensors are not read)")
    oli = lid >= 8
    layout = _OLI if oli else _TM
    bands = []
    for name, ob in layout:
        suffix = "_VCID_1" if (lid == 7 and ob == "6") else ""
        thermal = name == "TEMP"
        b: Dict[str, Any] = dict(name=name, band=ob, thermal=thermal, file=first.get(f"FILE_NAME_BAND_{ob}{suffix}"))
        for tag, field in (("RADIANCE_MAXIMUM", "lmax"), ("RADIANCE_MINIMUM", "lmin"), ("QUANTIZE_CAL_MAX", "qmax"),
                           ("QUANTIZE_CAL_MIN", "qmin")):
            value = first.get(f"{tag}_BAND_{ob}{suffix}")
            b[field] = _f32(value) if value is not None else None
        if thermal:
            for tag, field in (("K1_CONSTANT", "k1"), ("K2_CONSTANT", "k2")):
                value = first.get(f"{tag}_BAND_{ob}{suffix}")
                b[field] = _f32(value) if value is not None else None
            if b["k1"] is None and lid in _K_DEFAULT:
                b["k1"] = np.float32(_K_DEFAULT[lid][0])
            if b["k2"] is None and lid in _K_DEFAULT:
                b["k2"] = np.float32(_K_DEFAULT[lid][1])
        else:
            for tag, field in (("REFLECTANCE_MULT", "rmul"), ("REFLECTANCE_ADD", "radd")):
                value = first.get(f"{tag}_BAND_{ob}{suffix}")
                b[field] = _f32(value) if value is not None else None
        bands.append(b)
    for b in bands:
        missing = [k for k in ("file", "lmax", "lmin", "qmax", "qmin") + (("k1", "k2") if b["thermal"] else ("rmul", "radd"))
                   if b.get(k) is None]
        if missing:
            hint = (" (a Collection 2 MTL has REFLECTANCE_MULT_BAND_n; the pre-collection DN to reflectance route with the "
                    "solar irradiance table is not ported)") if {"rmul", "radd"} & set(missing) else ""
            raise ValueError(f"MTL: band {b['band']} ({b['name']}) has no {', '.join(missing)}{hint}")

    date = need("DATE_ACQUIRED") if "DATE_ACQUIRED" in first else need("ACQUISITION_DATE")
    clock = first.get("SCENE_CENTER_TIME") or first.get("SCENE_CENTER_SCAN_TIME") or "00:00:00"
    t = re.match(r"^(\d{1,2}):(\d{2}):(\d{2})(\.\d+)?", clock)
    if not t:
        raise ValueError(f"MTL: cannot read the time {clock!r}")
    when = datetime.datetime.strptime(date, "%Y-%m-%d").replace(
        hour=int(t.group(1)), minute=int(t.group(2)), second=int(t.group(3)),
        microsecond=int(round(float(t.group(4) or 0.0) * 1e6)), tzinfo=datetime.timezone.utc)
    path, row = int(need("WRS_PATH")), int(first.get("WRS_ROW") or need("STARTING_ROW"))
    res = float(first.get("GRID_CELL_SIZE_REFLECTIVE") or need("GRID_CELL_SIZE_REF"))
    ncols = int(first.get("REFLECTIVE_SAMPLES") or need("PRODUCT_SAMPLES_REF"))
    nrows = int(first.get("REFLECTIVE_LINES") or need("PRODUCT_LINES_REF"))
    ulx = float(first.get("CORNER_UL_PROJECTION_X_PRODUCT") or need("PRODUCT_UL_CORNER_MAPX"))
    uly = float(first.get("CORNER_UL_PROJECTION_Y_PRODUCT") or need("PRODUCT_UL_CORNER_MAPY"))
    # the corner of the MTL is the centre of the first pixel: FORCE moves it by 15 m (``set_brick_ulx``, ``set_brick_uly``)
    transform = (res, 0.0, ulx - 15.0, 0.0, -res, uly + 15.0)
    epsg = None
    if first.get("MAP_PROJECTION", "").upper() == "UTM" and "UTM_ZONE" in first:
        epsg = 32600 + int(first["UTM_ZONE"])
    correction = first.get("DATA_TYPE") or first.get("PROCESSING_LEVEL") or first.get("PRODUCT_TYPE")
    category = first.get("COLLECTION_CATEGORY")
    return dict(
        product=first.get("LANDSAT_PRODUCT_ID") or first.get("LANDSAT_SCENE_ID"), spacecraft=craft,
        sensor=f"LND{lid:02d}", datetime=when, doy=when.timetuple().tm_yday, wrs=f"{path:03d}{row:03d}", path=path, row=row,
        tier=_tier(pairs), category=category, correction=correction,
        sun_elevation=float(first["SUN_ELEVATION"]) if "SUN_ELEVATION" in first else None,
        sun_azimuth=float(first["SUN_AZIMUTH"]) if "SUN_AZIMUTH" in first else None,
        dtype_bits=16 if oli else 8, saturation=65535 if oli else 255,
        nrows=nrows, ncols=ncols, resolution=res, transform=transform, epsg=epsg, bands=bands)


# --- DN to TOA reflectance and brightness temperature -----------------------------------------------------------------


def bounds(dn: np.ndarray, desc: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """The no-data and the saturation masks of the DNs ``(nbands, nrows, ncols)`` in the order of ``desc["bands"]``, as
    ``bounds_level1`` has them: a DN of 0 in any band but the cirrus is no data; a DN at the saturation value in a band but the
    thermal is saturated; the first band that tells decides, as FORCE's loop breaks there. Raises ``ValueError`` for a
    thermal band that has no valid value (FORCE's "zero-filled temperature")."""
    off = np.zeros(dn.shape[1:], dtype=bool)
    sat = np.zeros(dn.shape[1:], dtype=bool)
    alive = np.ones(dn.shape[1:], dtype=bool)
    thermal_valid = 0
    for i, b in enumerate(desc["bands"]):
        d = dn[i]
        void = alive & (d == 0) & (b["name"] != "CIRRUS")
        saturated = alive & ~void & (d >= desc["saturation"]) & (not b["thermal"])
        off |= void
        sat |= saturated
        alive &= ~(void | saturated)
        if b["thermal"]:
            thermal_valid = int(alive.sum())
    if any(b["thermal"] for b in desc["bands"]) and thermal_valid == 0:
        raise ValueError("zero-filled temperature: the thermal band has no valid value")
    return off, sat


def dn_to_toa(dn: np.ndarray, desc: Dict[str, Any], cos_zenith: Any = None) -> Tuple[np.ndarray, np.ndarray]:
    """The DNs ``(nbands, nrows, ncols)`` (the bands of ``desc["bands"]``) as ``convert_level1`` of FORCE converts them.

    A reflective band is ``(REFLECTANCE_ADD + REFLECTANCE_MULT * DN) / cos(sun zenith)`` times 10000, an ``int16`` cut off
    towards zero. A pixel with a result under the smallest ``float32`` is no data (-9999) in that band and the following ones
    (and in the mask), but the cirrus band takes 0. The thermal band is the radiance ``(LMAX - LMIN) / (QMAX - QMIN) *
    (DN - QMIN) + LMIN`` as the brightness temperature ``K2 / ln(K1 / L + 1)`` in kelvin times 100, at most 32767. All is
    ``float32`` as in FORCE. ``cos_zenith`` is the cosine of the sun zenith, a number or an array that broadcasts to a band;
    the default is the sine of the ``SUN_ELEVATION`` of the MTL, one value for the scene (FORCE computes it for each cell of
    its atmospheric grid from the position and the time; the MTL has the value of the scene centre).

    Returns ``(toa, off)``: ``int16`` ``(nbands, nrows, ncols)`` and the ``bool`` mask of the pixels that are no data."""
    dn = np.asarray(dn)
    if dn.ndim != 3 or dn.shape[0] != len(desc["bands"]):
        raise ValueError(f"dn must be ({len(desc['bands'])}, nrows, ncols), got {dn.shape}")
    if cos_zenith is None:
        if desc.get("sun_elevation") is None:
            raise ValueError("the MTL has no SUN_ELEVATION: give cos_zenith")
        cos_zenith = math.sin(math.radians(desc["sun_elevation"]))
    cz = np.asarray(cos_zenith, dtype=np.float32)
    off, _ = bounds(dn, desc)
    off = off.copy()
    out = np.empty(dn.shape, dtype=np.int16)
    scale = np.float32(TOA_SCALE)
    with np.errstate(all="ignore"):
        for i, b in enumerate(desc["bands"]):
            d = dn[i].astype(np.float32)
            if b["thermal"]:
                a = np.float32((b["lmax"] - b["lmin"]) / (b["qmax"] - b["qmin"]))
                rad = a * (d - b["qmin"]) + b["lmin"]
                ratio = (b["k1"] / rad + np.float32(1.0)).astype(np.float32)
                tmp = (float(b["k2"]) / np.log(ratio.astype(np.float64)) * BT_SCALE).astype(np.float32)
                value = np.where(tmp < 32767, np.trunc(np.clip(tmp, -32768, 32767)), 32767).astype(np.int16)
                out[i] = np.where(off, np.int16(NODATA), value)
            else:
                tmp = ((b["radd"] + b["rmul"] * d) / cz).astype(np.float32)
                tiny = ~(tmp >= np.float32(_FLT_MIN))
                value = np.trunc(np.clip(tmp * scale, -32768, 32767)).astype(np.int16)
                cirrus = b["name"] == "CIRRUS"
                value = np.where(tiny, np.int16(0 if cirrus else NODATA), value)
                out[i] = np.where(off, np.int16(NODATA), value)
                if not cirrus:
                    off |= tiny & ~off
    return out, off


class LandsatL1:
    """The files of a Landsat Collection 2 Level 1 folder that FORCE reads, the scene descriptor ``desc`` and ``crs``, the CRS
    of the band files (the one FORCE takes; ``desc["epsg"]`` is its EPSG code, None if it has none). The band files must
    have the size and the transform the MTL gives, and one CRS."""

    def __init__(self, folder: Any):
        self.path = Path(folder)
        if not self.path.is_dir():
            raise ValueError(f"{folder}: not a directory")
        mtl = sorted(p for p in self.path.iterdir() if p.is_file() and "MTL" in p.name and p.suffix.lower() == ".txt")
        if not mtl:
            raise ValueError(f"{folder}: no *MTL*.txt (the MTL of a Landsat Level 1 product)")
        self.mtl = mtl[0]
        self.desc = describe_mtl(self.mtl.read_text(encoding="utf-8", errors="replace"))
        self.bands = []
        for b in self.desc["bands"]:
            f = self.path / b["file"]
            if not f.is_file():
                raise ValueError(f"{folder}: no band file {b['file']} (band {b['band']}, {b['name']})")
            self.bands.append(f)
        self.crs = self._check_grid()
        self.desc["epsg"] = self.crs.to_epsg()

    def _check_grid(self) -> Any:
        """The CRS of the band files, after checking them against the grid of the MTL (the headers only)."""
        import rasterio

        d = self.desc
        shape, want = (d["nrows"], d["ncols"]), d["transform"]
        crs = None
        for f in self.bands:
            with rasterio.open(f) as src:
                got, t, c = src.shape, tuple(src.transform)[:6], src.crs
            if got != shape:
                raise ValueError(f"{self.path}: {f.name} has {got[0]} x {got[1]} pixels, the MTL says {shape[0]} x {shape[1]}")
            if any(abs(a - b) > 0.01 for a, b in zip(t, want)):
                raise ValueError(f"{self.path}: the transform of {f.name} is {t}, the MTL gives {want}")
            if c is None:
                raise ValueError(f"{self.path}: {f.name} has no CRS")
            if crs is not None and c != crs:
                raise ValueError(f"{self.path}: the band files have different CRS ({crs} and {c} in {f.name})")
            crs = c
        return crs

    @property
    def tier(self) -> int:
        """The tier of the product (1, 2 or 3), what FORCE's ``TIER`` compares with."""
        return self.desc["tier"]

    def read_dn(self) -> np.ndarray:
        """The DNs as ``uint16`` ``(nbands, nrows, ncols)`` in the order of FORCE (``desc["bands"]``)."""
        import rasterio

        arrays = []
        for f in self.bands:
            with rasterio.open(f) as d:
                arrays.append(d.read(1).astype(np.uint16))
        shapes = {a.shape for a in arrays}
        if len(shapes) != 1:
            raise ValueError(f"{self.path}: the band files have different sizes: {sorted(shapes)}")
        return np.stack(arrays)

    def to_toa(self, dn: Optional[np.ndarray] = None, cos_zenith: Any = None) -> Tuple[np.ndarray, np.ndarray]:
        """``dn_to_toa`` of the scene (``dn`` default: ``read_dn()``): ``(int16 TOA x 10000 and BT x 100, no-data mask)``."""
        return dn_to_toa(self.read_dn() if dn is None else dn, self.desc, cos_zenith)


def read_landsat_l1(folder: Any, *, max_tier: Optional[int] = None) -> LandsatL1:
    """Read a Landsat Collection 2 Level 1 folder (what ``download_landsat_l1`` writes, or a USGS package).

    ``folder`` holds the ``*_MTL.txt`` and the band files named in it. The ``MTL.txt`` gives the descriptor ``.desc``: sensor
    (FORCE's ``"LND08"``), date and time, sun, WRS-2 path and row, tier, the grid and, band by band in the order of FORCE, the
    file, the calibration (radiance limits, reflectance multiplier and offset, ``K1`` and ``K2``). ``.read_dn()`` reads the DNs and
    ``.to_toa()`` gives the TOA reflectance times 10000 and the brightness temperature in kelvin times 100 as ``int16``, as FORCE.
    ``max_tier`` is FORCE's ``TIER``: a product with a higher tier raises ``ValueError`` (``"Unacceptable tier"`` in FORCE).
    """
    scene = LandsatL1(folder)
    if max_tier is not None:
        if int(max_tier) not in (1, 2, 3):
            raise ValueError("max_tier must be 1, 2 or 3")
        if scene.tier > int(max_tier):
            raise ValueError(f"{folder}: the tier of the product is {scene.tier}, above max_tier={max_tier} "
                             "(1 is L1TP in T1, 2 also T2, 3 also RT)")
    return scene
