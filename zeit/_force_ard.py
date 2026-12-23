"""``zeit.load_force_ard``: FORCE's Level 2 ARD datacube as one lazy ``(time, band, y, x)`` cube.

The layout, the file search and the filters are those of FORCE 3.11.00 (David Frantz, GPL-3.0-or-later,
https://github.com/davidfrantz/force): ``datacube-definition.prj`` (``write_datacube_def`` and
``read_datacube_def`` of ``cube-cl.c``), the tile allow-list (``tile_readlist`` of ``tile-cl.c``), the file listing
(``list_ard`` of ``read-ard-hl.c``), the temporal window (``param-hl.c``) and the bands of each sensor
(``misc/runtime-data/sensors.json``). The products of the files (``PRODUCT_TYPE_MAIN``, ``PRODUCT_TYPE_QUALITY``)
are ``BOA`` and ``QAI`` for the optical sensors and, for Sentinel-1 and the other radar sensors, ``SIG`` with no quality
file (``NULL``: an observation is dropped where any band read is no data, ``read-ard-hl.c``).

Copyright (C) 2013-2022 David Frantz, FORCE, GPL-3.0-or-later (https://github.com/davidfrantz/force).
"""

import os
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xarray as xr

# sensors.json of FORCE 3.11.00: the key, the "name" the files carry, and the band names in
# the order of the file's bands. The lower-case keys are the 4-band (10 m) Sentinel-2 definitions, whose files are
# named SEN2A and so on too. tests/test_force_ard.py compares this table with the JSON when FORCE's source is there.
_LANDSAT = ("BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2")
_MODIS = ("BLUE", "GREEN", "RED", "NIR", "SWIR0", "SWIR1", "SWIR2")
_SEN2 = ("BLUE", "GREEN", "RED", "REDEDGE1", "REDEDGE2", "REDEDGE3", "BROADNIR", "NIR", "SWIR1", "SWIR2")
_SEN2_10M = ("BLUE", "GREEN", "RED", "BROADNIR")
_S1 = ("VV", "VH", "HH", "HV")
# the radar sensors: no band in common with the optical ones; their default products are SIG and no quality file
FORCE_RADAR: Tuple[str, ...] = ("S1AIA", "S1AID", "S1BIA", "S1BID", "S1CIA", "S1CID", "VVVHP", "FULLP")
FORCE_SENSORS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    **{k: (k, _LANDSAT) for k in ("LND04", "LND05", "LND07", "LND08", "LND09", "LNDLG")},
    **{k: (k, _MODIS) for k in ("MOD01", "MOD02", "MODIS")},
    "RGB": ("R-G-B", ("BLUE", "GREEN", "RED")),
    **{k: (k, _SEN2) for k in ("SEN2A", "SEN2B", "SEN2C", "SEN2D", "SEN2L")},
    **{k.lower(): (k, _SEN2_10M) for k in ("SEN2A", "SEN2B", "SEN2C", "SEN2D", "SEN2L")},
    **{k: (k, ("VV", "VH") if k == "VVVHP" else _S1) for k in FORCE_RADAR},
}

_NODATA = -9999
_QAI_NODATA = 1                      # the QAI of a missing observation: bit 0, no data
_TILE_RE = re.compile(r"^X(\d{4})_Y(\d{4})$")
_EXTENSIONS = (".dat", ".bsq", ".bil", ".tif", ".vrt")      # list_ard, read-ard-hl.c
_DEFINITION = "datacube-definition.prj"
_DEFINITION_TAGS = ("PROJECTION", "ORIGIN_GEO_X", "ORIGIN_GEO_Y", "ORIGIN_MAP_X", "ORIGIN_MAP_Y",
                    "TILE_SIZE_X", "TILE_SIZE_Y")
_CUM = np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334])


class NoObservationsError(ValueError):
    """The selected tiles, sensors and dates have no BOA/QAI (or other product) file (FORCE: ``FAIL_IF_EMPTY`` decides
    whether it is an error)."""


def read_datacube_definition(root: Any) -> Dict[str, Any]:
    """The grid of a FORCE datacube, from ``<root>/datacube-definition.prj`` (``read_datacube_def``, ``cube-cl.c``).

    The file has seven ``TAG = value`` lines: ``PROJECTION`` (WKT, the rest of the line), ``ORIGIN_GEO_X`` and
    ``ORIGIN_GEO_Y`` (the geographic position of the origin), ``ORIGIN_MAP_X`` and ``ORIGIN_MAP_Y`` (the upper left
    corner of tile X0000_Y0000 in the projection) and ``TILE_SIZE_X`` and ``TILE_SIZE_Y`` (the size of a tile, in
    projection units). Any other tag, or a missing one, is an error, as in FORCE.
    """
    path = Path(root) / _DEFINITION
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: {root} is not a FORCE datacube (no {_DEFINITION})")
    values: Dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip() if line.lstrip().startswith("PROJECTION") else line.split("#", 1)[0].strip()
        if not line:
            continue
        tag, _, value = line.partition("=")
        tag = tag.strip()
        if tag not in _DEFINITION_TAGS:
            raise ValueError(f"unknown tag in {path}: {tag!r}")
        values[tag] = value.strip()
    missing = [t for t in _DEFINITION_TAGS if t not in values]
    if missing:
        raise ValueError(f"incomplete datacube definition {path}: missing {', '.join(missing)}")
    return {
        "wkt": values["PROJECTION"],
        "origin_geo": (float(values["ORIGIN_GEO_X"]), float(values["ORIGIN_GEO_Y"])),
        "origin_map": (float(values["ORIGIN_MAP_X"]), float(values["ORIGIN_MAP_Y"])),
        "tile_size": (float(values["TILE_SIZE_X"]), float(values["TILE_SIZE_Y"])),
    }


def _tile_id(name: str) -> Tuple[int, int]:
    m = _TILE_RE.match(str(name).strip())
    if not m:
        raise ValueError(f"a tile is named like 'X0069_Y0042', got {name!r}")
    return int(m.group(1)), int(m.group(2))


def _read_til(path: Path) -> List[Tuple[int, int]]:
    """A tile allow-list as ``tile_readlist`` (``tile-cl.c``) reads it: the first line is the number of tiles, then one
    tile ``X0069_Y0042`` per line (characters 2-5 and 8-11)."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    try:
        k = int(lines[0].strip())
    except (IndexError, ValueError):
        k = 0
    if k <= 0:
        raise ValueError(f"{path}: the first line of a tile list is the number of tiles")
    body = [ln for ln in lines[1:] if ln.strip()]
    if len(body) < k:
        raise ValueError(f"{path}: {k} tiles announced, {len(body)} found")
    return [_tile_id(ln.strip()[:11]) for ln in body[:k]]


def _tile_list(root: Path, tiles: Any, x_tiles: Any, y_tiles: Any) -> List[Tuple[int, int]]:
    """The allow-list and the ranges of FORCE (``FILE_TILE``, ``X_TILE_RANGE``, ``Y_TILE_RANGE``) as the tiles of the
    root that pass both, row by row (y, then x), as ``tile_active`` loops."""
    if isinstance(tiles, tuple) and len(tiles) == 2 and all(isinstance(r, (tuple, list)) and len(r) == 2 for r in tiles):
        if x_tiles is not None or y_tiles is not None:
            raise ValueError("tiles= is a pair of ranges already: do not pass x_tiles= or y_tiles= as well")
        x_tiles, y_tiles = tiles
        tiles = None
    allow: Optional[List[Tuple[int, int]]] = None
    if tiles is not None:
        if isinstance(tiles, (str, os.PathLike)) and not _TILE_RE.match(str(tiles).strip()):
            p = Path(tiles)
            if not p.is_file():
                raise FileNotFoundError(f"tile list {tiles} not found")
            allow = _read_til(p)
        elif isinstance(tiles, (str, os.PathLike)):
            allow = [_tile_id(str(tiles))]
        else:
            allow = [_tile_id(t) for t in tiles]
    present = sorted(_tile_id(d.name) for d in os.scandir(root) if d.is_dir() and _TILE_RE.match(d.name))
    out = []
    for tx, ty in sorted(present, key=lambda t: (t[1], t[0])):
        if allow is not None and (tx, ty) not in allow:
            continue
        if x_tiles is not None and not (x_tiles[0] <= tx <= x_tiles[1]):
            continue
        if y_tiles is not None and not (y_tiles[0] <= ty <= y_tiles[1]):
            continue
        out.append((tx, ty))
    if allow is not None:
        missing = [t for t in allow if t not in present and (x_tiles is None or x_tiles[0] <= t[0] <= x_tiles[1])
                   and (y_tiles is None or y_tiles[0] <= t[1] <= y_tiles[1])]
        if missing:
            warnings.warn("tiles without a folder in the datacube: "
                          + ", ".join(f"X{x:04d}_Y{y:04d}" for x, y in missing), stacklevel=3)
    return out


def _force_doy(year: int, month: int, day: int) -> int:
    """FORCE's day of year: no leap days (29 February and 1 March are day 60, 31 December is day 365)."""
    return int(_CUM[month - 1]) + day


def _date_of(name: str) -> Tuple[int, int, int]:
    """The date a file name starts with (``date_from_string``, ``date-cl.c``: the first token, 8 digits)."""
    token = re.split(r"[ ,;\-_.]", name, maxsplit=1)[0]
    if len(token) != 8 or not token.isdigit():
        raise ValueError(name)
    y, m, d = int(token[:4]), int(token[4:6]), int(token[6:])
    if not (1900 <= y <= 2100 and 1 <= m <= 12 and 1 <= d <= 31):
        raise ValueError(name)
    return y, m, d


def _doy_window(doy: Optional[Sequence[int]]) -> Optional[np.ndarray]:
    """``DOY_RANGE`` of ``param-hl.c``: the days from the first to the last, and when the first is not less than the
    last, from 1 to the last and from the first to 365 (so a range across the new year, and, as in FORCE, a range
    of one day that is every day). Only used when both are positive."""
    if doy is None:
        return None
    lo, hi = (int(v) for v in doy)
    if lo <= 0 or hi <= 0:
        return None
    days = np.zeros(366, dtype=bool)
    if lo < hi:
        days[lo:hi + 1] = True
    else:
        days[1:hi + 1] = True
        days[lo:366] = True
    return days


def _list_tile(root: Path, tx: int, ty: int, tokens: Dict[str, str], ce_range: Tuple[int, int],
               doys: Optional[np.ndarray], lnd07_after: Optional[int], product: str,
               quality: Optional[str]) -> Dict[Tuple[str, str], Tuple[str, Optional[str]]]:
    """``list_ard`` for one tile: ``{(date, sensor): (product path, quality path)}`` of the files that pass the filters
    (the quality path is None without a quality product)."""
    folder = root / f"X{tx:04d}_Y{ty:04d}"
    found: Dict[Tuple[str, str], Tuple[str, Optional[str]]] = {}
    for entry in sorted(os.scandir(folder), key=lambda e: e.name):
        name = entry.name
        if os.path.splitext(name)[1] not in _EXTENSIONS or product not in name:
            continue
        sensor = next((s for s in tokens if s in name), None)
        if sensor is None:
            continue
        try:
            y, m, d = _date_of(name)
        except ValueError:
            warnings.warn(f"{entry.path}: no date in the first 8 characters of the name; skipped", stacklevel=4)
            continue
        doy = _force_doy(y, m, d)
        ce = y * 365 + doy
        if ce < ce_range[0] or ce > ce_range[1]:
            continue
        if doys is not None and not doys[doy]:
            continue
        if "LND07" in name and lnd07_after is not None and ce > lnd07_after:
            continue
        qai = None if quality is None else os.path.join(folder, name.replace(product, quality))
        if qai is not None and not os.path.exists(qai):
            raise FileNotFoundError(f"{qai}: the {quality} of {entry.path} (FORCE reads it next to the {product}, "
                                    f"replacing {product} by {quality} in the name)")
        found[(f"{y:04d}{m:02d}{d:02d}", tokens[sensor])] = (entry.path, qai)
    return found


def _ce_of(value: Any, name: str) -> int:
    ts = pd.Timestamp(value)
    return int(ts.year) * 365 + _force_doy(int(ts.year), int(ts.month), int(ts.day))


def _int16_nodata(src: Any, band: int) -> int:
    """The no data value of a band of the files FORCE takes it from: FORCE reads 16-bit integers and stops without one."""
    if np.issubdtype(np.dtype(src.dtypes[band - 1]), np.floating):
        raise ValueError(f"{src.name}: {src.dtypes[band - 1]} values; FORCE's ARD is 16-bit integers")
    value = src.nodatavals[band - 1]
    if value is None:
        raise ValueError(f"{src.name}: band {band} has no no data value (FORCE stops too)")
    return int(value)


class _TiffBlocks:
    """A lazy view of the bands of a GeoTIFF ``(band, y, x)``, for ``dask.array.from_array``: reads the window of a
    chunk when asked (the file is opened for each read, so no handle stays open in the graph)."""

    ndim = 3

    def __init__(self, path: str, indexes: Sequence[int], shape: Tuple[int, int, int], dtype: str = "int16",
                 file_nodata: bool = False):
        self.file_nodata = file_nodata                  # True: the file's no data value becomes _NODATA
        self.path = path
        self.indexes = [int(i) for i in indexes]        # 1-based band numbers of the file
        self.shape = shape
        self.dtype = np.dtype(dtype)

    def __getitem__(self, key):
        import rasterio
        from rasterio.windows import Window

        kb, ky, kx = key
        single = isinstance(kb, (int, np.integer))      # dask fuses a later [0] into the read
        bands = [self.indexes[kb]] if single else self.indexes[kb]
        y0, y1, _ = ky.indices(self.shape[1])
        x0, x1, _ = kx.indices(self.shape[2])
        with rasterio.open(self.path) as src:
            if src.height != self.shape[1] or src.width != self.shape[2]:
                raise ValueError(f"{self.path}: {src.width} x {src.height} pixels, the datacube's tiles have "
                                 f"{self.shape[2]} x {self.shape[1]}")
            if max(bands) > src.count:
                raise ValueError(f"{self.path}: {src.count} bands, FORCE's table of this sensor needs band {max(bands)}")
            nodata = [_int16_nodata(src, b) for b in bands] if self.file_nodata else None
            out = src.read(bands, window=Window(x0, y0, x1 - x0, y1 - y0))
        out = out.astype(self.dtype, copy=False)
        if nodata is not None:
            for k, value in enumerate(nodata):
                if value != _NODATA:
                    out[k][out[k] == value] = _NODATA
        return out[0] if single else out


def load_force_ard(root: Any, *, tiles: Any = None, x_tiles: Optional[Sequence[int]] = None,
                   y_tiles: Optional[Sequence[int]] = None, sensors: Optional[Sequence[str]] = None,
                   start: Any = None, end: Any = None, doy: Optional[Sequence[int]] = None,
                   bands: Optional[Sequence[str]] = None, flags: Any = None, above_noise: float = 0.0,
                   below_noise: float = 0.0, noise_band: Optional[str] = None, mosaic: bool = True,
                   chunks: Any = "auto", ignore_landsat7_after: Any = None, product: Optional[str] = None,
                   quality: Optional[str] = None):
    """FORCE's Level 2 ARD datacube, read as the higher-level modules read it, as one lazy ``(time, band, y, x)`` cube.

    ``root`` is the datacube FORCE's ``force-level2`` (or Zeit's ``zeit.level2``) writes: ``datacube-definition.prj``
    and one folder ``X0069_Y0042`` per tile with ``<YYYYMMDD>_LEVEL2_<SENSOR>_BOA.tif`` and, next to each,
    ``..._QAI.tif``. The grid is read from the definition (not assumed), the files are found as ``list_ard`` of
    ``read-ard-hl.c`` finds them (by name: the extension is ``.tif``, ``.vrt``, ``.dat``, ``.bsq`` or ``.bil``, the
    name contains ``BOA`` and the sensor, and starts with the date; the QAI is the same name with ``QAI``), and the
    parameters are the ones of a FORCE higher-level ``.prm`` (see the table in the force_tsa tutorial).

    **Radar** (Sentinel-1 as ``S1AIA`` ... ``S1CID``, ``VVVHP``, ``FULLP``): the files are ``..._SIG.tif`` (16-bit
    integers, bands VV and VH) with no QAI. An observation is dropped where any band read is the no data value of the
    file (with ``bands=["VV"]`` a no data in VH alone does not drop VV; with both bands, it does), as FORCE does. The
    values are those of the file, in float32 with NaN: **they are not reflectance times 10000**, FORCE does not define
    the scale of the radar ARD, and the cube has no ``attrs["scale"]``. If your files hold dB times 100, ``cube / 100``
    is dB (``zeit.from_db`` gives linear power). Radar and optical sensors have no band in common and are not read
    together.

    An optical cube is reflectance times 10000 (FORCE's int16 scale) in float32, NaN where the observation is not usable:
    where the QAI says so (``flags``), where the noise filter says so (``above_noise``, ``below_noise``) and where
    the BOA is no data (-9999). **The order is FORCE's**: the BOA is read raw, ``zeit.qa_mask(qai, "force",
    flags=flags)`` makes the mask, ``zeit.screen_noise`` runs on the raw band (it restores observations the QAI
    masked, so the value under the mask must reach it) and only then NaN goes where the final mask says. The result
    is lazy: nothing is read until it is computed (``chunks=None`` reads it now, and puts the counts of the filter in
    ``attrs``).

    Parameters
    ----------
    root
        The datacube folder.
    tiles
        Which tiles (``FILE_TILE``): ``None`` for all the tiles of the folder, a list of ``["X0069_Y0042", ...]``, a
        single ``"X0069_Y0042"``, the path of a tile list (FORCE's ``.til``: the number of tiles on the first line, a
        tile per line), or the ranges as a pair ``((x0, x1), (y0, y1))`` (``X_TILE_RANGE`` and ``Y_TILE_RANGE``).
    x_tiles, y_tiles
        ``X_TILE_RANGE`` and ``Y_TILE_RANGE``: ``(first, last)`` tile numbers, both included. With a list or a file
        of tiles as well, the tiles must pass both, as in FORCE.
    sensors
        ``SENSORS``: names as in FORCE's ``sensors.json`` (``"LND04"`` to ``"LND09"``, ``"LNDLG"``, ``"MOD01"``,
        ``"MOD02"``, ``"MODIS"``, ``"RGB"``, ``"SEN2A"`` to ``"SEN2D"``, ``"SEN2L"``; the lower-case ``"sen2a"`` and
        so on are the 4-band 10 m definition of Sentinel-2) and the radar ones above. ``None``: every optical sensor
        found in the files and, if there is none, every radar sensor (a datacube with both gives the optical ones:
        name the radar sensors to read them). With sensors of different bands the cube has the bands they all have,
        in the order of the first one (``get_band_intersection``, ``sensor-hl.c``).
    start, end
        ``DATE_RANGE``: the first and the last date (anything ``pandas.Timestamp`` reads), both included. They
        are compared on FORCE's calendar of 365-day years (29 February is day 60 as 1 March is).
    doy
        ``DOY_RANGE``: ``(first, last)`` day of the year (1-365 of FORCE's calendar, see above). If the first is
        less than the last, the days between; otherwise (a range over the new year) the days from the first to 365
        and from 1 to the last. As in FORCE, a range of one day (``first == last``) is every day.
    bands
        The bands to read, by FORCE's names (``"BLUE"``, ``"GREEN"``, ``"RED"``, ``"REDEDGE1"`` ..., ``"BROADNIR"``,
        ``"NIR"``, ``"SWIR1"``, ``"SWIR2"``; radar: ``"VV"``, ``"VH"``, ``"HH"``, ``"HV"``): ``None`` for all the
        bands of the sensors (radar: those the files have). They come in FORCE's order, the one of the sensor's file,
        whatever the order of ``bands``.
    flags
        ``SCREEN_QAI``: the flags of the QAI that mask, as in ``zeit.qa_mask(..., "force", flags=)`` (``None``: the
        default of FORCE).
    above_noise, below_noise
        ``ABOVE_NOISE`` and ``BELOW_NOISE`` (``zeit.screen_noise``): 0 and 0 is off.
    noise_band
        The band the filter reads. By default **the one of the shortest wavelength among the bands read** (the
        first in FORCE's order), as FORCE does: it reads band 0 of the bands its indices need
        (``remove_unused_bands``), so it is blue only with ``bands=None`` or when blue is among them. To reproduce
        a ``.prm`` with ``INDEX = NDVI`` pass ``bands=["RED", "NIR"]`` (the filter reads RED) or ``noise_band="RED"``.
        A band that is not in ``bands`` is read for the filter and dropped from the cube.
    mosaic
        ``True``: one cube on the common grid of the tiles (they are on the same grid: nothing is resampled; a
        tile or a date a tile lacks is NaN). ``False``: a dict ``{"X0069_Y0042": cube}`` with each tile's own
        observations.
    chunks
        ``"auto"`` (256 x 256 pixels, a few dozen dates a chunk), a dict of ``time``, ``band``, ``y``, ``x`` sizes,
        or ``None`` to read it all now.
    ignore_landsat7_after
        ``DATE_IGNORE_LANDSAT_7``: the Landsat 7 files after this date are ignored.
    product
        ``PRODUCT_TYPE_MAIN``: the files whose names contain it (``None``: ``"BOA"``, or ``"SIG"`` for radar;
        e.g. ``"TOA"`` or ``"BAP"``).
    quality
        ``PRODUCT_TYPE_QUALITY``: the quality file is the same name with this instead of ``product``; band 1 is read
        as the QAI (``None``: ``"QAI"``, or none for radar; e.g. ``"INF"``). ``"NULL"``: no quality file, only the
        no data of the files (read from them), where any band read has it.

    Returns
    -------
    xarray.DataArray or dict
        ``(time, band, y, x)`` float32, ``time`` the date of each observation with the coordinate ``sensor``
        along it: two sensors on the same day are two observations, ordered as FORCE lists the files (by name:
        date, then ``SEN2A`` before ``SEN2B``). ``x`` and ``y`` are the pixel centres, the CRS is that of the
        definition. ``attrs`` has ``force_projection`` (the WKT), ``origin_geo``, ``origin_map``, ``tile_size``,
        ``resolution``, ``tiles``, ``sensors``, ``flags``, ``above_noise``, ``below_noise`` and ``noise_band``
        and, for ``chunks=None``, ``removed`` and ``restored`` (the observations the filter took out of the QAI
        mask and put back).

    Examples
    --------
    >>> cube = zeit.load_force_ard("level2", tiles="tiles.til", sensors=["SEN2A", "SEN2B"],
    ...                            bands=["RED", "NIR"], above_noise=3, below_noise=1)   # the filter reads RED
    >>> ndvi = zeit.compute_indices(cube, "ndvi")
    """
    root = Path(root)
    grid = read_datacube_definition(root)
    selected = _tile_list(root, tiles, x_tiles, y_tiles)

    # sensors, products and bands
    if sensors is not None and isinstance(sensors, str):
        sensors = [sensors]
    for name, value in (("product", product), ("quality", quality)):
        if value is not None and not (isinstance(value, str) and value):
            raise ValueError(f"{name} is the text in the file names (e.g. 'BOA', 'SIG', 'QAI', 'NULL'), got {value!r}")
    optical = [k for k in FORCE_SENSORS if k == k.upper() and k != "RGB" and k not in FORCE_RADAR]
    if sensors is not None:
        unknown = [s for s in sensors if s not in FORCE_SENSORS]
        if unknown:
            raise ValueError(f"unknown sensors {unknown}; FORCE's: {', '.join(FORCE_SENSORS)}")
        radar = [s for s in sensors if s in FORCE_RADAR]
        if radar and len(radar) < len(sensors):
            raise ValueError(f"radar ({', '.join(radar)}) and optical sensors have no band in common: read them apart")
        attempts = [(list(sensors), bool(radar))]
    else:
        attempts = [(optical, False), (list(FORCE_RADAR), True)]       # radar only where there is no optical file

    ce_range = (_ce_of(start, "start") if start is not None else 1900 * 365,
                _ce_of(end, "end") if end is not None else 2099 * 365 + 365)
    doys = _doy_window(doy)
    lnd07 = _ce_of(ignore_landsat7_after, "ignore_landsat7_after") if ignore_landsat7_after is not None else None
    listing = {}
    searched = []
    for candidates, is_radar in attempts:
        tokens = {FORCE_SENSORS[s][0]: s for s in candidates}           # the name in the files -> the sensor key
        main = product or ("SIG" if is_radar else "BOA")
        qual = quality or ("NULL" if is_radar else "QAI")
        qual = None if qual == "NULL" else qual
        searched.append(f"{main}{'/' + qual if qual else ''} files of {', '.join(tokens)}")
        for tx, ty in selected:
            files = _list_tile(root, tx, ty, {n: n for n in tokens}, ce_range, doys, lnd07, main, qual)
            if files:
                listing[(tx, ty)] = files
        if listing:
            break
    if not listing:
        raise NoObservationsError(f"no {' or '.join(searched)} in the requested tiles and dates of {root}")
    used_names = sorted({sen for files in listing.values() for (_, sen) in files}, key=list(tokens).index)
    keys = [tokens[n] for n in used_names]                       # the keys of the sensors in the files, in the order asked
    is_radar = keys[0] in FORCE_RADAR                            # one attempt, one family
    common = [b for b in FORCE_SENSORS[keys[0]][1] if all(b in FORCE_SENSORS[k][1] for k in keys[1:])]
    if not common:
        raise ValueError(f"the sensors {keys} have no band in common")
    file_nodata = is_radar or qual is None
    if is_radar:                                                 # the ARD has fewer bands than sensors.json lists (VV, VH)
        common = _bands_in_files(listing, used_names, common)
    if bands is None:
        wanted = list(common)
    else:
        wanted = [str(b).upper() for b in ([bands] if isinstance(bands, str) else bands)]
        bad = [b for b in wanted if b not in common]
        if bad:
            where = "the files and in all of" if is_radar else "all of"
            raise ValueError(f"bands {bad} are not in {where} {keys}; the common bands are {common}")
        wanted = [b for b in common if b in wanted]
    filtering = bool(above_noise) or bool(below_noise)
    if filtering:
        if noise_band is None:
            noise_name = wanted[0]
        else:
            noise_name = str(noise_band).upper()
            if noise_name not in common:
                raise ValueError(f"noise_band {noise_band!r} is not one of the bands {common}")
    else:
        noise_name = None
    read = list(wanted)
    if noise_name is not None and noise_name not in read:
        read = [b for b in common if b in set(wanted) | {noise_name}]

    lazy = chunks is not None
    result = {}
    if mosaic:
        groups = {None: list(listing)}
    else:
        groups = {(tx, ty): [(tx, ty)] for tx, ty in listing}
    for key, members in groups.items():
        cube = _build(root, grid, listing, members, FORCE_SENSORS, tokens, read, wanted, noise_name, flags,
                      float(above_noise), float(below_noise), chunks, lazy, file_nodata)
        cube.attrs["sensors"] = list(used_names)
        cube.name = main.lower()
        if (main, qual) != ("BOA", "QAI"):
            cube.attrs.update({"product": main, "quality": qual or "NULL"})
        if is_radar:
            del cube.attrs["scale"]                              # FORCE does not define the scale of the radar ARD
        result[key] = cube
    if mosaic:
        return result[None]
    return {f"X{tx:04d}_Y{ty:04d}": cube for (tx, ty), cube in result.items()}


def _bands_in_files(listing, names, common):
    """The first of ``common`` that the files have (FORCE takes a band by its position in the sensor's definition), from
    the first file of each sensor, which must be 16-bit integers with a no data value."""
    import rasterio

    count = len(common)
    for name in names:
        path = next(v[0] for files in listing.values() for (_, sen), v in files.items() if sen == name)
        with rasterio.open(path) as src:
            count = min(count, src.count)
            for b in range(1, min(len(common), src.count) + 1):
                _int16_nodata(src, b)
    return common[:count]


def _chunk_sizes(chunks: Any, nb: int) -> Tuple[Optional[int], int, int]:
    """The chunk sizes ``(time or None for auto, y, x)`` of ``chunks``."""
    if chunks is None or chunks == "auto":
        return None, 256, 256
    if not isinstance(chunks, dict):
        raise ValueError(f"chunks is 'auto', None or a dict of time/band/y/x sizes, got {chunks!r}")
    unknown = set(chunks) - {"time", "band", "y", "x"}
    if unknown:
        raise ValueError(f"chunks has the dims time, band, y and x, not {sorted(unknown)}")
    t = chunks.get("time")
    return (None if t in (None, "auto") else int(t)), int(chunks.get("y", 256) or 256), int(chunks.get("x", 256) or 256)


def _build(root, grid, listing, members, table, tokens, read, wanted, noise_name, flags, above, below, chunks, lazy,
           file_nodata=False):
    import dask
    import dask.array as da

    from ._threads import resolve
    from .qc import qa_mask
    from ._tsa import screen_noise

    first = next(iter(listing[members[0]].values()))[0]
    import rasterio

    with rasterio.open(first) as src:
        res_x, res_y = abs(src.transform.a), abs(src.transform.e)
        ny, nx = src.height, src.width
    tile_x, tile_y = grid["tile_size"]
    if abs(nx * res_x - tile_x) > 1e-6 * tile_x or abs(ny * res_y - tile_y) > 1e-6 * tile_y:
        raise ValueError(f"{first}: {nx} x {ny} pixels of {res_x} x {res_y} do not fill the tile of "
                         f"{tile_x} x {tile_y} the datacube definition gives")

    txs = [t[0] for t in members]
    tys = [t[1] for t in members]
    x_lo, x_hi, y_lo, y_hi = min(txs), max(txs), min(tys), max(tys)
    obs = sorted({o for t in members for o in listing[t]})        # (date, sensor name): the order of FORCE's listing
    nt, nb = len(obs), len(read)
    tchunk, cy, cx = _chunk_sizes(chunks, nb)

    key_of = tokens
    rows_boa, rows_qai = [], []
    null_quality = next(iter(listing[members[0]].values()))[1] is None
    for date_sensor in obs:
        boa_rows, qai_rows = [], []
        for ty in range(y_lo, y_hi + 1):
            boa_row, qai_row = [], []
            for tx in range(x_lo, x_hi + 1):
                entry = listing.get((tx, ty), {}).get(date_sensor) if (tx, ty) in members else None
                if entry is None:
                    boa_row.append(da.full((nb, ny, nx), _NODATA, dtype="int16", chunks=(nb, min(cy, ny), min(cx, nx))))
                    qai_row.append(da.full((ny, nx), _QAI_NODATA, dtype="int16", chunks=(min(cy, ny), min(cx, nx))))
                    continue
                sensor_bands = table[key_of[date_sensor[1]]][1]
                idx = [sensor_bands.index(b) + 1 for b in read]
                # inline_array: without it dask's fusion handed the data of one date to another (seen in 2026.7.1, hash-seed dependent)
                boa_row.append(da.from_array(_TiffBlocks(entry[0], idx, (nb, ny, nx), file_nodata=file_nodata),
                                             chunks=(nb, min(cy, ny), min(cx, nx)),
                                             name=f"force-boa-{entry[0]}-{','.join(read)}{'-nd' if file_nodata else ''}",
                                             asarray=True, inline_array=True))
                if entry[1] is None:
                    qai_row.append(None)                        # made from the bands below
                    continue
                qai_row.append(da.from_array(_TiffBlocks(entry[1], [1], (1, ny, nx)), chunks=(1, min(cy, ny), min(cx, nx)),
                                             name=f"force-qai-{entry[1]}", asarray=True, inline_array=True)[0])
            boa_rows.append(boa_row)
            qai_rows.append(qai_row)
        rows_boa.append(da.block(boa_rows))
        if not null_quality:
            rows_qai.append(da.block(qai_rows))
    raw = da.stack(rows_boa)
    Y, X = raw.shape[2], raw.shape[3]
    raw = raw.rechunk({0: 1, 1: nb, 2: cy, 3: cx})
    if null_quality:                                      # read-ard-hl.c: off where any band read is no data
        qai = (raw == _NODATA).any(axis=1).astype("int16")
    else:
        qai = da.stack(rows_qai)
    qai = qai.rechunk({0: 1, 1: cy, 2: cx})

    time = pd.DatetimeIndex([pd.Timestamp(d) for d, _ in obs])
    sensor_names = [s for _, s in obs]
    x0 = grid["origin_map"][0] + x_lo * tile_x
    y0 = grid["origin_map"][1] - y_lo * tile_y
    xs = x0 + (np.arange(X) + 0.5) * res_x
    ys = y0 - (np.arange(Y) + 0.5) * res_y

    def compute(a):
        with dask.config.set(scheduler="threads", num_workers=resolve(None)):
            return a.compute()

    if not lazy:
        raw, qai = compute(raw), compute(qai)

    qai_da = xr.DataArray(qai, dims=("time", "y", "x"), coords={"time": time})
    valid = qa_mask(qai_da, "force", flags=flags)
    attrs = {}
    final = valid
    if noise_name is not None:
        band = xr.DataArray(raw[:, read.index(noise_name)], dims=("time", "y", "x"), coords={"time": time})
        keep = screen_noise(band, valid, above=above, below=below, n_jobs=1 if lazy else -1)
        final = keep
        if not lazy:
            attrs["removed"], attrs["restored"] = int(keep.attrs["removed"]), int(keep.attrs["restored"])
    keep_values = final.data
    sel = [read.index(b) for b in wanted]
    sub = raw[:, sel]
    values = sub.astype("float32")
    out = (da.where if lazy else np.where)(keep_values[:, None] & (sub != _NODATA), values, np.float32("nan"))
    if lazy:
        if tchunk is None:
            tchunk = max(1, int(64e6 // max(1, len(sel) * cy * cx * 4)))
        out = out.rechunk({0: min(tchunk, nt), 1: len(sel), 2: cy, 3: cx})

    cube = xr.DataArray(out, dims=("time", "band", "y", "x"),
                        coords={"time": time, "sensor": ("time", sensor_names), "band": wanted, "y": ys, "x": xs},
                        name="boa")
    cube = cube.rio.write_crs(grid["wkt"])
    tiles_used = [f"X{tx:04d}_Y{ty:04d}" for tx, ty in members]
    cube.attrs.update({
        "algorithm": "load_force_ard", "force_projection": grid["wkt"], "origin_geo": list(grid["origin_geo"]),
        "origin_map": list(grid["origin_map"]), "tile_size": list(grid["tile_size"]),
        "resolution": [res_x, res_y], "tiles": tiles_used, "flags": "default" if flags is None else flags,
        "above_noise": above, "below_noise": below, "noise_band": noise_name, "scale": 10000.0,
    })
    cube.attrs.update(attrs)
    return cube
