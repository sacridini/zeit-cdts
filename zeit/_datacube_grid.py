"""``zeit.datacube_grid``: the grid of a FORCE datacube, read, built from parameters or taken from a predefined system.

The grid is what FORCE 3.11.00 (David Frantz, GPL-3.0-or-later, https://github.com/davidfrantz/force) keeps in
``datacube-definition.prj`` (``write_datacube_def`` and ``read_datacube_def`` of ``cube-cl.c``). From parameters it is
built as ``start_datacube`` of ``cube-ll.c`` and ``force-cube-init`` do (the origin of the tiles, geographic or in map
coordinates, and the tile size); the GLANCE-7 grids are ``start_glance7cube`` of ``glance7-ll.c``, with the tile finder
``tile_find`` of ``cube-cl.c`` and the choice of the continents that cover a scene.

The GLANCE-7 grid was adopted by FORCE from the BU MEaSUREs GLobal LANd Cover and Estimation (GLANCE) project, version 01
(https://github.com/measures-glance/glance-grids), Copyright (C) 2019, Global LANdcover mapping and Estimation (GLANCE),
BSD-3-Clause. The data are in ``_glance7_tiles.py``. EQUI7 (``equi7-ll.c``) is not here: see ``datacube_grid``.

Copyright (C) 2013-2022 David Frantz, FORCE, GPL-3.0-or-later (https://github.com/davidfrantz/force).
"""

import math
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ._force_ard import _DEFINITION
from ._force_tsa_io import _grid_of
from ._glance7_tiles import GRIDS as _GLANCE_GRIDS
from ._glance7_tiles import TILES as _GLANCE_TILES

_TOL = 5e-3                                  # the tolerance of FORCE's fmod tests
_GLANCE_TILE = 150000.0                      # tile_size of glance7-ll.c
_CONTINENTS = ("AF", "AN", "AS", "EU", "NA", "OC", "SA")
_FOLDERS = {"AF": "africa", "AN": "antarctica", "AS": "asia", "EU": "europe", "NA": "n-america", "OC": "oceania",
            "SA": "s-america"}
_SYSTEM_RE = re.compile(r"^(GLANCE7|EQUI7)(?:-(AF|AN|AS|EU|NA|OC|SA))?$", re.I)
_DEFAULT_ORIGIN = (-25.0, 60.0)              # force-cube-init and GRID_ORIGIN
_DEFAULT_TILE = 30000.0
_rows_cache: Dict[str, Dict[int, List[Tuple[int, int]]]] = {}


def _glance_rows(continent: str) -> Dict[int, List[Tuple[int, int]]]:
    if continent not in _rows_cache:
        count, text = _GLANCE_TILES[continent]
        rows: Dict[int, List[Tuple[int, int]]] = {}
        for row in text.split(";"):
            y, runs = row.split(":")
            rows[int(y)] = [(int(r.split("-")[0]), int(r.split("-")[1])) for r in runs.split(",")]
        assert sum(b - a + 1 for v in rows.values() for a, b in v) == count
        _rows_cache[continent] = rows
    return _rows_cache[continent]


def glance7_tile_allowed(continent: str, x: int, y: int) -> bool:
    """Whether tile ``X{x}_Y{y}`` is one of the tiles FORCE allows in the GLANCE-7 cube of ``continent`` (``"AF"``...)."""
    return any(a <= x <= b for a, b in _glance_rows(continent.upper()).get(int(y), ()))


def _tile_find(x: float, y: float, grid: Dict[str, Any]) -> Tuple[int, int]:
    """The tile ID of a map coordinate, as ``tile_find`` of ``cube-cl.c``: a coordinate on the left or the bottom edge of a
    tile is in the neighbour on that side, except the origin itself (the loops of the C, in closed form)."""
    def one(d: float) -> int:
        if d > 0:
            return math.ceil(d) - 1
        return math.floor(d) if d < 0 else 0
    return (one((x - grid["origin_map"][0]) / grid["tile_size"][0]),
            one((grid["origin_map"][1] - y) / grid["tile_size"][1]))


def _crs(spec: Any):
    from pyproj import CRS
    return CRS.from_user_input(spec)


def _to_wkt(projection: Any) -> str:
    """The text FORCE stores after ``PROJECTION =``: a WKT is kept as it is (on one line); anything else GDAL knows
    (``"EPSG:3035"``, a PROJ string, an EPSG code) is converted to WKT1 (GDAL flavour)."""
    if isinstance(projection, str) and "[" in projection:
        return re.sub(r"\s*[\r\n]+\s*", "", projection.strip())
    return _crs(projection).to_wkt("WKT1_GDAL")


def _transformer(src: Any, dst: Any):
    from pyproj import Transformer
    return Transformer.from_crs(_crs(src), _crs(dst), always_xy=True)


def _six(v: float) -> float:
    """The value as it is after FORCE wrote it with ``%f`` and read it back."""
    return float(f"{float(v):f}")


def _pair(v: Any, name: str) -> Tuple[float, float]:
    a = [float(t) for t in (v if isinstance(v, (tuple, list)) else (v, v))]
    if len(a) != 2 or any(not math.isfinite(t) or t <= 0 for t in a):
        raise ValueError(f"{name} is a number > 0, or a pair (x, y) of them, got {v!r}")
    return a[0], a[1]


def _check_multiple(size: Tuple[float, float], res: float, what: str, of: str) -> None:
    if any(math.fmod(s, res) > _TOL for s in size):
        raise ValueError(f"{what} must be a multiple of {of} ({size} and {res})")


def _footprint(like: Any) -> Tuple[Tuple[float, float, float, float], Any]:
    """``((left, bottom, right, top), crs)`` of a scene: a raster file, an open rasterio dataset, an xarray object with a CRS,
    ``(west, south, east, north)`` or ``(west, south, east, north, crs)``, or a point ``(lon, lat)``."""
    if isinstance(like, (tuple, list)):
        if len(like) == 2:
            return (float(like[0]), float(like[1]), float(like[0]), float(like[1])), "EPSG:4326"
        if len(like) == 4:
            return tuple(float(v) for v in like), "EPSG:4326"      # type: ignore[return-value]
        if len(like) == 5:
            return tuple(float(v) for v in like[:4]), like[4]      # type: ignore[return-value]
        raise ValueError("like= as a tuple is (lon, lat), (west, south, east, north) or (left, bottom, right, top, crs)")
    if hasattr(like, "rio"):
        if like.rio.crs is None:
            raise ValueError("like= has no CRS")
        return tuple(float(v) for v in like.rio.bounds()), like.rio.crs      # type: ignore[return-value]
    if hasattr(like, "bounds") and hasattr(like, "crs"):
        b = like.bounds
        return (float(b.left), float(b.bottom), float(b.right), float(b.top)), like.crs
    import rasterio
    with rasterio.open(like) as src:
        b = src.bounds
        return (float(b.left), float(b.bottom), float(b.right), float(b.top)), src.crs


def _glance_grid(continent: str, resolution: Optional[float], block: Optional[Tuple[float, float]]) -> Dict[str, Any]:
    wkt, ul = _GLANCE_GRIDS[continent]
    tile = (_GLANCE_TILE, _GLANCE_TILE)
    if resolution is not None:
        _check_multiple(tile, resolution, "TILE_SIZE", "RESOLUTION")
    gx, gy = _transformer(wkt, "EPSG:4326").transform(ul[0], ul[1])
    if continent in ("NA", "OC"):
        warnings.warn(
            f"GLANCE7-{continent}: FORCE 3.11.00's glance7-ll.c has the upper left corners of North America and Oceania "
            "swapped with respect to the GLANCE project's GLANCE_GRID_V01_PARAMETERS.yml (the tile lists are the "
            "project's); the grid is FORCE's, so it is the one FORCE's datacubes have, but the tiles do not sit on the "
            "continent where the project puts them", stacklevel=3)
    return {"wkt": wkt, "origin_geo": (_six(gx), _six(gy)), "origin_map": (_six(ul[0]), _six(ul[1])),
            "tile_size": tile, "resolution": resolution, "block_size": block,
            "name": f"GLANCE7-{continent}", "continent": continent, "folder": _FOLDERS[continent]}


def _system(projection: str) -> Optional[Tuple[str, Optional[str]]]:
    m = _SYSTEM_RE.match(projection.strip()) if isinstance(projection, str) else None
    return (m.group(1).upper(), m.group(2).upper() if m.group(2) else None) if m else None


def datacube_continents(system: str = "GLANCE7", *, like: Any) -> List[str]:
    """The continents whose datacube a scene falls in, as FORCE chooses them with ``PROJECTION = GLANCE7``
    (``start_glance7cube``, ``glance7-ll.c``): the four corners of the scene are projected to the continent, the tiles they
    fall in give a box of tile IDs, and the continent is chosen when one of its allowed tiles is in the box. A scene can
    fall in more than one; FORCE then writes one datacube for each. In FORCE's order (AF, AN, AS, EU, NA, OC, SA)."""
    s = _system(system)
    if s is None or s[0] != "GLANCE7" or s[1] is not None:
        raise ValueError(f"system is 'GLANCE7' (EQUI7 is not supported), got {system!r}")
    (left, bottom, right, top), crs = _footprint(like)
    out = []
    for c in _CONTINENTS:
        grid = _glance_grid_quiet(c)
        tr = _transformer(crs, grid["wkt"])
        ids = []
        for x, y in ((left, top), (right, top), (right, bottom), (left, bottom)):
            px, py = tr.transform(x, y)
            if not (math.isfinite(px) and math.isfinite(py)):
                raise ValueError(f"a corner of the scene cannot be projected to {grid['name']}")
            ids.append(_tile_find(px, py, grid))
        x0, x1 = min(i[0] for i in ids), max(i[0] for i in ids)
        y0, y1 = min(i[1] for i in ids), max(i[1] for i in ids)
        rows = _glance_rows(c)
        if any(a <= x1 and b >= x0 for y in range(y0, y1 + 1) for a, b in rows.get(y, ())):
            out.append(c)
    return out


def _glance_grid_quiet(continent: str) -> Dict[str, Any]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _glance_grid(continent, None, None)


def datacube_grid(definition: Any = None, *, projection: Any = None, origin: Optional[Sequence[float]] = None,
                  tile_size: Any = None, block_size: Any = None, resolution: Optional[float] = None,
                  origin_type: str = "geo", like: Any = None) -> Dict[str, Any]:
    """The grid of a FORCE datacube, as the dict ``{wkt, origin_geo, origin_map, tile_size}`` of ``datacube-definition.prj``.

    Three ways, as FORCE has them:

    * ``definition``: a datacube folder, its ``datacube-definition.prj``, a dict of this function, or a cube of
      ``load_force_ard``. The file is read as ``read_datacube_def`` (``cube-cl.c``) reads it.
    * ``projection`` (with ``origin``, ``tile_size``, ``block_size``, ``resolution``): what ``force-cube-init`` and
      ``force-l2ps`` build from ``PROJECTION``, ``GRID_ORIGIN`` (``ORIGIN_LON``, ``ORIGIN_LAT`` before 3.11),
      ``TILE_SIZE`` and ``RESOLUTION``. ``projection`` is a WKT (kept as it is, which is what FORCE writes), or anything
      pyproj reads (``"EPSG:3035"``, a PROJ string), converted to WKT1. ``origin`` is ``(lon, lat)`` (the default is
      FORCE's, ``(-25, 60)``), or ``(x, y)`` in map units with ``origin_type="map"``; the other of the two is computed.
      ``tile_size`` (default 30000) is one number or ``(x, y)``, in map units. The values are as FORCE writes them (6
      decimals).
    * ``projection="GLANCE7-EU"`` (or ``-AF``, ``-AN``, ``-AS``, ``-NA``, ``-OC``, ``-SA``): the continental grid of
      the GLANCE-7 system (Lambert azimuthal equal-area, tiles of 150 km). ``origin``, ``tile_size`` and ``origin_type``
      are ignored, as FORCE ignores them (a warning says so). With ``projection="GLANCE7"`` and ``like=`` (a raster file,
      an xarray object with a CRS, or ``(west, south, east, north)`` / ``(lon, lat)`` in degrees) the continent is the one
      FORCE chooses for that scene; if the scene falls in more than one, it is an error naming them
      (see ``datacube_continents``).

    ``resolution`` and ``block_size`` are not in the file; they are kept in the result (``resolution``, ``block_size`` as
    ``(x, y)`` or ``None``) and checked as FORCE does: the tile is a multiple of both. A predefined grid also has
    ``name``, ``continent`` and ``folder`` (the folder name FORCE gives the continent's datacube).

    EQUI7 is not supported: FORCE's ``equi7-ll.c`` carries Equi7Grid version 13, which the Equi7Grid repository licenses
    under CC BY-NC-SA 4.0 (the MIT licence is of the code of version 14).
    """
    res = None if resolution is None else float(resolution)
    if res is not None and not (math.isfinite(res) and res > 0):
        raise ValueError(f"resolution is a number > 0, got {resolution!r}")
    block = None if block_size is None else _pair(block_size, "block_size")
    if definition is not None:
        if projection is not None or origin is not None or tile_size is not None:
            raise ValueError("pass the definition or projection=, origin= and tile_size=, not both")
        if isinstance(definition, (str, Path)) and Path(definition).is_file() and Path(definition).name != _DEFINITION:
            raise ValueError(f"{definition}: FORCE's datacube definition is a file named {_DEFINITION}")
        grid = dict(_grid_of(definition, None))
    else:
        if projection is None:
            raise ValueError("pass a definition (a datacube folder or datacube-definition.prj) or projection=")
        s = _system(projection) if isinstance(projection, str) else None
        if s is not None:
            if s[0] == "EQUI7":
                raise NotImplementedError(
                    "EQUI7 is not supported: FORCE's grid is Equi7Grid version 13, licensed CC BY-NC-SA 4.0 by TU Wien, "
                    "which is not compatible with Zeit's licence; GLANCE7 is")
            if any(v is not None for v in (origin, tile_size)):
                warnings.warn("origin and tile_size are ignored with a predefined grid, as in FORCE", stacklevel=2)
            continent = s[1]
            if continent is None:
                if like is None:
                    raise ValueError("projection='GLANCE7' has one grid for each continent: name it ('GLANCE7-EU') or give "
                                     "like= (the scene) to get the one FORCE chooses")
                found = datacube_continents("GLANCE7", like=like)
                if len(found) != 1:
                    raise ValueError("the scene is in " + (", ".join(f"GLANCE7-{c}" for c in found) or "no continent") +
                                     ("; FORCE writes a datacube for each, ask for one by name" if found else ""))
                continent = found[0]
            grid = _glance_grid(continent, res, block)
        else:
            wkt = _to_wkt(projection)
            tile = _pair(_DEFAULT_TILE if tile_size is None else tile_size, "tile_size")
            org = _DEFAULT_ORIGIN if origin is None else tuple(float(v) for v in origin)
            if len(org) != 2:
                raise ValueError("origin is (x, y): (lon, lat), or map units with origin_type='map'")
            kind = str(origin_type).lower()
            if kind not in ("geo", "map"):
                raise ValueError("origin_type is 'geo' or 'map'")
            if res is not None:
                _check_multiple(tile, res, "TILE_SIZE", "RESOLUTION")
            if kind == "geo":
                if not (-180 <= org[0] <= 180 and -90 <= org[1] <= 90):
                    raise ValueError("a geographic origin is (lon, lat), longitude in [-180, 180], latitude in [-90, 90]")
                mx, my = _transformer("EPSG:4326", wkt).transform(*org)
                geo = org
            else:
                mx, my = org
                geo = _transformer(wkt, "EPSG:4326").transform(*org)
                if not (-180 <= geo[0] <= 180 and -90 <= geo[1] <= 90):
                    raise ValueError("the origin is out of the valid range of latitudes and longitudes")
            if not all(math.isfinite(v) for v in (mx, my, geo[0], geo[1])):
                raise ValueError("the origin cannot be converted between geographic and map coordinates in this projection")
            grid = {"wkt": wkt, "origin_geo": (_six(geo[0]), _six(geo[1])), "origin_map": (_six(mx), _six(my)),
                    "tile_size": (_six(tile[0]), _six(tile[1])), "resolution": res, "block_size": block}
    grid.setdefault("resolution", res)
    grid.setdefault("block_size", block)
    if definition is not None:
        grid["resolution"], grid["block_size"] = res, block
        if res is not None:
            _check_multiple(grid["tile_size"], res, "TILE_SIZE", "RESOLUTION")
    if block is not None:
        ts = grid["tile_size"]
        if any(int(t / b) < 1 for t, b in zip(ts, block)):
            raise ValueError("BLOCK_SIZE cannot be larger than TILE_SIZE")
        if any(math.fmod(t, b) > _TOL for t, b in zip(ts, block)):
            raise ValueError("TILE_SIZE must be a multiple of BLOCK_SIZE")
        if res is not None:
            _check_multiple(block, res, "BLOCK_SIZE", "RESOLUTION")
    return grid
