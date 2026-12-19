"""``zeit.to_force_cube``: a Level 2 scene reprojected to a FORCE datacube grid and cut into tiles, as ``force-l2ps`` writes it.

What ``force-l2ps`` of FORCE 3.11.00 (David Frantz, GPL-3.0-or-later, https://github.com/davidfrantz/force) does with
``DO_REPROJ = TRUE`` and ``DO_TILE = TRUE`` after the correction of one scene, from ``src/modules``:

* the resolution of the cube is ``RESOLUTION_SENTINEL2`` or ``RESOLUTION_LANDSAT`` (``lower-level/meta-ll.c`` 1458-1465);
* the tiles the scene touches are those of the box of the tile IDs of its four corners (``start_datacube``,
  ``lower-level/cube-ll.c`` 366-419; ``start_glance7cube``, ``lower-level/glance7-ll.c``, which also chooses the
  continents and writes ``datacube-definition.prj`` in the folder of each);
* the products are warped to the cube's projection and resolution by GDAL's warper (``warp_from_brick_to_unknown_brick``,
  ``cross-level/brick_io-cl.cpp`` 634-885): the extent is GDAL's suggested output, aligned to the tiles with ``tile_align``
  (``cross-level/cube-cl.c`` 516-537) and widened by 10 cells, the source's no data is the fill of every band, ``RESAMPLING``
  is nearest, bilinear or cubic (``NN``, ``BL``, ``CC``) for the BOA and always nearest for the QAI
  (``lower-level/atmo-ll.c`` 1099 and 1167);
* the QAI keeps the OFF bit alone where the pixel is off (``atmo-ll.c`` 1172-1177);
* the tiles: ``tile_level2`` (``cube-ll.c`` 44-212) cuts each tile from the warped products, a tile is empty when the QAI has
  no valid pixel, and ``MAX_CLOUD_COVER_TILE`` drops a tile whose cloud, cloud shadow share of the valid pixels is above it;
  FORCE does not use the list of the allowed tiles of GLANCE7 here (it is used by the higher-level modules);
* the files are ``<YYYYMMDD>_LEVEL2_<SENSOR>_BOA.tif`` and ``..._QAI.tif`` in ``X<tx>_Y<ty>``, written by ``write_brick``
  (``cross-level/brick_io-cl.cpp`` 46-535) with ``gdalopt-cl.c``'s GeoTIFF options (ZSTD, predictor 2, tiled 256), the
  description, no data and ``FORCE`` metadata of each band; a file that already exists (a scene of the same sensor and day) is
  merged: the BOA takes the mean of two valid values (truncated to 16 bits), the QAI ``merge_qai_from_values``
  (``cross-level/quality-cl.c`` 375-430), a value valid on one side only is kept.

Copyright (C) 2013-2022 David Frantz, FORCE, GPL-3.0-or-later (https://github.com/davidfrantz/force).
"""

import math
import os
import platform
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import rasterio
import xarray as xr
from rasterio.crs import CRS
from rasterio.transform import Affine
from rasterio.windows import Window

from ._datacube_grid import _check_multiple, _system, datacube_continents, datacube_grid
from ._force_ard import _QAI_NODATA, _read_til
from ._force_tsa_io import _write_definition
from ._level2 import BOA_BANDS, BOA_NODATA

_GTIFF = dict(driver="GTiff", compress="zstd", predictor=2, interleave="band", bigtiff="yes", tiled=True,
              blockxsize=256, blockysize=256)               # GTIFF_OPTIONS of gdalopt-cl.c
_RESAMPLING = {"nn": "nearest", "nearest": "nearest", "bl": "bilinear", "bilinear": "bilinear", "cc": "cubic",
               "cubic": "cubic"}
# the main wavelength (um) of the ten BOA bands, `wavelength` of table-ll.c from the relative spectral responses
# (FORCE points Sentinel-2C and 2D at the rows of 2A)
_WAVELENGTH = {
    "SEN2A": ("0.492", "0.560", "0.665", "0.704", "0.740", "0.783", "0.833", "0.865", "1.614", "2.202"),
    "SEN2B": ("0.492", "0.559", "0.665", "0.704", "0.739", "0.780", "0.833", "0.864", "1.610", "2.186"),
}
_WAVELENGTH["SEN2C"] = _WAVELENGTH["SEN2D"] = _WAVELENGTH["SEN2A"]
_RES = {"SEN2": 10.0, "LND": 30.0}                           # RESOLUTION_SENTINEL2 and RESOLUTION_LANDSAT, as in the .prm
_PIXELS = 1 << 26                                            # values of a BOA strip written at once


def _tile_name(tx: int, ty: int) -> str:
    return f"X{tx:04d}_Y{ty:04d}"


def _tile_find(x: float, y: float, grid: Dict[str, Any]) -> Tuple[int, int, float, float]:
    """``tile_find`` of ``cube-cl.c`` (442-502), loops included: ``(tile x, tile y, upper left x, upper left y)`` of the tile
    a coordinate is in (on a left or bottom edge it is in the neighbour on that side)."""
    tx, ty = grid["origin_map"]
    sx, sy = grid["tile_size"]
    px = py = 0
    if x > tx:
        while x > tx:
            tx += sx
            px += 1
        tx -= sx
        px -= 1
    elif x < tx:
        while x < tx:
            tx -= sx
            px -= 1
    if y < ty:
        while y < ty:
            ty -= sy
            py += 1
        ty += sy
        py -= 1
    elif y > ty:
        while y > ty:
            ty += sy
            py -= 1
    return px, py, tx, ty


def _tile_align(grid: Dict[str, Any], ulx: float, uly: float, res: float) -> Tuple[float, float]:
    """``tile_align`` of ``cube-cl.c`` (516-537): the upper left corner of the warped image, put on the cells of the tiles."""
    _, _, t0x, t0y = _tile_find(ulx, uly, grid)
    while t0x < ulx:
        t0x += res
    t0x -= res
    while t0y > uly:
        t0y -= res
    t0y += res
    return t0x, t0y


def _qai_merge(now: np.ndarray, old: np.ndarray) -> np.ndarray:
    """``merge_qai_from_values`` of ``quality-cl.c`` (375-430) on arrays: the most restrictive of two valid QAI values."""
    def field(v, shift, bits):
        return (v >> shift) & ((1 << bits) - 1)

    out = now.astype(np.int32)
    spec = ((0, 1, np.logical_and), (1, 2, np.maximum), (3, 1, np.logical_or), (4, 1, np.logical_or),
            (5, 1, np.logical_or), (6, 2, np.maximum), (8, 1, np.logical_or), (9, 1, np.logical_or),
            (10, 1, np.logical_or), (11, 2, np.minimum), (13, 1, np.logical_or), (14, 1, np.logical_or))
    a, b = now.astype(np.int32), old.astype(np.int32)
    for shift, bits, op in spec:
        v = op(field(a, shift, bits), field(b, shift, bits)).astype(np.int32)
        out = (out & ~(((1 << bits) - 1) << shift)) | (v << shift)
    return out.astype(np.int16)


def _is_def_system(grid: Any) -> bool:
    return isinstance(grid, str) and _system(grid) is not None and not os.path.exists(grid)


class _Scene:
    """What ``to_force_cube`` needs of a scene: BOA ``(band, y, x)`` and QAI ``(y, x)`` as ``int16`` arrays (maybe lazy), their
    CRS and transform, the sensor, the date and the metadata of the bands."""

    def __init__(self, boa: xr.DataArray, qai: xr.DataArray, sensor: str, when: Tuple[int, int, int, int, int, int],
                 names: Sequence[str], boa_tags: Optional[List[Dict[str, str]]] = None):
        self.boa, self.qai, self.sensor, self.when, self.names, self.boa_tags = boa, qai, sensor, when, list(names), boa_tags
        self.crs = CRS.from_user_input(boa.rio.crs)
        from ._warp import transform_of
        self.transform = transform_of(boa)
        self.shape = (boa.sizes["y"], boa.sizes["x"])

    @property
    def compact(self) -> str:
        return f"{self.when[0]:04d}{self.when[1]:02d}{self.when[2]:02d}"

    @property
    def long(self) -> str:
        y, mo, d, hh, mi, ss = self.when
        return f"{y:04d}-{mo:02d}-{d:02d}T{hh:02d}:{mi:02d}:{ss:02d}.0Z"

    def footprint(self) -> Tuple[float, float, float, float]:
        h, w = self.shape
        t = self.transform
        return t.c, t.f + h * t.e, t.c + w * t.a, t.f


def _when(text: Any) -> Tuple[int, int, int, int, int, int]:
    import pandas as pd
    t = pd.Timestamp(text)
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    return t.year, t.month, t.day, t.hour, t.minute, t.second


def _open(path: Path, chunks: Any) -> xr.DataArray:
    import rioxarray  # noqa: F401  (registers the .rio accessor)
    da = rioxarray.open_rasterio(path, chunks=chunks, masked=False)
    return da


def _from_force_files(boa_path: Path, sensor: Optional[str], date: Any) -> _Scene:
    """A FORCE Level 2 BOA file and the QAI next to it (``BOA`` replaced by ``QAI`` in the name)."""
    import re
    m = re.match(r"^(\d{8})_LEVEL2_([A-Za-z0-9]+)_BOA\.(?:tif|vrt)$", boa_path.name)
    qai_path = boa_path.with_name(boa_path.name.replace("_BOA.", "_QAI."))
    if not qai_path.is_file():
        raise FileNotFoundError(f"{qai_path} not found: the QAI is next to the BOA file")
    with rasterio.open(boa_path) as src:
        names = [d or "" for d in src.descriptions]
        tags = [src.tags(i + 1, ns="FORCE") for i in range(src.count)]
    sensor = sensor or (m.group(2) if m else tags[0].get("Sensor"))
    if date is None:
        text = tags[0].get("Date") if tags else None
        if text is None and m:
            text = f"{m.group(1)[:4]}-{m.group(1)[4:6]}-{m.group(1)[6:]}"
        date = text
    if not sensor or date is None:
        raise ValueError(f"{boa_path}: cannot tell the sensor and the date; pass sensor= and date=")
    return _Scene(_open(boa_path, {"band": 1, "x": 2048, "y": 2048}), _open(qai_path, {"band": 1, "x": 2048, "y": 2048}).isel(band=0, drop=True),
                  str(sensor), _when(date), names, tags)


def _read_scene(scene: Any, sensor: Optional[str], date: Any) -> _Scene:
    from ._level2_series import MARKER, _read_json
    if isinstance(scene, xr.Dataset):
        if "boa" not in scene or "qai" not in scene:
            raise ValueError("the scene (a Dataset) needs the variables boa and qai, as zeit.level2 returns them")
        sn = sensor or scene.attrs.get("sensor")
        dt = date if date is not None else scene.attrs.get("datetime")
        if not sn or dt is None:
            raise ValueError("the scene has no sensor and datetime in its attrs: pass sensor= and date=")
        boa = scene["boa"]
        if boa.rio.nodata is None:
            boa = boa.rio.write_nodata(BOA_NODATA)
        names = [str(b) for b in boa["band"].values] if "band" in boa.coords else list(BOA_BANDS)
        return _Scene(boa, scene["qai"], str(sn), _when(dt), names)
    path = Path(os.path.expanduser(os.fspath(scene)))
    if path.is_file():
        return _from_force_files(path, sensor, date)
    if not path.is_dir():
        raise FileNotFoundError(f"{scene}: not a folder of a level2 scene, a FORCE BOA file or a Dataset")
    force = sorted(path.glob("*_LEVEL2_*_BOA.tif"))
    if force and not (path / "boa.tif").is_file():
        if len(force) > 1:
            raise ValueError(f"{path} has {len(force)} BOA files; pass the one to take")
        return _from_force_files(force[0], sensor, date)
    if not (path / "boa.tif").is_file() or not (path / "qai.tif").is_file():
        raise FileNotFoundError(f"{path} has no boa.tif and qai.tif (zeit.level2's folder) nor a FORCE *_LEVEL2_*_BOA.tif")
    marker = _read_json(path / MARKER) or {}
    attrs = marker.get("attrs") or {}
    sn = sensor or attrs.get("sensor")
    dt = date if date is not None else (attrs.get("datetime") or marker.get("datetime"))
    if not sn or dt is None:
        raise ValueError(f"{path}: no sensor and date (the {MARKER} of zeit.level2_series has them): pass sensor= and date=")
    boa = _open(path / "boa.tif", {"band": 1, "x": 2048, "y": 2048})
    qai = _open(path / "qai.tif", {"band": 1, "x": 2048, "y": 2048}).isel(band=0, drop=True)
    return _Scene(boa, qai, str(sn), _when(dt), list(BOA_BANDS))


def _band_tags(scene: _Scene) -> Tuple[List[str], List[Dict[str, str]]]:
    if scene.boa_tags is not None and len(scene.boa_tags) == scene.boa.sizes["band"]:
        tags = []
        for t in scene.boa_tags:
            t = dict(t)
            t["Sensor"], t["Date"] = scene.sensor, scene.long
            tags.append(t)
        return scene.names, tags
    wl = _WAVELENGTH.get(scene.sensor)
    if wl is None or len(scene.names) != len(wl) or list(scene.names) != list(BOA_BANDS):
        raise ValueError(f"the bands' wavelengths of sensor {scene.sensor!r} are not known; give a FORCE BOA file as the scene "
                         f"(its band metadata is copied) or a Sentinel-2 level2 scene")
    tags = [{"Domain": n, "Wavelength": w, "Wavelength_unit": "micrometers", "Scale": "10000.000", "Sensor": scene.sensor,
             "Date": scene.long} for n, w in zip(scene.names, wl)]
    return list(scene.names), tags


def _file_tags(product: str) -> Dict[str, str]:
    from ._level2_series import _version
    u = platform.uname()
    try:
        version = _version()
    except Exception:  # noqa: BLE001  (the version of a source tree)
        version = "unknown"
    return {"Sys_system_name": u.system, "Sys_host_name": u.node, "Sys_OS_release": u.release, "Sys_OS_version": u.version,
            "Sys_machine": u.machine, "Sys_operator": os.environ.get("USERNAME") or os.environ.get("USER") or "unknown",
            "FORCE_version": "3.11.00", "FORCE_description": "FORCE Level 2 Processing System", "FORCE_product": product,
            "Zeit_version": str(version)}


def _brick(scene: _Scene, grid: Dict[str, Any], res: float) -> Dict[str, Any]:
    """The image ``warp_from_brick_to_unknown_brick`` warps to: GDAL's suggested output of the scene in the cube's projection,
    its upper left corner on the cells of the tiles, ``size * suggested / res + 10`` cells a side."""
    from rasterio.warp import calculate_default_transform
    dst = CRS.from_wkt(grid["wkt"])
    left, bottom, right, top = scene.footprint()
    h, w = scene.shape
    t, nx, ny = calculate_default_transform(scene.crs, dst, w, h, left=left, bottom=bottom, right=right, top=top)
    ulx, uly = _tile_align(grid, t.c, t.f, res)
    return {"ulx": ulx, "uly": uly, "nx": int(nx * t.a / res + 10), "ny": int(ny * -t.e / res + 10), "crs": dst}


def _extent(scene: _Scene, grid: Dict[str, Any]) -> Tuple[int, int, int, int]:
    """The box of the tile IDs of the four corners of the scene: ``(x min, x max, y min, y max)``."""
    from ._datacube_grid import _transformer
    left, bottom, right, top = scene.footprint()
    tr = _transformer(scene.crs, grid["wkt"])
    ids = []
    for x, y in ((left, top), (right, top), (right, bottom), (left, bottom)):
        px, py = tr.transform(x, y)
        if not (math.isfinite(px) and math.isfinite(py)):
            raise ValueError("a corner of the scene cannot be projected to the datacube's projection")
        ids.append(_tile_find(px, py, grid)[:2])
    return min(i[0] for i in ids), max(i[0] for i in ids), min(i[1] for i in ids), max(i[1] for i in ids)


def _force_scales(src_shape: Tuple[int, int], dst_shape: Tuple[int, int]) -> Tuple[float, float]:
    """GDAL's ``dfXScale`` and ``dfYScale`` of FORCE's warp: ``WarpRegionToBuffer`` is given the whole destination and the whole
    source as its window (``brick_io-cl.cpp`` 855-861), so, unlike ``gdalwarp``, which computes the window it needs, the scale
    is the destination's size over the source's (``GDALWarpKernel::PerformWarp``: 1 when the sizes are equal, and a reciprocal
    within 0.05 of a whole number is made whole). A scale of 0.95 or more makes the cubic and bilinear kernels use their
    four-sample formulas, as the BOA of the reprojected scene of FORCE has them."""
    out = []
    for n_dst, n_src in zip(dst_shape, src_shape):
        s = n_dst / n_src
        if n_src == n_dst:
            s = 1.0
        if s < 1.0:
            r = 1.0 / s
            whole = int(r + 0.5)
            if abs(r - whole) < 0.05:
                s = 1.0 / whole
        out.append(s)
    return out[1], out[0]


def _warp_brick(da: xr.DataArray, src: _Scene, brick: Dict[str, Any], res: float, method: str, nodata: int,
                n_jobs: int) -> xr.DataArray:
    """The scene warped to the whole image of FORCE (``warp_from_brick_to_unknown_brick``), lazily: the coordinates are exact
    (the ``GDALGenImgProjTransform`` that FORCE gives the warper, not the approximation of ``gdalwarp``), the kernel scale the
    one of FORCE's call, a cell outside the source is ``nodata``."""
    from ._warp import _grid, to_grid
    t = Affine(res, 0.0, brick["ulx"], 0.0, -res, brick["uly"])
    da = da.chunk({d: (-1 if d not in ("y", "x") else 2048) for d in da.dims})
    return to_grid(da, _grid(t, (brick["ny"], brick["nx"]), brick["crs"]), method, tolerance=0, n_threads=n_jobs,
                   nodata=nodata, dtype="int16",
                   kernel_scales=_force_scales(src.shape, (brick["ny"], brick["nx"])))


def _cut(warped: xr.DataArray, brick: Dict[str, Any], row0: int, col0: int, rows: int, cols: int, nodata: int) -> np.ndarray:
    """The cells ``[row0, row0 + rows) x [col0, col0 + cols)`` of the warped image (``(..., rows, cols)``); the cells outside
    it, which FORCE's tile does not read, are ``nodata`` (``tile_level2``)."""
    lead = tuple(warped.sizes[d] for d in warped.dims if d not in ("y", "x"))
    out = np.full(lead + (rows, cols), nodata, dtype=np.int16)
    r0, r1 = max(row0, 0), min(row0 + rows, brick["ny"])
    c0, c1 = max(col0, 0), min(col0 + cols, brick["nx"])
    if r0 < r1 and c0 < c1:
        got = warped.isel(y=slice(r0, r1), x=slice(c0, c1))
        out[..., r0 - row0:r1 - row0, c0 - col0:c1 - col0] = np.asarray(got.values, dtype=np.int16).reshape(
            lead + (r1 - r0, c1 - c0))
    return out


def _writer(path: Path, rows: int, cols: int, count: int, crs: CRS, transform: Affine, nodata: int):
    return rasterio.open(path, "w", dtype="int16", count=count, width=cols, height=rows, crs=crs, transform=transform,
                         nodata=nodata, **_GTIFF)


def _finish(dst, product: str, names: Sequence[str], tags: Sequence[Dict[str, str]]) -> None:
    for i, (name, t) in enumerate(zip(names, tags), 1):
        dst.set_band_description(i, name)
        dst.update_tags(i, ns="FORCE", **t)
    dst.update_tags(ns="FORCE", **_file_tags(product))


def to_force_cube(scene: Any, root: Any, *, grid: Any, resampling: str = "cubic", max_cloud_tile: Optional[float] = None,
                  resolution: Optional[float] = None, tiles: Any = None, sensor: Optional[str] = None, date: Any = None,
                  merge: bool = True, n_jobs: int = 8, verbose: bool = False) -> Dict[str, Dict[str, Any]]:
    """A Level 2 scene reprojected to a datacube grid and cut into tiles, as ``force-l2ps`` writes them.

    This is what the L2PS does after the correction with ``DO_REPROJ = TRUE`` and ``DO_TILE = TRUE``: the BOA and the QAI are
    warped to the grid, cut into the tiles the scene touches and written as FORCE's files, ``<root>/X0031_Y0024/<YYYYMMDD>_LEVEL2_<SENSOR>_BOA.tif`` and
    ``..._QAI.tif``, which ``zeit.load_force_ard`` and FORCE's higher-level modules read. ``datacube-definition.prj`` goes in
    ``root`` (or in the folder of the continent). A tile with no valid pixel is not written.

    Parameters
    ----------
    scene
        What ``zeit.level2`` made: the Dataset it returns, or the folder it was saved in (``boa.tif``, ``qai.tif``; the sensor
        and the date from the ``.zeit-level2.json`` of ``zeit.level2_series``, or ``sensor=`` and ``date=``). Also a Level 2
        product of FORCE that has not been reprojected (``DO_REPROJ = FALSE``): its BOA file, or the folder with it; the band
        metadata of the file is copied.
    root
        The folder of the datacube (created).
    grid
        The grid, anything ``zeit.datacube_grid`` takes: the dict it returns, a datacube folder or ``datacube-definition.prj``,
        or ``"GLANCE7"`` (FORCE's seven continental cubes: one is written, in the folder ``europe``, ``africa``..., for each
        continent the scene touches, see ``zeit.datacube_continents``) or ``"GLANCE7-EU"`` (one continent).
    resampling
        ``"cubic"`` (``RESAMPLING = CC``, the default), ``"bilinear"`` (``BL``) or ``"nearest"`` (``NN``) of the BOA, GDAL's
        warper with exact coordinates; the QAI is always nearest. ``"CC"``, ``"BL"`` and ``"NN"`` are accepted.
    max_cloud_tile
        ``MAX_CLOUD_COVER_TILE``, percent: a tile whose cloud, cloud buffer, cirrus or cloud shadow cover more than that of its
        valid pixels is not written. Default: no limit.
    resolution
        The cell of the cube in map units. Default: the grid's ``resolution`` if it has one, else 10 m for Sentinel-2 and 30 m for
        Landsat (the values of ``RESOLUTION_SENTINEL2`` and ``RESOLUTION_LANDSAT`` in FORCE's parameter files). The tile size
        must be a multiple of it.
    tiles
        FORCE's ``FILE_TILE``: a ``.til`` file or a list of ``(x, y)`` tile IDs; only these tiles are written.
    sensor, date
        When the scene does not carry them (``"SEN2B"``; ``"2023-07-28T13:22:39"``).
    merge
        As FORCE does, a file of the same sensor and day that is already in the tile is merged with the new one (the BOA is the
        mean of two valid values, truncated; the QAI the most restrictive flags). ``False`` writes over it.
    n_jobs
        Threads of the warp.

    Returns
    -------
    dict
        For each cube written, the key being its folder: ``written`` (the tile names), ``empty`` (tiles of the box of the scene
        with no valid pixel), ``cloudy`` (``{tile: cloud percent}`` of the tiles over ``max_cloud_tile``) and ``files``.

    Notes
    -----
    The scene is warped as one image, as FORCE does (lazily, in blocks of the source it needs), and each tile, and each strip of
    a tile, is cut from it. The coordinates are those of the PROJ of the machine: a different PROJ version moves them by up to
    a fraction of a millimetre, which changes a BOA value by 1 in about 1 pixel in 4000 and a QAI class where a pixel centre
    falls exactly on the edge of a source pixel. Landsat and the other products of ``force-l2ps`` (``DST``, ``VZN``, ``HOT``,
    ``AOD``, ``WVP``, ``OVV``) are not written.

    Examples
    --------
    >>> l2 = zeit.level2(safe, dem=dem)
    >>> zeit.to_force_cube(l2, "cube", grid="GLANCE7", resampling="cubic", max_cloud_tile=75)
    >>> zeit.to_force_cube("l2_20230728", "cube", grid=zeit.datacube_grid(projection="EPSG:3035", tile_size=30000))
    """
    method = _RESAMPLING.get(str(resampling).lower())
    if method is None:
        raise ValueError(f"resampling is 'cubic' (CC), 'bilinear' (BL) or 'nearest' (NN), got {resampling!r}")
    if max_cloud_tile is not None and not (1 <= float(max_cloud_tile) <= 100):
        raise ValueError("max_cloud_tile is a percentage in [1, 100]")
    src = _read_scene(scene, sensor, date)
    names, btags = _band_tags(src)
    root = Path(os.path.expanduser(os.fspath(root)))
    maxtc = 100.0 if max_cloud_tile is None else float(np.float32(max_cloud_tile))
    allow = None
    if tiles is not None:
        allow = set(_read_til(Path(tiles))) if isinstance(tiles, (str, os.PathLike)) else {(int(a), int(b)) for a, b in tiles}
    footprint = (*src.footprint(), src.crs)
    if _is_def_system(grid):
        s = _system(grid)
        if s[1] is None:
            conts = datacube_continents(grid, like=footprint)
            cubes = [datacube_grid(projection=f"{s[0]}-{c}", resolution=resolution) for c in conts]
        else:
            cubes = [datacube_grid(projection=grid, resolution=resolution)]
            if s[1] not in datacube_continents(s[0], like=footprint):
                warnings.warn(f"the scene is not in {cubes[0]['name']}: nothing is written (FORCE skips the cube)",
                              stacklevel=2)
                cubes = []
    elif isinstance(grid, dict) and "wkt" in grid:
        cubes = [dict(grid)]
    else:
        cubes = [datacube_grid(grid)]
    res = resolution
    result: Dict[str, Dict[str, Any]] = {}
    for g in cubes:
        r = float(g.get("resolution") if res is None and g.get("resolution") else (res or _RES.get(src.sensor[:3], 10.0)))
        _check_multiple(tuple(g["tile_size"]), r, "TILE_SIZE", "RESOLUTION")
        folder = root / g["folder"] if g.get("folder") else root
        folder.mkdir(parents=True, exist_ok=True)
        _write_definition(folder, g)
        result[str(folder)] = _one_cube(src, g, folder, r, method, maxtc, allow, names, btags, merge, n_jobs, verbose)
    return result


def _one_cube(src: _Scene, g: Dict[str, Any], folder: Path, res: float, method: str, maxtc: float, allow: Any,
              names: Sequence[str], btags: Sequence[Dict[str, str]], merge: bool, n_jobs: int, verbose: bool) -> Dict[str, Any]:
    brick = _brick(src, g, res)
    x0, x1, y0, y1 = _extent(src, g)
    tcols = int(math.floor(g["tile_size"][0] / res))
    trows = int(math.floor(g["tile_size"][1] / res))
    out: Dict[str, Any] = {"written": [], "empty": [], "cloudy": {}, "files": []}
    crs = CRS.from_wkt(g["wkt"])
    qai_names, qai_tags = ["Quality assurance information"], [{
        "Domain": "QAI", "Wavelength": "1.000", "Wavelength_unit": "unknown", "Scale": "1.000", "Sensor": src.sensor,
        "Date": src.long}]
    stem = f"{src.compact}_LEVEL2_{src.sensor}"
    qai_da = src.qai.rio.write_nodata(_QAI_NODATA)
    boa_da = src.boa
    if boa_da.rio.nodata is None:
        boa_da = boa_da.rio.write_nodata(BOA_NODATA)
    qai_warped = _warp_brick(qai_da, src, brick, res, "nearest", _QAI_NODATA, n_jobs)
    boa_warped = _warp_brick(boa_da, src, brick, res, method, BOA_NODATA, n_jobs)
    for ty in range(y0, y1 + 1):
        for tx in range(x0, x1 + 1):
            if allow is not None and (tx, ty) not in allow:
                continue
            tulx = g["origin_map"][0] + tx * g["tile_size"][0]
            tuly = g["origin_map"][1] - ty * g["tile_size"][1]
            jstart = int(math.floor((tulx - brick["ulx"]) / res))
            istart = int(math.floor((brick["uly"] - tuly) / res))
            q = _cut(qai_warped, brick, istart, jstart, trows, tcols, _QAI_NODATA)
            q[(q & 1) != 0] = 1                                     # the OFF bit alone (compile_l2_qai)
            valid = (q & 1) == 0
            ndata = int(valid.sum())
            name = _tile_name(tx, ty)
            if ndata == 0:
                out["empty"].append(name)
                continue
            cloudy = valid & ((((q >> 1) & 3) > 0) | (((q >> 3) & 1) != 0))
            ncld = float(cloudy.sum()) / ndata * 100.0
            if ncld > maxtc:
                out["cloudy"][name] = ncld
                continue
            tdir = folder / name
            tdir.mkdir(parents=True, exist_ok=True)
            transform = Affine(res, 0.0, tulx, 0.0, -res, tuly)
            qpath, bpath = tdir / f"{stem}_QAI.tif", tdir / f"{stem}_BOA.tif"
            _write_qai(qpath, q, crs, transform, qai_names, qai_tags, merge)
            _write_boa(bpath, boa_warped, brick, istart, jstart, trows, tcols, crs, transform, names, btags, merge)
            out["written"].append(name)
            out["files"] += [str(qpath), str(bpath)]
            if verbose:
                print(f"{name}: {ncld:.1f} % cloud", flush=True)
    return out


def _write_qai(path: Path, q: np.ndarray, crs: CRS, transform: Affine, names: Sequence[str],
               tags: Sequence[Dict[str, str]], merge: bool) -> None:
    if merge and path.exists():
        with rasterio.open(path) as old_f:
            if old_f.count != 1 or old_f.shape != q.shape:
                raise ValueError(f"{path}: cannot be merged (another number of bands or size)")
            old = old_f.read(1)
        both = (q != _QAI_NODATA) & (old != _QAI_NODATA)
        merged = np.where(both, _qai_merge(q, old), np.where((q == _QAI_NODATA) & (old != _QAI_NODATA), old, q))
        q = merged.astype(np.int16)
    part = path.with_name(path.name + ".part")
    with _writer(part, q.shape[0], q.shape[1], 1, crs, transform, _QAI_NODATA) as dst:
        dst.write(q, 1)
        _finish(dst, "QAI", names, tags)
    os.replace(part, path)


def _write_boa(path: Path, boa: xr.DataArray, brick: Dict[str, Any], istart: int, jstart: int, rows: int, cols: int,
               crs: CRS, transform: Affine, names: Sequence[str], tags: Sequence[Dict[str, str]], merge: bool) -> None:
    nb = boa.sizes["band"]
    old_f = None
    if merge and path.exists():
        old_f = rasterio.open(path)
        if old_f.count != nb or old_f.shape != (rows, cols):
            old_f.close()
            raise ValueError(f"{path}: cannot be merged (another number of bands or size)")
    step = max(256, (_PIXELS // (nb * cols)) // 256 * 256)
    part = path.with_name(path.name + ".part")
    try:
        with _writer(part, rows, cols, nb, crs, transform, BOA_NODATA) as dst:
            for r in range(0, rows, step):
                n = min(step, rows - r)
                new = _cut(boa, brick, istart + r, jstart, n, cols, BOA_NODATA)
                if old_f is not None:
                    old = old_f.read(window=Window(0, r, cols, n))
                    both = (new != BOA_NODATA) & (old != BOA_NODATA)
                    mean = np.trunc((new.astype(np.float32) + old.astype(np.float32)) / 2.0).astype(np.int16)
                    new = np.where(both, mean, np.where((new == BOA_NODATA) & (old != BOA_NODATA), old, new)).astype(np.int16)
                dst.write(new, window=Window(0, r, cols, n))
            _finish(dst, "BOA", names, tags)
    finally:
        if old_f is not None:
            old_f.close()
    os.replace(part, path)
