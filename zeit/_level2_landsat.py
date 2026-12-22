# SPDX-License-Identifier: GPL-3.0-or-later
"""The atmospheric correction of a Landsat 4-9 Level 1 scene: the Landsat side of ``zeit.level2`` (the engine,
``_landsat_arrays``, gives arrays).

What FORCE's ``force-l2ps`` does for one image (``zeit._core.l2scene``, a port of FORCE 3.11.00 by David Frantz,
GPL-3.0-or-later), on a folder of a Collection 2 Level 1 product. ``zeit._landsat_l1`` reads the MTL and the band files;
this module adds what ``zeit._level2`` adds for Sentinel-2:

* the geography: longitude and latitude of the corners of the coarse grid and of the other points the core asks for, from
  the CRS of the band files (never guessed from the MTL: USGS distributes the southern hemisphere in the northern UTM
  zone, with negative ``y``);
* the DEM and the GSWO on the 30 m grid of the scene;
* the cloud, shadow, snow and water flags of Zeit's Fmask 4.7, at 30 m, on the TOA of ``prepare_landsat`` (reflectance and
  brightness temperature), with the sun of the MTL;
* the water vapour, which Landsat cannot measure: a constant or FORCE's tables, given by the user.
"""

import glob
import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
import rasterio

from . import _core
from ._landsat_l1 import LandsatL1, read_landsat_l1
from ._level2 import (DEM_NODATA, _buffer_m, _check_cirrus, _cirrus_info, _dataset, _plain, _toa_coregister, _warp_dem, _warp_gswo)

#: FORCE's name of the sensor and the name the Fmask has for it.
_FMASK_SENSOR = {"LND04": "L_TM", "LND05": "L_TM", "LND07": "L_ETM_PLUS", "LND08": "L_OLI_TIRS", "LND09": "L_OLI_TIRS"}
#: The range of ``WATER_VAPOR`` of FORCE's parameter file, in cm.
_WVP_RANGE = (0.0, 15.0)
_PROVENANCE = ("Landsat Level 1 to Level 2: the atmospheric correction of FORCE's force-l2ps (Frantz 2019, Remote Sensing "
               "11:1124; FORCE 3.11.00, David Frantz, GPL-3.0-or-later) ported to the Zeit core, with the cloud, shadow, snow "
               "and water flags of Zeit's Fmask 4.7 port (Qiu, Zhu and Woodcock 2019, Remote Sensing of Environment "
               "231:111205) unless flags were given or the Fmask was switched off")


def _water_vapor(value: Any) -> Tuple[float, Optional[str]]:
    """``water_vapor`` as ``(cm, None)`` or ``(0, folder of the WVP tables)``."""
    if value is None:
        raise ValueError(
            "zeit.level2: a Landsat scene needs water_vapor=: Landsat has no water vapour band. Pass the precipitable water "
            "in cm (a number from 0 to 15) or the folder of FORCE's WVP_*.txt tables (DIR_WVPLUT). FORCE with "
            "WATER_VAPOR = NULL uses 0 cm, that is, no correction of the water vapour: pass water_vapor=0 for that")
    if isinstance(value, (str, os.PathLike)):
        folder = os.path.expanduser(os.fspath(value))
        if not os.path.isdir(folder):
            raise ValueError(f"zeit.level2: water_vapor={value!r} is not a folder (of FORCE's WVP_*.txt tables); for a "
                             "constant pass a number of cm")
        if not glob.glob(os.path.join(glob.escape(folder), "WVP_*.txt")):
            raise ValueError(f"zeit.level2: water_vapor: no WVP_*.txt in {folder}")
        return 0.0, folder
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"zeit.level2: water_vapor must be a number of cm or a folder of WVP tables, got {value!r}")
    v = float(value)
    if not (np.isfinite(v) and _WVP_RANGE[0] <= v <= _WVP_RANGE[1]):
        raise ValueError(f"zeit.level2: water_vapor must be from {_WVP_RANGE[0]:g} to {_WVP_RANGE[1]:g} cm, got {value!r}")
    return v, None


def _scene(folder: Any, max_tier: int) -> LandsatL1:
    """The ``LandsatL1`` of ``folder`` (or ``folder`` itself), its tier within ``max_tier``."""
    if isinstance(max_tier, bool) or max_tier not in (1, 2, 3):
        raise ValueError(f"zeit.level2: max_tier must be 1, 2 or 3 (FORCE's TIER), got {max_tier!r}")
    if not isinstance(folder, LandsatL1):
        return read_landsat_l1(folder, max_tier=max_tier)
    if folder.tier > max_tier:
        raise ValueError(f"{folder.path}: the tier of the product is {folder.tier}, above max_tier={max_tier}")
    return folder


def _descriptor(scene: LandsatL1, max_tier: int) -> Dict[str, Any]:
    """``_core.l2scene.describe_landsat`` of the scene, with the CRS of the band files and the fields of the Python reader."""
    desc = dict(_core.l2scene.describe_landsat(scene.mtl.read_bytes(), str(scene.path), int(max_tier)))
    names = [b["name"] for b in scene.desc["bands"]]
    if names != list(desc["domains"]) or [b["band"] for b in scene.desc["bands"]] != list(desc["orig_band"]):
        raise ValueError(f"{scene.path}: the bands of the reader {names} are not those of the core {list(desc['domains'])}")
    desc.update(crs=scene.crs, epsg=scene.desc["epsg"])
    return desc


def _grid(scene: LandsatL1):
    """The grid (``_warp.Grid``) of the band files."""
    from ._load import grid_of

    return grid_of(str(scene.bands[0]))


def _to_geo(crs: Any):
    """``(x, y) -> (lon, lat)`` of the map points of ``crs``."""
    from rasterio.warp import transform

    def to_geo(x: float, y: float) -> Tuple[float, float]:
        lon, lat = transform(crs, "EPSG:4326", [x], [y])
        return lon[0], lat[0]

    return to_geo


def _geography(desc: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Longitude and latitude of the corners ``desc["geo_grid"]`` lists, row by row."""
    from rasterio.warp import transform

    ulx, uly, res, nx, ny = desc["geo_grid"]
    j, i = np.meshgrid(np.arange(nx), np.arange(ny))
    lon, lat = transform(desc["crs"], "EPSG:4326", (ulx + j.ravel() * res).tolist(), (uly - i.ravel() * res).tolist())
    return np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)


def _glo30(scene: LandsatL1):
    """The Copernicus GLO-30 DEM of the footprint of the scene (``download_dem`` of its box)."""
    from rasterio.warp import transform_bounds

    from ._s2fetch import download_dem

    g = _grid(scene)
    h, w = g.shape
    t = g.transform
    xs, ys = (t.c, t.c + t.a * w), (t.f, t.f + t.e * h)
    return download_dem(transform_bounds(g.crs, "EPSG:4326", min(xs), min(ys), max(xs), max(ys), densify_pts=101))


def fmask_flags_landsat(
    scene: LandsatL1,
    desc: Dict[str, Any],
    dn: np.ndarray,
    toa: np.ndarray,
    qai: np.ndarray,
    *,
    dem: Optional[np.ndarray] = None,
    gswo: Any = None,
    compat: bool = False,
    n_jobs: int = 8,
    cloud_buffer: float = 300.0,
    shadow_buffer: float = 90.0,
    snow_buffer: float = 30.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """The cloud, shadow, snow and water bits of the QAI (``int16`` ``(nrows, ncols)``, 30 m) from Zeit's Fmask 4.7, and a
    dict of what it did.

    ``dn`` is ``(nb, nrows, ncols)``; ``toa`` and ``qai`` are those of ``prepare_landsat`` (reflectance times 10000 and the
    temperature in kelvin times 100). The Fmask reads the brightness temperature in hundredths of a degree Celsius, -9999 in
    every band where a band has no data, and the saturation flags of the visible bands (the DN at the saturation value). The
    sun is that of the MTL (one pair for the scene); no view angles (the Landsat route of the Fmask reads none). ``dem`` is
    an array on the grid of the scene, ``DEM_NODATA`` where it has none; ``gswo`` a raster or a ``uint8`` array (percent).
    """
    cloud_buffer = _buffer_m("cloud_buffer", cloud_buffer)
    shadow_buffer = _buffer_m("shadow_buffer", shadow_buffer)
    snow_buffer = _buffer_m("snow_buffer", snow_buffer)
    fr = _core.fmask_run
    nr, nc = desc["nrows"], desc["ncols"]
    domains = list(desc["domains"])
    sensor = _FMASK_SENSOR[desc["sensor"]]
    zen_mtl, azi_mtl = scene.desc.get("sun_elevation"), scene.desc.get("sun_azimuth")
    if zen_mtl is None or azi_mtl is None:
        raise ValueError(f"{scene.mtl}: no SUN_ELEVATION or SUN_AZIMUTH, which the Fmask needs")
    zen, azi = 90.0 - float(zen_mtl), float(azi_mtl)

    toa = toa.reshape((len(domains), nr, nc))
    off = (qai.reshape(nr, nc) & 1) != 0
    used = ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"] + (["CIRRUS"] if "CIRRUS" in domains else []) + ["TEMP"]
    for name in used:
        off |= toa[domains.index(name)] == -9999

    def band(name: str) -> np.ndarray:
        a = toa[domains.index(name)].astype(np.float32)
        if name == "TEMP":
            a -= np.float32(27315.0)  # kelvin x 100 to degrees Celsius x 100
        a[off] = -9999
        return a.ravel()

    satu = {k: np.ascontiguousarray(dn[domains.index(n)] >= desc["sat"], dtype=np.uint8).ravel()
            for k, n in (("blue", "BLUE"), ("green", "GREEN"), ("red", "RED"))}
    cirrus = band("CIRRUS") if "CIRRUS" in domains else np.zeros(0, np.float32)

    kw: Dict[str, Any] = {}
    if dem is not None:
        d = np.asarray(dem, dtype=np.float32)
        if d.shape != (nr, nc):
            raise ValueError(f"dem has shape {d.shape}, expected the grid of the scene {(nr, nc)}")
        d = np.ascontiguousarray(np.where(d == DEM_NODATA, np.float32(np.nan), d), dtype=np.float32)
        slope, aspect = fr.slope_aspect_deg(d.ravel(), nr, nc, float(desc["res"]))
        kw.update(dem=d.ravel(), slope=slope, aspect=aspect)
    if gswo is not None:
        g = np.asarray(gswo, dtype=np.uint8) if isinstance(gswo, np.ndarray) else _warp_gswo(gswo, _grid(scene))
        if g.shape != (nr, nc):
            raise ValueError(f"gswo has shape {g.shape}, expected the grid of the scene {(nr, nc)}")
        kw.update(gswo=np.ascontiguousarray(g).ravel())

    empty = np.zeros(0, np.float32)
    r = fr.run_fmask(nr, nc, band("BLUE"), band("GREEN"), band("RED"), band("NIR"), band("SWIR1"), band("SWIR2"), cirrus,
                     satu["blue"], satu["green"], satu["red"], empty, empty, zen, azi, compat, False,
                     sensor=sensor, bt=band("TEMP"), **kw)
    q = fr.to_qai(nr, nc, 1, float(desc["res"]), r["mask"], r["pcloud"], r["water"], r["psnow"], r["pshadow"], cloud_buffer,
                  int(n_jobs), shadow_buffer, snow_buffer)
    flags = np.ascontiguousarray(q, dtype=np.int16).reshape(nr, nc)

    obs = np.asarray(r["mask"]).astype(bool)
    n_obs = max(int(obs.sum()), 1)
    frac = lambda a: float(np.asarray(a).astype(bool)[obs].sum()) / n_obs
    info = dict(
        sum_clr=r["sum_clr"], few_clear=r["few_clear"], match_skipped=r["match_skipped"], clr_pct=r["clr_pct"],
        observed=float(obs.mean()), cloud=frac(r["pcloud"]), shadow=frac(r["pshadow"]), snow=frac(r["psnow"]),
        water=frac(r["water"]), sensor=sensor, sun_zenith=zen, sun_azimuth=azi, dem=dem is not None, gswo=gswo is not None,
        compat=bool(compat), grid=(nr, nc), cloud_buffer_m=cloud_buffer, shadow_buffer_m=shadow_buffer,
        snow_buffer_m=snow_buffer,
    )
    return flags, info


def _landsat_arrays(
    scene: Any,
    *,
    water_vapor: Any = None,
    max_tier: int = 1,
    impulse_noise: bool = True,
    dem: Any = None,
    flags: Optional[np.ndarray] = None,
    dobrdf: bool = True,
    dotopo: bool = True,
    doaod: bool = True,
    doenv: bool = True,
    domulti: bool = True,
    erase_cloud: bool = False,
    dem_resampling: str = "bilinear",
    n_jobs: int = 8,
    geography: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    sun: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    brdf_table: Optional[np.ndarray] = None,
    fmask: bool = True,
    gswo: Any = None,
    fmask_compat: bool = False,
    reference: Any = None,
    coreg_band: Optional[str] = None,
    coreg_ref_band: Any = None,
    cloud_buffer: float = 300.0,
    shadow_buffer: float = 90.0,
    snow_buffer: float = 30.0,
    cirrus: bool = True,
    cirrus_buffer: float = 0.0,
) -> Dict[str, Any]:
    """The Level 2 products of a Landsat scene, as ``_level2_arrays`` gives those of Sentinel-2: ``boa``
    ``(6, nrows, ncols)`` ``int16`` (reflectance x 10000, ``-9999`` no data), ``qai``, ``dst``, ``vzn``, ``hot``, ``aod``,
    ``wvp`` ``(nrows, ncols)`` and the other values of the core, ``desc`` and, when the Fmask ran, ``fmask``.

    ``scene`` is the folder or a ``LandsatL1``. ``flags``: the cloud, shadow, snow and water bits of the QAI; without them
    the Fmask makes them (``fmask=False`` runs none) and the core flags the cirrus of OLI (``cirrus``, ``cirrus_buffer``, see
    ``zeit.level2``). ``geography`` replaces the longitude and latitude of the corners,
    ``sun`` the sun angles of the coarse cells, ``brdf_table`` the BRDF factor of every band and cell. ``reference`` moves
    the TOA and the QAI (``_toa_coregister``) between the flags and the correction.
    """
    for name, v in ("cloud_buffer", cloud_buffer), ("shadow_buffer", shadow_buffer), ("snow_buffer", snow_buffer):
        _buffer_m(name, v)
    _check_cirrus(cirrus, cirrus_buffer)
    wvp, wvp_dir = _water_vapor(water_vapor)
    s = _scene(scene, max_tier)
    desc = _descriptor(s, max_tier)
    nr, nc = desc["nrows"], desc["ncols"]
    domains = list(desc["domains"])
    band = None
    if reference is not None:
        coreg_band = "NIR" if coreg_band is None else str(coreg_band).upper()
        allowed = [d for d in domains if d != "TEMP"]
        if coreg_band not in allowed:
            raise ValueError(f"coreg_band must be one of {allowed}, got {coreg_band!r}")
        band = domains.index(coreg_band)
    with rasterio.Env(GDAL_NUM_THREADS=int(n_jobs)):
        dn = np.ascontiguousarray(s.read_dn())
    dem_array = None if dem is None else _warp_dem(dem, _grid(s), dem_resampling)
    lon, lat = geography if geography is not None else _geography(desc)
    lon, lat = np.ascontiguousarray(lon, dtype=np.float64), np.ascontiguousarray(lat, dtype=np.float64)
    mtl, folder, to_geo = s.mtl.read_bytes(), str(s.path), _to_geo(desc["crs"])

    info = None
    if flags is None and fmask:
        p = _core.l2scene.prepare_landsat(mtl, folder, int(max_tier), dn.ravel(), lon, lat, to_geo,
                                          dict(buffer_nodata=False, impulse=bool(impulse_noise), n_jobs=int(n_jobs)))
        flags, info = fmask_flags_landsat(s, desc, dn, p["toa"], p["qai"], dem=dem_array, gswo=gswo, compat=fmask_compat,
                                          n_jobs=n_jobs, cloud_buffer=cloud_buffer, shadow_buffer=shadow_buffer,
                                          snow_buffer=snow_buffer)
        del p

    f = np.zeros(0, dtype=np.int16) if flags is None else np.ascontiguousarray(flags, dtype=np.int16).ravel()
    d = np.zeros(0, dtype=np.float32) if dem_array is None else dem_array.ravel()
    params = dict(domulti=domulti, doenv=doenv, doatmo=True, dotopo=dotopo, dobrdf=dobrdf, erase_cloud=erase_cloud,
                  doaod=doaod, odst=True, ovzn=True, ohot=True, oaod=True, owvp=True, dem_nodata=DEM_NODATA,
                  buffer_nodata=False, impulse=bool(impulse_noise), wvp=wvp, wvp_dir=wvp_dir, wvp_strict=False,
                  n_jobs=int(n_jobs))
    # only when the Fmask ran, and only for a sensor with the cirrus band
    detect = bool(cirrus) and info is not None and "CIRRUS" in domains
    params["cirrus_buffer"] = float(cirrus_buffer) if detect else None
    kw: Dict[str, Any] = {}
    if sun is not None:
        kw.update(sun_zen=np.ascontiguousarray(sun[0], dtype=np.float32), sun_azi=np.ascontiguousarray(sun[1], dtype=np.float32))
    if brdf_table is not None:
        kw.update(brdf=np.ascontiguousarray(brdf_table, dtype=np.float32).ravel())
    coreg_info: Dict[str, Any] = {}
    if reference is not None:
        shape3 = (len(domains), nr, nc)

        def hook(toa: np.ndarray, qai: np.ndarray):
            toa, qai, found = _toa_coregister(toa.reshape(shape3), qai.reshape(nr, nc), desc, reference, band,
                                              coreg_ref_band, n_jobs)
            coreg_info.update(found)
            return np.ascontiguousarray(toa, dtype=np.int16).ravel(), np.ascontiguousarray(qai, dtype=np.int16).ravel()

        kw.update(toa_hook=hook)
    out = _core.l2scene.run_landsat(mtl, folder, int(max_tier), dn.ravel(), f, d, lon, lat, to_geo, params, **kw)
    if reference is not None:
        out["coreg"] = coreg_info
    shape = (nr, nc)
    for k in ("qai", "dst", "vzn", "hot", "aod", "wvp"):
        if k in out:
            out[k] = out[k].reshape(shape)
    out["boa"] = out["boa"].reshape((-1,) + shape)
    out["desc"] = desc
    out["scene"] = s
    out["water_vapor_source"] = "constant" if wvp_dir is None else wvp_dir
    if info is not None:
        if detect:
            info.update(_cirrus_info(out["qai"], cirrus_buffer))
        out["fmask"] = info
    return out


def landsat_level2(folder: Any, dem: Any, *, merge: Optional[str], **kw: Any):
    """``zeit.level2`` for a Landsat Level 1 folder: the arguments are those of ``_landsat_arrays``, checked, and the result
    is the Dataset."""
    if merge is not None:
        raise ValueError("zeit.level2: merge is for Sentinel-2 only (it merges its 20 m bands to 10 m)")
    if isinstance(dem, str) and dem.lower() == "glo30":
        # the arguments are checked before the download
        _water_vapor(kw.get("water_vapor"))
        folder = _scene(folder, kw.get("max_tier", 1))
        dem = _glo30(folder)
    out = _landsat_arrays(folder, dem=dem, **kw)
    desc, scene = out["desc"], out["scene"]
    head = {"sensor": _plain(desc["sensor"])}
    extra = dict(product=str(scene.desc["product"]), wrs=scene.desc["wrs"], tier=int(desc["tier"]),
                 water_vapor_source=out["water_vapor_source"])
    return _dataset(out, desc, list(out["boa_domain"]), list(desc["domains"]).index("GREEN"), head, extra, None,
                    kw.get("reference"), _PROVENANCE)
