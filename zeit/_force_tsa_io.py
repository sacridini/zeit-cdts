"""``zeit.save_force_tsa``: Zeit's time series analysis products written as FORCE's higher-level TSA writes them.

The names, the layout and the values are those of FORCE 3.11.00 (David Frantz, GPL-3.0-or-later,
https://github.com/davidfrantz/force): the file name ``<YYYYMMDD>-<YYYYMMDD>_<DDD>-<DDD>_HL_TSA_<TARGET>_<INDEX>_<PRODUCT>.tif``,
the band descriptions and the band metadata (``compile_tsa_brick`` and ``compile_tsa`` of ``tsa-hl.c``), the 16-bit integer
products (``stm-hl.c``, ``fold-hl.c``, ``trend-hl.c``, ``polar-hl.c``), the tile folders and the datacube definition
(``cube-cl.c``) and the GeoTIFF (``brick_io-cl.cpp`` and the default options of ``gdalopt-cl.c``).

Copyright (C) 2013-2022 David Frantz, FORCE, GPL-3.0-or-later (https://github.com/davidfrantz/force).
"""

import functools
import re
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xarray as xr

from ._force_ard import FORCE_RADAR, FORCE_SENSORS, _CUM, _DEFINITION, _force_doy, read_datacube_definition

_NODATA = -9999
_SCALE = "10000.000"                  # FORCE sets this scale on every ARD and copies it into the products (radar: left out here)
_BLEND = "BLEND"

TREND_BANDS = ("MEAN", "OFFSET", "SLOPE", "PCT_GAIN", "ABS_GAIN", "RSQ", "SIG", "RMSE", "MAE", "MAXRES", "NUM", "LENGTH")
_TREND_VARS = ("mean", "offset", "slope", "pct_gain", "abs_gain", "rsq", "sig", "rmse", "mae", "maxe", "num", "len")
CAT_BANDS = (("CHANGE", "LOSS", "YEAR-OF-CHANGE")
             + tuple(f"{p}-{b.replace('_', '-')}" for p in ("TOTAL", "BEFORE", "AFTER") for b in TREND_BANDS))
_CAT_VARS = (("change", "loss", "change_time")
             + tuple(f"{p}_{v}" for p in ("total", "before", "after") for v in _TREND_VARS))

# the products of FORCE's TSA the writer knows, by the dimension that labels their bands
_FOLDS = {"FBY": "year", "FBQ": "quarter", "FBM": "month", "FBW": "week", "FBD": "doy"}
_TRENDS = ("TRY", "TRQ", "TRM", "TRW", "TRD")
_CATS = ("CAY", "CAQ", "CAM", "CAW", "CAD")
_SERIES = ("TSS", "NRT", "TSI", "PCX", "PCY")
# the first ten polar metrics are dates: FORCE counts them in days from 1 January of the first year (Zeit: of the band's
# year), and the trend of the first nine treats them as continuous days (``in_ce`` of ``trend-hl.c``)
_POL_DATES = ("DEM", "DLM", "DPS", "DSS", "DMS", "DES", "DEV", "DAV", "DLV", "DPY")
_POL_IN_CE = _POL_DATES[:9]
_FIXED_STATS = {"min": "MIN", "max": "MAX", "range": "RNG", "iqr": "IQR", "mean": "AVG", "std": "STD", "skew": "SKW",
                "kurtosis": "KRT", "count": "NUM", "median": "Q50"}
_PERIOD_UNIT = {"year": "year", "quarter": "quarter", "month": "month", "week": "week", "doy": "day of year"}

_LANDSAT_NAMES = ("LND04", "LND05", "LND07", "LND08", "LND09", "LNDLG")
_SEN2_NAMES = ("SEN2A", "SEN2B", "SEN2C", "SEN2D", "SEN2L")
_MODIS_NAMES = ("MOD01", "MOD02", "MODIS")

PRODUCTS = _SERIES + ("STM",) + tuple(_FOLDS) + _TRENDS + _CATS + ("POL", "TRO", "CAO", "PCT")


def _polar_names() -> Tuple[str, ...]:
    from ._tsa import POLAR_NAMES

    return tuple(POLAR_NAMES)


# ---- names -----------------------------------------------------------------------------------------------------------

def target_sensor(sensors: Any) -> str:
    """The ``<TARGET>`` of the file names for these input sensors: FORCE's ``TARGET_SENSOR``.

    FORCE does not derive it: ``TARGET_SENSOR`` is a parameter, a key of ``sensors.json`` whose bands are the ones the input
    sensors have in common. This is the choice for the usual cases: one sensor is its own target (``SEN2A``, ``LND08``);
    several of one family are the generic sensor of the family (``SEN2L``, ``LNDLG``, ``MODIS``); Landsat, Sentinel-2 and
    MODIS mixed have the six Landsat bands in common, which is ``LNDLG``. Several radar sensors are ``FULLP`` (VV, VH, HH,
    HV), ``VVVHP`` (VV, VH) if that one is among them. Any other combination needs ``target=``.
    """
    names: List[str] = []
    for s in ([sensors] if isinstance(sensors, str) else list(sensors)):
        s = str(s).strip()
        if s not in FORCE_SENSORS:
            raise ValueError(f"unknown sensor {s!r}; FORCE's: {', '.join(FORCE_SENSORS)}")
        n = FORCE_SENSORS[s][0]
        if n not in names:
            names.append(n)
    if not names:
        raise ValueError("no sensors to name the target of the files: pass target=")
    if len(names) == 1:
        return names[0]
    if all(n in FORCE_RADAR for n in names):                # FORCE needs a target with the bands they share
        return "VVVHP" if "VVVHP" in names else "FULLP"
    if all(n in _SEN2_NAMES for n in names):
        return "SEN2L"
    if all(n in _LANDSAT_NAMES for n in names):
        return "LNDLG"
    if all(n in _MODIS_NAMES for n in names):
        return "MODIS"
    if all(n in _LANDSAT_NAMES + _SEN2_NAMES + _MODIS_NAMES for n in names):
        return "LNDLG"
    raise ValueError(f"no generic FORCE sensor for the combination {names}: pass target= (FORCE's TARGET_SENSOR)")


def _force_date(doy: int) -> Tuple[int, int]:
    """Month and day of FORCE's day of year (365 days: 29 February is not there)."""
    month = int(np.searchsorted(_CUM, doy, side="left"))
    return month, int(doy - _CUM[month - 1])


def _long_date(year: int, month: int, day: int) -> str:
    return f"{year:04d}-{month:02d}-{day:02d}T00:00:00.0Z"


def _stat_tag(metric: str) -> str:
    m = str(metric).strip().lower()
    if m in _FIXED_STATS:
        return _FIXED_STATS[m]
    hit = re.fullmatch(r"p(\d{1,3})", m)
    if hit and 1 <= int(hit.group(1)) <= 99:
        return f"Q{int(hit.group(1)):02d}"
    raise ValueError(f"the statistic {metric!r} is not one of FORCE's STM and folds (min, max, range, iqr, mean, std, skew, "
                     "kurtosis, count, median, p1 to p99)")


# ---- the 16-bit integers ---------------------------------------------------------------------------------------------

class _Counter:
    """The values that did not fit 16 bits, per product, to report once."""

    def __init__(self):
        self.wrapped: Dict[str, int] = {}


def _short(x: Any, counter: Optional[_Counter] = None, product: str = "", nan: int = _NODATA) -> np.ndarray:
    """``(short)x`` of a double as FORCE writes it: truncation toward zero, then the low 16 bits (what gcc does on x86-64: a
    value past the range wraps, it does not saturate); a NaN is ``nan`` (the no data value)."""
    x = np.asarray(x, dtype=np.float64)
    bad = ~np.isfinite(x)
    t = np.trunc(np.where(bad, 0.0, x))
    if counter is not None:
        n = int((np.abs(t) > 32767).sum())
        if n:
            counter.wrapped[product] = counter.wrapped.get(product, 0) + n
    t = np.where(np.abs(t) >= 2.0 ** 31, 0.0, t).astype(np.int64)      # past an int, x86 gives INT_MIN: low bits 0
    out = (((t + 32768) & 0xFFFF) - 32768).astype(np.int16)
    out[bad] = nan
    return out


# ---- the grid and the tiles ------------------------------------------------------------------------------------------

def _grid_of(grid: Any, first: Any) -> Dict[str, Any]:
    """The datacube definition ``{wkt, origin_geo, origin_map, tile_size}`` from ``grid`` or from the attrs of the product."""
    if grid is None:
        grid = first
    if isinstance(grid, (xr.DataArray, xr.Dataset)):
        a = grid.attrs
        need = ("force_projection", "origin_geo", "origin_map", "tile_size")
        missing = [k for k in need if k not in a]
        if missing:
            raise ValueError(f"the product has no datacube grid (a cube of zeit.load_force_ard has it in its attrs; missing "
                             f"{', '.join(missing)}): pass grid= (the folder or the datacube-definition.prj of a FORCE "
                             "datacube, or a cube of zeit.load_force_ard)")
        return {"wkt": str(a["force_projection"]), "origin_geo": tuple(float(v) for v in a["origin_geo"]),
                "origin_map": tuple(float(v) for v in a["origin_map"]), "tile_size": tuple(float(v) for v in a["tile_size"])}
    if isinstance(grid, Mapping):
        need = ("wkt", "origin_geo", "origin_map", "tile_size")
        if any(k not in grid for k in need):
            raise ValueError(f"grid= as a dict has {', '.join(need)} (as read_datacube_definition returns it)")
        return {"wkt": str(grid["wkt"]), "origin_geo": tuple(float(v) for v in grid["origin_geo"]),
                "origin_map": tuple(float(v) for v in grid["origin_map"]),
                "tile_size": tuple(float(v) for v in grid["tile_size"])}
    p = Path(grid)
    if p.is_file():
        if p.name != _DEFINITION:
            raise ValueError(f"{p}: FORCE's datacube definition is a file named {_DEFINITION}")
        p = p.parent
    return read_datacube_definition(p)


def _write_definition(root: Path, grid: Dict[str, Any]) -> None:
    """``write_datacube_def`` of ``cube-cl.c``: written only when the file is not there."""
    path = root / _DEFINITION
    if path.exists():
        return
    text = (f"PROJECTION = {grid['wkt']}\nORIGIN_GEO_X = {grid['origin_geo'][0]:f}\nORIGIN_GEO_Y = {grid['origin_geo'][1]:f}\n"
            f"ORIGIN_MAP_X = {grid['origin_map'][0]:f}\nORIGIN_MAP_Y = {grid['origin_map'][1]:f}\n"
            f"TILE_SIZE_X = {grid['tile_size'][0]:f}\nTILE_SIZE_Y = {grid['tile_size'][1]:f}\n")
    path.write_text(text, encoding="utf-8", newline="\n")


def _layout(first: Any, grid: Dict[str, Any], wanted: Optional[Sequence[str]]):
    """The tiles of the grid the cube touches: ``[(tx, ty, ys, xs, row0, col0)]`` (``ys`` and ``xs`` the pixels of the cube,
    ``row0`` and ``col0`` where they go in the tile), the pixels of a tile side and the resolution."""
    if "x" not in first.coords or "y" not in first.coords:
        raise ValueError("the product has no x and y coordinates to place it on the datacube's tiles")
    x = np.asarray(first["x"].values, dtype=np.float64)
    y = np.asarray(first["y"].values, dtype=np.float64)
    res = first.attrs.get("resolution")
    res_x = abs(x[1] - x[0]) if len(x) > 1 else (float(res[0]) if res is not None else None)
    res_y = abs(y[1] - y[0]) if len(y) > 1 else (float(res[1]) if res is not None else None)
    if res_x is None or res_y is None:
        raise ValueError("a product of one pixel needs attrs['resolution'] to be placed on the tiles")
    if len(y) > 1 and y[1] > y[0]:
        raise ValueError("the product's y coordinates must decrease (north up), as FORCE's tiles do")
    if abs(res_x - res_y) > 1e-6 * res_x:
        raise ValueError(f"FORCE's tiles have square pixels, the product has {res_x} x {res_y}")
    tile_x, tile_y = grid["tile_size"]
    n_x, n_y = tile_x / res_x, tile_y / res_y
    if abs(n_x - round(n_x)) > 1e-6 or abs(n_y - round(n_y)) > 1e-6 or round(n_x) != round(n_y):
        raise ValueError(f"the tile of {tile_x} x {tile_y} does not hold a whole number of pixels of {res_x}")
    n = int(round(n_x))
    ox, oy = grid["origin_map"]
    left, top = x[0] - res_x / 2, y[0] + res_x / 2
    off_x, off_y = (left - ox) / res_x, (oy - top) / res_x
    if abs(off_x - round(off_x)) > 1e-3 or abs(off_y - round(off_y)) > 1e-3:
        raise ValueError("the product's pixels are not on the pixel grid of the datacube (its origin is not a whole number "
                         "of pixels from the datacube's)")
    gx0, gy0 = int(round(off_x)), int(round(off_y))                     # the cube's first pixel in the grid's pixels
    gx1, gy1 = gx0 + len(x), gy0 + len(y)
    out = []
    for ty in range(int(np.floor(gy0 / n)), int(np.floor((gy1 - 1) / n)) + 1):
        for tx in range(int(np.floor(gx0 / n)), int(np.floor((gx1 - 1) / n)) + 1):
            if tx < 0 or ty < 0:
                raise ValueError(f"the product reaches tile X{tx:04d}_Y{ty:04d}, before the datacube's origin")
            if wanted is not None and f"X{tx:04d}_Y{ty:04d}" not in wanted:
                continue
            c0, c1 = max(gx0, tx * n), min(gx1, (tx + 1) * n)
            r0, r1 = max(gy0, ty * n), min(gy1, (ty + 1) * n)
            out.append((tx, ty, slice(r0 - gy0, r1 - gy0), slice(c0 - gx0, c1 - gx0), r0 - ty * n, c0 - tx * n))
    return out, n, res_x


# ---- the products ----------------------------------------------------------------------------------------------------

class _Output:
    """One file: its product code, band descriptions and metadata, and how a tile's values become int16."""

    def __init__(self, product: str, descriptions: List[str], meta: List[Dict[str, str]], fn: Callable[[Any], np.ndarray]):
        self.product, self.descriptions, self.meta, self.fn = product, descriptions, meta, fn


class _Unit:
    """What is sliced by tile (an xarray object) and the files made from the slice."""

    def __init__(self, source: Any, outputs: List[_Output]):
        self.source, self.outputs = source, outputs


def _band_meta(index: str, product: str, wavelength: float, unit: str, sensor: str, date: Tuple[int, int, int]) -> Dict[str, str]:
    # FORCE keeps the wavelength in a 32-bit float (brick_base-cl): 2020.5315 prints as 2020.531
    return {"Domain": f"{index}_{product}", "Wavelength": f"{float(np.float32(wavelength)):.3f}", "Wavelength_unit": unit, "Scale": _SCALE,
            "Sensor": sensor, "Date": _long_date(*date)}


def _period_meta(index: str, product: str, dim: str, labels: Sequence[Any]) -> Tuple[List[str], List[Dict[str, str]]]:
    """Descriptions and metadata of the bands of a fold or of the polar metrics (``compile_tsa``): YEAR-2018, QUARTER-1,
    MONTH-01, WEEK-01, DOY-001."""
    desc, meta = [], []
    for v in labels:
        k = int(round(float(v)))
        if dim == "year":
            d, date = f"YEAR-{k:04d}", (k, 1, 1)
        elif dim == "quarter":
            d, date = f"QUARTER-{k:01d}", (2000, 3 * (k - 1) + 1, 1)
        elif dim == "month":
            d, date = f"MONTH-{k:02d}", (2000, k, 1)
        elif dim == "week":
            d, date = f"WEEK-{k:02d}", (2000, *_force_date((k - 1) * 7 + 1))
        else:
            d, date = f"DOY-{k:03d}", (2000, *_force_date(k))
        desc.append(d)
        meta.append(_band_meta(index, product, float(k), _PERIOD_UNIT[dim], _BLEND, date))
    return desc, meta


def _flat_meta(index: str, product: str, n: int) -> List[Dict[str, str]]:
    """STM, trend and change bands: no date (``compile_tsa``: wavelength 0, unit NA, 2000-01-01)."""
    return [_band_meta(index, product, 0.0, "NA", _BLEND, (2000, 1, 1)) for _ in range(n)]


def _series_meta(index: str, product: str, times: pd.DatetimeIndex, sensors: Optional[Sequence[str]]):
    """TSS and NRT: ``<date>_<sensor>`` and the sensor of each observation; TSI, PCX and PCY: ``<date>`` and BLEND."""
    desc, meta = [], []
    for i, t in enumerate(times):
        stamp = f"{t.year:04d}{t.month:02d}{t.day:02d}"
        doy = _force_doy(t.year, t.month, t.day)
        desc.append(f"{stamp}_{sensors[i]}" if sensors is not None else stamp)
        meta.append(_band_meta(index, product, t.year + (doy - 1) / 365.0, "decimal year",
                               str(sensors[i]) if sensors is not None else _BLEND, (t.year, t.month, t.day)))
    return desc, meta


def _times_of(da: xr.DataArray) -> pd.DatetimeIndex:
    if "time" not in da.coords:
        raise ValueError(f"the {da.dims} product has no time coordinate for the band names")
    t = pd.DatetimeIndex(da["time"].values)
    if t.isna().any():
        raise ValueError("the time coordinate has a missing date")
    return t


def _as_cube(da: xr.DataArray, what: str) -> xr.DataArray:
    """A ``(time, y, x)`` cube: a ``band`` dimension of one is dropped, with more the user chooses."""
    if "band" in da.dims:
        if da.sizes["band"] != 1:
            raise ValueError(f"{what} is one index: choose a band with .sel(band=...)  (it has {list(da['band'].values)})")
        da = da.isel(band=0, drop=True)
    if set(da.dims) != {"time", "y", "x"}:
        raise ValueError(f"{what} needs a (time, y, x) cube, got {da.dims}")
    return da.transpose("time", "y", "x")


def _series_unit(da: xr.DataArray, product: str, index: str, sensors: Optional[Sequence[str]], counter: _Counter) -> _Unit:
    da = _as_cube(da, f"{product}")
    times = _times_of(da)
    per_obs = None
    if product in ("TSS", "NRT"):
        if "sensor" in da.coords and da["sensor"].dims == ("time",):
            per_obs = [str(s) for s in da["sensor"].values]
        elif sensors is not None and len({FORCE_SENSORS[s][0] for s in sensors}) == 1:
            per_obs = [FORCE_SENSORS[sensors[0]][0]] * len(times)
        else:
            raise ValueError(f"{product} names each band <date>_<sensor>: the cube needs the coordinate 'sensor' along time "
                             "(a cube of zeit.load_force_ard has it) or sensors= must be one sensor")
    desc, meta = _series_meta(index, product, times, per_obs)
    nan = 0 if product in ("PCX", "PCY") else _NODATA          # a pixel without any value: 0 in the PCT (FORCE fills it)

    def fn(tile):
        return _short(tile.values, counter, product, nan)
    return _Unit(da, [_Output(product, desc, meta, fn)])


def _metric_name(da: xr.DataArray, metric: Optional[str]) -> Optional[str]:
    if "metric" in da.coords and da["metric"].ndim == 0:
        return str(da["metric"].values)
    return None if metric is None else str(metric)


def _fold_unit(da: xr.DataArray, product: str, index: str, metric: Optional[str], counter: _Counter) -> _Unit:
    """One statistic of ``zeit.temporal_metrics(..., by=)`` (FORCE writes one ``FOLD_TYPE`` a run, whatever the name)."""
    dim = _FOLDS[product]
    if "metric" in da.dims:
        names = [str(m) for m in da["metric"].values]
        if metric is None and len(names) != 1:
            raise ValueError(f"{product}: the product has the statistics {names}, FORCE's fold writes one: choose it with metric=")
        if metric is not None and str(metric) not in names:
            raise ValueError(f"metric {metric!r} is not in the product {names}")
        da = da.sel(metric=str(metric)) if metric is not None else da.isel(metric=0)
    name = _metric_name(da, metric)
    if name is None:
        raise ValueError(f"{product}: say which statistic the product holds with metric= (FORCE's FOLD_TYPE)")
    _stat_tag(name)
    if set(da.dims) != {dim, "y", "x"}:
        raise ValueError(f"{product} needs a product along {dim!r} (zeit.temporal_metrics(..., by={dim!r})), got {da.dims}")
    desc, meta = _period_meta(index, product, dim, da[dim].values)
    key = name.lower()

    def fn(tile):
        x = tile.transpose(dim, "y", "x").values
        out = _stat_short({key: x}, key, True, counter, product)
        if key == "count":
            out = np.where(np.nan_to_num(x, nan=0.0) <= 0, _NODATA, out).astype(np.int16)
        return out
    return _Unit(da.transpose(dim, "y", "x"), [_Output(product, desc, meta, fn)])


def _stat_short(values: Dict[str, np.ndarray], metric: str, fold: bool, counter: _Counter, product: str) -> np.ndarray:
    """One statistic as FORCE writes it (``stm-hl.c``, ``fold-hl.c``) from the float one: truncated, SKW and KRT times 1000
    and clamped to 30000, RNG as the difference of the truncated extremes and (STM) IQR of the truncated quartiles."""
    m = str(metric).lower()
    x = values[m].astype(np.float64)
    if m in ("skew", "kurtosis"):
        x = np.clip(x * 1000.0, -30000.0, 30000.0)
    elif m == "range" and "min" in values and "max" in values:
        x = np.trunc(values["max"].astype(np.float64)) - np.trunc(values["min"].astype(np.float64))
    elif m == "iqr" and not fold and "p25" in values and "p75" in values:
        x = np.trunc(values["p75"].astype(np.float64)) - np.trunc(values["p25"].astype(np.float64))
    return _short(x, counter, product)


def _stm_unit(da: xr.DataArray, index: str, counter: _Counter) -> _Unit:
    if "metric" not in da.dims or set(da.dims) != {"metric", "y", "x"}:
        raise ValueError(f"STM needs a (metric, y, x) product (zeit.temporal_metrics without by=), got {da.dims}")
    names = [str(m).lower() for m in da["metric"].values]
    tags = [_stat_tag(m) for m in names]
    if len(set(tags)) != len(tags):
        raise ValueError(f"the statistics {names} repeat a band of FORCE's STM")

    def fn(tile):
        vals = {m: tile.isel(metric=i).values for i, m in enumerate(names)}
        if "count" in vals:                                                   # a moment of one value: 0/0, (short) gives 0
            for m in ("std", "skew", "kurtosis"):
                if m in vals:
                    vals[m] = _zero_if_undefined(vals[m], np.nan_to_num(vals["count"], nan=0.0) > 0)
        out = np.stack([_stat_short(vals, m, False, counter, "STM") for m in names])
        if "count" in vals:
            out[:, np.nan_to_num(vals["count"], nan=0.0) <= 0] = _NODATA        # no value: every band is no data
        return out
    return _Unit(da.transpose("metric", "y", "x"), [_Output("STM", tags, _flat_meta(index, "STM", len(tags)), fn)])


def _polar_unit(da: xr.DataArray, index: str, year0: int, counter: _Counter) -> _Unit:
    """The metrics of ``zeit.polar_metrics``: one ``<METRIC>-POL`` file each, the dates in days from 1 January of
    ``year0`` (the first year of the date range, as FORCE counts them)."""
    names = _polar_names()
    if "metric" in da.dims:
        metrics = [str(m).upper() for m in da["metric"].values]
        da = da.assign_coords(metric=metrics)
    else:
        one = _metric_name(da, None)
        if one is None:
            raise ValueError("a polar product has the dimension 'metric' (zeit.polar_metrics) or is one metric with its name")
        metrics = [one.upper()]
        da = da.expand_dims(metric=metrics)
    bad = [m for m in metrics if m not in names]
    if bad:
        raise ValueError(f"unknown polar metrics {bad}: FORCE's are {', '.join(names)}")
    if set(da.dims) != {"metric", "year", "y", "x"}:
        raise ValueError(f"POL needs (metric, year, y, x) (zeit.polar_metrics), got {da.dims}")
    da = da.transpose("metric", "year", "y", "x")
    years = np.asarray(da["year"].values).astype(int)
    desc, meta = None, None
    outputs = []
    for m in metrics:
        product = f"{m}-POL"
        desc, meta = _period_meta(index, product, "year", years)

        def fn(tile, m=m, product=product):
            x = tile.sel(metric=m).values.astype(np.float64)                 # (year, y, x)
            if m in _POL_DATES:
                x = x + 365.0 * (years - year0)[:, None, None]
            return _short(x, counter, product)
        outputs.append(_Output(product, desc, meta, fn))
    return _Unit(da, outputs)


def _trend_array(tile: Any, conf_tail: Tuple[float, str], in_ce: bool, product: str) -> np.ndarray:
    """The 12 bands of a trend ``(12, y, x)`` as floats, FORCE's R-squared times 10000 and, for a series of dates in
    continuous days (``in_ce``), the mean, the slope (per year, times 1000), the gains and the R-squared of those."""
    z = np.stack([tile[v].values.astype(np.float64) for v in _TREND_VARS])
    if in_ce:
        import zeit

        ser = tile["_series"]
        dim = [d for d in ser.dims if d not in ("y", "x")][0]
        s = ser.transpose(dim, "y", "x").values.astype(np.float64)
        nf = s.shape[0]
        step = np.arange(nf, dtype=np.float64)[:, None, None]
        valid = np.isfinite(s)
        mean_index = (valid * step).sum(0) / np.maximum(valid.sum(0), 1)
        cont = xr.DataArray(s + 365.0 * step, dims=("time", "y", "x"))
        rsq = zeit.linear_trend(cont, conf=conf_tail[0], tail=conf_tail[1], nodata=None, n_jobs=1)["rsq"].values
        slope = z[2] * 1000.0
        with np.errstate(all="ignore"):
            z[0] = z[0] + 365.0 * mean_index - float((365 * (nf - 1)) // 2)
            # a pixel with no trend (offset NaN) stays no data; FORCE's gain is 0 only where the offset is not positive
            z[3] = np.where(np.isnan(z[1]), np.nan, np.where(z[1] > 0, slope * z[11] / z[1] * 100.0, 0.0))
            z[4] = slope * z[11]
        z[2] = slope
        z[5] = rsq
    z[5] = _zero_if_undefined(z[5] * 10000.0, z[10] >= 3)
    return z


def _zero_if_undefined(x: np.ndarray, defined: np.ndarray) -> np.ndarray:
    """FORCE's ``(short)`` of a NaN (a 0/0, as the R-squared of a constant series) is 0 where the pixel has the rest of its
    values; where the pixel has no result at all it stays the no data value."""
    return np.where(np.isnan(x) & defined, 0.0, x)


def _trend_unit(ds: xr.Dataset, product: str, index: str, counter: _Counter, in_ce: bool = False,
                series: Optional[xr.DataArray] = None) -> _Unit:
    missing = [v for v in _TREND_VARS if v not in ds.data_vars]
    if missing:
        raise ValueError(f"{product} is the result of zeit.linear_trend (12 variables): missing {', '.join(missing)}")
    conf_tail = (float(ds.attrs.get("conf", 0.95)), str(ds.attrs.get("tail", "two")))
    src = ds[list(_TREND_VARS)]
    if in_ce:
        src = src.assign(_series=series)

    def fn(tile):
        return _short(_trend_array(tile, conf_tail, in_ce, product), counter, product)
    return _Unit(src, [_Output(product, list(TREND_BANDS), _flat_meta(index, product, len(TREND_BANDS)), fn)])


def _cat_unit(ds: xr.Dataset, product: str, index: str, counter: _Counter) -> _Unit:
    missing = [v for v in _CAT_VARS if v not in ds.data_vars]
    if missing:
        raise ValueError(f"{product} is the result of zeit.cat (change, loss, change_time and 3 x 12 variables): missing "
                         f"{', '.join(missing)}")
    src = ds[list(_CAT_VARS)]

    def fn(tile):
        rows = []
        for v in _CAT_VARS:
            a = tile[v].values
            if np.issubdtype(a.dtype, np.datetime64):             # the date of the change: its year
                a = np.where(np.isnat(a), np.nan, a.astype("datetime64[Y]").astype(np.int64) + 1970.0)
            rows.append(np.asarray(a, dtype=np.float64))
        z = np.stack(rows)
        for i, b in enumerate(CAT_BANDS):
            if b.endswith("-RSQ"):
                part = b.split("-")[0]
                z[i] = _zero_if_undefined(z[i] * 10000.0, z[CAT_BANDS.index(f"{part}-NUM")] >= 3)
            elif b.endswith("-PCT-GAIN"):                          # no offset, no gain: no data, not the 0 of offset <= 0
                part = b.split("-")[0]
                z[i] = np.where(np.isnan(z[CAT_BANDS.index(f"{part}-OFFSET")]), np.nan, z[i])
        out = _short(z, counter, product)
        # FORCE's LOSS is the (float) change over the offset it wrote, both truncated to 16 bits: from those values
        change, offset = out[0].astype(np.float32), out[CAT_BANDS.index("TOTAL-OFFSET")].astype(np.float32)
        with np.errstate(all="ignore"):
            loss = np.where(offset > 0, _short(change / np.where(offset > 0, offset, np.float32(1)) * np.float32(100), counter,
                                               product), 0)
        out[1] = np.where(out[0] == _NODATA, _NODATA, loss).astype(np.int16)
        return out
    return _Unit(src, [_Output(product, list(CAT_BANDS), _flat_meta(index, product, len(CAT_BANDS)), fn)])


# ---- the file --------------------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _compression() -> str:
    """ZSTD as FORCE (``gdalopt-cl.c``), or DEFLATE when this GDAL has no ZSTD."""
    from rasterio.io import MemoryFile

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with MemoryFile() as mem:
                with mem.open(driver="GTiff", width=1, height=1, count=1, dtype="int16", compress="zstd"):
                    pass
        return "zstd"
    except Exception:
        return "deflate"


def _create_file(path: Path, nb: int, ny: int, nx: int, descriptions: Sequence[str], meta: Sequence[Dict[str, str]],
                 tags: Dict[str, str], wkt: str, transform: Any):
    """The GeoTIFF of FORCE's options, open for writing, with its descriptions and metadata set."""
    import rasterio
    from rasterio.crs import CRS

    path.parent.mkdir(parents=True, exist_ok=True)
    dst = rasterio.open(path, "w", driver="GTiff", width=nx, height=ny, count=nb, dtype="int16", crs=CRS.from_wkt(wkt),
                        transform=transform, nodata=_NODATA, tiled=True, blockxsize=256, blockysize=256,
                        compress=_compression(), predictor=2, interleave="band", bigtiff="YES")
    for i, (d, m) in enumerate(zip(descriptions, meta), 1):
        dst.set_band_description(i, d)
        dst.update_tags(i, ns="FORCE", **m)
    dst.update_tags(ns="FORCE", **tags)
    return dst


def _write_file(path: Path, array: np.ndarray, descriptions: Sequence[str], meta: Sequence[Dict[str, str]],
                tags: Dict[str, str], wkt: str, transform: Any) -> None:
    nb, ny, nx = array.shape
    with _create_file(path, nb, ny, nx, descriptions, meta, tags, wkt, transform) as dst:
        dst.write(array)


def _file_name(date_range: Tuple[pd.Timestamp, pd.Timestamp], doy_range: Tuple[int, int], target: str, index: str,
               product: str) -> str:
    a, b = date_range
    return (f"{a.year:04d}{a.month:02d}{a.day:02d}-{b.year:04d}{b.month:02d}{b.day:02d}_{int(doy_range[0]):03d}-"
            f"{int(doy_range[1]):03d}_HL_TSA_{target}_{index}_{product}.tif")


def _version() -> str:
    try:
        import importlib.metadata

        return importlib.metadata.version("zeit-cdts")
    except Exception:  # pragma: no cover - not installed
        return "unknown"


def _first(obj: Any) -> Any:
    return next(iter(obj.values())) if isinstance(obj, dict) else obj


def _guess_name(first: Any) -> str:
    a = first.attrs.get("algorithm")
    if a == "temporal_metrics":
        by = first.attrs.get("by", "none")
        if by == "none":
            return "STM"
        return {v: k for k, v in _FOLDS.items()}[by]
    if a == "polar_metrics":
        return "POL"
    if a == "polar_coordinates":
        return "PCT"
    if a == "interpolate":
        return "TSI"
    raise ValueError("name= is needed: the product does not say which of FORCE's it is (TSS, TSI, STM, FBY, FBQ, FBM, FBW, "
                     "FBD, TRY, TRQ, TRM, TRW, TRD, CAY, CAQ, CAM, CAW, CAD, POL, <METRIC>-TRO, <METRIC>-CAO, PCT, PCX, PCY)")


def _span(first: Any, name: str) -> Optional[Tuple[pd.Timestamp, pd.Timestamp]]:
    """The dates the product itself tells: the first and last date of a series, 1 January of the first year to 31 December
    of the last of the yearly products."""
    if "time" in first.coords and "time" in getattr(first, "dims", ()):
        t = pd.DatetimeIndex(first["time"].values)
        if len(t):
            return t.min().normalize(), t.max().normalize()
    if "year" in first.coords:
        y = np.asarray(first["year"].values).astype(int)
        if len(y):
            return pd.Timestamp(int(y.min()), 1, 1), pd.Timestamp(int(y.max()), 12, 31)
    return None


class _Job:
    """What a call to ``save_force_tsa`` has worked out: the files to write and how the product is cut on the tiles."""

    def __init__(self, **kw: Any):
        self.__dict__.update(kw)


def _prepare(product: Any, root: Any, *, name: Optional[str], index: Optional[str], sensors: Optional[Sequence[str]],
             target: Optional[str], date_range: Any, doy_range: Optional[Sequence[int]], grid: Any,
             tiles: Optional[Sequence[str]], metric: Optional[str], series: Any, subfolders: bool,
             counter: Optional[_Counter] = None) -> _Job:
    """The checks of ``save_force_tsa`` and the units (what is read tile by tile and the files made from it)."""
    root = Path(root)
    first = _first(product)
    if not isinstance(first, (xr.DataArray, xr.Dataset)):
        raise TypeError(f"product is an xarray DataArray or Dataset (a dict of them for TRO and CAO), got {type(product).__name__}")
    if name is None:
        name = _guess_name(first)
    name = str(name).strip()
    suffix = re.fullmatch(r"([A-Z]{3})-(POL|TRO|CAO)", name)
    code = suffix.group(2) if suffix else name
    if code not in PRODUCTS:
        raise ValueError(f"unknown FORCE product {name!r}; the writer knows {', '.join(PRODUCTS)} and <METRIC>-POL, "
                         "<METRIC>-TRO, <METRIC>-CAO")
    if isinstance(product, dict) and code not in ("TRO", "CAO"):
        raise TypeError(f"a dict of results is for TRO and CAO ({{metric: result}}), not {name}")
    if code in ("TRO", "CAO") and not suffix and not isinstance(product, dict):
        raise ValueError(f"{code} is written for each polar metric: name='DSS-{code}', or a dict {{'DSS': result}} with name={code!r}")

    index = index if index is not None else first.attrs.get("index")
    if index is None:
        raise ValueError("index= is needed (FORCE's INDEX: NDVI, EVI, TC-BRIGHT...): it is in the file names")
    index = str(index).strip()
    if not re.fullmatch(r"[A-Za-z0-9\-]+", index):
        raise ValueError(f"index {index!r}: letters, digits and '-' only (it is part of the file name)")

    g = _grid_of(grid, first)
    if sensors is None:
        sensors = first.attrs.get("sensors")
        if sensors is None and isinstance(grid, (xr.DataArray, xr.Dataset)):
            sensors = grid.attrs.get("sensors")
    if sensors is not None and isinstance(sensors, str):
        sensors = [sensors]
    if target is None:
        if sensors is None:
            raise ValueError("the <TARGET> of the file names is FORCE's TARGET_SENSOR: pass target= or sensors= (the cube "
                             "of zeit.load_force_ard carries them: grid=cube)")
        target = target_sensor(sensors)
    else:
        target = str(target)
        if target not in FORCE_SENSORS:
            raise ValueError(f"unknown target sensor {target!r}; FORCE's: {', '.join(FORCE_SENSORS)}")
        target = FORCE_SENSORS[target][0]

    if date_range is None:
        date_range = first.attrs.get("date_range")
    if date_range is None:
        span = _span(first, code)
        if span is None:
            raise ValueError(f"date_range= is needed for {name}: the product has no dates (FORCE's DATE_RANGE, in the file "
                             "names)")
        dates = span
    else:
        if len(date_range) != 2:
            raise ValueError("date_range is (first date, last date)")
        dates = (pd.Timestamp(date_range[0]).normalize(), pd.Timestamp(date_range[1]).normalize())
        if dates[1] < dates[0]:
            raise ValueError("date_range is (first date, last date), in order")
    doy = tuple(int(v) for v in (doy_range if doy_range is not None else first.attrs.get("doy_range", (1, 365))))
    if len(doy) != 2 or not (1 <= doy[0] <= 365 and 1 <= doy[1] <= 365):
        raise ValueError("doy_range is (first day, last day) of FORCE's 365-day year")

    wanted = None
    if tiles is not None:
        wanted = [tiles] if isinstance(tiles, str) else list(tiles)
    layout, n, res = _layout(first, g, wanted)
    if not layout:
        raise ValueError("no tile to write: the product does not touch the tiles asked for")

    counter = counter if counter is not None else _Counter()
    units: List[_Unit] = []
    if code in _SERIES:
        units.append(_series_unit(product, code, index, sensors, counter))
    elif code == "PCT":
        if "component" not in product.dims:
            raise ValueError("PCT is the result of zeit.polar_coordinates (component, time, y, x); a single series is "
                             "name='PCX' or 'PCY'")
        for comp, pcode in (("x", "PCX"), ("y", "PCY")):
            units.append(_series_unit(product.sel(component=comp, drop=True), pcode, index, sensors, counter))
    elif code == "STM":
        units.append(_stm_unit(product, index, counter))
    elif code in _FOLDS:
        units.append(_fold_unit(product, code, index, metric, counter))
    elif code == "POL":
        units.append(_polar_unit(product, index, dates[0].year, counter))
    elif code in _TRENDS:
        units.append(_trend_unit(product, code, index, counter))
    elif code in _CATS:
        units.append(_cat_unit(product, code, index, counter))
    else:                                                                    # <METRIC>-TRO and <METRIC>-CAO
        items = dict(product) if isinstance(product, dict) else {suffix.group(1): product}
        names = _polar_names()
        for m, ds in items.items():
            m = str(m).upper()
            if m not in names:
                raise ValueError(f"unknown polar metric {m!r}: FORCE's are {', '.join(names)}")
            pname = f"{m}-{code}"
            if not isinstance(ds, xr.Dataset):
                raise TypeError(f"{pname} is the result of zeit.{'linear_trend' if code == 'TRO' else 'cat'} (a Dataset)")
            if code == "CAO":
                units.append(_cat_unit(ds, pname, index, counter))
                continue
            if m in _POL_IN_CE:
                if series is None:
                    raise ValueError(f"{pname}: FORCE reads the date metric {m} in continuous days, which needs the yearly series "
                                     "the trend came from: pass series= (the result of zeit.polar_metrics)")
                s = series.sel(metric=m) if isinstance(series, xr.DataArray) and "metric" in series.dims else series
                units.append(_trend_unit(ds, pname, index, counter, True, s))
            else:
                units.append(_trend_unit(ds, pname, index, counter))

    if target in FORCE_RADAR:                    # FORCE writes the optical 10000 here too, but the radar ARD has no such scale
        for band in (band for u in units for o in u.outputs for band in o.meta):
            band.pop("Scale", None)

    return _Job(root=root, units=units, layout=layout, dates=dates, doy=doy, target=target, index=index, g=g, n=n, res=res,
                counter=counter, subfolders=subfolders)


def save_force_tsa(product: Any, root: Any, *, name: Optional[str] = None, index: Optional[str] = None,
                   sensors: Optional[Sequence[str]] = None, target: Optional[str] = None, date_range: Any = None,
                   doy_range: Optional[Sequence[int]] = None, grid: Any = None, tiles: Optional[Sequence[str]] = None,
                   metric: Optional[str] = None, series: Any = None, overwrite: bool = False,
                   subfolders: bool = False) -> List[Path]:
    """Writes a product of Zeit's time series analysis in the format and with the names of FORCE's higher-level TSA.

    Scripts and tools that read FORCE's output (``force-mosaic``, ``force-pyramid``, QGIS projects, the R and Python code
    of a FORCE project) read the files by name: ``<root>/X0069_Y0042/<DATE1>-<DATE2>_<DOY1>-<DOY2>_HL_TSA_<TARGET>_<INDEX>_<PRODUCT>.tif``
    (``tsa-hl.c``). The cube is cut on the tiles of the datacube grid; each file has FORCE's band descriptions and band
    metadata, 16-bit integers truncated as FORCE's ``(short)``, no data -9999, and the GeoTIFF options of FORCE (ZSTD,
    horizontal predictor, 256 x 256 tiles). ``datacube-definition.prj`` is written in ``root`` when it is not there (FORCE
    copies it from the ARD datacube).

    The values are the product's own, in the units of the data it was computed from: FORCE's TSS and TSI of an index are
    the index times 10000, so compute it from ``index * 10000`` (as ``zeit.load_force_ard`` reflectance is, times 10000).
    The writer applies FORCE's own scales and conversions where they exist: the R-squared times 10000 (trend, change),
    the skewness and kurtosis times 1000 clamped to 30000, the polar dates counted from 1 January of the first year, the
    range of the STM as the difference of the truncated extremes, the change's loss from its truncated offset.

    Parameters
    ----------
    product
        The result of a Zeit function:

        =========================================  ============================================================
        Zeit                                       FORCE product (``name=``)
        =========================================  ============================================================
        ``(time, y, x)`` series, raw               ``TSS`` (needs the coordinate ``sensor``, as ``load_force_ard``)
        ``zeit.interpolate(...)``                  ``TSI`` (``NRT`` for the harmonic fit's monitoring period)
        ``zeit.temporal_metrics(...)``             ``STM`` (``(metric, y, x)``, the 16 statistics)
        ``temporal_metrics(..., by="year")``       ``FBY``; ``by="quarter"``, ``"month"``, ``"week"``, ``"doy"``:
                                                   ``FBQ``, ``FBM``, ``FBW``, ``FBD`` (one statistic: ``metric=``)
        ``zeit.linear_trend(fold)``                ``TRY``, ``TRQ``, ``TRM``, ``TRW``, ``TRD``
        ``zeit.cat(fold)``                         ``CAY``, ``CAQ``, ``CAM``, ``CAW``, ``CAD``
        ``zeit.polar_metrics(...)``                ``POL``: a file ``<METRIC>-POL`` for each metric
        ``zeit.linear_trend(pol.sel(metric=M))``   ``<M>-TRO`` (a dict ``{M: result}``: ``TRO``)
        ``zeit.cat(pol.sel(metric=M))``            ``<M>-CAO`` (a dict ``{M: result}``: ``CAO``)
        ``zeit.polar_coordinates(tsi)``            ``PCT``: the two files ``PCX`` and ``PCY`` (``PCX`` or ``PCY`` for one)
        =========================================  ============================================================

        The product is read tile by tile, so a large lazy (dask) product is fine.
    root
        The datacube folder to write (``DIR_HIGHER``); created if needed.
    name
        FORCE's product code (the table above). By default it is read from the product when Zeit says what it is
        (``temporal_metrics``, ``polar_metrics``, ``polar_coordinates`` and ``interpolate`` results).
    index
        The index's name as in FORCE's ``INDEX`` (``NDVI``, ``EVI``, ``TC-BRIGHT``, ``NIR``...), the ``<INDEX>`` of the file
        names. Required unless the product has ``attrs['index']``.
    sensors, target
        ``<TARGET>`` is FORCE's ``TARGET_SENSOR`` (a parameter, not derived by FORCE): ``target=`` writes it as it is
        (a name of FORCE's ``sensors.json``, ``"SEN2L"``, ``"LNDLG"``, ``"SEN2A"``...). Without it, ``sensors`` (the names
        of the sensors of the cube: ``["SEN2A", "SEN2B"]``, by default ``attrs['sensors']`` of the product or of the cube in
        ``grid=``) gives it: one sensor is its own target, several of one family are the generic sensor of the family
        (``SEN2A`` + ``SEN2B``: ``SEN2L``; ``LND08`` + ``LND09``: ``LNDLG``) and a mix of Landsat and Sentinel-2 is ``LNDLG``
        (see ``zeit._force_tsa_io.target_sensor``).
    date_range
        ``(first, last)`` date: FORCE's ``DATE_RANGE``, in the first part of the file names. By default the first and
        last date of a series (a TSI, a TSS) or 1 January of the first year to 31 December of the last of a yearly
        product, from the product itself: with a ``DATE_RANGE`` that is not that (it needs the real one) or a product
        without dates (STM, folds by month, trends and changes) pass it, or put it in ``attrs['date_range']``.
    doy_range
        ``(first, last)`` day of the year: FORCE's ``DOY_RANGE`` (default ``(1, 365)``, ``attrs['doy_range']``).
    grid
        The datacube grid: the folder of a FORCE datacube (the ARD one, with its ``datacube-definition.prj``), the file
        ``datacube-definition.prj`` itself, the dict of ``zeit._force_ard.read_datacube_definition``, or a cube of
        ``zeit.load_force_ard`` (whose ``attrs`` have it, and the sensors). Without it, the product's own ``attrs``
        (``force_projection``, ``origin_geo``, ``origin_map``, ``tile_size``), which most of Zeit's functions do not keep:
        pass ``grid=``.
    tiles
        Write only these tiles (``["X0069_Y0042", ...]``). By default all the tiles the product covers; a tile the product
        covers in part is written whole, no data outside.
    metric
        For a fold with several statistics (``temporal_metrics(..., by="year", metrics=[...])``): the one to write.
    series
        For the trend of a polar date metric (``DEM``, ``DLM``, ``DPS``, ``DSS``, ``DMS``, ``DES``, ``DEV``, ``DAV``,
        ``DLV``): the yearly series it was computed from, ``zeit.polar_metrics``'s result (all the metrics, or the one).
        FORCE reads those dates in continuous days (``in_ce``), which changes the mean, the slope (times 1000), the gains and
        the R-squared, and they need the series to be converted. Required for those; the change (``CAO``) of the date
        metrics is **not** converted (see Notes).
    overwrite
        Replace files that exist; otherwise an existing file is an error (before anything is written).
    subfolders
        FORCE's ``OUTPUT_SUBFOLDERS``: one folder per product inside the tile's.

    Returns
    -------
    list of pathlib.Path
        The files written, sorted.

    Notes
    -----
    - **What FORCE writes where Zeit has no value.** A pixel that has no value in the series gets 0 in ``PCX`` and ``PCY``
      (FORCE leaves it 0; Zeit's ``polar_coordinates`` has NaN) and ``-9999`` in the other products. What FORCE leaves undefined
      (a standard deviation, skewness or kurtosis of a single value, a season of no length) it casts to an arbitrary integer;
      Zeit's NaN is written as ``-9999`` here.
    - **Integers that do not fit** wrap as FORCE's ``(short)`` does on x86-64 (it does not saturate); one warning counts them.
    - **Differences from FORCE that remain.** The files are not FORCE's: ``FORCE_param`` and the ``Sys_*`` of the dataset
      metadata are not written (``FORCE_version`` is not either; ``Zeit_version`` is), the polar metric ``DPV`` without
      ``adaptive`` is 0 (FORCE: minus ``DPY``), the change of the nine polar date metrics (``CAO``) has the dates in days from
      1 January of the band's year (FORCE: continuous days, with its own scaling of the slope), and a fold of a date range
      shorter than a year has all its periods (FORCE: only those the range covers).

    Examples
    --------
    >>> cube = zeit.load_force_ard("level2", sensors=["SEN2A", "SEN2B"], bands=["RED", "NIR"])
    >>> ndvi = zeit.compute_indices(cube, "ndvi") * 10000
    >>> tsi = zeit.interpolate(ndvi, "rbf", step=16)
    >>> zeit.save_force_tsa(tsi, "higher", name="TSI", index="NDVI", grid=cube, date_range=("2018-01-01", "2022-12-31"))
    >>> fby = zeit.temporal_metrics(tsi, ["mean"], by="year")
    >>> zeit.save_force_tsa(fby, "higher", index="NDVI", grid=cube, date_range=("2018-01-01", "2022-12-31"))   # FBY
    """
    job = _prepare(product, root, name=name, index=index, sensors=sensors, target=target, date_range=date_range,
                   doy_range=doy_range, grid=grid, tiles=tiles, metric=metric, series=series, subfolders=subfolders)
    root = job.root
    units, layout, dates, doy, target, index = job.units, job.layout, job.dates, job.doy, job.target, job.index
    g, n, res, counter = job.g, job.n, job.res, job.counter

    # the files
    stamp = {}
    for u in units:
        for o in u.outputs:
            fname = _file_name(dates, doy, target, index, o.product)
            for tx, ty, *_ in layout:
                folder = root / f"X{tx:04d}_Y{ty:04d}" / (o.product if subfolders else "")
                stamp[(tx, ty, o.product)] = folder / fname
    clash = [p for p in stamp.values() if p.exists()]
    if clash and not overwrite:
        raise FileExistsError(f"{len(clash)} file(s) exist (overwrite=True replaces them), the first: {clash[0]}")

    root.mkdir(parents=True, exist_ok=True)
    _write_definition(root, g)
    from rasterio.transform import from_origin

    written = []
    ox, oy = g["origin_map"]
    for tx, ty, ys, xs, r0, c0 in layout:
        transform = from_origin(ox + tx * g["tile_size"][0], oy - ty * g["tile_size"][1], res, res)
        for u in units:
            tile = u.source.isel(y=ys, x=xs).load()
            for o in u.outputs:
                part = o.fn(tile)
                full = np.full((part.shape[0], n, n), _NODATA, dtype=np.int16)
                full[:, r0:r0 + part.shape[1], c0:c0 + part.shape[2]] = part
                tags = {"FORCE_description": "FORCE Time Series Analysis", "FORCE_product": o.product,
                        "Zeit_version": _version(), "Zeit_function": "save_force_tsa"}
                path = stamp[(tx, ty, o.product)]
                _write_file(path, full, o.descriptions, o.meta, tags, g["wkt"], transform)
                written.append(path)
    if counter.wrapped:
        warnings.warn("values outside the 16-bit integers wrapped, as FORCE's (short) does: "
                      + ", ".join(f"{k} {v}" for k, v in sorted(counter.wrapped.items())), stacklevel=2)
    return sorted(written)


class TileSink:
    """The files of one tile written window by window, as ``zeit.force_tsa`` does: ``write`` takes a product that covers a window
    of the tile (a block of rows and columns), ``commit`` renames the files to their names, ``abort`` removes them.

    The product of each call is turned into the 16-bit integers of ``save_force_tsa`` (the same code), so that the file is the
    one ``save_force_tsa`` would write of the whole tile, band by band and pixel by pixel. The files are written under the name
    plus ``.part`` and only get their names at ``commit``: a tile that stops half way leaves no file FORCE's names would let be
    taken for a product. Each file is created by the first window it gets and stays open until ``commit``.
    """

    def __init__(self, root: Any, tile: str, *, overwrite: bool = False, suffix: str = ".part"):
        self.root, self.tile, self.overwrite, self.suffix = Path(root), str(tile), bool(overwrite), suffix
        self._open: Dict[Path, Any] = {}
        self._closed: List[Path] = []
        self._counter = _Counter()
        self.paths: List[Path] = []

    def targets(self, product: Any, **kw: Any) -> List[Path]:
        """The final paths of the files ``write`` would make of ``product``."""
        return self._plan(product, **kw)[1]

    def _plan(self, product: Any, **kw: Any):
        job = _prepare(product, self.root, tiles=[self.tile], counter=self._counter, **kw)
        if len(job.layout) != 1:
            raise ValueError(f"a window of tile {self.tile} was expected, the product touches {len(job.layout)} tiles")
        paths = []
        for u in job.units:
            for o in u.outputs:
                folder = job.root / self.tile / (o.product if job.subfolders else "")
                paths.append(folder / _file_name(job.dates, job.doy, job.target, job.index, o.product))
        return job, paths

    def write(self, product: Any, **kw: Any) -> None:
        job, paths = self._plan(product, **kw)
        tx, ty, ys, xs, r0, c0 = job.layout[0]
        from rasterio.transform import from_origin
        from rasterio.windows import Window

        self.root.mkdir(parents=True, exist_ok=True)
        _write_definition(self.root, job.g)
        g = job.g
        transform = from_origin(g["origin_map"][0] + tx * g["tile_size"][0], g["origin_map"][1] - ty * g["tile_size"][1], job.res, job.res)
        k = 0
        for u in job.units:
            tile = u.source.isel(y=ys, x=xs).load()
            for o in u.outputs:
                final = paths[k]
                k += 1
                part = o.fn(tile)
                dst = self._open.get(final)
                if dst is None:
                    if final.exists() and not self.overwrite:
                        raise FileExistsError(f"{final} exists (overwrite=True replaces it)")
                    tags = {"FORCE_description": "FORCE Time Series Analysis", "FORCE_product": o.product,
                            "Zeit_version": _version(), "Zeit_function": "save_force_tsa"}
                    dst = _create_file(final.with_name(final.name + self.suffix), part.shape[0], job.n, job.n, o.descriptions, o.meta,
                                       tags, g["wkt"], transform)
                    self._open[final] = dst
                dst.write(part, window=Window(c0, r0, part.shape[2], part.shape[1]))

    def wrapped(self) -> Dict[str, int]:
        """The values that did not fit 16 bits (they wrap as FORCE's ``(short)`` does), per product."""
        return dict(self._counter.wrapped)

    def close_open(self) -> None:
        """Closes the files being written (a file closed is complete: the next window of it would need ``write`` to reopen
        it, which it does not: use it between passes over the tile, when each product has all its windows)."""
        for final, dst in self._open.items():
            dst.close()
            self._closed.append(final)
        self._open = {}

    def commit(self) -> List[Path]:
        """Closes the files and gives them their names (replacing what is there); returns them, sorted."""
        self.close_open()
        out = []
        for final in self._closed:
            part = final.with_name(final.name + self.suffix)
            part.replace(final)
            out.append(final)
        self._closed = []
        self.paths = sorted(out)
        return self.paths

    def abort(self) -> None:
        """Closes the files and deletes what was written under the ``.part`` names."""
        self.close_open()
        for final in self._closed:
            part = final.with_name(final.name + self.suffix)
            try:
                part.unlink()
            except OSError:
                pass
        self._closed = []
