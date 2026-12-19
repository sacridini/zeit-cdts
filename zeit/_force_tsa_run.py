"""``zeit.force_tsa``: runs a FORCE TSA ``.prm`` tile by tile, block by block, as the Zeit calls the plan lists.

``zeit._force_prm`` reads and validates the file and turns it into a plan of public Zeit calls; this module walks the plan: for each
tile of ``DIR_LOWER`` the reader (``zeit.load_force_ard``), then, block by block (a window of rows and columns of the tile, sized
so that the block fits the memory), the index (``force_index``: FORCE's arithmetic of ``index-compute-hl.c``) -> the series (TSS)
-> ``zeit.interpolate`` (TSI) -> the folds and the statistics -> the polar metrics and coordinates -> the trends and the changes
-> ``save_force_tsa``'s writer (a window of each file at a time). Every function is a public one, so that the result is the one of
calling them one after the other on the whole tile (a test).

What FORCE does that the plain calls do not, and this module adds:

- the integer casts: FORCE keeps the index, the TSI and the folds in 16 bits (``(short)``), and what comes after reads the
  truncated values (``Step.int16``: truncated toward zero, kept as float64, so that what is truncated is computed in float64);
- the folds only have the periods ``DOY_RANGE`` covers and the years of ``DATE_RANGE`` (``fold-hl.c``, ``param-hl.c``);
- ``force_nrt``, the near-real-time monitoring of the harmonic fit;
- the standardization of what is written (``standardize-hl.c``: times 10000, clipped to 16 bits).

Copyright (C) 2013-2022 David Frantz, FORCE, GPL-3.0-or-later (https://github.com/davidfrantz/force): ``index_differenced``,
``index_resistance``, ``index_tasseled`` and ``index_band`` of ``index-compute-hl.c``, ``interpolate_harmonic`` (the NRT) of
``interpolate-hl.c``, the periods of ``param-hl.c`` and ``fold-hl.c``, ``standardize_timeseries`` of ``standardize-hl.c``.
"""

import contextlib
import hashlib
import inspect
import json
import time
import traceback
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import xarray as xr

from ._force_ard import _CUM, NoObservationsError, load_force_ard
from ._force_prm import ForcePrm, ForceTsaPlan, IndexPlan, Step, _ce, plan_force_tsa

_MARKER = ".zeit-force-tsa-{}.json"
# keys that change how the run goes and nothing it writes: the marker of a tile done does not depend on them
_NOT_IN_MARKER = ("NTHREAD_READ", "NTHREAD_COMPUTE", "NTHREAD_WRITE", "CHUNK_SIZE", "STREAMING", "PRETTY_PROGRESS",
                  "DIR_PROVENANCE", "READ_ERROR_PRIMARY", "FAIL_IF_EMPTY", "OUTPUT_INITIALIZE")
_ROLES = ("blue", "green", "red", "nir", "swir1", "swir2")
# the ten bands of zeit.spectral_adjust (named as Earth Search names them) as FORCE's sensors.json names them
_ADJUST_NAMES = {"blue": "BLUE", "green": "GREEN", "red": "RED", "rededge1": "REDEDGE1", "rededge2": "REDEDGE2",
                 "rededge3": "REDEDGE3", "nir": "BROADNIR", "nir08": "NIR", "swir16": "SWIR1", "swir22": "SWIR2"}


# ---- the integer casts -----------------------------------------------------------------------------------------------------

def _int16_values(x: Any) -> np.ndarray:
    """FORCE's ``(short)x`` of a float, kept as float64: truncation toward zero, wrapped in 16 bits where it does not fit (as
    gcc does on x86-64); a NaN stays NaN (the no data value)."""
    x = np.asarray(x, dtype=np.float64)
    bad = ~np.isfinite(x)
    t = np.trunc(np.where(bad, 0.0, x))
    t = np.where(np.abs(t) >= 2.0 ** 31, 0.0, t)
    wrapped = np.mod(t + 32768.0, 65536.0) - 32768.0
    return np.where(bad, np.nan, wrapped)


def _to_int16(da: Any, dtype: Any = np.float64) -> Any:
    """``da`` cast to 16 bits as FORCE stores it, in ``dtype``."""
    return xr.apply_ufunc(lambda a: _int16_values(a).astype(dtype), da, dask="parallelized", output_dtypes=[dtype],
                          keep_attrs=True)


# ---- force_index -----------------------------------------------------------------------------------------------------------

_INDEX_KINDS = ("band", "differenced", "resistance", "tasseled")


def _differenced(a: np.ndarray) -> np.ndarray:
    """``index_differenced``: ``(b1 - b2) / (b1 + b2)`` in float32 times 10000, no data where the sum is 0 or the index is outside
    [-1, 1]. ``a`` is ``(..., 2)``."""
    x = np.trunc(a.astype(np.float32, copy=False))
    b1, b2 = x[..., 0], x[..., 1]
    with np.errstate(all="ignore"):
        tmp = b1 + b2
        ind = (b1 - b2) / tmp
        out = ind * np.float32(10000.0)
    bad = (tmp == 0) | (ind < -1) | (ind > 1)
    return np.where(bad, np.float32(np.nan), out).astype(np.float32)


def _resistance(a: np.ndarray, f: Sequence[float], rbc: bool) -> np.ndarray:
    """``index_resistance``: ``f1 (nir - red) / (nir + f2 red - f3 blue + f4 10000)`` times 10000 in float32 (``red`` is
    ``red - (blue - red)`` with ``rbc``); no data where the denominator is 0. ``a`` is ``(..., 3)``: NIR, RED, BLUE."""
    x = np.trunc(a.astype(np.float32, copy=False))
    nir, red, blue = x[..., 0], x[..., 1], x[..., 2]
    f1, f2, f3, f4 = (np.float32(v) for v in f)
    scale = np.float32(10000.0)
    with np.errstate(all="ignore"):
        if rbc:
            red = red - np.float32(1.0) * (blue - red)
        tmp = nir + f2 * red - f3 * blue + f4 * scale
        ind = f1 * (nir - red) / tmp
        out = ind * scale
    return np.where(tmp == 0, np.float32(np.nan), out).astype(np.float32)


def force_index(data: Any, *, kind: str, bands: Sequence[str], name: Optional[str] = None,
                f: Optional[Sequence[float]] = None, rbc: bool = False, component: Optional[str] = None,
                n_jobs: int = -1) -> xr.DataArray:
    """One spectral index of FORCE's ``INDEX`` as ``index-compute-hl.c`` computes it, on a ``load_force_ard`` cube.

    The bands are the ARD's 16-bit integers (reflectance times 10000: the values are truncated toward zero as FORCE's
    ``short`` is), the arithmetic is float32 in FORCE's order, the index is the value times 10000 (not rounded: the executor
    truncates it as FORCE's ``(short)`` does, see ``Step.int16``), and where the observation is missing (NaN) so is the index.

    ``kind`` is the function of FORCE: ``"band"`` (``index_band``: the band as it is), ``"differenced"``
    (``index_differenced``: ``(b1 - b2) / (b1 + b2)`` of the two ``bands``; no data where the sum is 0 or the index is outside
    -1 and 1: NDVI, NBR, NDWI of McFeeters, NDMI...), ``"resistance"`` (``index_resistance``: ``f1 (nir - red) / (nir + f2 red -
    f3 blue + f4 10000)`` of ``bands = (NIR, RED, BLUE)``, ``f`` its four factors, ``rbc`` the red-blue correction: EVI with
    ``f = (2.5, 6, 7.5, 1)``, SAVI with ``f = (1.5, 1, 0, 0.5)``, no data where the denominator is 0) and ``"tasseled"``
    (``index_tasseled``: the ``component`` (``brightness``, ``greenness``, ``wetness`` or ``disturbance``) of Crist's matrix on
    ``bands = (BLUE, GREEN, RED, NIR, SWIR1, SWIR2)``, which is ``zeit.tasseled_cap`` in FORCE's arithmetic).

    Returns a float32 ``(time, y, x)`` cube with the coordinates of ``data`` (the ``sensor`` along ``time`` too).
    """
    if not isinstance(data, xr.DataArray) or "band" not in data.dims:
        raise ValueError("force_index needs a (time, band, y, x) cube with the bands named as FORCE names them (zeit.load_force_ard)")
    if kind not in _INDEX_KINDS:
        raise NotImplementedError(f"the index kind {kind!r} is not implemented ({', '.join(_INDEX_KINDS)} are)")
    bands = [str(b) for b in bands]
    have = [str(b) for b in data["band"].values]
    missing = [b for b in bands if b not in have]
    if missing:
        raise ValueError(f"the cube has the bands {have}, not {missing} that the index {name or kind} needs")
    need = {"band": 1, "differenced": 2, "resistance": 3, "tasseled": 6}[kind]
    if len(bands) != need:
        raise ValueError(f"a {kind} index takes {need} band(s), got {bands}")
    if kind == "band":
        out = _to_trunc32(data.sel(band=bands[0], drop=True))
    elif kind == "tasseled":
        from ._tasseled import tasseled_cap

        if component not in ("brightness", "greenness", "wetness", "disturbance"):
            raise ValueError("a tasseled index needs component= brightness, greenness, wetness or disturbance")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tc = tasseled_cap(data.sel(band=bands), [component], coefficients="crist1985", bands=dict(zip(_ROLES, bands)),
                              nodata=None, n_jobs=n_jobs)
        out = tc.sel(band=component, drop=True)
        out.attrs = dict(data.attrs)
    else:
        if kind == "differenced":
            fn = _differenced
        else:
            if f is None or len(f) != 4:
                raise ValueError("a resistance index needs f= (its four factors)")
            fn = lambda a: _resistance(a, f, bool(rbc))                            # noqa: E731
        sub = data.sel(band=bands)
        if sub.chunks is not None:
            sub = sub.chunk({"band": -1})
        out = xr.apply_ufunc(fn, sub, input_core_dims=[["band"]], dask="parallelized", output_dtypes=[np.float32])
        out.attrs = dict(data.attrs)
    out = out.astype(np.float32)
    out.name = name
    out.attrs.update({"algorithm": "force_index", "index": name, "index_kind": kind})
    return out


def _to_trunc32(da: xr.DataArray) -> xr.DataArray:
    out = xr.apply_ufunc(lambda a: np.trunc(a.astype(np.float32, copy=False)), da, dask="parallelized",
                         output_dtypes=[np.float32], keep_attrs=True)
    return out


# ---- force_nrt -------------------------------------------------------------------------------------------------------------

def force_nrt(tss: xr.DataArray, *, fit: Sequence[Any], modes: int = 3, trend: bool = True, calendar: str = "force",
              nodata: Any = None, n_jobs: int = -1) -> xr.DataArray:
    """FORCE's near-real-time monitoring product (``OUTPUT_NRT``, ``interpolate_harmonic``): at each observation after the end of
    the harmonic fit's range, the observation less the prediction of the harmonic model fit within ``fit``.

    ``tss`` is the series of observations ``(time, y, x)`` (NaN missing; the dates of the observations, repeated ones included).
    The result has the observations after ``fit[1]`` (in ``calendar``'s days) in the order of ``tss``, NaN where the observation
    or the fit is missing, with ``tss``'s coordinates (the ``sensor`` along time): FORCE writes it as ``(short)``.
    """
    from ._tsa import _check_calendar, _force_calendar, interpolate

    calendar = _check_calendar(calendar)
    index = pd.DatetimeIndex(tss["time"].values)
    last = pd.Timestamp(fit[1]).normalize()
    if calendar == "force":
        late = _force_calendar(index) > int(_force_calendar(pd.DatetimeIndex([last]))[0])
    else:
        late = np.asarray(index.normalize() > last)
    obs = tss.isel(time=np.flatnonzero(late))
    if obs.sizes["time"] == 0:
        return obs
    pred = interpolate(tss, "harmonic", modes=modes, trend=trend, fit=tuple(fit), calendar=calendar, times=index[late],
                       nodata=nodata, n_jobs=n_jobs)
    out = obs.copy(data=obs.data - pred.data)
    out.attrs = {**tss.attrs, "algorithm": "force_nrt"}
    return out


# ---- folds, periods and standardization ------------------------------------------------------------------------------------

def _covered(by: str, doy_range: Tuple[int, int]) -> List[int]:
    """The periods (quarters, months, weeks or days of the year) FORCE's ``DOY_RANGE`` covers (``param-hl.c``): the days of the
    range, or, when it does not rise (``min >= max``), from the first day to 365 and from 1 to the last."""
    lo, hi = int(doy_range[0]), int(doy_range[1])
    days = list(range(lo, hi + 1)) if lo < hi else list(range(1, hi + 1)) + list(range(lo, 366))
    doy = np.array(sorted(set(days)), dtype=np.int64)
    month = np.searchsorted(_CUM, doy, side="left")                      # 1-12 (the doy2m of date-cl.c)
    number = {"doy": doy, "month": month, "quarter": -(-month // 3), "week": np.minimum(-(-doy // 7), 52)}[by]
    return sorted(set(int(v) for v in number))


def _fit_fold(res: xr.DataArray, by: str, prm: ForcePrm) -> xr.DataArray:
    """The fold FORCE has: the years of ``DATE_RANGE`` and, of the other periods, those ``DOY_RANGE`` covers (``fold-hl.c``: a
    period with no value is no data); where there are no valid values a count of 0 is no data too."""
    d0, d1 = prm["DATE_RANGE"]
    if by == "year":
        res = res.reindex(year=np.arange(d0.year, d1.year + 1))
    else:
        keep = _covered(by, prm["DOY_RANGE"])
        if len(keep) < res.sizes[by]:
            res = res.sel({by: keep})
    if "count" in [str(m) for m in res["metric"].values]:
        res = res.where((res["metric"] != "count") | (res > 0))
    return res


_MOMENTS = ("std", "skew", "kurtosis")


def _zero_one_value_moments(res: xr.DataArray, drop_count: bool) -> xr.DataArray:
    """FORCE computes the moments of a period in float: with one value it is 0/0 = NaN, and its ``(short)`` is 0 on x86 (only a
    period with no value is no data). Sets the std, skew and kurtosis NaN of a period with a value to 0 and drops the added count."""
    names = [str(m) for m in res["metric"].values]
    cnt = res.sel(metric="count")
    has = (cnt > 0).drop_vars("metric")
    parts = [res.sel(metric=m).drop_vars("metric").where(~(res.sel(metric=m).drop_vars("metric").isnull() & has), 0.0)
             if m in _MOMENTS else res.sel(metric=m).drop_vars("metric") for m in names]
    out = xr.concat(parts, dim=xr.DataArray(names, dims="metric", name="metric")).transpose(*res.dims)
    out.attrs = res.attrs
    if drop_count:
        out = out.sel(metric=[m for m in names if m != "count"])
    return out


def _fit_polar(res: xr.DataArray, prm: ForcePrm) -> xr.DataArray:
    """One band for each year of ``DATE_RANGE`` (``pol.ny``), as FORCE has, in 16 bits: the trend and the change read the shorts
    FORCE keeps (``tsa-hl.c``), not the floats."""
    d0, d1 = prm["DATE_RANGE"]
    return _to_int16(res.reindex(year=np.arange(d0.year, d1.year + 1)))


_POL_DATES = ("DEM", "DLM", "DPS", "DSS", "DMS", "DES", "DEV", "DAV", "DLV", "DPY")


def _polar_series(pol: xr.DataArray, prm: ForcePrm, which: str) -> xr.DataArray:
    """The series FORCE's trend (``tro``) and change (``cao``) read for each polar metric (``tsa-hl.c``, ``polar-hl.c``): the shorts
    of the polar metrics, the dates in continuous days (365 days a year from the first one: the change reads all ten of them
    so; the trend of the first nine reads them from 1 January of each year and ``save_force_tsa(series=)`` converts what comes
    out, only DPY is trended in continuous days), and ``DPV`` without ``POL_ADAPTIVE`` is FORCE's ``-DPY`` (its ``theta0`` is 0)."""
    names = [str(m) for m in pol["metric"].values]
    years = np.asarray(pol["year"].values).astype(int)
    shift = xr.DataArray(365.0 * (years - years[0]), dims="year", coords={"year": pol["year"]})
    ce = {m: pol.sel(metric=m) + shift for m in names if m in _POL_DATES}
    parts = []
    for m in names:
        x = pol.sel(metric=m)
        if m in _POL_DATES and (which == "cao" or m == "DPY"):
            x = ce[m]
        if m == "DPV" and not prm["POL_ADAPTIVE"] and "DPY" in ce:
            x = -ce["DPY"]
        parts.append(x)
    return xr.concat(parts, dim=xr.DataArray(names, dims="metric", name="metric")).transpose(*pol.dims)


def _scaled_std(res: xr.DataArray, method: str) -> xr.DataArray:
    """What FORCE keeps of a standardized series: the z-score times 10000 (``NORMALIZE``: the deviation is in units of
    1e-4) or the centered value, clipped to the 16 bits (``standardize-hl.c``)."""
    if method.lower() == "normalize":
        res = res * 10000.0
    return res.clip(-32768.0, 32767.0)


# ---- the report ------------------------------------------------------------------------------------------------------------

@dataclass
class TileRun:
    """What happened to a tile: ``status`` is ``done``, ``skipped`` (it was done by an earlier run), ``empty`` (no observation:
    a warning, unless ``FAIL_IF_EMPTY``) or ``failed`` (``error`` says why)."""
    tile: str
    status: str
    files: List[Path] = field(default_factory=list)
    seconds: float = 0.0
    blocks: int = 0
    error: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    peak_bytes: int = 0


@dataclass
class ForceTsaReport:
    """The result of ``zeit.force_tsa``: one ``TileRun`` per tile."""
    plan: ForceTsaPlan
    runs: Dict[str, TileRun] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    dry_run: bool = False
    planned: Dict[str, List[Path]] = field(default_factory=dict)
    seconds: float = 0.0
    stopped: bool = False

    def _of(self, status: str) -> List[str]:
        return [t for t, r in self.runs.items() if r.status == status]

    done = property(lambda self: self._of("done"))
    skipped = property(lambda self: self._of("skipped"))
    failed = property(lambda self: self._of("failed"))
    empty = property(lambda self: self._of("empty"))

    @property
    def files(self) -> List[Path]:
        """The files written by this run."""
        return sorted(f for r in self.runs.values() if r.status == "done" for f in r.files)

    @property
    def ok(self) -> bool:
        """No tile failed (and the run was not stopped)."""
        return not self.failed and not self.stopped

    def __str__(self) -> str:
        if self.dry_run:
            n = sum(len(v) for v in self.planned.values())
            return f"dry run: {len(self.planned)} tile(s), {n} file(s) would be written"
        lines = [f"force_tsa: {len(self.done)} done, {len(self.skipped)} skipped, {len(self.empty)} empty, "
                 f"{len(self.failed)} failed; {len(self.files)} file(s) written in {self.seconds:.1f} s"]
        for t, r in self.runs.items():
            extra = f"  {r.error}" if r.error else ""
            lines.append(f"  {t}: {r.status}  {len(r.files)} files, {r.blocks} block(s), {r.seconds:.1f} s{extra}")
        lines += [f"  warning: {w}" for w in self.warnings]
        return "\n".join(lines)

    __repr__ = __str__


class ForceTsaFailed(RuntimeError):
    """A tile failed with ``READ_ERROR_PRIMARY = STOP``: the batch stopped (``report`` has what was done)."""

    def __init__(self, message: str, report: ForceTsaReport):
        super().__init__(message)
        self.report = report


# ---- blocks ----------------------------------------------------------------------------------------------------------------

def _bytes_per_pixel(nt: int, ni: int, nb: int) -> int:
    """What a pixel of a block takes at the most: the bands as they are read (int16, float32, the masked copy), the index in
    float64 with its copies, and the interpolated series with the products made of it."""
    return int(nt * (nb * 10 + 56) + ni * 64 + 4096)


def _default_memory() -> int:
    try:
        import psutil

        return int(min(4 * 2 ** 30, 0.35 * psutil.virtual_memory().available))
    except Exception:                                                   # pragma: no cover - psutil is a dependency of dask's extras
        return 2 * 2 ** 30


def _block_shape(ny: int, nx: int, res: float, chunk_size: Optional[Tuple[float, float]], block_size: Any,
                 per_pixel: int, budget: int) -> Tuple[int, int]:
    """The rows and columns of a block: ``block_size`` as it is, else ``CHUNK_SIZE`` (map units; rounded up to the 256-pixel
    blocks of the reader and the files when the tile has them), reduced until a block fits ``budget`` bytes."""
    if block_size is not None:
        by, bx = (int(block_size), int(block_size)) if np.ndim(block_size) == 0 else (int(block_size[0]), int(block_size[1]))
        if by < 1 or bx < 1:
            raise ValueError(f"block_size must be positive, got {block_size!r}")
        return min(by, ny), min(bx, nx)
    wy, wx = ny, nx
    if chunk_size is not None:
        wx = max(1, int(round(chunk_size[0] / res)))
        wy = max(1, int(round(chunk_size[1] / res)))
        if ny > 256:
            wy = -(-wy // 256) * 256
        if nx > 256:
            wx = -(-wx // 256) * 256
        wy, wx = min(wy, ny), min(wx, nx)
    side = max(wy, wx)
    options = sorted({s for s in [side] + [k * 256 for k in range(1, side // 256 + 1)] + [128, 64, 32, 16, 8, 4, 2, 1] if s <= side},
                     reverse=True)
    for s in options:
        by, bx = min(wy, s), min(wx, s)
        if by * bx * per_pixel <= budget:
            return by, bx
    return 1, 1                                                         # pragma: no cover


def _windows(ny: int, nx: int, by: int, bx: int) -> List[Tuple[int, int, int, int]]:
    return [(y, min(y + by, ny), x, min(x + bx, nx)) for y in range(0, ny, by) for x in range(0, nx, bx)]


# ---- the steps -------------------------------------------------------------------------------------------------------------

def _function(func: str):
    """The callable of a step: a public function of ``zeit`` or a primitive of this module."""
    if func == "force_index":
        return force_index
    if func == "force_nrt":
        return force_nrt
    if func.startswith("zeit."):
        import zeit

        return getattr(zeit, func[5:])
    raise ValueError(f"the plan calls {func!r}, which the executor does not know")


class _Context:
    def __init__(self, plan: ForceTsaPlan, threads: int):
        self.plan, self.prm, self.threads = plan, plan.prm, threads


def _run_step(step: Step, results: Dict[str, Any], ctx: _Context) -> Any:
    """One call of the plan on the results so far: the function, ``each`` metric, the integer cast and FORCE's periods."""
    ins = [results[i] for i in step.inputs]
    if step.func == "=":
        return ins[0]
    fn = _function(step.func)
    kw = dict(step.args)
    if "n_jobs" in inspect.signature(fn).parameters:
        kw["n_jobs"] = ctx.threads
    if step.each:
        src = ins[0]
        if step.id in ("tro", "cao"):
            src = _polar_series(src, ctx.prm, step.id)
        return {str(m): fn(src.sel(metric=m), **kw) for m in src["metric"].values}
    moments = step.func == "zeit.temporal_metrics" and any(str(m).lower() in _MOMENTS for m in kw.get("metrics", ()))
    if moments:                                                         # a count is needed to tell 0/0 from no value
        asked = [str(m).lower() for m in kw["metrics"]]
        if "count" not in asked:
            kw["metrics"] = asked + ["count"]
    res = fn(*ins, **kw)
    if moments:
        res = _zero_one_value_moments(res, drop_count="count" not in asked)
    if step.func == "zeit.temporal_metrics" and step.args.get("by"):
        res = _fit_fold(res, step.args["by"], ctx.prm)
    elif step.func == "zeit.polar_metrics":
        res = _fit_polar(res, ctx.prm)
    elif step.func == "zeit.standardize":
        res = _scaled_std(res, step.args["method"])
    if step.int16:
        res = _to_int16(res)
    return res


def _adjusted(cube: xr.DataArray, step: Step) -> xr.DataArray:
    """``SPECTRAL_ADJUST``: ``zeit.spectral_adjust`` on the cube (lazy), the ten bands named as FORCE names them and cast to 16
    bits as FORCE's ``(short)`` does."""
    from ._specadjust import spectral_adjust

    if all(str(s).startswith("SEN2") for s in cube["sensor"].values):
        return cube                                                       # Sentinel-2 passes through: FORCE's ten bands as they are
    out = spectral_adjust(cube, bands=dict(step.args["bands"]), sensor=[str(s) for s in cube["sensor"].values], n_jobs=1)
    out = out.assign_coords(band=[_ADJUST_NAMES[str(b)] for b in out["band"].values])
    out = xr.apply_ufunc(lambda a: np.trunc(a), out, dask="parallelized", output_dtypes=[out.dtype], keep_attrs=True)
    return out


# ---- the tiles -------------------------------------------------------------------------------------------------------------

def _fingerprint(plan: ForceTsaPlan) -> str:
    items = sorted((k, repr(v)) for k, v in plan.prm.values.items() if k not in _NOT_IN_MARKER)
    return hashlib.sha1(json.dumps(items).encode("utf-8")).hexdigest()[:10]


def _targets(plan: ForceTsaPlan, tile: str) -> List[Path]:
    """The files the plan writes for a tile (``plan.file_names``, in the tile's folder or, with subfolders, the product's)."""
    root = Path(plan.write_args["root"])
    out = []
    for ip in plan.indices:
        for code, name in zip(plan.product_names(ip.name), plan.file_names(ip.name)):
            out.append(root / tile / (code if plan.write_args.get("subfolders") else "") / name)
    return out


def _marker(plan: ForceTsaPlan, tile: str) -> Path:
    return Path(plan.write_args["root"]) / tile / _MARKER.format(_fingerprint(plan))


def _is_done(plan: ForceTsaPlan, tile: str) -> bool:
    """The tile was finished by an earlier run of this file: its marker is there and so are the files it lists."""
    m = _marker(plan, tile)
    if not m.is_file():
        return False
    try:
        listed = json.loads(m.read_text(encoding="utf-8"))["files"]
    except (OSError, ValueError, KeyError):
        return False
    return all((m.parent / f).is_file() for f in listed)


def _write_product(sink: Any, step: Step, res: Any, ip: IndexPlan, results: Dict[str, Any], plan: ForceTsaPlan, grid: Any) -> None:
    w = plan.write_args
    extra = dict(step.write)
    if "series" in extra:
        extra["series"] = results[extra["series"]]
    if isinstance(res, xr.DataArray) and "time" in res.dims and res.sizes["time"] == 0:
        warnings.warn(f"{ip.name} {step.product}: no observation after the end of the fit range, nothing to write", stacklevel=2)
        return
    sink.write(res, name=step.product, index=ip.name, sensors=w["sensors"], target=w["target"], date_range=w["date_range"],
               doy_range=w["doy_range"], grid=grid, subfolders=w["subfolders"], metric=extra.pop("metric", None),
               series=extra.pop("series", None))


def _check_resolution(cube: xr.DataArray, plan: ForceTsaPlan) -> None:
    res = float(plan.options["resolution"])
    px = [float(v) for v in cube.attrs["resolution"]]
    if any(abs(p - res) > 1e-6 * res for p in px):
        raise ValueError(f"RESOLUTION = {res:g}, but the ARD's pixels are {px[0]:g} x {px[1]:g} m: FORCE would resample "
                         "(nearest) to RESOLUTION, Zeit does not; set RESOLUTION to the ARD's")


def _run_tile(plan: ForceTsaPlan, tile: str, threads: int, overwrite: bool, block_size: Any, memory: Optional[int],
              verbose: bool, groups: Optional[List[List[IndexPlan]]] = None) -> TileRun:
    import dask

    from ._force_tsa_io import TileSink

    t0 = time.perf_counter()
    args = dict(plan.load.args)
    root = args.pop("root")
    run = TileRun(tile, "done")
    try:
        cube = load_force_ard(root, tiles=[tile], **args)
    except NoObservationsError as e:
        if plan.options["fail_if_empty"]:
            raise
        run.status, run.error = "empty", str(e)
        run.warnings.append(f"{tile}: {e} (FAIL_IF_EMPTY = FALSE: nothing is written)")
        return run
    _check_resolution(cube, plan)
    grid = cube
    if plan.adjust is not None:
        cube = _adjusted(cube, plan.adjust)
    ny, nx = cube.sizes["y"], cube.sizes["x"]
    nt = cube.sizes["time"]
    d0, d1 = plan.prm["DATE_RANGE"]
    ni = nt if plan.prm["INTERPOLATE"] == "NONE" else max(1, int((_ce(d1) - _ce(d0) + 1) // plan.prm["INT_DAY"]))
    res = float(cube.attrs["resolution"][0])
    budget = memory if memory is not None else _default_memory()
    by, bx = _block_shape(ny, nx, res, plan.options["chunk_size"], block_size, _bytes_per_pixel(nt, ni, cube.sizes["band"]), budget)
    windows = _windows(ny, nx, by, bx)
    run.blocks = len(windows)
    if verbose:
        print(f"  {tile}: {nt} observations, {ny} x {nx} pixels in {len(windows)} block(s) of {by} x {bx}", flush=True)
    todo = groups if groups is not None else [list(plan.indices)]
    sink = TileSink(plan.write_args["root"], tile, overwrite=overwrite)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for group in todo:
                for k, (y0, y1, x0, x1) in enumerate(windows):
                    with dask.config.set(scheduler="threads", num_workers=threads):
                        block = cube.isel(y=slice(y0, y1), x=slice(x0, x1)).compute()
                    for ip in group:
                        results: Dict[str, Any] = {"cube": block}
                        ctx = _Context(plan, threads)
                        for step in ip.steps:
                            results[step.id] = _run_step(step, results, ctx)
                            if step.product is not None:
                                _write_product(sink, step, results[step.id], ip, results, plan, grid)
                        results.clear()
                sink.close_open()
        written = sink.commit()
    except BaseException:
        sink.abort()
        raise
    wrapped = sink.wrapped()
    if wrapped:
        run.warnings.append("values outside the 16-bit integers wrapped, as FORCE's (short) does: "
                            + ", ".join(f"{k} {v}" for k, v in sorted(wrapped.items())))
    run.warnings += sorted({f"{w.category.__name__}: {w.message}" for w in caught if issubclass(w.category, UserWarning)
                            and "wrapped" not in str(w.message)})
    run.files = written
    expected = {p for p in _targets(plan, tile)}
    unexpected = [p for p in written if p not in expected]
    if unexpected:                                                       # pragma: no cover - the plan and the writer agree
        run.warnings.append(f"{len(unexpected)} file(s) are not the ones the plan lists, the first: {unexpected[0].name}")
    run.seconds = time.perf_counter() - t0
    m = _marker(plan, tile)
    m.write_text(json.dumps({"files": sorted(p.name if not plan.write_args.get("subfolders") else str(p.relative_to(m.parent))
                                             for p in written), "prm": str(plan.prm.path), "seconds": run.seconds,
                             "blocks": run.blocks}, indent=1), encoding="utf-8")
    return run


def _groups(plan: ForceTsaPlan, max_open: int) -> List[List[IndexPlan]]:
    """The indices of a pass over the tile: all of them while their files (kept open until the tile is done) are at most
    ``max_open``, else the indices a few at a time (the ARD is read again for each pass)."""
    out: List[List[IndexPlan]] = [[]]
    n = 0
    for ip in plan.indices:
        k = len(plan.product_names(ip.name))
        if out[-1] and n + k > max_open:
            out.append([])
            n = 0
        out[-1].append(ip)
        n += k
    return out


# ---- the entry point -------------------------------------------------------------------------------------------------------

def force_tsa(prm: Union[ForcePrm, ForceTsaPlan, str, Path], *, n_jobs: int = 8, tiles: Optional[Sequence[str]] = None,
              overwrite: bool = False, dry_run: bool = False, block_size: Any = None, max_memory: Optional[float] = None,
              max_open_files: int = 400, verbose: bool = False) -> ForceTsaReport:
    """Runs a FORCE TSA parameter file (``++PARAM_TSA_START++``) with Zeit and writes FORCE's products.

    The file is read as FORCE reads it, validated, and **refused before anything is written** when it asks for something Zeit does
    not do (``zeit.read_force_prm``: ``ForcePrmUnsupported`` lists each key, value and reason; nothing is ignored in silence). Then,
    for each tile of ``DIR_LOWER`` the file selects (``FILE_TILE``, ``X_TILE_RANGE``, ``Y_TILE_RANGE``) the plan of
    ``zeit.plan_force_tsa`` runs: the ARD is read (``zeit.load_force_ard``: QAI screening, noise filter, dates, sensors), and,
    block by block, each ``INDEX`` goes through ``force_index`` -> the series (TSS) -> ``zeit.interpolate`` (TSI) -> the folds and
    statistics -> the polar metrics and coordinates -> the trends and changes -> ``zeit.save_force_tsa``'s files (a window at a time).
    ``dry_run=True`` only prints the plan and the files that would be written.

    A block is a window of the tile that fits the memory; the results do not depend on its size. A tile that finishes gets a marker
    (``.zeit-force-tsa-<id>.json`` in its folder) and the files their names; a tile with its marker is skipped when the file is
    run again, so an interrupted batch resumes where it stopped. A tile that fails (an unreadable file, ...) is reported and the
    others go on (``READ_ERROR_PRIMARY = SKIP``, the default; ``STOP`` stops the batch with ``ForceTsaFailed``), its half-written
    files removed. A tile with no observation at all is a warning, an error with ``FAIL_IF_EMPTY = TRUE``.

    Parameters
    ----------
    prm
        The ``.prm`` (a path), a ``ForcePrm`` or a ``ForceTsaPlan``.
    n_jobs
        Threads (at most; ``NTHREAD_COMPUTE`` of the file lowers it): the reading, the core of each function and the writer share them.
        One tile at a time, one block at a time.
    tiles
        Only these tiles (``["X0069_Y0042", ...]``) of the ones the file selects.
    overwrite
        Replace the files a tile has (without it, a tile whose files exist and that has no marker is an error before anything runs).
    dry_run
        Print the plan (the calls, the files) and write nothing.
    block_size
        Rows and columns of a block (an int or a pair), instead of deriving it from ``CHUNK_SIZE`` (in map units, rounded up to
        the 256 pixels of the files) and ``max_memory``.
    max_memory
        Bytes (a block takes about ``bytes_per_pixel x pixels``; default the smaller of 4 GiB and a third of the free memory).
    max_open_files
        The files of the products are kept open until the tile is done; with more than this many, the indices go in passes.
    verbose
        Print a line for each tile.

    Returns
    -------
    ForceTsaReport
        ``done``, ``skipped``, ``empty`` and ``failed`` tiles, the ``files`` written, ``warnings`` and the seconds; ``ok`` is False when
        a tile failed.
    """
    if n_jobs is None or int(n_jobs) <= 0:
        from ._threads import resolve

        n_jobs = resolve(-1)
    plan = prm if isinstance(prm, ForceTsaPlan) else plan_force_tsa(prm, n_jobs=int(n_jobs))
    threads = int(plan.options["n_jobs"] or n_jobs)
    names = plan.tile_names()
    if not names:
        raise ValueError(f"{plan.prm._where()}: no tile of {plan.load.args['root']} is selected by FILE_TILE, X_TILE_RANGE and Y_TILE_RANGE")
    if tiles is not None:
        want = [tiles] if isinstance(tiles, str) else list(tiles)
        unknown = [t for t in want if t not in names]
        if unknown:
            raise ValueError(f"tiles {unknown} are not among the tiles the file selects ({', '.join(names)})")
        names = [t for t in names if t in want]
    memory = None if max_memory is None else int(max_memory)
    report = ForceTsaReport(plan=plan, dry_run=dry_run)
    report.warnings = list(plan.warnings)
    if dry_run:
        print(plan.describe())
        print(f"\nTiles ({len(names)}): {', '.join(names)}")
        for i, t in enumerate(names):
            files = _targets(plan, t)
            report.planned[t] = files
            state = "  (done: skipped)" if not overwrite and _is_done(plan, t) else ""
            if i == 0:
                print(f"\n{len(files)} files per tile, in {Path(plan.write_args['root']) / t}{state}:")
                for f in files:
                    print(f"  {f.name}" if not plan.write_args.get("subfolders") else f"  {f.relative_to(f.parents[1])}")
            else:
                print(f"{t}: the same {len(files)} files{state}")
        return report

    # nothing is run if a tile's files are there and it was not finished: they are not ours to replace
    if not overwrite:
        clash = []
        for t in names:
            if _is_done(plan, t):
                continue
            clash += [p for p in _targets(plan, t) if p.exists()]
        if clash:
            raise FileExistsError(f"{len(clash)} output file(s) exist in tiles that were not finished by this file (overwrite=True "
                                  f"replaces them), the first: {clash[0]}")
    groups = _groups(plan, int(max_open_files))
    t_start = time.perf_counter()
    for tile in names:
        if not overwrite and _is_done(plan, tile):
            report.runs[tile] = TileRun(tile, "skipped", files=_targets(plan, tile))
            if verbose:
                print(f"  {tile}: done before, skipped", flush=True)
            continue
        try:
            run = _run_tile(plan, tile, threads, overwrite, block_size, memory, verbose, groups)
        except KeyboardInterrupt:
            raise
        except Exception as e:                                           # noqa: BLE001 - a tile that fails does not stop the batch
            run = TileRun(tile, "failed", error=f"{type(e).__name__}: {e}")
            run.warnings.append(traceback.format_exc(limit=-3))
            report.runs[tile] = run
            if verbose:
                print(f"  {tile}: FAILED {run.error}", flush=True)
            if plan.options["on_error"] == "stop":
                report.stopped = True
                report.seconds = time.perf_counter() - t_start
                raise ForceTsaFailed(f"tile {tile} failed and READ_ERROR_PRIMARY = STOP: {run.error}", report) from e
            continue
        report.runs[tile] = run
        report.warnings += [w for w in run.warnings if w not in report.warnings]
        if verbose:
            print(f"  {tile}: {run.status}  {len(run.files)} files, {run.seconds:.1f} s", flush=True)
    report.seconds = time.perf_counter() - t_start
    return report
