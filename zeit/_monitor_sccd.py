"""``zeit.monitor(method="sccd")``: S-CCD on every pixel of the mask, going on from each pixel's
saved state. Experimental.

``SCCD`` gives ``_monitor.Monitor`` what differs between the methods (see ``_monitor._how``). The
state of a block is in three parts: the Kalman filters (``model``), the counters, alerts and
anomalies (``state``) and the observations each pixel still needs (``queue``, one row per
observation, not per pixel). The engine is ``_core.sccd.monitor_*``, in Rust; the parameters are
not in the state and are given to it, the same, at every update.
"""

import datetime
import json
import logging
import os
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd
import xarray as xr

from ._bandpass import _NAMES
from ._ccdc_api import _as_ccdc_cube, _band_indices, _missing_values, _to_10000
from ._cva import ROLES as RULE_ROLES, _roles_of
from ._load import load_raster
from ._monitor import (ALERTS, CONFIRMED, NO_MODEL, NONE, PROVISIONAL, RECOVERED, _MAPS, _to_dates)
from ._monitor_store import SCCD_FORMAT_VERSION

_log = logging.getLogger(__name__)

Columns = Dict[str, np.ndarray]

_EPOCH = 719_163  # the ordinal day of 1970-01-01
_WAITING, _MONITORING, _FAILED = 0, 1, 3  # the modes of the state
#: Where red, NIR and SWIR1 are among Blue, Green, Red, NIR, SWIR1, SWIR2.
_ORDER = [2, 3, 4]


class _Source(NamedTuple):
    cube: xr.DataArray            # (time, band, y, x), in date order
    qa: Optional[xr.DataArray]    # (time, y, x), the Fmask codes; None: every date clear
    sentinels: list               # the values that are no observation, besides NaN
    factor: Optional[np.ndarray]  # what takes the values to reflectance x 10000, None: already there


def _one_date(data: Any, qa: Any, chunks: Any) -> Tuple[Any, Any]:
    """One dated image has its date as a scalar coordinate and no time axis; an update takes it as
    a cube of one date."""
    if isinstance(data, (str, os.PathLike)):
        data = load_raster(data, chunks=chunks)
    if isinstance(data, (xr.DataArray, xr.Dataset)) and "time" not in data.dims and "time" in data.coords \
            and data.coords["time"].ndim == 0:
        data = data.expand_dims("time")
    if qa is not None and not isinstance(qa, str) and np.ndim(qa) == 2:  # the codes of one image
        qa = np.asarray(qa)[None]
    return data, qa


def _rule(names: List[str], known: bool, direction: str) -> Optional[List[int]]:
    """The positions of red, NIR and SWIR1, which tell a gain from a loss: by the names of the bands,
    else by the order of 6 bands. None when they are not known."""
    lower = [n.lower() for n in names] if known else []
    if known:
        same = {role: names[lower.index(role)] for role in RULE_ROLES if role in lower}
        found = _roles_of(names, same)
        if found:
            return [found[role] for role in RULE_ROLES]
    # names that put one of the three elsewhere say the order is another
    moved = any(name in (role,) + tuple(n.lower() for n in _NAMES[role]) and i != at
                for role, at in zip(RULE_ROLES, _ORDER) for i, name in enumerate(lower))
    if len(names) == 6 and not moved:
        return list(_ORDER)
    missing = (f"zeit.monitor: the red, NIR and SWIR1 bands are not known among {names} (name them 'red', 'nir' and "
               "'swir1', or give the 6 bands Blue, Green, Red, NIR, SWIR1, SWIR2)")
    if direction == "gain":
        raise ValueError(f"{missing}: direction='gain' cannot tell the gains from the losses")
    _log.warning("%s: every break is an alert, gains included", missing)
    return None


def _keywords(params: Dict[str, Any], threads: int) -> Dict[str, Any]:
    year = params["train_end"]
    return dict(conse=params["conse"], prob_threshold=params["prob_threshold"], outlier_prob=params["outlier_prob"],
                max_angle=params["max_angle"], detection_bands=params["detection_bands"],
                tmask_bands=params["tmask_bands"], valid_min=params["valid_min"], valid_max=params["valid_max"],
                max_queue=params["max_queue"],
                alert_from=0 if year is None else datetime.date(year, 1, 1).toordinal(), rule=params["rule"],
                gain=params["direction"] == "gain", n_jobs=threads)


def _values(source: _Source, ys: slice, xs: slice, inside: np.ndarray, threads: int) -> Tuple[np.ndarray, np.ndarray]:
    """Of one block, the values (pixels of the mask, bands, images) in reflectance x 10000 and the
    Fmask codes (pixels, images); an image with a band missing is no observation (255, values 0)."""
    block = source.cube.isel(y=ys, x=xs)
    codes = None if source.qa is None else source.qa.isel(y=ys, x=xs)
    lazy = [block.data] if block.chunks is not None else []
    if codes is not None and codes.chunks is not None:
        lazy.append(codes.data)
    if lazy:
        import dask

        options = dict(scheduler="threads", num_workers=threads) if threads > 1 else dict(scheduler="synchronous")
        computed = list(dask.compute(*lazy, **options))
    data = computed.pop(0) if block.chunks is not None else block.values
    n_images, n_bands = data.shape[:2]
    if codes is None:
        qa = np.zeros((n_images, inside.size), dtype=np.int32)
    else:
        qa = np.asarray(computed.pop(0) if codes.chunks is not None else codes.values, dtype=np.float64)
        qa = np.where(np.isnan(qa), 255, qa).astype(np.int32).reshape(n_images, inside.size)
    data = np.array(data, dtype=np.float64).reshape(n_images, n_bands, inside.size)
    if not inside.all():
        data, qa = data[:, :, inside.ravel()], qa[:, inside.ravel()]
    for value in source.sentinels:
        data[data == value] = np.nan
    if source.factor is not None:
        data *= source.factor.reshape(1, -1, 1)
    values, qa = np.ascontiguousarray(data.transpose(2, 1, 0)), np.ascontiguousarray(qa.T)
    complete = np.isfinite(values).all(axis=1)
    if not complete.all():
        qa[~complete] = 255
        values[np.broadcast_to(~complete[:, None], values.shape)] = 0.0
    return values, qa


def _join_days(values: np.ndarray, qa: np.ndarray, images: np.ndarray,
               params: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """One observation per day (``images``: the day of each): the mean of the clear images of the
    day, or, without a clear one, the image of the lowest Fmask code."""
    first = np.flatnonzero(np.diff(images, prepend=-1))
    if len(first) == len(images):
        return values, qa
    joined, codes = values[:, :, first], qa[:, first]
    for day in np.flatnonzero(np.bincount(images) > 1):
        same = np.flatnonzero(images == day)
        v, q = values[:, :, same], qa[:, same]
        clear = (q < 2) & ((v > params["valid_min"]) & (v < params["valid_max"])).all(axis=1)
        count = clear.sum(axis=1)[:, None]
        best = np.argmin(q, axis=1)[:, None]
        other = np.take_along_axis(v, best[:, None], axis=2)[:, :, 0]
        mean = np.where(clear[:, None], v, 0.0).sum(axis=2) / np.maximum(count, 1)
        joined[:, :, day] = np.where(count > 0, mean, other)
        codes[:, day] = np.where(count[:, 0] > 0, np.where(clear, q, 255).min(axis=1),
                                 np.take_along_axis(q, best, axis=1)[:, 0])
    return joined, codes


def _update(parts: tuple, values: np.ndarray, qa: np.ndarray, days: np.ndarray, params: Dict[str, Any],
            threads: int) -> Dict[str, Columns]:
    from . import _core

    out = _core.sccd.monitor_update(*parts, values, qa, (days + _EPOCH).astype(np.int32), **_keywords(params, threads))
    return dict(zip(_Sccd.parts, out))


def _modelled(state: Columns) -> np.ndarray:
    return (state["n_models"] > 0) & (state["mode"] != _FAILED)


def _same_bytes(a: Columns, b: Columns) -> bool:
    return all(a[k].shape == b[k].shape
               and np.array_equal(np.ascontiguousarray(a[k]).reshape(-1).view(f"u{a[k].itemsize}"),
                                  np.ascontiguousarray(b[k]).reshape(-1).view(f"u{b[k].itemsize}")) for k in a)


class _Sccd:
    name, algorithm, version = "sccd", "S-CCD", SCCD_FORMAT_VERSION
    parts = ("model", "state", "queue")
    writes_model = True  # an update changes the filters too

    # -- the data ------------------------------------------------------------

    def read(self, data: Any, *, dates: Any, band: Any, nodata: Any, chunks: Any, qa: Any, bands: Any,
             scale: Any) -> Tuple[_Source, bool, tuple]:
        """The data, True for one pixel, and (band names, scale_factor, add_offset), None where unknown."""
        if band is not None:
            raise ValueError("band: only with method='ewmacd' or 'cusum', not with method='sccd' (bands= chooses its "
                             "bands)")
        data, qa = _one_date(data, qa, chunks)
        cube, codes, pixel = _as_ccdc_cube(data, qa=qa, dates=dates, bands=bands, chunks=chunks)
        times = pd.DatetimeIndex(cube.time.values)
        if not times.is_monotonic_increasing:
            order = np.argsort(times.values, kind="stable")
            cube = cube.isel(time=order)
            codes = None if codes is None else codes.isel(time=order)
        names = [str(b) for b in cube.band.values]
        known = None if all(n.isdigit() for n in names) or names == ["value"] else names
        scale_factor, offset = (None if cube.attrs.get(k) is None else float(cube.attrs[k])
                                for k in ("scale_factor", "add_offset"))
        source = _Source(cube, codes, _missing_values(cube, nodata), _to_10000(cube, scale))
        return source, pixel, (known, scale_factor, offset)

    def cube(self, source: _Source) -> xr.DataArray:
        return source.cube

    def take(self, source: _Source, images: np.ndarray) -> _Source:
        qa = None if source.qa is None else source.qa.isel(time=images)
        return source._replace(cube=source.cube.isel(time=images), qa=qa)

    def items(self, n_images: int, params: Dict[str, Any]) -> int:
        """Values held per pixel, in float64: those read, and the block's parts (the old and the
        new ones, about 2 KB per pixel with 6 bands, mostly the filters)."""
        return (n_images + 40) * params["n_bands"]

    # -- parameters ----------------------------------------------------------

    def setup(self, source: _Source, names: tuple, years: np.ndarray, normalization: Any,
              given: Dict[str, Any]) -> Dict[str, Any]:
        from . import _core

        def of(name: str, default: Any) -> Any:
            return default if given[name] is None else given[name]

        labels = [str(b) for b in source.cube.band.values]
        probability = float(of("prob_threshold", 0.999999))
        valid = of("valid_range", (0.0, 10000.0))
        year = given["train_end"]
        params = dict(
            conse=int(of("conse", 6)), prob_threshold=probability,
            outlier_prob=float(of("outlier_prob", max(1 - (1 - probability) / 10, 0.99999))),
            max_angle=float(of("max_angle", 30.0)),
            detection_bands=_band_indices(given["detection_bands"], labels, "detection_bands"),
            tmask_bands=_band_indices(given["tmask_bands"], labels, "tmask_bands"),
            valid_min=float(valid[0]), valid_max=float(valid[1]), max_queue=int(of("max_queue", 300)),
            train_end=None if year is None else int(year), direction=given["direction"],
            rule=_rule(labels, names[0] is not None, given["direction"]), precision=given["precision"],
            to_10000=1.0 if source.factor is None else float(source.factor.flat[0]), n_bands=len(labels),
            masked_by_qa=source.qa is not None, spatial_normalize=normalization)
        # the core's own checks, before any block or folder
        empty = _core.sccd.monitor_new(0, len(labels), params["precision"])
        _update(empty, np.zeros((0, len(labels), 1)), np.zeros((0, 1), np.int32), np.array([1]), params, 1)
        return params

    def stored(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return dict(params)

    def check_new(self, trained: tuple, new: tuple, source: _Source, params: Dict[str, Any]) -> None:
        names = [str(b) for b in source.cube.band.values]
        if len(names) != params["n_bands"] or (trained[0] is not None and new[0] is not None and trained[0] != new[0]):
            was = trained[0] if trained[0] is not None else f"{params['n_bands']} bands"
            raise ValueError(f"the new data has the bands {names} and the monitor {was}: give the same bands in the "
                             "same order (bands=), and the Fmask codes with qa=")
        if params["masked_by_qa"] and source.qa is None:
            raise ValueError("the monitor was created with qa= and the new data has none, so its clouds would be taken "
                             "as clear: give the Fmask codes with qa=")
        for label, before, now in zip(("scale_factor", "add_offset"), trained[1:], new[1:]):
            if before is not None and now is not None and before != now:
                raise ValueError(f"the new data has the {label} {now!r} and the training had {before!r}")
        factor = 1.0 if source.factor is None else float(source.factor.flat[0])
        if not np.isclose(factor, params["to_10000"]):
            raise ValueError(f"the new data is multiplied by {factor:g} to be reflectance x 10000 and that of the "
                             f"monitor by {params['to_10000']:g}: give scale= as in zeit.monitor")

    def check_years(self, years: np.ndarray, params: Dict[str, Any]) -> None:
        pass  # no training period: any date after the last one used

    def monitor_start(self, before: int, years: np.ndarray, days: np.ndarray, params: Dict[str, Any]) -> int:
        return 0

    # -- blocks --------------------------------------------------------------

    def train(self, source: _Source, ys: slice, xs: slice, inside: np.ndarray, images: np.ndarray,
              years: np.ndarray, doys: np.ndarray, days: np.ndarray, params: Dict[str, Any], threads: int) -> tuple:
        from . import _core

        values, qa = _join_days(*_values(source, ys, xs, inside, threads), images, params)
        new = _core.sccd.monitor_new(len(values), params["n_bands"], params["precision"])
        out = _update(new, values, qa, days, params, threads)
        return tuple(out[kind] for kind in self.parts)

    def modelled(self, parts: Dict[str, Columns]) -> int:
        return int(_modelled(parts["state"]).sum())

    def advance(self, load: Any, entry: dict, monitor_start: int, source: _Source, ys: slice, xs: slice,
                inside: np.ndarray, images: np.ndarray, years: np.ndarray, doys: np.ndarray, days: np.ndarray,
                params: Dict[str, Any], threads: int) -> Optional[tuple]:
        """The parts of a block that changed and its pixels with a model; None when the new dates
        hold no observation of it (nothing is read or written)."""
        values, qa = _join_days(*_values(source, ys, xs, inside, threads), images, params)
        if not (qa < 255).any():
            return None
        old = {kind: load(entry[kind]) for kind in self.parts}
        new = _update(tuple(old[kind] for kind in self.parts), values, qa, days, params, threads)
        changed = {kind: new[kind] for kind in self.parts if not _same_bytes(old[kind], new[kind])}
        return changed, self.modelled(new)

    # -- maps ----------------------------------------------------------------

    def alert_columns(self, load: Any, entry: dict, monitor_start: int, since: int, params: Dict[str, Any],
                      threads: int) -> Columns:
        """The maps of the pixels of a state; dates as days since 1970-01-01, 0 for none."""
        state = load(entry["state"])
        mode = state["mode"]
        modelled = _modelled(state)
        start, loss, confirm = (state[k].astype(np.int64) for k in ("anomaly_start", "loss_date", "loss_confirm"))
        year = params["train_end"]
        from_day = 0 if year is None else datetime.date(year, 1, 1).toordinal() - _EPOCH

        provisional = modelled & (mode == _MONITORING) & (state["n_anomalies"] > 0) & (start >= from_day)
        if params["rule"] is not None:
            red, nir, swir1 = (state["anomaly_magnitude"][b] for b in params["rule"])
            provisional &= ((red < 0) & (nir > 0) & (swir1 < 0)) == (params["direction"] == "gain")

        alert = np.full(mode.shape, NONE, dtype=np.uint8)
        alert[loss > 0] = CONFIRMED
        alert[(loss > 0) & (state["recovered"] > 0)] = RECOVERED
        alert[provisional] = PROVISIONAL
        alert[~modelled] = NO_MODEL

        magnitude = np.full(state["loss_magnitude"].shape, np.nan, dtype=np.float32)
        for where, column in (((alert == CONFIRMED) | (alert == RECOVERED), "loss_magnitude"),
                              (provisional, "anomaly_magnitude")):
            magnitude[:, where] = state[column][:, where]
        return dict(
            alert=alert,
            alert_date=np.where(provisional, start, np.where(modelled, loss, 0)),
            confirm_date=np.where(modelled & ~provisional, confirm, 0),
            last_observation=np.where(modelled, state["last_date"].astype(np.int64), 0),
            new=modelled & (confirm > since),
            n_anomalies=np.where(provisional, state["n_anomalies"], 0).astype(np.uint16),
            magnitude=magnitude,
            mode=np.where(mode == _FAILED, NO_MODEL, mode).astype(np.uint8),
        )

    def maps(self, params: Dict[str, Any]) -> Dict[str, tuple]:
        """name -> (dtype, fill, the dimensions before (y, x))."""
        out = {name: (dtype, fill, ()) for name, (dtype, fill) in _MAPS.items()}
        out["magnitude"] = (np.float32, np.nan, (params["n_bands"],))
        out["mode"] = (np.uint8, NO_MODEL, ())
        return out

    def dataset(self, maps: Dict[str, Any], coords: Dict[str, Any], pixel: bool, attrs: Dict[str, Any],
                names: tuple) -> xr.Dataset:
        labels = names[0] if names[0] is not None else [str(i) for i in range(len(maps["magnitude"]))]
        variables = {name: (("band", "y", "x") if values.ndim == 3 else ("y", "x"), values)
                     for name, values in maps.items()}
        ds = xr.Dataset(variables, coords=dict(coords, band=list(labels)), attrs=attrs)
        ds["alert"].attrs.update(flag_values=[0, 1, 2, 3], flag_meanings=" ".join(ALERTS), _FillValue=NO_MODEL)
        ds["mode"].attrs.update(flag_values=[0, 1], flag_meanings="waiting monitoring", _FillValue=NO_MODEL)
        return ds.squeeze(("y", "x"), drop=True) if pixel else ds

    def attrs(self, params: Dict[str, Any]) -> Dict[str, Any]:
        from . import _core

        out = {k: json.dumps(v) if isinstance(v, dict) else v for k, v in params.items()
               if v is not None and k != "masked_by_qa"}
        out["threshold"] = _core.sccd.threshold(params["n_bands"], params["prob_threshold"], params["detection_bands"])
        return out

    # -- disk ----------------------------------------------------------------

    def space(self, p: Dict[str, Any], pixels: int, model: bool, dates: int) -> int:
        """A generous estimate of the bytes a new generation writes."""
        real = 4 if p["precision"] == "float32" else 8
        bands = p["n_bands"]
        # the filters (33 numbers per band); the state (about 90 bytes with 6 bands); the queue,
        # measured at about 25 observations per pixel, with room for 80
        queued = min(dates, p["max_queue"] or dates, 80)
        bytes_ = 33 * bands * real + 48 + 8 * bands + queued * (2 + bands * real)
        return int(1.2 * bytes_ * pixels) + (16 << 20)


SCCD = _Sccd()
