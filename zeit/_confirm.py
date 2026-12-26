"""``zeit.confirm_alerts``: S-CCD on the alerted pixels alone, a second opinion on the alerts of a
cheaper monitor. Optional: ``zeit.monitor(method="sccd")`` runs S-CCD on every pixel. It keeps no
state: the monitor of S-CCD with the alerted pixels as its mask, over the whole series.
"""

from typing import Any, Dict, Sequence

import numpy as np
import xarray as xr

from ._monitor import CONFIRMED, NO_MODEL, PROVISIONAL, Monitor, _check_grid, _grid_of, _layout, _to_dates, monitor

#: ``agreement``: what S-CCD says of an alert.
AGREEMENT = ("no", "provisional", "confirmed", "unknown")
NO, PENDING, AGREED, UNKNOWN = range(4)
_OPTIONS = ("bands", "conse", "prob_threshold", "outlier_prob", "max_angle", "detection_bands", "tmask_bands",
            "valid_range", "scale", "max_queue", "direction", "precision", "nodata", "dates")


def confirm_alerts(
    alerts: xr.Dataset,
    data: Any,
    *,
    qa: Any = None,
    codes: Sequence[int] = (CONFIRMED,),
    window: int = 90,
    chunks: Any = None,
    n_jobs: int = -1,
    **sccd_options: Any,
) -> xr.Dataset:
    """Checks the alerts of a monitor with S-CCD, on the alerted pixels alone. **Experimental.**

    A monitor of one index (``zeit.monitor`` with EWMACD) is cheap on every pixel; S-CCD tests
    several bands together. This runs S-CCD over the whole series of the pixels in alert, and only
    of those, and says whether it finds a change at the same time. It does not replace a monitor:
    what the first one missed is not looked for here. To watch every pixel with S-CCD use
    ``zeit.monitor(method="sccd")``.

    Parameters
    ----------
    alerts
        The maps of :meth:`zeit.Monitor.update` or ``Monitor.alerts`` (any dataset with ``alert``
        and ``alert_date`` ``(y, x)``).
    data, qa, chunks, n_jobs
        The series of the bands, history included, and its Fmask codes, as for
        ``zeit.monitor(method="sccd")``, on the grid of the alerts. Of a lazy cube (``chunks=``)
        only the 512 x 512 blocks with an alert are read.
    codes
        The values of ``alert`` to check: 2, the confirmed ones. ``(1, 2)`` takes the provisional
        ones too.
    window
        Days between ``alert_date`` and the date of the S-CCD change for both to be the same event.
    **sccd_options
        ``bands``, ``conse``, ``prob_threshold``, ``outlier_prob``, ``max_angle``,
        ``detection_bands``, ``tmask_bands``, ``valid_range``, ``scale``, ``max_queue``,
        ``direction``, ``precision``, ``nodata``, ``dates``: as for
        ``zeit.monitor(method="sccd")``, with its defaults. Give ``direction`` as in the monitor
        of the alerts.

    Returns
    -------
    xarray.Dataset
        ``alerts`` with three variables more:

        - ``agreement (y, x)``: 0 no, S-CCD watched the pixel and found no change within
          ``window`` days of the alert; 1 provisional, its latest observations depart from the
          model since then but fewer than ``conse``; 2 confirmed, it found the change; 3 unknown,
          S-CCD had no model of the pixel at the alert (too few observations, or a change less than
          about a year before); 255 not checked;
        - ``sccd_date (y, x)``: the first observation of the S-CCD change (NaT for the others);
        - ``sccd_magnitude (band, y, x)``: its median difference from the model per band.

    Examples
    --------
    >>> alerts = zeit.open_monitor("state/20LKP").update(new_ndvi)
    >>> checked = zeit.confirm_alerts(alerts, bands_cube, qa="fmask")
    >>> sure = checked.alert.where(checked.agreement == 2)
    """
    missing = [v for v in ("alert", "alert_date") if not isinstance(alerts, xr.Dataset) or v not in alerts]
    if missing:
        raise ValueError(f"alerts must be a Dataset with {' and '.join(missing)}, as Monitor.update returns")
    wrong = [k for k in sccd_options if k not in _OPTIONS]
    if wrong:
        raise TypeError(f"confirm_alerts() got {', '.join(wrong)}: the options of S-CCD are {', '.join(_OPTIONS)}")
    codes = [int(c) for c in np.atleast_1d(codes)]
    if not codes or not set(codes) <= {1, 2, 3}:
        raise ValueError(f"codes must be among 1 (provisional), 2 (confirmed) and 3 (recovered), got {codes}")
    if not window >= 0:
        raise ValueError(f"window must be 0 days or more, got {window!r}")

    pixel = alerts["alert"].ndim == 0
    given = alerts[["alert", "alert_date"]].compute()
    code, date = np.atleast_2d(given["alert"].values), np.atleast_2d(given["alert_date"].values)
    checked = np.isin(code, codes) & ~np.isnat(date)
    # a monitor needs a pixel in its mask: without any alert, one is run and thrown away
    mask = checked if checked.any() else np.eye(1, code.size, dtype=bool).reshape(code.shape)
    found = monitor(data, method="sccd", qa=qa, mask=mask, chunks=chunks, n_jobs=n_jobs, **sccd_options)
    if not pixel:
        _check_grid(_grid_of(alerts["alert"].expand_dims("time"), False), found._grid, "the series")
    maps, state = found.alerts, _state_maps(found, ("loss_date", "model_start", "loss_magnitude"))

    def near(when: np.ndarray) -> np.ndarray:
        return checked & ~np.isnat(when) & (np.abs(when - date) <= np.timedelta64(int(window), "D"))

    # the latest break, and the anomalies after it, which the maps show instead of it
    loss, start = _to_dates(state["loss_date"]), _to_dates(state["model_start"])
    anomaly = np.where(np.atleast_2d(maps["alert"].values) == PROVISIONAL, np.atleast_2d(maps["alert_date"].values),
                       np.datetime64("NaT", "ns"))
    agreed = near(loss)
    pending = near(anomaly) & ~agreed
    # it could not have seen the alert: no model now, or one that started after it
    blind = np.isnat(start) | (start > date)
    agreement = np.full(code.shape, NO_MODEL, dtype=np.uint8)
    agreement[checked] = np.where(blind, UNKNOWN, NO)[checked]
    agreement[pending], agreement[agreed] = PENDING, AGREED
    provisional = maps["magnitude"].values.reshape(state["loss_magnitude"].shape)
    magnitude = np.where(agreed, state["loss_magnitude"], np.where(pending, provisional, np.float32(np.nan)))
    ours = np.where(agreed, loss, np.where(pending, anomaly, np.datetime64("NaT", "ns")))

    dims = alerts["alert"].dims
    out = alerts.copy()
    out["agreement"] = (dims, agreement.reshape(alerts["alert"].shape))
    out["agreement"].attrs.update(flag_values=[0, 1, 2, 3], flag_meanings=" ".join(AGREEMENT), _FillValue=NO_MODEL)
    out["sccd_date"] = (dims, ours.reshape(alerts["alert"].shape))
    if "band" in out.coords and "band" not in out.dims:
        out = out.drop_vars("band")
    clash = "band" in out.dims and list(out["band"].values) != list(maps["band"].values)
    band = "sccd_band" if clash else "band"
    out["sccd_magnitude"] = ((band,) + dims, magnitude.reshape((len(magnitude),) + alerts["alert"].shape))
    out = out.assign_coords({band: maps["band"].values})
    out.attrs.update(confirmed_by="S-CCD", sccd_conse=maps.attrs["conse"],
                     sccd_prob_threshold=maps.attrs["prob_threshold"], agreement_window_days=int(window))
    return out


def _state_maps(mon: Monitor, names: Sequence[str]) -> Dict[str, np.ndarray]:
    """Columns of the state of an S-CCD monitor as maps, 0 outside its mask."""
    out: Dict[str, np.ndarray] = {}
    for key, ys, xs in _layout(mon._mask, mon._size):
        state, inside = mon._store.load(mon._blocks[key]["state"]), mon._mask[ys, xs]
        for name in names:
            column = state[name]
            if name not in out:
                out[name] = np.zeros(column.shape[:-1] + mon._mask.shape, dtype=column.dtype)
            out[name][..., ys, xs][..., inside] = column
    return out
