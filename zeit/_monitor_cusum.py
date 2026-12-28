"""``zeit.monitor(method="cusum")``: the one-sided CUSUM of Page (1954) on the residuals of a
harmonic model. Experimental.

``CUSUM`` gives ``_monitor.Monitor`` what differs between the methods (see ``_monitor._how``); the
reading of the data, the dates and the maps are those of ``_Ewmacd``, which it extends. The model
is fitted once, by least squares on the clear observations of the training years. Every later clear
observation gives a residual ``r``, turned into a standard normal ``z`` (positive for a loss) through
the Student distribution of a prediction error, and ``S = max(0, S + z - slack)`` is kept per pixel: a
loss is confirmed when ``S`` passes ``limit``, and is over when ``S`` is back at 0. NumPy alone,
vectorized over the pixels, with a loop over the dates.

Every real number of the state is rounded to ``precision`` at each date, so that any split of the
dates into updates gives the same bytes.
"""

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import xarray as xr
from scipy.special import ndtri, stdtr

from ._ewmacd import _training_years
from ._monitor import (CONFIRMED, NO_MODEL, NONE, PROVISIONAL, RECOVERED, _Ewmacd, _prepare, _values)
from ._monitor_store import CUSUM_FORMAT_VERSION

Columns = Dict[str, np.ndarray]

CLIP = 6.0          # the most one observation adds to or takes from S, in z
EXTRA = 5           # training observations a model needs beyond its coefficients
CHUNK = 1 << 14     # pixels computed together by one thread
_REAL = ("s", "run_sum", "latest_magnitude")
_COUNT = ("run_start", "run_n", "last_date", "latest_date", "latest_confirm", "latest_end")


def _design(doys: np.ndarray, order: int) -> np.ndarray:
    """(dates, coefficients): a constant, the sines, the cosines, of the angle of ``zeit.ewmacd``."""
    angle = doys * 2.0 * np.pi / 365.0
    k = np.arange(1, order + 1) * angle[:, None]
    return np.concatenate([np.ones((len(doys), 1)), np.sin(k), np.cos(k)], axis=1)


def _triangle(p: int) -> list:
    """(row, column) of the lower triangle of a symmetric matrix, the order of its columns."""
    return [(i, j) for i in range(p) for j in range(i + 1)]


def _in_parts(function: Callable[[slice], None], pixels: int, threads: int) -> None:
    """``function`` of consecutive slices of the pixels, which writes into arrays of its own slice."""
    parts = [slice(a, min(a + CHUNK, pixels)) for a in range(0, pixels, CHUNK)]
    if threads <= 1 or len(parts) <= 1:
        for part in parts:
            function(part)
        return
    with ThreadPoolExecutor(min(threads, len(parts))) as pool:
        list(pool.map(function, parts))


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

def _fit(values: np.ndarray, x: np.ndarray, precision: str, threads: int) -> Tuple[Columns, np.ndarray]:
    """The model of every pixel from its training values (pixels, dates) and the design ``x``
    (dates, p): coefficients, residual standard deviation, degrees of freedom and the lower
    triangle of the inverse of X'X. NaN without a model."""
    n_pixels, p = len(values), x.shape[1]
    pairs = _triangle(p)
    real = np.dtype(precision)
    model = dict(beta=np.full((p, n_pixels), np.nan, dtype=real), sigma=np.full(n_pixels, np.nan, dtype=real),
                 dof=np.zeros(n_pixels, dtype=np.uint16),
                 inverse=np.full((len(pairs), n_pixels), np.nan, dtype=real))

    def fit(part: slice) -> None:
        v = np.ascontiguousarray(values[part].T)
        m = v.shape[1]
        clear = np.isfinite(v)
        v = np.where(clear, v, 0.0)
        count = clear.sum(axis=0)
        a = {ij: np.zeros(m) for ij in pairs}  # X'X and X'v over the clear dates of each pixel
        b = [np.zeros(m) for _ in range(p)]
        for t in range(len(x)):
            w = clear[t].astype(np.float64)
            for i, j in pairs:
                a[i, j] += w * (x[t, i] * x[t, j])
            for i in range(p):
                b[i] += v[t] * x[t, i]

        # Cholesky, pixel by pixel in NumPy: a singular system fails alone, not the whole block
        ok = count >= p + EXTRA
        scale = np.max([a[i, i] for i in range(p)], axis=0)
        low: dict = {}
        inv: dict = {}  # the inverse of the factor
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            for i, j in pairs:
                s = a[i, j] - sum(low[i, e] * low[j, e] for e in range(j))
                if i == j:
                    ok &= s > 1e-12 * scale
                    low[i, i] = np.sqrt(np.where(s > 0, s, np.nan))
                else:
                    low[i, j] = s / low[j, j]
            for j in range(p):
                inv[j, j] = 1.0 / low[j, j]
                for i in range(j + 1, p):
                    inv[i, j] = -sum(low[i, e] * inv[e, j] for e in range(j, i)) / low[i, i]
            forward = [sum(inv[i, e] * b[e] for e in range(i + 1)) for i in range(p)]
            beta = [sum(inv[e, i] * forward[e] for e in range(i, p)) for i in range(p)]
            squares = np.zeros(m)
            for t in range(len(x)):
                r = v[t] - sum(beta[i] * x[t, i] for i in range(p))
                squares += np.where(clear[t], r * r, 0.0)
            dof = np.maximum(count - p, 1)
            sigma = np.sqrt(squares / dof).astype(real)
            inverse = [sum(inv[e, i] * inv[e, j] for e in range(i, p)).astype(real) for i, j in pairs]
            ok &= np.isfinite(sigma) & (sigma > 0)
            for column in inverse:
                ok &= np.isfinite(column)
            for i in range(p):
                model["beta"][i, part] = np.where(ok, beta[i], np.nan)
            for k, column in enumerate(inverse):
                model["inverse"][k, part] = np.where(ok, column, np.nan)
            model["sigma"][part] = np.where(ok, sigma, np.nan)
            model["dof"][part] = np.where(ok, dof, 0)

    _in_parts(fit, n_pixels, threads)
    # the last clear observation the model used, where the state starts
    clear = np.isfinite(values)
    last = np.where(clear.any(axis=1), values.shape[1] - 1 - np.argmax(clear[:, ::-1], axis=1), -1)
    return model, np.where(np.isfinite(model["sigma"]), last, -1)


def _new_state(n_pixels: int, precision: str) -> Columns:
    real = np.dtype(precision)
    state = {name: np.zeros(n_pixels, dtype=real) for name in _REAL}
    state["latest_magnitude"][:] = np.nan
    state.update({name: np.zeros(n_pixels, dtype=np.uint16) for name in _COUNT})
    return state


# ---------------------------------------------------------------------------
# The chart
# ---------------------------------------------------------------------------

def _advance(model: Columns, state: Columns, values: np.ndarray, x: np.ndarray, days: np.ndarray,
             params: Dict[str, Any], threads: int) -> Columns:
    """The state after the dates of ``values`` (pixels, dates), all of monitoring years; ``state``
    itself is left as it was."""
    p = x.shape[1]
    pairs = _triangle(p)
    state = {name: np.array(column) for name, column in state.items()}
    real = state["s"].dtype.type
    slack, limit, clip = params["slack"], params["limit"], params["clip"]

    def advance(part: slice) -> None:
        here = {name: column[part] for name, column in state.items()}  # views: written in place
        sigma, dof = model["sigma"][part], model["dof"][part]
        beta, inverse = model["beta"][:, part], model["inverse"][:, part]
        modelled = np.isfinite(sigma)
        for t, day in enumerate(days):
            value = values[part, t]
            i = np.flatnonzero(modelled & np.isfinite(value))
            if not i.size:
                continue
            predicted = np.zeros(i.size)
            for k in range(p):
                predicted += beta[k][i].astype(np.float64) * x[t, k]
            spread = np.ones(i.size)  # 1 + x' (X'X)^-1 x, the variance of a prediction error over sigma^2
            for k, (a, b) in enumerate(pairs):
                spread += inverse[k][i].astype(np.float64) * ((1 if a == b else 2) * x[t, a] * x[t, b])
            r = value[i] - predicted
            student = -r / (sigma[i].astype(np.float64) * np.sqrt(np.maximum(spread, 1.0)))
            tail = np.maximum(stdtr(dof[i].astype(np.float64), -np.abs(student)), 1e-300)
            z = np.clip(-ndtri(tail) * np.sign(student), -clip, clip)

            s = np.maximum(here["s"][i].astype(np.float64) + z - slack, 0.0).astype(real)
            is_open = (here["latest_confirm"][i] > 0) & (here["latest_end"][i] == 0)
            here["last_date"][i] = day

            # an open loss: S is held at the limit, or a long one would never end
            held = i[is_open]
            below = np.minimum(s[is_open], real(limit))
            here["s"][held] = below
            here["latest_end"][held[below == 0]] = day

            # otherwise the run since S left 0, and its confirmation
            free, s, r = i[~is_open], s[~is_open], r[~is_open]
            here["s"][free] = s
            gone = free[s == 0]
            for name in ("run_start", "run_n", "run_sum"):
                here[name][gone] = 0
            run, r = free[s > 0], r[s > 0]
            here["run_start"][run[here["run_start"][run] == 0]] = day
            here["run_n"][run] += 1
            here["run_sum"][run] = (here["run_sum"][run].astype(np.float64) + r).astype(real)
            done = run[here["s"][run] > limit]
            here["latest_date"][done] = here["run_start"][done]
            here["latest_confirm"][done] = day
            here["latest_end"][done] = 0
            here["latest_magnitude"][done] = here["run_sum"][done].astype(np.float64) / here["run_n"][done]
            here["s"][done] = real(limit)
            for name in ("run_start", "run_n", "run_sum"):
                here[name][done] = 0

    _in_parts(advance, len(values), threads)
    return state


# ---------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------

class _Cusum(_Ewmacd):
    name, algorithm, version = "cusum", "CUSUM", CUSUM_FORMAT_VERSION

    def setup(self, source: xr.DataArray, names: tuple, years: np.ndarray, normalization: Any,
              given: Dict[str, Any]) -> Dict[str, Any]:
        start, end = _training_years(years, given["train_start"], given["train_end"])
        self.check_dates(years)
        low, clip = given["low"], given["clip"]
        return dict(train_start=start, train_end=end, order=int(given["order"]), slack=float(given["slack"]),
                    limit=float(given["limit"]), clip=CLIP if clip is None else float(clip),
                    low=None if low is None else float(low), direction=given["direction"],
                    precision=given["precision"], spatial_normalize=normalization)

    @staticmethod
    def check_dates(years: np.ndarray) -> None:
        # the dates of the state are uint16 days since 1970-01-01, 0 for none
        if years.size and (years.min() <= 1970 or years.max() > 2148):
            raise ValueError("method='cusum' takes dates from 1971 to 2148")

    def check_years(self, years: np.ndarray, params: Dict[str, Any]) -> None:
        super().check_years(years, params)
        self.check_dates(years)

    def stored(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return dict(params)

    def train(self, source: xr.DataArray, ys: slice, xs: slice, inside: np.ndarray, images: np.ndarray,
              years: np.ndarray, doys: np.ndarray, days: np.ndarray, params: Dict[str, Any], threads: int) -> tuple:
        values = _prepare(_values(source, ys, xs, inside, threads), images, params)
        x = _design(doys, params["order"])
        training = np.flatnonzero((years >= params["train_start"]) & (years < params["train_end"]))
        model, last = _fit(values[:, training], x[training], params["precision"], threads)
        state = _new_state(len(values), params["precision"])
        state["last_date"] = np.where(last >= 0, days[training][last], 0).astype(np.uint16)
        later = np.flatnonzero(years >= params["train_end"])
        return model, _advance(model, state, values[:, later], x[later], days[later], params, threads)

    def next_state(self, model: Columns, state: Columns, monitor_start: int, values: np.ndarray, years: np.ndarray,
                   doys: np.ndarray, days: np.ndarray, params: Dict[str, Any], threads: int) -> Columns:
        return _advance(model, state, values, _design(doys, params["order"]), days, params, threads)

    def alert_columns(self, load: Any, entry: dict, monitor_start: int, since: int, params: Dict[str, Any],
                      threads: int) -> Columns:
        """The maps of the pixels of a state; dates as days since 1970-01-01, 0 for none."""
        model, state = load(entry["model"]), load(entry["state"])
        modelled = np.isfinite(model["sigma"])
        confirm = state["latest_confirm"].astype(np.int64)
        is_open = (confirm > 0) & (state["latest_end"] == 0)
        pending = ~is_open & (state["s"].astype(np.float64) > params["limit"] / 2)

        alert = np.full(modelled.shape, NONE, dtype=np.uint8)
        alert[(confirm > 0) & ~is_open] = RECOVERED
        alert[is_open] = CONFIRMED
        alert[pending] = PROVISIONAL
        alert[~modelled] = NO_MODEL

        magnitude = state["latest_magnitude"].astype(np.float32)
        magnitude[pending] = state["run_sum"][pending].astype(np.float64) / state["run_n"][pending]
        if params["direction"] == "gain":
            magnitude = -magnitude
        return dict(
            alert=alert,
            alert_date=np.where(pending, state["run_start"], state["latest_date"]),
            confirm_date=np.where(pending, 0, confirm),
            last_observation=np.where(modelled, state["last_date"], 0),
            new=confirm > since,
            n_anomalies=np.where(pending, state["run_n"], 0).astype(np.uint16),
            magnitude=magnitude,
        )

    def space(self, p: Dict[str, Any], pixels: int, model: bool, dates: int) -> int:
        real = 4 if p["precision"] == "float32" else 8
        coefficients = 1 + 2 * p["order"]
        bytes_ = real * len(_REAL) + 2 * len(_COUNT)
        if model:
            bytes_ += real * (coefficients + 1 + coefficients * (coefficients + 1) // 2) + 2
        return int(1.2 * bytes_ * pixels) + (16 << 20)


CUSUM = _Cusum()
