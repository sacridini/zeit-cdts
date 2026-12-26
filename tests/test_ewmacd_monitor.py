"""_core.ewmacd.monitor_*: EWMACD going on from each pixel's saved state. The reference is the
batch on the same prefix of the series; splitting the new dates into updates changes no byte."""

import numpy as np
import pytest

from zeit import _core

M = _core.ewmacd


def calendar(first=2005, last=2012, per_year=14, seed=1):
    """years, doys, times (decimal years) and dates (days since 1970) of irregular dates."""
    rng = np.random.default_rng(seed)
    days = [np.datetime64(f"{y}-01-01") + np.timedelta64(int(d), "D")
            for y in range(first, last + 1) for d in np.sort(rng.choice(365, per_year, replace=False))]
    days = np.array(days, dtype="datetime64[D]")
    years = (days.astype("datetime64[Y]").astype(int) + 1970).astype(np.int32)
    doys = (days - days.astype("datetime64[Y]")).astype(np.float64) + 1
    return years, doys, years + (doys - 1) / 365.25, days.astype(np.int64)


def synthetic(n, cal, seed, noise=25.0):
    """Seasonal series with steps (losses and gains), recoveries, second drops, noise of the
    size of the small steps (many short runs), outliers and 0 to 60% of the dates missing."""
    rng = np.random.default_rng(seed)
    t = cal[2]
    th = 2 * np.pi * cal[1] / 365
    v = 500 + 120 * np.sin(th) - 60 * np.cos(th) + rng.normal(0, 1, (n, len(t))) * rng.uniform(0.3, 2, (n, 1)) * noise
    for _ in range(2):
        at = rng.uniform(t[0] + 2, t[-1], (n, 1))
        until = at + rng.choice([0.2, 1.0, 10.0], (n, 1))
        step = rng.choice([-200.0, -60.0, -25.0, 0.0, 25.0, 60.0], (n, 1))
        v += np.where((t[None, :] >= at) & (t[None, :] < until), step, 0.0)
    v += np.where(rng.random(v.shape) < 0.02, rng.choice([-500.0, 500.0], v.shape), 0.0)
    v[rng.random(v.shape) < rng.uniform(0, 0.6, (n, 1))] = np.nan
    return v


def start(values, cal, k, train, precision="float64", **kw):
    years, doys, _, dates = cal
    return M.monitor_start(values[:, :k], years[:k], doys[:k], dates[:k], *train, precision=precision, **kw)


def update(model, state, ms, values, cal, a, b, train, **kw):
    years, doys, _, dates = cal
    return M.monitor_update(model, state, ms, values[:, a:b], years[a:b], doys[a:b], dates[a:b], *train, **kw)


def assert_is_batch(model, state, ms, values, cal, k, train, kw, fit=None):
    """The events and the model equal those of the batch on the first k dates; returns them."""
    years, doys, times, dates = cal
    _, maps = M.ewmacd_batch(values[:, :k], years[:k], doys[:k], times[:k], *train, **kw)
    ev = M.monitor_events(model, state, ms)
    for row, key in ((0, "break_date"), (2, "recovery_date"), (3, "gain_date")):
        got = np.where(ev[key] > 0, times[np.minimum(np.searchsorted(dates, ev[key]), len(dates) - 1)], np.nan)
        np.testing.assert_array_equal(got, maps[row], err_msg=f"{key} at date {k}, {kw}")
    np.testing.assert_array_equal(ev["severity"], maps[1], err_msg=f"severity at date {k}, {kw}")
    np.testing.assert_array_equal(ev["state"], maps[4], err_msg=f"state at date {k}, {kw}")
    # the batch gives sigma 0 where there is no chart, the model NaN
    np.testing.assert_array_equal(model["sigma"], np.where(maps[5] > 0, maps[5], np.nan))
    np.testing.assert_array_equal(model["beta"], maps[8:])
    if fit is not None:
        np.testing.assert_array_equal(fit["rmse"], maps[6])
        np.testing.assert_array_equal(fit["r2"], maps[7])
    brk, confirm = ev["break_date"], ev["confirm_date"]
    assert np.all((confirm == 0) | ((brk > 0) & (confirm >= brk)))
    return ev


def assert_same_bytes(a, b):
    assert a.keys() == b.keys()
    for key in a:
        assert a[key].dtype == b[key].dtype and a[key].shape == b[key].shape, key
        assert a[key].tobytes() == b[key].tobytes(), key


def latest_episode(flags, dates, k0):
    """The most recent episode of loss by the batch's flags (pixels, prefix) from column k0 on: from
    a negative flag to the first back at 0 or above -> first date, end (0 while open), severity."""
    n = len(flags)
    date, end, severity = np.zeros(n, int), np.zeros(n, int), np.full(n, np.nan)
    for j in range(k0, flags.shape[1]):
        f = flags[:, j]
        opened = (date > 0) & (end == 0)
        new, more = (f < 0) & ~opened, (f < 0) & opened
        severity[more] = np.minimum(severity[more], f[more])
        severity[new], date[new], end[new] = f[new], dates[j], 0
        end[(f >= 0) & opened] = dates[j]
    return date, end, severity


def pending_losses(values, cal, train, kw):
    """The loss still too short to count after each prefix, from persistence's definition alone:
    with flags of persistence 1, the trailing run of one sign in the chart, negative, shorter than
    `persistence`, the last run that lasted not negative, in a chart of more than 3 dates. ->
    (pixels, prefix length + 1) of its first date (0 without) and length."""
    years, doys, times, dates = cal
    persistence = kw.get("persistence", 3)
    first = np.zeros((len(values), len(dates) + 1), int)
    length = np.zeros_like(first)
    for i, v in enumerate(values):
        e = M.ewmacd_pixel(v, years, doys, times, *train, **dict(kw, persistence=1))
        charted, run, sign, since, lasting, count = e["charted"], 0, None, 0, 0.0, 0
        for k in range(len(dates)):
            if charted[k]:
                flag = e["flags"][k]
                count += 1
                if np.sign(flag) != sign:
                    run, sign, since = 0, np.sign(flag), dates[k]
                run += 1
                if run >= persistence:
                    lasting = flag
            if count > 3 and sign < 0 and run < persistence and lasting >= 0:
                first[i, k + 1], length[i, k + 1] = since, run
    return first, length


def assert_is_latest(state, ms, ev, values, cal, k, train, kw, pending):
    """The latest episode and the pending loss of the first k dates, against their references."""
    years, doys, times, dates = cal
    if ms == 0:
        for key in ("latest_date", "latest_confirm", "latest_end", "pending_date", "n_pending"):
            assert not ev[key].any(), key
        assert np.isnan(ev["latest_severity"]).all()
        return
    flags, _ = M.ewmacd_batch(values[:, :k], years[:k], doys[:k], times[:k], *train, **kw)
    k0 = int(np.searchsorted(dates, ms))
    date, end, severity = latest_episode(flags, dates, k0)
    for key, want in (("latest_date", date), ("latest_end", end), ("latest_severity", severity)):
        np.testing.assert_array_equal(ev[key], want, err_msg=f"{key} at date {k}, {kw}")
    latest, confirm = ev["latest_date"], ev["latest_confirm"]
    assert np.all((confirm == 0) | ((latest > 0) & (confirm >= latest)))
    first = latest == ev["break_date"]
    np.testing.assert_array_equal(confirm[first], ev["confirm_date"][first])
    assert np.all(latest >= ev["break_date"])
    since, length = pending[0][:, k], pending[1][:, k]
    np.testing.assert_array_equal(ev["n_pending"], length, err_msg=f"n_pending at date {k}, {kw}")
    np.testing.assert_array_equal(ev["pending_date"], np.where(length > 0, np.maximum(since, ms), 0),
                                  err_msg=f"pending_date at date {k}, {kw}")


def every_prefix(values, cal, train, kw):
    """Starts on the training dates and takes the others one by one, comparing after each."""
    k0 = int(np.sum(cal[0] < train[1]))
    model, state, ms, fit = start(values, cal, k0, train, **kw)
    assert ms == 0
    ev = assert_is_batch(model, state, ms, values, cal, k0, train, kw, fit)
    assert np.isnan(ev["state"]).all() and not ev["break_date"].any()
    seen = dict(short=0, pending=0, breaks=0, recoveries=0, provisional=0, again=0, losing=0)
    pending = pending_losses(values, cal, train, kw)
    assert_is_latest(state, ms, ev, values, cal, k0, train, kw, pending)
    for k in range(k0, len(cal[0])):
        state, ms = update(model, state, ms, values, cal, k, k + 1, train, **kw)
        ev = assert_is_batch(model, state, ms, values, cal, k + 1, train, kw)
        assert_is_latest(state, ms, ev, values, cal, k + 1, train, kw, pending)
        seen["again"] += int(np.sum(ev["latest_date"] > ev["break_date"]))
        seen["losing"] += int(np.sum(ev["n_pending"] > 0))
        seen["short"] += int(np.sum((state["count"] > 0) & (state["count"] <= 3)))
        seen["pending"] += int(np.sum((state["count"] > 3) & (state["n_pending"] > 0)))
        seen["breaks"] += int(np.sum(ev["break_date"] > 0))
        seen["recoveries"] += int(np.sum(ev["recovery_date"] > 0))
        seen["provisional"] += int(np.sum((ev["break_date"] > 0) & (ev["confirm_date"] == 0)))
    assert ms == cal[3][k0]
    return seen


CASES = [
    dict(persistence=1),
    dict(persistence=2, sigmas=1.0),
    dict(persistence=3),
    dict(persistence=6, sigmas=1.0),
    dict(persistence=3, rounding=False, sigmas=1.0),
    dict(persistence=6, rounding=False, sigmas=0.5),
    dict(persistence=1, rounding=False, harmonics=1),
    dict(persistence=3, harmonics=1, lmbda=0.1, sigmas=1.0),
    dict(persistence=2, lmbda=1.0, sigmas=1.0),
    dict(persistence=3, lmbda=1.0, rounding=False),
    dict(persistence=3, xbar_train=0.5, sigmas=1.0),
    dict(persistence=2, xbar_monitor=2.0, sigmas=1.0),
    dict(persistence=3, low=420.0, sigmas=1.0),
]


@pytest.mark.parametrize("case", range(len(CASES)))
def test_every_prefix_is_the_batch(case):
    cal = calendar(seed=case)
    seen = every_prefix(synthetic(300, cal, seed=100 + case), cal, (2005, 2008), CASES[case])
    assert seen["breaks"] > 0 and seen["again"] > 0
    assert seen["pending"] > 0 or CASES[case]["persistence"] == 1
    assert (seen["losing"] > 0) == (CASES[case]["persistence"] > 1)


@pytest.mark.parametrize("persistence", [1, 2, 3, 6])
def test_a_train_start_after_the_first_date(persistence):
    cal = calendar(seed=20)
    seen = every_prefix(synthetic(200, cal, seed=21), cal, (2006, 2009), dict(persistence=persistence, sigmas=1.0))
    assert seen["breaks"] > 0 and seen["recoveries"] > 0


def short_charts(cal, train, kw):
    """Series whose chart still has at most 3 dates after the 6 training ones: the model needs 4
    of them kept and the second screen must then drop one, about one series in 10,000."""
    picked = []
    for seed in range(10):
        v = synthetic(100_000, cal, seed=200 + seed)
        model, state, _, _ = start(v, cal, 6, train, **kw)
        picked.append(v[np.isfinite(model["sigma"]) & (state["count"] <= 3)])
    return np.concatenate(picked)


@pytest.mark.parametrize("persistence", [1, 2, 3, 6])
def test_charts_of_up_to_3_dates(persistence):
    cal = calendar(2007, 2010, per_year=6, seed=30)
    train, kw = (2007, 2008), dict(harmonics=1, xbar_train=0.8, sigmas=0.5, persistence=persistence)
    v = short_charts(cal, train, kw)
    assert len(v) > 30
    seen = every_prefix(v, cal, train, kw)
    assert seen["short"] > 0 and seen["breaks"] > 0
    for precision in ("float32", "float64"):
        model, state, ms, _ = start(v, cal, len(cal[0]), train, precision, **kw)
        m, s, n, _ = start(v, cal, 6, train, precision, **kw)
        for j in range(6, len(cal[0])):
            s, n = update(m, s, n, v, cal, j, j + 1, train, **kw)
        assert_same_bytes(s, state)


def test_a_start_with_monitoring_dates():
    cal = calendar(seed=40)
    v = synthetic(200, cal, seed=41)
    kw = dict(sigmas=1.0)
    for k in (43, 50, 70, len(cal[0])):
        model, state, ms, fit = start(v, cal, k, (2005, 2008), **kw)
        assert ms == cal[3][42]
        assert_is_batch(model, state, ms, v, cal, k, (2005, 2008), kw, fit)


@pytest.mark.parametrize("rounding", [True, False])
def test_first_monitoring_date_cloudy(rounding):
    """A negative signal of the training years reaches a first monitoring date left out of the
    chart: sustained, or in a pending run that then lasts or falls apart."""
    cal = calendar(seed=50)
    k0 = 42
    train, kw = (2005, 2008), dict(sigmas=1.0, persistence=3, rounding=rounding)
    n = 6000
    rng = np.random.default_rng(51)
    th = 2 * np.pi * cal[1] / 365
    v = 500 + 100 * np.sin(th) + rng.normal(0, 20, (n, len(th)))
    last = rng.integers(1, 9, (n, 1))
    v[:, :k0] -= np.where(np.arange(k0)[None, :] >= k0 - last, rng.uniform(10, 40, (n, 1)), 0.0)
    state = start(v, cal, k0, train, **kw)[1]
    sustained = (state["n_pending"] == 0) & (state["last"] < 0)
    pending = (state["n_pending"] > 0) & (state["pending_flag"][0] < 0)
    assert sustained.sum() > 20 and pending.sum() > 20
    confirms = pending & (np.arange(n) % 2 == 0)
    falls = pending & (np.arange(n) % 2 == 1)
    v[:, k0] = np.nan
    v[confirms, k0 + 1:] -= 150
    v[falls, k0 + 1:] += 150
    pick = sustained | pending
    v, sustained, confirms, falls = v[pick], sustained[pick], confirms[pick], falls[pick]

    every_prefix(v, cal, train, kw)

    model, state, ms, _ = start(v, cal, k0 + 1, train, **kw)
    ev = assert_is_batch(model, state, ms, v, cal, k0 + 1, train, kw)
    assert ms == cal[3][k0]
    assert np.all(ev["break_date"][sustained] == ms) and np.all(ev["confirm_date"][sustained] == ms)
    assert np.all(state["last_date"] < ms)
    model, state, ms, _ = start(v, cal, len(th), train, **kw)
    ev = assert_is_batch(model, state, ms, v, cal, len(th), train, kw)
    assert np.any(ev["break_date"][confirms] == ms)
    assert np.any(ev["break_date"][falls] != ms)


def test_pixels_without_a_model():
    cal = calendar(seed=60)
    v = synthetic(5, cal, seed=61)
    v[0] = np.nan
    v[1, cal[0] < 2008] = np.nan  # no training date
    v[2] = 0.0  # sigma 0
    v[3, 5:42] = np.nan  # too few training dates
    every_prefix(v, cal, (2005, 2008), {})
    model, state, ms, fit = start(v, cal, len(cal[0]), (2005, 2008))
    assert np.isnan(model["sigma"][:4]).all() and np.isfinite(model["sigma"][4])
    for key, column in state.items():
        assert not column[..., :4].any(), key
    ev = M.monitor_events(model, state, ms)
    assert np.isnan(ev["state"][:4]).all() and not ev["break_date"][:4].any()


def test_a_date_left_out_changes_no_byte():
    cal = calendar(seed=70)
    v = synthetic(400, cal, seed=71)
    kw = dict(sigmas=1.0, low=0.0)
    for k, value in ((42, np.nan), (60, np.nan), (60, -3.0), (60, 1e9)):
        model, state, ms, _ = start(v, cal, k, (2005, 2008), **kw)
        before = {key: column.copy() for key, column in state.items()}
        w = v.copy()
        w[:, k] = value
        after, ms2 = update(model, state, ms, w, cal, k, k + 1, (2005, 2008), **kw)
        assert_same_bytes(after, before)
        assert ms2 == cal[3][42]
        assert_same_bytes(state, before)  # the state given is not changed
        assert_is_batch(model, after, ms2, w, cal, k + 1, (2005, 2008), kw)


def test_recovery_and_a_second_drop():
    cal = calendar(seed=80)
    t = cal[2]
    th = 2 * np.pi * cal[1] / 365
    rng = np.random.default_rng(81)
    v = 500 + 100 * np.sin(th) + rng.normal(0, 10, (1, len(t)))
    v[0] -= np.where(((t >= 2009) & (t < 2010)) | (t >= 2011.5), 100.0, 0.0)
    every_prefix(v, cal, (2005, 2008), {})
    model, state, ms, _ = start(v, cal, len(t), (2005, 2008))
    ev = M.monitor_events(model, state, ms)
    assert ev["state"][0] == 1 and ev["break_date"][0] < ev["recovery_date"][0] < cal[3][-1]
    assert ev["severity"][0] < 0 and ev["confirm_date"][0] > ev["break_date"][0]
    assert ev["last_date"][0] == cal[3][-1]
    # the first loss stays in break_date; the second is the latest episode, still open
    assert ev["break_date"][0] < cal[3][np.searchsorted(cal[2], 2010)]
    assert ev["latest_date"][0] >= cal[3][np.searchsorted(cal[2], 2011.5)] > ev["recovery_date"][0]
    assert ev["latest_end"][0] == 0 and ev["latest_severity"][0] < 0
    assert ev["latest_confirm"][0] >= ev["latest_date"][0]
    assert ev["n_pending"][0] == 0 and ev["pending_date"][0] == 0


def _splits(rng, a, b):
    cuts = [a] + sorted(rng.choice(np.arange(a, b + 1), int(rng.integers(1, 12)))) + [b]
    return list(zip(cuts[:-1], cuts[1:]))


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("persistence", [1, 3, 6])
def test_any_split_gives_the_same_bytes(precision, persistence):
    cal = calendar(seed=90)
    v = synthetic(700, cal, seed=91)
    T, train = len(cal[0]), (2005, 2008)
    kw = dict(sigmas=1.0, persistence=persistence, rounding=persistence != 3)
    model, state, ms, fit = start(v, cal, T, train, precision, **kw)
    assert model["beta"].dtype == state["z"].dtype == state["pending_flag"].dtype == precision
    rng = np.random.default_rng(92)
    for trial in range(5):
        k = int(rng.integers(42, T)) if trial else 42
        m, s, n, f = start(v, cal, k, train, precision, **kw)
        for a, b in _splits(rng, k, T) if trial < 4 else [(j, j + 1) for j in range(k, T)]:
            s, n = update(m, s, n, v, cal, a, b, train, **kw)
        assert n == ms
        assert_same_bytes(m, model)
        assert_same_bytes(f, fit)
        assert_same_bytes(s, state)
        assert_same_bytes(M.monitor_events(m, s, n), M.monitor_events(model, state, ms))


def test_threads_do_not_change_the_result():
    cal = calendar(seed=95)
    v = synthetic(1500, cal, seed=96)
    out = []
    for n_jobs in (1, 4):
        model, state, ms, fit = start(v, cal, 60, (2005, 2008), "float32", n_jobs=n_jobs)
        state, ms = update(model, state, ms, v, cal, 60, len(cal[0]), (2005, 2008), n_jobs=n_jobs)
        out.append((model, state, fit, M.monitor_events(model, state, ms, n_jobs=n_jobs)))
    for a, b in zip(*out):
        assert_same_bytes(a, b)


def test_float32_against_float64():
    """A measure, printed (-s), not a promise: the pixels whose events differ between the two."""
    cal = calendar(seed=97)
    v = synthetic(20000, cal, seed=98)
    for kw in (dict(), dict(rounding=False)):
        out = []
        for precision in ("float32", "float64"):
            model, state, ms, _ = start(v, cal, len(cal[0]), (2005, 2008), precision, **kw)
            out.append(M.monitor_events(model, state, ms))
        a, b = out
        dates = np.zeros(len(v), bool)
        for key in ("break_date", "recovery_date", "gain_date", "confirm_date", "last_date", "latest_date",
                    "latest_confirm", "latest_end", "pending_date", "n_pending"):
            dates |= a[key] != b[key]
        dates |= np.nan_to_num(a["state"], nan=-1) != np.nan_to_num(b["state"], nan=-1)
        severity = ~np.isclose(a["severity"], b["severity"], rtol=1e-4, atol=0, equal_nan=True)
        print(f"\nfloat32 against float64, {kw or 'defaults'}: dates or state differ in {dates.mean():.4%} of the "
              f"pixels, severity (beyond 1e-4) in {severity.mean():.4%}, of {len(v)} pixels x {len(cal[0])} dates")
        assert dates.mean() < 0.01


def test_errors():
    cal = calendar(seed=99)
    years, doys, _, dates = cal
    v = synthetic(3, cal, seed=99)
    train = (2005, 2008)
    model, state, ms, _ = start(v, cal, 50, train, "float32")
    with pytest.raises(ValueError, match="strictly increasing"):
        M.monitor_start(v[:, :2], years[:2], doys[:2], dates[[1, 1]], *train)
    with pytest.raises(ValueError, match="precision"):
        start(v, cal, 50, train, "float16")
    with pytest.raises(ValueError, match="already used"):
        update(model, state, ms, v, cal, 49, 52, train)
    with pytest.raises(ValueError, match="train_end"):
        update(model, state, ms, v, cal, 10, 11, train)
    with pytest.raises(ValueError, match="days since"):
        M.monitor_update(model, state, ms, v[:, 50:51], years[50:51], doys[50:51], [70000], *train)
    with pytest.raises(ValueError, match="pixels"):
        update(model, state, ms, v[:2], cal, 50, 51, train)
    with pytest.raises(ValueError, match="dates"):
        M.monitor_update(model, state, ms, v[:, 50:52], years[50:51], doys[50:51], dates[50:51], *train)
    with pytest.raises(ValueError, match="no column 'z'"):
        update(model, {k: c for k, c in state.items() if k != "z"}, ms, v, cal, 50, 51, train)
    with pytest.raises(ValueError, match="float32"):
        update(model, dict(state, z=state["z"].astype(np.float64)), ms, v, cal, 50, 51, train)
    with pytest.raises(ValueError, match="uint16"):
        M.monitor_events(model, dict(state, count=state["count"].astype(np.int32)), ms)
    with pytest.raises(ValueError, match="shape"):
        M.monitor_events(model, dict(state, last=state["last"][:2]), ms)
    with pytest.raises(ValueError, match="shape"):
        update(model, state, ms, v, cal, 50, 51, train, persistence=6)
    with pytest.raises(ValueError, match="shape"):
        update(model, state, ms, v, cal, 50, 51, train, harmonics=1)
    with pytest.raises(ValueError, match="n_pending"):
        M.monitor_events(model, dict(state, n_pending=np.full(3, 9, np.uint16)), ms)
    with pytest.raises(ValueError, match="persistence"):
        start(v, cal, 50, train, persistence=70000)
    with pytest.raises(ValueError, match="no column 'latest_end'"):
        M.monitor_events(model, {k: c for k, c in state.items() if k != "latest_end"}, ms)
    with pytest.raises(ValueError, match="float32"):
        M.monitor_events(model, dict(state, latest_severity=state["latest_severity"].astype(np.float64)), ms)
    for bad in (dict(latest_date=np.zeros(3, np.uint16), latest_end=np.full(3, 9, np.uint16)),
                dict(latest_date=np.full(3, 9, np.uint16), break_date=np.zeros(3, np.uint16))):
        with pytest.raises(ValueError, match="latest_date"):
            M.monitor_events(model, dict(state, **bad), ms)
