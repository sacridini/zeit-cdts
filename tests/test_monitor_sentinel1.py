"""The Sentinel-1 recipe of docs/tutorials/monitoring.md: Lee's filter, cells, decibels, the median of the forest removed on
each date and zeit.monitor, on simulated backscatter with speckle, where the whole forest gets darker for a while."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import zeit

CELL, ENL, N = 5, 4.4, 150
OPTIONS = dict(train_end=2021, order=1, sigmas=6, persistence=3)
CLEARED = pd.Timestamp("2021-05-01")
DRY = slice("2021-02-01", "2021-03-31")          # every pixel 2 dB lower
BLOCK = (slice(8, 14), slice(10, 18))            # in cells


@pytest.fixture(scope="module")
def backscatter():
    """(time, band, y, x) linear power every 12 days: gamma speckle, a season, a dry spell and a clearing of -4 dB."""
    rng = np.random.default_rng(34)
    dates = pd.date_range("2019-07-01", "2021-12-31", freq="12D")
    db = np.zeros((len(dates), 2, N, N)) + np.array([-7.0, -13.0])[None, :, None, None]
    db += 0.3 * np.sin(2 * np.pi * dates.dayofyear.to_numpy() / 365)[:, None, None, None]
    db += rng.normal(0, 0.4, (N // CELL, N // CELL)).repeat(CELL, 0).repeat(CELL, 1)
    db[dates.slice_indexer(DRY.start, DRY.stop)] -= 2
    y, x = (slice(s.start * CELL, s.stop * CELL) for s in BLOCK)
    db[dates >= CLEARED, :, y, x] -= 4
    power = 10 ** (db / 10) * rng.gamma(ENL, 1 / ENL, db.shape)
    cube = xr.DataArray(power.astype("float32"), dims=("time", "band", "y", "x"),
                        coords={"time": dates, "band": ["vv", "vh"], "y": 9000000 - 10.0 * np.arange(N),
                                "x": 500000 + 10.0 * np.arange(N)})
    return cube.rio.write_crs("EPSG:32721")


def _decibels(s):
    s = zeit.speckle_filter(s, "lee", enl=ENL, n_jobs=2).coarsen(y=CELL, x=CELL, boundary="trim").mean()
    return zeit.to_db(s).mean("band")


def _prepare(s, forest):
    return zeit.spatial_normalize(_decibels(s), region=max(forest.shape), percentile=50, mask=forest, n_jobs=2)


def _watch(cube, prepare, forest):
    """The monitor after every image of 2021, given one at a time, and the cells confirmed at some time."""
    mon = zeit.monitor(prepare(cube.sel(time=slice(None, "2020"))), mask=forest, n_jobs=2, **OPTIONS)
    ever = np.zeros(forest.shape, bool)
    for t in cube.time.sel(time="2021").values:
        ever |= mon.update(prepare(cube.sel(time=[t]))).alert.values == 2
    return mon, ever


@pytest.fixture(scope="module")
def forest():
    return np.ones((N // CELL, N // CELL), bool)


def test_the_clearing_is_confirmed_and_the_forest_is_not(backscatter, forest):
    mon, ever = _watch(backscatter, lambda s: _prepare(s, forest), forest)
    inside = np.zeros_like(forest)
    inside[BLOCK] = True
    alerts = mon.alerts
    assert (alerts.alert.values[inside] == 2).all()
    dates = backscatter.time.values
    after = dates[dates >= np.datetime64(CLEARED)]
    started, confirmed = alerts.alert_date.values[inside], alerts.confirm_date.values[inside]
    assert (started >= after[0]).all()
    assert (started == after[0]).mean() > 0.7          # speckle delays some cells by an image or two
    assert np.median(confirmed.astype("int64")) == after[2].astype("int64")          # persistence=3
    away = np.ones_like(forest)          # the filter reaches one cell beyond the clearing
    away[BLOCK[0].start - 1:BLOCK[0].stop + 1, BLOCK[1].start - 1:BLOCK[1].stop + 1] = False
    assert ever[away].mean() < 0.01


def test_without_the_median_of_the_forest_a_dry_spell_is_a_loss(backscatter, forest):
    before = backscatter.sel(time=slice(None, "2021-04-15"))
    _, plain = _watch(before, _decibels, forest)
    _, recipe = _watch(before, lambda s: _prepare(s, forest), forest)
    assert plain.mean() > 0.5
    assert recipe.mean() < 0.01


def test_an_image_prepared_alone_gives_what_the_whole_series_gives(backscatter, forest):
    """Nothing of the recipe looks at another date, so the updates can come one by one."""
    one_by_one, _ = _watch(backscatter, lambda s: _prepare(s, forest), forest)
    series = _prepare(backscatter, forest)
    at_once = zeit.monitor(series.sel(time=slice(None, "2020")), mask=forest, n_jobs=2, **OPTIONS)
    at_once.update(series.sel(time="2021"))
    xr.testing.assert_identical(one_by_one.alerts.drop_vars("new"), at_once.alerts.drop_vars("new"))
