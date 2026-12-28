"""zeit.AlertLog and zeit.alert_events: the alerts of zeit.monitor as polygons that go on from one
update to the next, the same for any split of the dates, over tiles and through a file."""

import dask
import numpy as np
import pandas as pd
import pytest
import shapely
import xarray as xr
from affine import Affine
from rasterio.features import shapes
from shapely.geometry import shape
from shapely.geometry.polygon import orient

import zeit
import zeit._alert_events as events_module

COLUMNS = ["id", "first_date", "last_date", "confirmed", "updated", "pixels", "area_ha", "geometry"]
DAY = pd.Timedelta(1, "D")
T0 = pd.Timestamp("2020-03-01")


@pytest.fixture(autouse=True)
def two_workers():
    with dask.config.set(num_workers=2):
        yield


def _alerts(pixels, shape=(8, 10), *, ascending=False, x0=500000.0, y0=8000000.0, res=30.0, crs="EPSG:32720"):
    """The maps of an update: ``pixels`` is {(row from the north, column): days after T0 of the alert},
    each confirmed 30 days later. ``y0`` is the y of the north row."""
    ny, nx = shape
    new = np.zeros(shape, bool)
    alert = np.zeros(shape, np.uint8)
    first = np.full(shape, np.datetime64("NaT", "ns"))
    for (r, c), day in pixels.items():
        new[r, c], alert[r, c], first[r, c] = True, 2, T0 + day * DAY
    confirm = first + np.timedelta64(30, "D")
    y = y0 - res * np.arange(ny)
    out = xr.Dataset({name: (("y", "x"), v) for name, v in (
        ("new", new), ("alert", alert), ("alert_date", first), ("confirm_date", confirm),
        ("last_observation", confirm))}, coords={"y": y, "x": x0 + res * np.arange(nx)})
    if ascending:
        out = out.isel(y=slice(None, None, -1))
    return out if crs is None else out.rio.write_crs(crs)


def _log(*updates, **kw):
    log = zeit.AlertLog(**kw)
    for u in updates:
        log.add(u)
    return log


def _equal(a, b):
    assert list(a.columns) == COLUMNS == list(b.columns) and a.crs == b.crs
    pd.testing.assert_frame_equal(pd.DataFrame(a.drop(columns="geometry")), pd.DataFrame(b.drop(columns="geometry")))
    assert shapely.equals(shapely.normalize(a.geometry.values), shapely.normalize(b.geometry.values)).all()


# ---------------------------------------------------------------------------
# With the monitor
# ---------------------------------------------------------------------------

def _series(ny=14, nx=16, seed=3):
    """One permanent loss at most per pixel: patches of different dates, and quiet around them."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2000-01-01", periods=200, freq="16D")
    season = 200 * np.sin(2 * np.pi * dates.dayofyear.to_numpy() / 365.25)
    values = 500 + 300 * np.arange(6)[None, :, None, None] + season[:, None, None, None] \
        + rng.normal(0, 20, (len(dates), 6, ny, nx))
    loss = np.array([150.0, 200.0, 700.0, -900.0, 1000.0, 900.0])[None, :, None, None]
    at = np.full((ny, nx), len(dates))
    for r, c, h, w, k in ((1, 1, 4, 4, 140), (1, 5, 3, 3, 144), (7, 9, 5, 5, 160), (12, 2, 1, 1, 150),
                          (2, 12, 2, 2, 185)):
        at[r:r + h, c:c + w] = k
    at[7:12, 9:14] += rng.integers(0, 4, (5, 5))
    values = values + loss * (np.arange(len(dates))[:, None, None] >= at)[:, None]
    cube = xr.DataArray(values, dims=("time", "band", "y", "x"),
                        coords={"time": dates, "band": ["blue", "green", "red", "nir", "swir1", "swir2"],
                                "y": 8000000 - 30.0 * np.arange(ny), "x": 500000 + 30.0 * np.arange(nx)})
    return cube.rio.write_crs("EPSG:32720"), at < len(dates)


def _monitored(method, cuts, *, chunks=None, path=None):
    """The log of a monitor trained on the first 100 dates and updated with the parts of the rest."""
    cube, lost = _series()
    if method == "ewmacd":
        cube = cube.sel(band="nir", drop=True)
    if chunks:
        cube = cube.chunk(chunks)
    log, total = zeit.AlertLog(), np.zeros(lost.shape, int)
    kw = dict(train_end=2004, sigmas=8) if method == "ewmacd" else {}
    mon = zeit.monitor(cube.isel(time=slice(0, 100)), method=method, path=path, **kw)
    log.add(mon.alerts)
    for a, b in zip([100, *cuts], [*cuts, cube.sizes["time"]]):
        alerts = mon.update(cube.isel(time=slice(a, b)))
        total += np.asarray(alerts.new.values)
        added = log.add(alerts)
        assert added == int(alerts.new.sum()) and log.add(alerts) == 0  # twice changes nothing
    assert total.max() == 1
    return log, lost


@pytest.mark.parametrize("method", ["ewmacd", "sccd"])
def test_any_split_of_the_updates_gives_the_same_events(method):
    whole, lost = _monitored(method, [])
    events = whole.events(min_area_ha=0)
    assert len(events) >= 4 and len(whole) >= 0.9 * lost.sum()
    assert events.pixels.sum() == len(whole)
    rng = np.random.default_rng(5)
    for cuts in (list(range(101, 200)), sorted(rng.choice(np.arange(101, 200), 7, replace=False).tolist()),
                 [145, 148, 163]):
        log, _ = _monitored(method, cuts)
        _equal(log.events(min_area_ha=0), events)
        _equal(log.events(), whole.events())


@pytest.mark.parametrize("method", ["ewmacd", "sccd"])
def test_lazy_alerts(method, tmp_path):
    want = _monitored(method, [150])[0]
    got = _monitored(method, [150], chunks={"time": 50, "y": 5, "x": 7}, path=tmp_path / "state")[0]
    _equal(got.events(min_area_ha=0), want.events(min_area_ha=0))
    lazy = _alerts({(1, 1): 0, (6, 8): 3}).chunk({"y": 3, "x": 4})
    assert _log(lazy).events(min_area_ha=0).pixels.tolist() == [1, 1]


def test_alert_1_with_new_records_the_last_observation():
    a = _alerts({(2, 2): 100, (2, 3): 0})
    a["alert"].values[2, 2] = 1  # another loss is pending: its date is not the confirmed one's
    a["confirm_date"].values[2, 2] = np.datetime64("NaT", "ns")
    a["last_observation"].values[2, 2] = np.datetime64("2020-05-01", "ns")
    events = _log(a).events(days=10, min_area_ha=0)
    assert events.first_date.tolist() == [T0, pd.Timestamp("2020-05-01")]
    assert events.confirmed.tolist() == [T0 + 30 * DAY, pd.Timestamp("2020-05-01")]


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

def test_a_growing_event_keeps_its_id_and_two_that_meet_keep_the_older():
    log = _log(_alerts({(1, 1): 0}), _alerts({(1, 5): 20}))
    a = log.events(min_area_ha=0)
    assert a.id.tolist() == ["20200331_500030_7999970", "20200420_500150_7999970"]
    log.add(_alerts({(0, 1): 40, (1, 2): 40}))
    b = log.events(min_area_ha=0)
    assert b.id.tolist() == a.id.tolist() and b.pixels.tolist() == [3, 1]
    assert b.updated[0] == T0 + 70 * DAY and b.confirmed[0] == T0 + 30 * DAY
    assert b.first_date[0] == T0 and b.last_date[0] == T0 + 40 * DAY
    log.add(_alerts({(1, 3): 60, (1, 4): 60}))
    c = log.events(min_area_ha=0)
    assert c.id.tolist() == a.id.tolist()[:1] and c.pixels.tolist() == [6]


def test_the_seed_of_one_date_is_the_north_west_pixel():
    for ascending in (False, True):
        events = _log(_alerts({(3, 2): 0, (2, 3): 0, (2, 4): 0}, ascending=ascending)).events(min_area_ha=0)
        assert events.id.tolist() == ["20200331_500090_7999940"]


@pytest.mark.parametrize("cells", [[(2, 2), (2, 3)], [(2, 2), (3, 3)], [(2, 3), (3, 2)], [(2, 2), (2, 2)]])
def test_days_and_contacts(cells):
    log = _log(_alerts({cells[0]: 0}), _alerts({cells[1]: 120}))
    assert len(log) == 2
    one = log.events(min_area_ha=0)
    assert len(one) == 1 and one.pixels[0] == len(set(cells)) and one.geometry.is_valid.all()
    assert len(log.events(days=119, min_area_ha=0)) == 2
    log = _log(_alerts({cells[0]: 121}), _alerts({cells[1]: 0}))
    assert len(log.events(min_area_ha=0)) == 2 and len(log.events(days=121, min_area_ha=0)) == 1
    if abs(cells[0][0] - cells[1][0]) == 1:  # a contact at a corner only
        assert one.geom_type.tolist() == ["MultiPolygon"]
    assert len(_log(_alerts({(2, 2): 0, (2, 4): 0})).events(min_area_ha=0)) == 2


def test_min_area_filters_the_events_and_not_the_log():
    big = {(r, c): 0 for r in range(4) for c in range(3)}  # 12 pixels, about 1.08 ha
    log = _log(_alerts({**big, (6, 8): 0}))
    assert log.events().pixels.tolist() == [12] and len(log.events(min_area_ha=2)) == 0
    assert list(log.events(min_area_ha=2).columns) == COLUMNS
    assert log.events(min_area_ha=0).pixels.tolist() == [12, 1] and len(log) == 13


@pytest.mark.parametrize("crs, res, x0, y0", [("EPSG:32720", 30.0, 500000.0, 8000000.0),
                                              ("EPSG:4326", 0.00025, -60.0, -20.0),
                                              ("EPSG:6933", 30.0, -5000000.0, -2000000.0), (None, 10.0, 0.0, 100.0)])
def test_area_and_geometry(crs, res, x0, y0):
    ring = {(r, c): 0 for r in range(1, 5) for c in range(1, 6) if not (r in (2, 3) and c in (2, 3, 4))}
    a = _alerts(ring, res=res, x0=x0, y0=y0, crs=crs)
    events = _log(a).events(min_area_ha=0)
    assert events.pixels.tolist() == [len(ring)] and events.geometry.is_valid.all()
    assert events.crs == (None if crs is None else a.rio.crs)
    if crs is None:
        want = len(ring) * res ** 2
    else:
        area = zeit.pixel_area(a.new, samples=None)
        want = float(area.values[a.new.values].sum())  # by position: the centres differ by float noise
        geod, lonlat = events.crs.get_geod(), events.to_crs(events.crs.geodetic_crs).geometry
        if crs != "EPSG:6933":
            np.testing.assert_allclose(events.area_ha[0] * 1e4, abs(geod.geometry_area_perimeter(lonlat[0])[0]),
                                       rtol=1e-4)
    np.testing.assert_allclose(events.area_ha[0] * 1e4, want, rtol=1e-6)
    squares = shapely.union_all([shapely.box(float(a.x[c]) - res / 2, float(a.y[r]) - res / 2,
                                             float(a.x[c]) + res / 2, float(a.y[r]) + res / 2) for r, c in ring])
    assert shapely.symmetric_difference(events.geometry[0], squares).area < 1e-6 * res ** 2


def test_random_hits_against_brute_force():
    rng = np.random.default_rng(11)
    for trial in range(5):
        updates = [{(int(r), int(c)): int(d) for r, c, d in zip(rng.integers(0, 12, 40), rng.integers(0, 12, 40),
                                                                rng.integers(0, 400, 40))} for _ in range(4)]
        hits = sorted({(r, c, d) for u in updates for (r, c), d in u.items()})
        group = list(range(len(hits)))

        def root(i):
            while group[i] != i:
                i = group[i]
            return i

        for i, (r, c, d) in enumerate(hits):
            for j, (s, e, f) in enumerate(hits[:i]):
                if abs(r - s) <= 1 and abs(c - e) <= 1 and abs(d - f) <= 60:
                    group[root(i)] = root(j)
        want = {}
        for i, hit in enumerate(hits):
            want.setdefault(root(i), []).append(hit)
        want = sorted((len({h[:2] for h in g}), min(h[2] for h in g), max(h[2] for h in g)) for g in want.values())
        events = _log(*[_alerts(u, (12, 12)) for u in updates]).events(days=60, min_area_ha=0)
        got = sorted(zip(events.pixels, (events.first_date - T0).dt.days, (events.last_date - T0).dt.days))
        assert got == want and events.geometry.is_valid.all() and events.id.is_unique, trial


def test_empty_log_and_bad_arguments(tmp_path):
    for log in (zeit.AlertLog(), _log(_alerts({}))):
        events = log.events()
        assert len(events) == 0 and list(events.columns) == COLUMNS
    assert events.crs == "EPSG:32720"
    for kw in (dict(days=-1), dict(min_area_ha=-1), dict(days=np.nan)):
        with pytest.raises(ValueError, match="0 or more"):
            log.events(**kw)
    with pytest.raises(FileNotFoundError):
        zeit.alert_events(tmp_path / "none.parquet")
    with pytest.raises(TypeError, match="zeit.monitor"):
        zeit.AlertLog().add(_alerts({}).new)


# ---------------------------------------------------------------------------
# Tiles, files and grids
# ---------------------------------------------------------------------------

def test_tiles_are_the_whole(tmp_path):
    pixels = {(r, c): 5 * c for r in (2, 3) for c in range(2, 9)}
    whole = _log(_alerts(pixels, (8, 12))).events(min_area_ha=0)
    a = _alerts(pixels, (8, 12))
    for overlap in (0, 3):  # side by side, then both with the columns of the overlap
        paths = [tmp_path / f"{overlap}_{name}.parquet" for name in ("west", "east")]
        _log(a.isel(x=slice(0, 5 + overlap)), path=paths[0])
        _log(a.isel(x=slice(5, None)), path=paths[1])
        _equal(zeit.alert_events(paths, min_area_ha=0), whole)
        _equal(zeit.alert_events([zeit.AlertLog(p) for p in paths[::-1]], min_area_ha=0), whole)
        assert len(zeit.alert_events(paths[0], min_area_ha=0)) == 1
    one = _log(a.isel(x=slice(0, 5)), a.isel(x=slice(5, None)), a.isel(y=slice(2, 3)))  # one row: its transform
    _equal(one.events(min_area_ha=0), whole)


def test_the_file(tmp_path, monkeypatch):
    path = tmp_path / "log.parquet"
    log = zeit.AlertLog(path)
    assert not path.exists()
    assert log.add(_alerts({(1, 1): 0})) == 1
    again = zeit.AlertLog(path)
    assert len(again) == 1 and again.add(_alerts({(1, 1): 0})) == 0
    _equal(again.events(min_area_ha=0), log.events(min_area_ha=0))

    before = path.read_bytes()

    def crash(*args):
        raise OSError("crash")

    with monkeypatch.context() as m:
        m.setattr("os.replace", crash)
        with pytest.raises(OSError, match="crash"):
            log.add(_alerts({(4, 4): 0}))
    assert path.read_bytes() == before and len(log) == 1 and list(tmp_path.iterdir()) == [path]
    assert log.add(_alerts({(4, 4): 0})) == 1 and len(zeit.AlertLog(path)) == 2

    pd.DataFrame({"x": [1.0]}).to_parquet(tmp_path / "other.parquet")
    with pytest.raises(ValueError, match="not a log"):
        zeit.AlertLog(tmp_path / "other.parquet")


@pytest.mark.parametrize("kw, message", [(dict(crs="EPSG:32721"), "CRS"), (dict(crs=None), "CRS"),
                                         (dict(res=20.0), "pixels of"), (dict(x0=500015.0), "aligned"),
                                         (dict(y0=8000010.0), "aligned")])
def test_another_grid_is_refused(kw, message, tmp_path):
    log = _log(_alerts({(1, 1): 0}))
    for pixels in ({(2, 2): 0}, {}):
        with pytest.raises(ValueError, match=message):
            log.add(_alerts(pixels, **kw))
    assert len(log) == 1
    with pytest.raises(ValueError, match=message):
        zeit.alert_events([log, _log(_alerts({(2, 2): 0}, **kw))])
    assert log.add(_alerts({(2, 2): 0}, x0=500000.0 + 3000, y0=8000000.0 - 600)) == 1  # another tile


# ---------------------------------------------------------------------------
# Going back and the geometries
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["ewmacd", "sccd"])
def test_rewind_with_an_earlier_generation(method, tmp_path):
    cube, _ = _series()
    if method == "ewmacd":
        cube = cube.sel(band="nir", drop=True)
    kw = dict(train_end=2004, sigmas=8) if method == "ewmacd" else {}
    cuts = [100, 140, 150, 165, cube.sizes["time"]]

    def run(path, data, upto, log):
        mon = zeit.monitor(data.isel(time=slice(0, 100)), method=method, path=path, keep=5, **kw)
        log.add(mon.alerts)
        for a, b in zip(cuts[:upto], cuts[1:]):
            log.add(mon.update(data.isel(time=slice(a, b))))

    right = zeit.AlertLog()
    run(tmp_path / "right", cube, 4, right)
    # the line that errs: the same first update, then images that were wrong, with a loss everywhere
    loss = xr.DataArray([150.0, 200.0, 700.0, -900.0, 1000.0, 900.0], dims="band",
                        coords={"band": ["blue", "green", "red", "nir", "swir1", "swir2"]})
    wrong = cube + (loss.sel(band="nir", drop=True) if method == "ewmacd" else loss) * (cube.time >= cube.time[145])
    wrong = wrong.transpose(*cube.dims).rio.write_crs("EPSG:32720")
    log = zeit.AlertLog(tmp_path / "log.parquet")
    run(tmp_path / "wrong", wrong, 4, log)
    assert len(log) > len(right)

    mon = zeit.open_monitor(tmp_path / "wrong", at=cube.time.values[139])
    assert mon.last_date == pd.Timestamp(cube.time.values[139])
    before = len(log)
    removed = log.rewind(mon.last_date)
    assert removed > 0 and len(log) == before - removed == len(zeit.AlertLog(log.path))
    written = log.path.stat().st_mtime_ns
    assert log.rewind(mon.last_date) == 0 and log.path.stat().st_mtime_ns == written
    log.add(mon.update(cube.isel(time=slice(140, None))))
    _equal(log.events(min_area_ha=0), right.events(min_area_ha=0))
    assert len(log) == len(right)


def test_rewind_by_day_and_bad_dates(tmp_path):
    log = _log(_alerts({(1, 1): 0, (3, 3): 10}), path=tmp_path / "log.parquet")
    for bad in (None, pd.NaT, np.datetime64("NaT", "ns"), "soon", 2020, np.nan):
        with pytest.raises(ValueError, match="not a date"):
            log.rewind(bad)
    day = T0 + 30 * DAY  # the confirmation of the first
    assert log.rewind(str(day.date())) == 1 and log.rewind(day + pd.Timedelta(5, "h")) == 0
    assert log.rewind("2000-01-01") == 1 and len(log) == 0
    empty = zeit.AlertLog(log.path)
    assert len(empty) == 0 and len(empty.events()) == 0 and empty.add(_alerts({(1, 1): 0})) == 1


def _one_by_one(cells, pixels, labels):
    """The geometry of each event from its own window: what the batched one must give."""
    out = []
    for label in labels:
        of = pixels[pixels.label == label]
        row, col = of.row.to_numpy(), of.col.to_numpy()
        top, left = row.max(), col.min()
        window = np.zeros((top - row.min() + 1, col.max() - left + 1), np.uint8)
        window[top - row, col - left] = 1
        t = Affine(cells.dx, 0.0, cells.x0 + left * cells.dx, 0.0, -cells.dy, cells.y0 + (top + 1) * cells.dy)
        parts = [orient(shape(g)) for g, _ in shapes(window, mask=window.astype(bool), connectivity=4, transform=t)]
        out.append(parts[0] if len(parts) == 1 else shapely.MultiPolygon(parts))
    return out


@pytest.mark.parametrize("sheet", [2048, 16])  # 16: many rasters, and events larger than one
def test_geometries_in_batches(sheet, monkeypatch):
    monkeypatch.setattr(events_module, "_SHEET", sheet)
    rng = np.random.default_rng(4)
    parts = []
    for label, (h, w, share) in enumerate([(1, 1, 1.0), (2, 2, 0.5), (3, 40, 0.7), (25, 25, 0.8), (30, 2, 0.6)] * 6):
        row, col = np.nonzero(rng.random((h, w)) < share)  # holes and contacts at corners
        row, col = (row, col) if len(row) else (np.array([0]), np.array([0]))
        parts.append(pd.DataFrame({"label": label, "row": row + rng.integers(-50, 50), "col": col + rng.integers(99)}))
    pixels = pd.concat(parts, ignore_index=True)
    order = rng.permutation(len(parts))[:-3]
    cells = events_module._Cells(None, 0.00025, 0.00025, -60.0001, -20.3)
    got = np.array(events_module._geometries(cells, pixels, order), object)
    want = np.array(_one_by_one(cells, pixels, order), object)
    assert shapely.equals_exact(shapely.normalize(got), shapely.normalize(want), 0).all()
    np.testing.assert_array_equal(shapely.area(got), shapely.area(want))
    assert shapely.is_valid(got).all() and (shapely.get_type_id(got) == shapely.get_type_id(want)).all()
    for geometry in got:
        for polygon in getattr(geometry, "geoms", [geometry]):
            assert polygon.exterior.is_ccw and not any(hole.is_ccw for hole in polygon.interiors)
    assert any(p.interiors for g in got for p in getattr(g, "geoms", [g]))
    assert events_module._geometries(cells, pixels, order[:0]) == []
