"""The annual medoid of the Earth Engine downloads, computed by a small stand-in of Earth Engine that works on numpy arrays and
keeps its rules: ``sort`` orders images by a property, ``mosaic`` puts the last image on top, ``filterDate`` excludes its end."""
import datetime as dt

import numpy as np
import pytest

from zeit.gee import composites

BANDS = ["a", "b", "c"]


class Date:
    def __init__(self, d): self.d = d
    @staticmethod
    def fromYMD(y, m, d): return Date(dt.date(y, m, d))
    def advance(self, n, unit):
        assert unit == "year"
        return Date(self.d.replace(year=self.d.year + n))
    def millis(self): return self.d


class Img:
    """``data``: {band: 1-D array}, NaN where masked."""

    def __init__(self, data, **props): self.data, self.props = dict(data), props
    def _map(self, f): return Img({k: f(k, v) for k, v in self.data.items()}, **self.props)
    def subtract(self, o): return self._map(lambda k, v: v - o.data[k])
    def pow(self, n): return self._map(lambda k, v: v ** n)
    def sqrt(self): return self._map(lambda k, v: np.sqrt(v))
    def multiply(self, x): return self._map(lambda k, v: v * x)
    def mask(self): return self._map(lambda k, v: np.isfinite(v).astype(float))
    def updateMask(self, m): return self._map(lambda k, v: np.where(next(iter(m.data.values())) > 0, v, np.nan))
    def rename(self, name): return Img({name: next(iter(self.data.values()))}, **self.props)
    def addBands(self, o): return Img({**self.data, **o.data}, **self.props)
    def select(self, names): return Img({n: self.data[n] for n in names}, **self.props)
    def bandNames(self): return list(self.data)
    def set(self, k, v): return Img(self.data, **{**self.props, k: v})

    def reduce(self, how):  # the masked bands are left out, as Earth Engine does
        a = np.array(list(self.data.values()))
        return Img({how: np.nansum(a, 0) if how == "sum" else np.nanmin(a, 0)}, **self.props)


class Col:
    def __init__(self, images): self.images = list(images)
    def filterDate(self, a, b): return Col(i for i in self.images if a.d <= i.props["date"] < b.d)
    def first(self): return self.images[0]
    def map(self, f): return Col(f(i) for i in self.images)
    def sort(self, prop, ascending=True): return Col(sorted(self.images, key=lambda i: i.props.get(prop, 0), reverse=not ascending))

    def median(self):
        return Img({k: np.nanmedian([i.data[k] for i in self.images], 0) for k in self.images[0].data})

    def mosaic(self):
        out = {k: v.copy() for k, v in self.images[0].data.items()}
        for i in self.images[1:]:
            for k, v in i.data.items():
                out[k] = np.where(np.isfinite(v), v, out[k])
        return Img(out)

    def qualityMosaic(self, band):
        q = np.array([np.where(np.isfinite(i.data[band]), i.data[band], -np.inf) for i in self.images])
        best = q.argmax(0)
        return Img({k: np.array([i.data[k] for i in self.images])[best, np.arange(best.size)] for k in self.images[0].data})


@pytest.fixture
def ee(monkeypatch):
    class Reducer:
        sum = staticmethod(lambda: "sum")
        min = staticmethod(lambda: "min")

    monkeypatch.setattr(composites.ee, "Date", Date)
    monkeypatch.setattr(composites.ee, "Reducer", Reducer)


def collection(values, dates):
    return Col(Img({b: v[k] for k, b in enumerate(BANDS)}, date=d) for v, d in zip(values, dates))


def test_the_medoid_is_the_observation_closest_to_the_median(ee):
    rng = np.random.default_rng(0)
    v = rng.uniform(0, 1000, (9, 3, 200))
    v[rng.uniform(size=(9, 200)).repeat(3, 0).reshape(9, 3, 200) < 0.3] = np.nan  # clouds, every band of the observation
    v[4, 1, :50] = np.nan  # an observation that lacks one band
    out = composites.create_annual_medoid(collection(v, [dt.date(2023, m, 5) for m in range(1, 10)]), 2023)
    assert out.bandNames() == BANDS and out.props["system:time_start"] == dt.date(2023, 1, 1)
    d = ((v - np.nanmedian(v, 0)) ** 2).sum(1)
    k = np.where(np.isnan(d), np.inf, d).argmin(0)
    np.testing.assert_array_equal(np.array([out.data[b] for b in BANDS]), v[k, :, np.arange(200)].T)


def test_the_year_has_its_last_day_and_not_the_next_year(ee):
    v = np.array([[[0.0]] * 3, [[10.0]] * 3, [[11.0]] * 3, [[500.0]] * 3])
    dates = [dt.date(2023, 3, 1), dt.date(2023, 6, 1), dt.date(2023, 12, 31), dt.date(2024, 1, 1)]
    # the median of 0, 10 and 11 is 10; without the last day it would be 5
    seen = []
    col = collection(v, dates)
    col.filterDate = lambda a, b: seen.append((a.d, b.d)) or Col.filterDate(col, a, b)
    out = composites.create_annual_medoid(col, 2023)
    assert out.data["a"][0] == 10.0 and seen == [(dt.date(2023, 1, 1), dt.date(2024, 1, 1))]
