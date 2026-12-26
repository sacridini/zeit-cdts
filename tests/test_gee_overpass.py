"""Landsat and HLS from Earth Engine count each overpass once, computed by a small stand-in of Earth Engine that works on
numpy arrays: a masked pixel is transparent in ``mosaic``, which puts the last image on top and drops the properties."""
import datetime as dt

import numpy as np
import pytest

pytest.importorskip("ee")

import zeit.gee.harmonization as hz


class Img:
    """``data``: {band: (values, mask)}."""

    def __init__(self, data, props=None, log=None):
        self.data, self.props, self.log = dict(data), dict(props or {}), [] if log is None else log

    def _new(self, data, op):
        self.log.append(op)
        return Img(data, self.props, self.log)

    def _map(self, op, f):
        return self._new({k: (f(v), m) for k, (v, m) in self.data.items()}, op)

    def select(self, names, new=None):
        names = [names] if isinstance(names, str) else names
        return self._new({n2: self.data[n] for n, n2 in zip(names, new or names)}, "select")

    def bitwiseAnd(self, b): return self._map("bitwiseAnd", lambda v: v.astype(int) & b)
    def eq(self, x): return self._map("eq", lambda v: v == x)
    def neq(self, x): return self._map("neq", lambda v: v != x)
    def gt(self, x): return self._map("gt", lambda v: v > x)
    def And(self, o): return self._map("And", lambda v: v.astype(bool) & next(iter(o.data.values()))[0].astype(bool))
    def toFloat(self): return self._map("toFloat", lambda v: v.astype(float))

    def updateMask(self, m):
        v, ok = next(iter(m.data.values()))
        return self._new({k: (a, b & ok & (v != 0)) for k, (a, b) in self.data.items()}, "updateMask")

    def get(self, key): return self.props.get(key)

    def set(self, key, value):
        return Img(self.data, {**self.props, key: value}, self.log)

    def values(self, band):
        v, m = self.data[band]
        return np.where(m, v, np.nan)


class Col:
    def __init__(self, images): self.images = list(images)
    def filterBounds(self, roi): return self
    def filterDate(self, a, b): return self
    def merge(self, other): return Col(self.images + other.images)
    def map(self, f): return Col(f(i) for i in self.images)
    def select(self, names): return self.map(lambda i: i.select(names))
    def sort(self, key): return Col(sorted(self.images, key=lambda i: i.props[key]))

    def distinct(self, key):
        seen = {}
        for i in self.images:
            seen.setdefault(str(i.props[key]), i)
        return Col(seen.values())

    def mosaic(self):
        first = self.images[0]
        data = {k: (v.copy(), m.copy()) for k, (v, m) in first.data.items()}
        for image in self.images[1:]:
            for k, (v, m) in image.data.items():
                data[k] = (np.where(m, v, data[k][0]), data[k][1] | m)
        first.log.append("mosaic")
        return Img(data, {}, first.log)


class Parts(list):
    def get(self, k): return self[k]


class Str(str):
    def cat(self, other): return Str(self + other)
    def split(self, sep): return Parts(Str(p) for p in str.split(self, sep))
    def slice(self, a, b): return Str(self[a:b])


class Num:
    def __init__(self, v): self.v = float(v.v if isinstance(v, Num) else v)
    def subtract(self, o): return Num(self.v - Num(o).v)
    def multiply(self, o): return Num(self.v * Num(o).v)
    def divide(self, o): return Num(self.v / Num(o).v)
    def format(self, fmt): return Str(fmt % self.v)

    @staticmethod
    def parse(text): return Num(str(text))


class Date:
    def __init__(self, ms): self.t = dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc)

    def advance(self, n, unit):
        assert unit == "hour"
        out = Date(0)
        out.t = self.t + dt.timedelta(hours=Num(n).v)
        return out

    def format(self, fmt):
        assert fmt == "YYYY-MM-dd"
        return Str(self.t.strftime("%Y-%m-%d"))


class Saved:
    """``ee.Join.saveAll``."""

    def __init__(self, name, ordering, ascending): self.name, self.ordering = name, ordering

    def apply(self, primary, secondary, key):
        return Col(p.set(self.name, sorted((i for i in secondary.images if i.props[key] == p.props[key]),
                                           key=lambda i: i.props[self.ordering])) for p in primary.images)


class EE:
    Number, Date, String = Num, Date, Str
    Image = Img

    class Filter:
        @staticmethod
        def equals(leftField, rightField):
            assert leftField == rightField
            return leftField

    class Join:
        saveAll = Saved

    @staticmethod
    def List(value): return value

    def __init__(self, data):
        class ImageCollection:
            def __new__(cls, arg):
                return arg if isinstance(arg, Col) else Col(data.get(arg, []))

            @staticmethod
            def fromImages(images):
                return Col(images)

        self.ImageCollection = ImageCollection


def ms(text):
    return int(dt.datetime.fromisoformat(text).replace(tzinfo=dt.timezone.utc).timestamp() * 1000)


L8, L5 = "LANDSAT/LC08/C02/T1_L2", "LANDSAT/LT05/C02/T1_L2"
CLEAR, CLOUD, FILL = 1 << 6, 1 << 3, 1


def scene(time, qa, sr, path=193, spacecraft="LANDSAT_8", log=None, bands=range(1, 8)):
    """A raw Landsat image: the fill is 0 in the reflectance and 1 in QA_PIXEL, and not masked."""
    everywhere = np.ones(len(qa), bool)
    data = {f"SR_B{b}": (np.array(sr), everywhere) for b in bands}
    data["QA_PIXEL"] = (np.array(qa), everywhere)
    return Img(data, {"system:time_start": ms(time), "WRS_PATH": path, "SPACECRAFT_ID": spacecraft}, log)


def landsat(monkeypatch, scenes, collection=L8, **kw):
    monkeypatch.setattr(hz, "ee", EE({collection: scenes}))
    return hz.get_harmonized_collection("roi", "2023-01-01", "2023-12-31", **kw).images


def test_the_rows_of_a_pass_become_one_image(monkeypatch):
    log = []
    # pixels: only in the north scene; in both, cloudy in the south one (on top); in both; only in the south scene
    north = scene("2023-06-03T10:00:00", [CLEAR, CLEAR, CLEAR, FILL], [10, 11, 12, 0], log=log)
    south = scene("2023-06-03T10:00:24", [FILL, CLOUD, CLEAR, CLEAR], [0, 21, 22, 23], log=log)
    out, = landsat(monkeypatch, [south, north])   # the order of the catalog does not matter
    np.testing.assert_array_equal(out.values("SR_B2"), [10, np.nan, 22, 23])
    assert out.get("system:time_start") == north.get("system:time_start")
    assert set(out.data) == set(hz._COMMON_BANDS)
    # fill off each scene, then the mosaic, then the cloud mask
    assert log.index("updateMask") < log.index("mosaic") < len(log) - 1 - log[::-1].index("updateMask")


def test_landsat_5_and_7_are_joined_and_renamed(monkeypatch):
    kw = dict(spacecraft="LANDSAT_5", bands=(1, 2, 3, 4, 5, 7))
    out, = landsat(monkeypatch, [scene("2003-06-03T10:00:00", [CLEAR, FILL], [10, 0], **kw),
                                 scene("2003-06-03T10:00:24", [FILL, CLEAR], [0, 20], **kw)], collection=L5)
    np.testing.assert_array_equal(out.values("SR_B7"), [10, 20])
    assert set(out.data) == set(hz._COMMON_BANDS)


def test_the_solar_day_keeps_a_pass_over_midnight_utc_together(monkeypatch):
    out = landsat(monkeypatch, [scene("2023-06-03T23:59:50", [CLEAR], [1], path=90),
                                scene("2023-06-04T00:00:14", [CLEAR], [2], path=90)])
    assert len(out) == 1 and out[0].get("system:time_start") == ms("2023-06-03T23:59:50")


def test_other_paths_spacecraft_and_days_stay_apart(monkeypatch):
    first = "2023-06-03T10:00:00"
    out = landsat(monkeypatch, [scene(first, [CLEAR], [1]), scene(first, [CLEAR], [1], path=194),
                                scene(first, [CLEAR], [1], spacecraft="LANDSAT_9"),
                                scene("2023-06-19T10:00:00", [CLEAR], [1])])
    assert len(out) == 4


def test_the_clear_band_of_the_noise_filter_comes_after_the_mosaic(monkeypatch):
    log = []
    monkeypatch.setattr(Img, "unmask", lambda self, x: self, raising=False)
    monkeypatch.setattr(Img, "rename", lambda self, n: Img({n: next(iter(self.data.values()))}, self.props, self.log),
                        raising=False)
    monkeypatch.setattr(Img, "addBands", lambda self, o, overwrite=False: Img({**self.data, **o.data}, self.props, self.log),
                        raising=False)
    out, = landsat(monkeypatch, [scene("2023-06-03T10:00:00", [CLEAR, FILL], [1, 0], log=log),
                                 scene("2023-06-03T10:00:24", [FILL, CLOUD], [0, 2], log=log)], keep_clear_band=True)
    np.testing.assert_array_equal(out.values("SR_B2"), [1, 2])
    np.testing.assert_array_equal(out.values(hz._CLEAR_BAND), [1, 0])


def test_the_scenes_can_stay_apart(monkeypatch):
    out = landsat(monkeypatch, [scene("2023-06-03T10:00:00", [CLEAR, FILL], [10, 0]),
                                scene("2023-06-03T10:00:24", [FILL, CLEAR], [0, 20])], merge_granules=False)
    assert len(out) == 2
    np.testing.assert_array_equal(out[0].values("SR_B2"), [10, np.nan])


def tile(time, fmask, value, bands, index, **props):
    everywhere = np.ones(len(fmask), bool)
    data = {b: (np.array(value), everywhere) for b in bands}
    data["Fmask"] = (np.array(fmask), everywhere)
    return Img(data, {"system:time_start": ms(time), "system:index": index, **props})


def s30(mgrs, time, fmask, value):
    return tile(time, fmask, value, hz._HLS_S30_BANDS, f"T{mgrs}_20230605T101601")


def l30(mgrs, time, fmask, value, product="LC08_L1TP_193022_20230605_20230605_02_RT"):
    return tile(time, fmask, value, hz._HLS_L30_BANDS, f"T{mgrs}_{time}", LANDSAT_PRODUCT_ID=product)


@pytest.mark.parametrize("merge", [True, False])
def test_hls_tiles_of_an_overpass(monkeypatch, merge):
    # pixels: only in the first tile; cloud in the second (on top); only in the second
    t30 = [s30("32UQD", "2023-06-05T10:16:30", [64, 0, 255], [1, 2, -9999]),
           s30("33UUV", "2023-06-05T10:16:50", [255, 2, 64], [-9999, 3, 4])]
    t8 = [l30("32UQD", "2023-06-05T10:16:30", [64, 0, 255], [5, 6, -9999]),
          l30("33UUV", "2023-06-05T10:16:54", [255, 0, 0], [-9999, 7, 8],
              product="LC08_L1TP_193023_20230605_20230605_02_RT;LC08_L1TP_193024_20230605_20230605_02_RT"),
          l30("33UUV", "2023-06-05T11:00:00", [64, 0, 0], [9, 9, 9], product="LC09_L1TP_193022_20230605_20230605_02_T1")]
    monkeypatch.setattr(hz, "ee", EE({hz._HLS_S30_COLLECTION: t30, hz._HLS_L30_COLLECTION: t8}))
    out = hz.get_hls_collection("roi", "2023-01-01", "2023-12-31", merge_granules=merge).images
    if not merge:
        assert len(out) == 5
        return
    assert [i.get("hls_sensor") for i in out] == ["L30", "S30", "L30"]   # L30 and S30 are not joined; in time order
    np.testing.assert_array_equal(out[0].values("red"), [5, 7, 8])
    np.testing.assert_array_equal(out[1].values("red"), [1, np.nan, 4])
    assert [i.get("system:time_start") for i in out] == [ms("2023-06-05T10:16:30")] * 2 + [ms("2023-06-05T11:00:00")]


def test_l30_over_midnight_utc(monkeypatch):
    product = "LC09_L1TP_090080_20230603_20230604_02_T1"
    monkeypatch.setattr(hz, "ee", EE({hz._HLS_L30_COLLECTION: [
        l30("55HFA", "2023-06-03T23:59:50", [64], [1], product),
        l30("55HFV", "2023-06-04T00:00:14", [64], [2], product)]}))
    assert len(hz.get_hls_collection("roi", "2023-01-01", "2023-12-31").images) == 1
