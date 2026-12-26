"""HLS v2.0 support (sensor='hls') in zeit.gee (Phase 30d) without an Earth Engine account."""
import warnings

import pytest

pytest.importorskip("ee")

import zeit.gee.harmonization as hz
import zeit.gee.main as gm
import zeit.gee.roi as roi_mod


@pytest.fixture(autouse=True)
def _scenes_apart(monkeypatch):
    """The stand-ins here do not model the join of the overpasses, which test_gee_overpass.py tests."""
    monkeypatch.setattr(hz, "_one_per_overpass", lambda col, *a: col)


class Image:
    def __init__(self, name, calls, props=None):
        self.name = name
        self.calls = calls
        self.props = dict(props or {})

    def _record(self, op, *args, **kw):
        self.calls.append((self.name, op, args, kw))
        return self

    def select(self, *args): return self._record("select", *args)
    def neq(self, *args): return self._record("neq", *args)
    def bitwiseAnd(self, *args): return self._record("bitwiseAnd", *args)
    def eq(self, *args): return self._record("eq", *args)
    def And(self, *args): return self._record("And", *args)
    def updateMask(self, *args): return self._record("updateMask", *args)
    def toFloat(self): return self._record("toFloat")
    def multiply(self, *args): return self._record("multiply", *args)
    def add(self, *args): return self._record("add", *args)
    def addBands(self, *args, **kw): return self._record("addBands", *args, **kw)
    def normalizedDifference(self, *args): return self._record("normalizedDifference", *args)
    def unmix(self, *args, **kw): return self._record("unmix", *args, **kw)
    def expression(self, *args, **kw): return self._record("expression", *args, **kw)
    def rename(self, *args): return self._record("rename", *args)
    def get(self, key): return self.props.get(key)
    def set(self, key, value):
        self.props[key] = value
        self.calls.append((self.name, "set", (key, value), {}))
        return self


class Collection:
    def __init__(self, images, calls=None):
        self.images = list(images)
        self.calls = calls if calls is not None else []

    def filterBounds(self, roi): return self
    def filterDate(self, a, b): return self

    def merge(self, other):
        self.calls.append(("collection", "merge", (len(self.images), len(other.images)), {}))
        return Collection(self.images + other.images, self.calls)

    def map(self, fn):
        return Collection([fn(i) for i in self.images], self.calls)

    def sort(self, key):
        self.calls.append(("collection", "sort", (key,), {}))
        return Collection(sorted(self.images, key=lambda i: i.get(key) or 0), self.calls)

    def aggregate_array(self, key):
        return FakeList([i.get(key) for i in self.images])

    def toBands(self):
        self.calls.append(("collection", "toBands", (len(self.images),), {}))
        return Image("hls_dense_stack", self.calls)


class FakeList:
    def __init__(self, items):
        self.items = list(items)

    def getInfo(self):
        return list(self.items)


class FakeEE:
    class Image:
        pass

    def __init__(self, by_collection=None):
        self.calls = []
        self.collections_requested = []
        self._by_collection = by_collection or {}

        class _IC:
            def __new__(_cls, name):
                self.collections_requested.append(name)
                if name in self._by_collection:
                    imgs = self._by_collection[name]
                    for im in imgs:
                        im.calls = self.calls
                    col = Collection(imgs, self.calls)
                else:
                    col = Collection([Image(name.split("/")[2], self.calls)], self.calls)
                col.name = name
                return col

        self.ImageCollection = _IC


def _ops(calls, op):
    return [(n, args) for n, o, args, _ in calls if o == op]


def test_hls_collection_band_mapping_sensor_tag_merge_and_sort(monkeypatch):
    t1 = 1704067200000  # 2024-01-01
    t2 = 1704153600000  # 2024-01-02
    t3 = 1704240000000  # 2024-01-03

    l30_imgs = [
        Image("l30_1", [], {"system:time_start": t2}),
    ]
    s30_imgs = [
        Image("s30_1", [], {"system:time_start": t1}),
        Image("s30_2", [], {"system:time_start": t3}),
    ]
    fake = FakeEE({
        hz._HLS_L30_COLLECTION: l30_imgs,
        hz._HLS_S30_COLLECTION: s30_imgs,
    })
    monkeypatch.setattr(hz, "ee", fake)

    col = hz.get_sensor_collection("roi", "2024-01-01", "2024-12-31", sensor="hls")

    assert fake.collections_requested == [hz._HLS_L30_COLLECTION, hz._HLS_S30_COLLECTION]
    assert [i.get("system:time_start") for i in col.images] == [t1, t2, t3]
    assert [i.get("hls_sensor") for i in col.images] == ["S30", "L30", "S30"]

    selects = {(n, tuple(a[0]), tuple(a[1])) for n, a in _ops(fake.calls, "select") if len(a) == 2}
    assert ("l30_1", ("B2", "B3", "B4", "B5", "B6", "B7"), ("blue", "green", "red", "nir", "swir1", "swir2")) in selects
    assert ("s30_1", ("B2", "B3", "B4", "B8A", "B11", "B12"), ("blue", "green", "red", "nir", "swir1", "swir2")) in selects
    assert _ops(fake.calls, "merge") == [("collection", (1, 2))]
    assert _ops(fake.calls, "sort") == [("collection", ("system:time_start",))]


def test_apply_hls_mask_default_explicit_and_none():
    # Default mask: cloud (bits 1,2=6), shadow (bit 3=8), cirrus (bit 0=1), snow (bit 4=16) -> 31
    calls = []
    hz.apply_hls_mask(Image("h", calls))
    assert _ops(calls, "select") == [("h", ("Fmask",))]
    assert _ops(calls, "neq") == [("h", (255,))]
    assert _ops(calls, "bitwiseAnd") == [("h", (31,))]
    assert _ops(calls, "eq") == [("h", (0,))]

    # Explicit mask: water (bit 5=32)
    calls2 = []
    hz.apply_hls_mask(Image("h", calls2), mask=("water",))
    assert _ops(calls2, "neq") == [("h", (255,))]
    assert _ops(calls2, "bitwiseAnd") == [("h", (32,))]
    assert _ops(calls2, "eq") == [("h", (0,))]

    # mask="none": neq(255) only, no bitwiseAnd
    calls3 = []
    hz.apply_hls_mask(Image("h", calls3), mask="none")
    assert _ops(calls3, "neq") == [("h", (255,))]
    assert not _ops(calls3, "bitwiseAnd")


def test_compute_indices_hls_prescaled_and_allows_ndfi():
    calls = []
    img = Image("hls", calls)
    gm._compute_indices(img, ["NDVI", "NDFI", "nir"], sensor="hls")

    assert not _ops(calls, "multiply")
    assert not _ops(calls, "add")
    assert _ops(calls, "normalizedDifference") == [("hls", (["nir", "red"],))]
    assert _ops(calls, "unmix")
    assert ("hls", (["nir"],)) in _ops(calls, "select")


def test_hls_dense_dates_csv_with_sensor_and_annual_stm_naming(monkeypatch, tmp_path):
    t1 = 1704067200000  # 2024-01-01
    t2 = 1704499200000  # 2024-01-06
    calls = []
    imgs = [
        Image("s30_1", calls, {"system:time_start": t1, "hls_sensor": "S30"}),
        Image("l30_1", calls, {"system:time_start": t2, "hls_sensor": "L30"}),
    ]
    monkeypatch.setattr(gm, "initialize_gee", lambda **k: None)
    monkeypatch.setattr(gm, "resolve_roi", lambda roi, sensor=None: "geom")
    monkeypatch.setattr(gm, "get_sensor_collection", lambda *a, **k: Collection(imgs, calls))
    monkeypatch.setattr(gm, "create_annual_medoid", lambda col, year: Image(f"med_{year}", calls))
    monkeypatch.setattr(gm, "compute_stm", lambda col, indices, metrics, sensor="landsat": Image("stm", calls))

    downloaded = []
    monkeypatch.setattr(gm, "download_gee_image", lambda img, geom, fn, **kw: downloaded.append((fn, kw.get("scale"))))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gm.download_gee_timeseries(
            "23KPQ", "2024-01-01", "2024-12-31", str(tmp_path),
            sensor="hls", composite_type="dense", indices=["NDVI"],
        )
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]

    csv_file = tmp_path / "hls_dates.csv"
    assert csv_file.exists()
    lines = csv_file.read_text().strip().splitlines()
    assert lines == [
        "Date,Ordinal_Day,Sensor",
        "2024-01-01,738886,S30",
        "2024-01-06,738891,L30",
    ]
    assert downloaded == [(str(tmp_path / "hls_dense_stack.tif"), 30)]

    downloaded.clear()
    gm.download_gee_timeseries(
        "23KPQ", "2024-01-01", "2024-12-31", str(tmp_path),
        sensor="hls", composite_type="annual", indices=["NBR"],
    )
    assert downloaded == [(str(tmp_path / "hls_medoid_2024.tif"), 30)]

    downloaded.clear()
    gm.download_gee_timeseries(
        "23KPQ", "2024-01-01", "2024-12-31", str(tmp_path),
        sensor="hls", composite_type="stm", indices=["NDVI"],
    )
    assert downloaded == [(str(tmp_path / "hls_stm_2024.tif"), 30)]


def test_hls_validation_before_ee(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise AssertionError("Earth Engine was called")

    monkeypatch.setattr(gm, "initialize_gee", boom)

    with pytest.raises(ValueError, match="WRS-2"):
        gm.download_gee_timeseries("217/076", "2023-01-01", "2023-12-31", str(tmp_path), sensor="hls")
    with pytest.raises(ValueError, match="WRS-2"):
        roi_mod.resolve_roi("217/076", sensor="hls")

    # MGRS tile is accepted offline for HLS
    roi_mod.check_roi_for_sensor("23KPQ", "hls")

    for kw, match in [
        (dict(harmonize="oli_to_etm"), "harmonize"),
        (dict(cloud="scl"), "cloud"),
        (dict(nir="B8A"), "nir"),
        (dict(scale=0), "scale"),
    ]:
        with pytest.raises(ValueError, match=match):
            gm.download_gee_timeseries("23KPQ", "2023-01-01", "2023-12-31", str(tmp_path), sensor="hls", **kw)


def test_gee_tiles_hls_recipe_round_trip():
    import zeit
    from zeit._tiles._sources import check_recipe

    landsat = zeit.gee_tiles(["217/076"], start_year=2018, end_year=2020)
    lr = landsat.recipes["217_076"]
    assert "sensor" not in lr
    check_recipe(lr)

    hls = zeit.gee_tiles(["23KPQ"], start_year=2020, end_year=2024, sensor="hls", index="NDFI")
    hr = hls.recipes["23KPQ"]
    assert hr["sensor"] == "hls"
    assert hr["index"] == "NDFI"
    assert "cloud" not in hr and "nir" not in hr and "harmonize" not in hr
    check_recipe(hr)

    with pytest.raises(ValueError):
        check_recipe({**hr, "harmonize": "oli_to_etm", "fit": "rma"})
    with pytest.raises(ValueError):
        check_recipe({**hr, "cloud": "scl"})
    with pytest.raises(ValueError):
        check_recipe({**hr, "nir": "B8A"})
