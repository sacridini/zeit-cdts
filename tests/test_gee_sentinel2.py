"""Sentinel-2 support in zeit.gee (Phases 30b and 30c) without an Earth Engine account."""
import warnings

import pytest

pytest.importorskip("ee")

import zeit.gee.harmonization as hz
import zeit.gee.main as gm
import zeit.gee.roi as roi_mod


class Image:
    def __init__(self, name, calls, props=None):
        self.name = name
        self.calls = calls
        self.props = dict(props or {})

    def _record(self, op, *args, **kw):
        self.calls.append((self.name, op, args, kw))
        return self

    def select(self, *args): return self._record("select", *args)
    def gte(self, *args): return self._record("gte", *args)
    def lte(self, *args): return self._record("lte", *args)
    def neq(self, *args): return self._record("neq", *args)
    def And(self, *args): return self._record("And", *args)
    def updateMask(self, *args): return self._record("updateMask", *args)
    def toFloat(self): return self._record("toFloat")
    def multiply(self, *args): return self._record("multiply", *args)
    def add(self, *args): return self._record("add", *args)
    def addBands(self, *args, **kw): return self._record("addBands", *args, **kw)
    def normalizedDifference(self, *args): return self._record("normalizedDifference", *args)
    def rename(self, *args): return self._record("rename", *args)
    def expression(self, *args, **kw): return self._record("expression", *args, **kw)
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
    def filter(self, flt):
        key, val = flt
        return Collection([i for i in self.images if i.get(key) == val], self.calls)

    def linkCollection(self, other, bands):
        self.calls.append(("collection", "linkCollection", (other.name, tuple(bands)), {}))
        return self

    def map(self, fn):
        return Collection([fn(i) for i in self.images], self.calls)

    def distinct(self, key):
        seen = {}
        for i in self.images:
            seen.setdefault(str(i.get(key)), i)
        return Collection(seen.values(), self.calls)

    def sort(self, key):
        self.calls.append(("collection", "sort", (key,), {}))
        return Collection(sorted(self.images, key=lambda i: i.get(key) or 0), self.calls)

    def aggregate_array(self, key):
        return FakeList([i.get(key) for i in self.images])

    def first(self):
        return self.images[0]

    def mosaic(self):
        self.calls.append(("collection", "mosaic", tuple(i.name for i in self.images), {}))
        if len(self.images) == 1:
            return self.images[0]
        return Image("mosaic_" + "_".join(i.name for i in self.images), self.calls)

    def toBands(self):
        self.calls.append(("collection", "toBands", (len(self.images),), {}))
        return Image("dense_stack", self.calls)


class FakeList:
    def __init__(self, items):
        self.items = list(items)

    def distinct(self):
        out = []
        for x in self.items:
            if x not in out:
                out.append(x)
        return FakeList(out)

    def map(self, fn):
        return FakeList([fn(x) for x in self.items])

    def getInfo(self):
        return list(self.items)


class FakeString:
    def __init__(self, value):
        self.value = value.value if isinstance(value, FakeString) else str(value)

    def cat(self, other):
        return FakeString(self.value + (other.value if isinstance(other, FakeString) else str(other)))

    def __str__(self):
        return self.value

    def __eq__(self, other):
        return isinstance(other, FakeString) and self.value == other.value

    def __hash__(self):
        return hash(self.value)


class FakeDate:
    def __init__(self, ms):
        self.ms = ms

    def format(self, fmt):
        from datetime import datetime, timezone
        return FakeString(datetime.fromtimestamp(self.ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d"))


class FakeEE:
    class Filter:
        @staticmethod
        def eq(key, value):
            return (key, value)

        @staticmethod
        def equals(leftField, rightField):
            return (leftField, rightField)

    class Join:
        """``ee.Join.saveAll``: each image of the first collection gets the list of its matches in the second."""

        @staticmethod
        def saveAll(name, ordering, ascending):
            class _Join:
                def apply(self, primary, secondary, condition):
                    left, right = condition
                    for p in primary.images:
                        found = [i for i in secondary.images if i.get(right) == p.get(left)]
                        found.sort(key=lambda i: i.get(ordering), reverse=not ascending)
                        p.props[name] = FakeList(found)
                    return primary

            return _Join()

    class Algorithms:
        @staticmethod
        def String(val):
            return FakeString(val)

    class Image:
        def __new__(cls, obj):
            return obj

        @staticmethod
        def constant(values):
            return ("constant", tuple(values))

    class ImageCollection:
        def __new__(cls, name_or_col):
            # Handled via instance attribute in tests using FakeEE()
            raise AssertionError("Use FakeEE instance")

    def __init__(self, images=None):
        self.calls = []
        self.collections_requested = []
        self._images = images

        class _IC:
            def __new__(_cls, name):
                if isinstance(name, Collection):
                    return name
                self.collections_requested.append(name)
                if self._images is not None and name == hz._S2_COLLECTION:
                    col = Collection(self._images, self.calls)
                else:
                    col = Collection([Image(name.split("/")[1], self.calls, {"system:time_start": 0})], self.calls)
                col.name = name
                return col

            @staticmethod
            def fromImages(lst):
                return Collection(lst.items, self.calls)

        self.ImageCollection = _IC

    def Date(self, ms):
        return FakeDate(ms)

    def String(self, val):
        return FakeString(val)

    def List(self, val):
        return val if isinstance(val, FakeList) else FakeList(val)


def _ops(calls, op):
    return [(n, args) for n, o, args, _ in calls if o == op]


def test_sentinel2_default_uses_cs_plus_and_b8a(monkeypatch):
    fake = FakeEE()
    monkeypatch.setattr(hz, "ee", fake)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        hz.get_sentinel2_collection("roi", "2023-01-01", "2023-12-31")

    assert not caught
    assert fake.collections_requested == [hz._S2_COLLECTION, hz._CS_PLUS_COLLECTION]
    assert _ops(fake.calls, "linkCollection") == [("collection", (hz._CS_PLUS_COLLECTION, ("cs_cdf",)))]
    assert _ops(fake.calls, "gte") == [("S2_SR_HARMONIZED", (0.60,))]
    selects = _ops(fake.calls, "select")
    assert (("B2", "B3", "B4", "B8A", "B11", "B12"), ("blue", "green", "red", "nir", "swir1", "swir2")) in [
        (tuple(a[0]), tuple(a[1])) for _, a in selects if len(a) == 2
    ]
    assert _ops(fake.calls, "toFloat")


def test_sentinel2_custom_cs_band_threshold_and_nir_b8(monkeypatch):
    fake = FakeEE()
    monkeypatch.setattr(hz, "ee", fake)

    hz.get_sentinel2_collection("roi", "2023-01-01", "2023-12-31", cs_band="cs", cs_threshold=0.75, nir="b8")

    assert _ops(fake.calls, "linkCollection") == [("collection", (hz._CS_PLUS_COLLECTION, ("cs",)))]
    assert _ops(fake.calls, "gte") == [("S2_SR_HARMONIZED", (0.75,))]
    selects = [a for _, a in _ops(fake.calls, "select") if len(a) == 2]
    assert selects == [(["B2", "B3", "B4", "B8", "B11", "B12"], ["blue", "green", "red", "nir", "swir1", "swir2"])]


def test_sentinel2_cloud_scl_default_and_explicit_and_none(monkeypatch):
    # Default mask: cloud (8, 9), shadow (3), cirrus (10), snow (11); keeps water (6) and unclassified (7).
    fake = FakeEE()
    monkeypatch.setattr(hz, "ee", fake)
    hz.get_sentinel2_collection("roi", "2023-01-01", "2023-12-31", cloud="scl")
    assert not _ops(fake.calls, "linkCollection")
    assert _ops(fake.calls, "gte") == [("S2_SR_HARMONIZED", (3,))]
    assert _ops(fake.calls, "lte") == [("S2_SR_HARMONIZED", (11,))]
    assert [a[0] for _, a in _ops(fake.calls, "neq")] == [8, 9, 3, 10, 11]

    # Explicit mask with water
    fake2 = FakeEE()
    monkeypatch.setattr(hz, "ee", fake2)
    hz.get_sentinel2_collection("roi", "2023-01-01", "2023-12-31", cloud="scl", mask=("water",))
    assert [a[0] for _, a in _ops(fake2.calls, "neq")] == [6]

    # mask="none": only valid SCL range 3..11, no Cloud Score+ link, no neq exclusions
    fake3 = FakeEE()
    monkeypatch.setattr(hz, "ee", fake3)
    hz.get_sentinel2_collection("roi", "2023-01-01", "2023-12-31", cloud="cs_plus", mask="none")
    assert not _ops(fake3.calls, "linkCollection")
    assert _ops(fake3.calls, "gte") == [("S2_SR_HARMONIZED", (3,))]
    assert _ops(fake3.calls, "lte") == [("S2_SR_HARMONIZED", (11,))]
    assert not _ops(fake3.calls, "neq")


def test_sentinel2_cloud_both_combines_cs_plus_and_scl(monkeypatch):
    fake = FakeEE()
    monkeypatch.setattr(hz, "ee", fake)

    hz.get_sentinel2_collection("roi", "2023-01-01", "2023-12-31", cloud="both", cs_band="cs_cdf", cs_threshold=0.65)
    assert _ops(fake.calls, "linkCollection") == [("collection", (hz._CS_PLUS_COLLECTION, ("cs_cdf",)))]
    assert [a[0] for _, a in _ops(fake.calls, "gte")] == [0.65, 3]
    assert [a[0] for _, a in _ops(fake.calls, "lte")] == [11]
    assert [a[0] for _, a in _ops(fake.calls, "neq")] == [8, 9, 3, 10, 11]


def test_sentinel2_cs_plus_with_explicit_snow_or_water_warns_once_and_upgrades(monkeypatch):
    imgs = [Image(f"img{k}", [], {"system:time_start": k * 86400000, "SENSING_ORBIT_NUMBER": k}) for k in (1, 2)]
    fake = FakeEE(images=imgs)
    for im in imgs:
        im.calls = fake.calls
    monkeypatch.setattr(hz, "ee", fake)

    with pytest.warns(UserWarning, match="Cloud Score\\+") as record:
        hz.get_sentinel2_collection("roi", "2023-01-01", "2023-12-31", cloud="cs_plus", mask=("cloud", "snow"))
    assert len(record) == 1
    assert _ops(fake.calls, "linkCollection")
    assert [a[0] for _, a in _ops(fake.calls, "neq")] == [8, 9, 11, 8, 9, 11]

    fake_w = FakeEE()
    monkeypatch.setattr(hz, "ee", fake_w)
    with pytest.warns(UserWarning, match="snow or water"):
        hz.get_sentinel2_collection("roi", "2023-01-01", "2023-12-31", cloud="cs_plus", mask=("water",))
    assert [a[0] for _, a in _ops(fake_w.calls, "neq")] == [6]


def test_compute_indices_sentinel2_uses_1e4_scale_and_refuses_ndfi():
    calls = []
    img = Image("s2", calls)
    gm._compute_indices(img, ["NDVI", "nir"], sensor="sentinel2")

    assert _ops(calls, "multiply") == [("s2", (1e-4,))]
    assert _ops(calls, "add") == [("s2", (0.0,))]
    assert _ops(calls, "normalizedDifference") == [("s2", (["nir", "red"],))]
    assert ("s2", (["nir"],)) in _ops(calls, "select")

    with pytest.raises(ValueError, match="NDFI"):
        gm._compute_indices(Image("s2", []), ["NDFI"], sensor="sentinel2")


@pytest.mark.parametrize("sensor", ["landsat", "sentinel2", "hls"])
def test_radar_indices_are_a_clear_error_on_earth_engine(sensor):
    calls = []
    with pytest.raises(ValueError, match="radar index"):
        gm._compute_indices(Image("x", calls), ["RVI"], sensor=sensor)
    with pytest.raises(ValueError, match="radar index"):
        hz.check_sensor_options(sensor, indices=["NDVI", "vhvv"])
    with pytest.raises(ValueError, match="radar index"):
        gm.compute_stm(None, ["RVI"], sensor=sensor)
    assert not calls


def test_deduplicate_by_date_orbit(monkeypatch):
    calls = []
    t1 = 1704067200000  # 2024-01-01
    t2 = 1704499200000  # 2024-01-06
    imgs = [
        Image("g1", calls, {"system:time_start": t1, "SENSING_ORBIT_NUMBER": 24}),
        Image("g2", calls, {"system:time_start": t1, "SENSING_ORBIT_NUMBER": 24}),
        Image("g3", calls, {"system:time_start": t2, "SENSING_ORBIT_NUMBER": 24}),
    ]
    fake = FakeEE()
    fake.calls = calls
    monkeypatch.setattr(hz, "ee", fake)

    out = hz.deduplicate_by_date_orbit(Collection(imgs, calls))
    assert len(out.images) == 2
    assert [i.get("system:time_start") for i in out.images] == [t1, t2]
    # the granules of an overpass in order of time, the last one on top
    assert _ops(calls, "mosaic") == [("collection", ("g1", "g2")), ("collection", ("g3",))]


def test_band_names_are_valid_in_earth_engine():
    """Earth Engine refuses band names that start with an underscore ("Invalid band name")."""
    assert not hz._CLEAR_BAND.startswith("_")


def test_sentinel2_dense_dedup_and_file_naming(monkeypatch, tmp_path):
    t1 = 1704067200000  # 2024-01-01
    calls = []
    imgs = [
        Image("g1", calls, {"system:time_start": t1, "SENSING_ORBIT_NUMBER": 10}),
        Image("g2", calls, {"system:time_start": t1, "SENSING_ORBIT_NUMBER": 10}),
    ]
    fake = FakeEE(imgs)
    fake.calls = calls
    monkeypatch.setattr(hz, "ee", fake)
    monkeypatch.setattr(gm, "initialize_gee", lambda **k: None)
    monkeypatch.setattr(gm, "resolve_roi", lambda roi, sensor=None: "geom")

    downloaded = []
    monkeypatch.setattr(gm, "download_gee_image", lambda img, geom, fn, **kw: downloaded.append((fn, kw.get("scale"))))

    gm.download_gee_timeseries(
        "23KPQ", "2024-01-01", "2024-12-31", str(tmp_path),
        sensor="sentinel2", composite_type="dense", indices=["NDVI"],
    )

    assert downloaded == [(str(tmp_path / "sentinel2_dense_stack.tif"), 10)]
    csv_file = tmp_path / "sentinel2_dates.csv"
    assert csv_file.exists()
    lines = csv_file.read_text().strip().splitlines()
    assert len(lines) == 2  # header + 1 deduplicated date
    assert _ops(calls, "toBands") == [("collection", (1,))]


@pytest.mark.parametrize("composite_type", ["annual", "stm", "drive"])
def test_sentinel2_composites_use_each_overpass_once(monkeypatch, tmp_path, composite_type):
    """Where MGRS tiles overlap, the same acquisition is in the collection once per tile."""
    calls, t1 = [], 1704067200000
    imgs = [Image(n, calls, {"system:time_start": t1, "SENSING_ORBIT_NUMBER": 10}) for n in ("g1", "g2")]
    fake = FakeEE(imgs)
    fake.calls = calls
    monkeypatch.setattr(hz, "ee", fake)
    monkeypatch.setattr(gm, "initialize_gee", lambda **k: None)
    monkeypatch.setattr(gm, "resolve_roi", lambda roi, sensor=None: "geom")

    class Stop(Exception):
        pass

    seen = []

    def composite(col, *a, **k):
        seen.append(len(col.images))
        raise Stop

    monkeypatch.setattr(gm, "create_annual_medoid", composite)
    monkeypatch.setattr(gm, "compute_stm", composite)
    with pytest.raises(Stop):
        if composite_type == "drive":
            gm.download_gee_timeseries_drive("23KPQ", "2024-01-01", "2024-12-31", str(tmp_path), "t", sensor="sentinel2")
        else:
            gm.download_gee_timeseries("23KPQ", "2024-01-01", "2024-12-31", str(tmp_path), sensor="sentinel2",
                                       composite_type=composite_type)
    assert seen == [1]
    ops = [op for _, op, _, _ in calls]
    assert ops.count("mosaic") == 1 and ops.index("mosaic") < ops.index("updateMask")  # one granule's own mask


def test_sentinel2_granules_can_stay_apart(monkeypatch):
    imgs = [Image(n, [], {"system:time_start": 0, "SENSING_ORBIT_NUMBER": 10}) for n in ("g1", "g2")]
    monkeypatch.setattr(hz, "ee", FakeEE(imgs))
    assert len(hz.get_sentinel2_collection("roi", "2023-01-01", "2023-12-31").images) == 1
    assert len(hz.get_sentinel2_collection("roi", "2023-01-01", "2023-12-31", merge_granules=False).images) == 2


@pytest.mark.parametrize("roi, sensor, match", [
    ("217/076", "sentinel2", "WRS-2"),
    ("23KPQ", "landsat", "MGRS"),
    ("T23KPQ", "landsat", "MGRS"),
])
def test_roi_sensor_mismatch_refused_before_ee(monkeypatch, tmp_path, roi, sensor, match):
    def boom(*a, **k):
        raise AssertionError("Earth Engine was called")

    monkeypatch.setattr(gm, "initialize_gee", boom)
    with pytest.raises(ValueError, match=match):
        gm.download_gee_timeseries(roi, "2023-01-01", "2023-12-31", str(tmp_path), sensor=sensor)
    with pytest.raises(ValueError, match=match):
        roi_mod.resolve_roi(roi, sensor=sensor)


@pytest.mark.parametrize("kw, match", [
    (dict(sensor="modis"), "sensor must be"),
    (dict(sensor="sentinel2", harmonize="oli_to_etm"), "harmonize"),
    (dict(sensor="landsat", cloud="scl"), "cloud"),
    (dict(sensor="landsat", nir="B8A"), "nir"),
    (dict(sensor="sentinel2", cloud="qa60"), "cloud must be"),
    (dict(sensor="sentinel2", cs_band="bad"), "cs_band must be"),
    (dict(sensor="sentinel2", cs_threshold=1.5), "cs_threshold"),
    (dict(sensor="sentinel2", cs_threshold=True), "cs_threshold"),
    (dict(sensor="sentinel2", nir="B04"), "nir must be"),
    (dict(sensor="sentinel2", scale=0), "scale"),
    (dict(sensor="sentinel2", scale=True), "scale"),
    (dict(sensor="sentinel2", indices=["NDFI"]), "NDFI"),
])
def test_bad_sensor_options_refused_before_ee(monkeypatch, tmp_path, kw, match):
    def boom(*a, **k):
        raise AssertionError("Earth Engine was called")

    monkeypatch.setattr(gm, "initialize_gee", boom)
    roi = "23KPQ" if kw.get("sensor") == "sentinel2" else "217/076"
    with pytest.raises(ValueError, match=match):
        gm.download_gee_timeseries(roi, "2023-01-01", "2023-12-31", str(tmp_path), **kw)


def test_large_10m_emits_size_warning(monkeypatch, tmp_path):
    class Stop(Exception):
        pass

    monkeypatch.setattr(gm, "initialize_gee", lambda **k: (_ for _ in ()).throw(Stop()))
    with pytest.warns(UserWarning, match="10 m"):
        with pytest.raises(Stop):
            # 1x1 deg ~ 111 km x 111 km -> ~123M px * 6 bands * 4 bytes > 2.8 GB
            gm.download_gee_timeseries(
                [-48.0, -16.0, -47.0, -15.0], "2023-01-01", "2023-12-31", str(tmp_path),
                sensor="sentinel2",
            )


def test_gee_tiles_sentinel2_recipe_and_landsat_unchanged():
    import zeit
    from zeit._tiles._sources import check_recipe

    landsat = zeit.gee_tiles(["217/076"], start_year=2018, end_year=2020)
    lr = landsat.recipes["217_076"]
    assert "sensor" not in lr and "cloud" not in lr and "nir" not in lr
    check_recipe(lr)

    s2 = zeit.gee_tiles(
        ["23KPQ"], start_year=2020, end_year=2024,
        sensor="sentinel2", cloud="both", cs_band="cs", cs_threshold=0.7, nir="B8",
    )
    sr = s2.recipes["23KPQ"]
    assert sr["sensor"] == "sentinel2"
    assert sr["cloud"] == "both"
    assert sr["cs_band"] == "cs"
    assert sr["cs_threshold"] == 0.7
    assert sr["nir"] == "B8"
    check_recipe(sr)

    with pytest.raises(ValueError):
        check_recipe({**sr, "harmonize": "oli_to_etm", "fit": "rma"})
    with pytest.raises(ValueError):
        check_recipe({**lr, "cloud": "scl"})
