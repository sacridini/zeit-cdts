"""Sentinel-1 (sensor='sentinel1') in zeit.gee (Phase 33d) without an Earth Engine account."""
import csv
import warnings

import pytest

pytest.importorskip("ee")

import zeit.gee.harmonization as hz
import zeit.gee.main as gm


def _ms(text):
    from datetime import datetime, timezone
    return int(datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp() * 1000)


class Str:
    def __init__(self, value):
        self.value = value.value if isinstance(value, Str) else str(value)

    def split(self, sep):
        return List([Str(p) for p in self.value.split(sep)])

    def cat(self, other):
        return Str(self.value + Str(other).value)

    def toLowerCase(self):
        return Str(self.value.lower())

    def __str__(self):
        return self.value

    def __eq__(self, other):
        return self.value == str(other)

    def __hash__(self):
        return hash(self.value)


class List:
    def __init__(self, items):
        self.items = list(items.items if isinstance(items, List) else items)

    def get(self, i):
        return self.items[i]

    def getInfo(self):
        return [str(x) if isinstance(x, Str) else x for x in self.items]


class Image:
    def __init__(self, name, calls, props=None):
        self.name = name
        self.calls = calls
        self.props = dict(props or {})

    def _record(self, op, *args, **kw):
        self.calls.append((self.name, op, args, kw))
        return self

    def select(self, *args): return self._record("select", *args)
    def toFloat(self): return self._record("toFloat")
    def gt(self, *args): return self._record("gt", *args)
    def updateMask(self, *args): return self._record("updateMask", *args)
    def multiply(self, *args): return self._record("multiply", *args)
    def add(self, *args): return self._record("add", *args)
    def addBands(self, *args, **kw): return self._record("addBands", *args, **kw)
    def normalizedDifference(self, *args): return self._record("normalizedDifference", *args)
    def expression(self, *args, **kw): return self._record("expression", *args, **kw)
    def rename(self, *args): return self._record("rename", *args)
    def get(self, key): return self.props.get(key)

    def set(self, key, value):
        self.props[key] = value
        return self


class Collection:
    def __init__(self, images, calls):
        self.images = list(images)
        self.calls = calls

    def filterBounds(self, roi): return self

    def filterDate(self, a, b):
        self.calls.append(("collection", "filterDate", (a, b), {}))
        lo, hi = _ms(a), _ms(b)
        return Collection([i for i in self.images if lo <= i.get("system:time_start") < hi], self.calls)

    def filter(self, flt):
        op, key, value = flt
        self.calls.append(("collection", "filter", flt, {}))
        if op == "eq":
            keep = [i for i in self.images if i.get(key) == value]
        else:
            keep = [i for i in self.images if value in i.get(key)]
        return Collection(keep, self.calls)

    def map(self, fn):
        return Collection([fn(i) for i in self.images], self.calls)

    def sort(self, key):
        return Collection(sorted(self.images, key=lambda i: i.get(key)), self.calls)

    def distinct(self, key):
        seen = {}
        for i in self.images:
            seen.setdefault(str(i.get(key)), i)
        return Collection(seen.values(), self.calls)

    def aggregate_array(self, key):
        return List([i.get(key) for i in self.images])

    def size(self):
        return List([len(self.images)]).get_size()

    def mosaic(self):
        names = tuple(i.name for i in self.images)
        self.calls.append(("collection", "mosaic", names, {}))
        return Image("+".join(names), self.calls, {"system:index": self.images[0].get("system:index")})

    def mean(self):
        names = tuple(i.name for i in self.images)
        self.calls.append(("collection", "mean", names, {}))
        return Image("mean", self.calls)

    def toBands(self):
        return Image("dense_stack", self.calls)


class Size:
    def __init__(self, n):
        self.n = n

    def getInfo(self):
        return self.n


List.get_size = lambda self: Size(self.items[0])


class FakeEE:
    class Filter:
        @staticmethod
        def eq(key, value): return ("eq", key, value)

        @staticmethod
        def listContains(key, value): return ("contains", key, value)

        @staticmethod
        def equals(leftField, rightField): return (leftField, rightField)

    class Join:
        @staticmethod
        def saveAll(name, ordering, ascending):
            class _Join:
                def apply(self, primary, secondary, condition):
                    left, right = condition
                    for p in primary.images:
                        found = [i for i in secondary.images if i.get(right) == p.get(left)]
                        p.props[name] = List(sorted(found, key=lambda i: i.get(ordering), reverse=not ascending))
                    return primary

            return _Join()

    Image = Image  # named in annotations
    String = Str
    List = List

    def __init__(self, images):
        self.calls = []
        self.requested = []
        self.get_infos = 0
        for image in images:
            image.calls = self.calls
        outer = self

        class _IC:
            def __new__(_cls, name):
                if isinstance(name, Collection):
                    return name
                outer.requested.append(name)
                return Collection(images, outer.calls)

            @staticmethod
            def fromImages(lst):
                return Collection(lst.items, outer.calls)

        self.ImageCollection = _IC

    def Dictionary(self, mapping):
        outer = self

        class _Dict:
            def getInfo(self):
                outer.get_infos += 1
                return {k: v.getInfo() for k, v in mapping.items()}

        return _Dict()


def _s1(name, start, orbit=83, state="DESCENDING", take="048A5F", platform="S1A", **props):
    stamp = start.replace("-", "").replace(":", "")
    return Image(name, [], {
        "system:time_start": _ms(start),
        "system:index": f"{platform}_IW_GRDH_1SDV_{stamp}_{stamp}_038481_{take}_{name}",
        "instrumentMode": "IW",
        "transmitterReceiverPolarisation": ["VV", "VH"],
        "resolution_meters": 10,
        "relativeOrbitNumber_start": orbit,
        "orbitProperties_pass": state,
        **props,
    })


def _scenes():
    # Orbit 83: two passes, the first cut in two slices. Orbit 156: one pass.
    return [
        _s1("b", "2021-06-24T09:40:25", take="B"),
        _s1("a", "2021-06-24T09:40:00", take="B"),
        _s1("c", "2021-07-06T09:40:00", take="C"),
        _s1("d", "2021-06-28T22:00:00", orbit=156, state="ASCENDING", take="D"),
        _s1("ew", "2021-06-10T09:40:00", take="E", instrumentMode="EW"),
        _s1("vv_only", "2021-06-12T09:40:00", take="F", transmitterReceiverPolarisation=["VV"]),
        _s1("late", "2022-01-01T09:40:00", take="G"),
    ]


def _ops(calls, op):
    return [(n, args) for n, o, args, _ in calls if o == op]


@pytest.mark.parametrize("option", [
    {"mask": "none"}, {"mask": ("cloud",)}, {"harmonize": "oli_to_etm"}, {"cloud": "scl"}, {"nir": "B8"},
    {"buffer": 90}, {"noise": (3, 1)},
])
def test_optical_options_are_refused(option, monkeypatch, tmp_path):
    name = next(iter(option))
    with pytest.raises(ValueError, match=f"{name} is not supported for sensor='sentinel1'"):
        hz.check_sensor_options("sentinel1", **option)

    def forbidden(**kw):
        raise AssertionError("Earth Engine was contacted")

    monkeypatch.setattr(gm, "initialize_gee", forbidden)
    with pytest.raises(ValueError, match=name):
        gm.download_gee_timeseries("23KPQ", "2021-01-01", "2021-12-31", str(tmp_path), sensor="sentinel1",
                                   composite_type="dense", **option)


def test_options_defaults_and_validation():
    cfg = hz.check_sensor_options("Sentinel1", indices=["vv", "VH", "rvi", "VHVV"], relative_orbit="AUTO",
                                  orbit_state="Descending")
    assert (cfg["sensor"], cfg["scale"], cfg["relative_orbit"], cfg["orbit_state"]) == (
        "sentinel1", 10, "auto", "descending")
    assert hz.check_sensor_options("sentinel1", scale=30, relative_orbit=83)["scale"] == 30

    for bad in (["NDVI"], ["SR_B4"], ["angle"]):
        with pytest.raises(ValueError, match="sensor='sentinel1' is radar"):
            hz.check_sensor_options("sentinel1", indices=bad)
    for bad in (0, 176, True, 8.5, "first"):
        with pytest.raises(ValueError, match="relative_orbit must be"):
            hz.check_sensor_options("sentinel1", relative_orbit=bad)
    with pytest.raises(ValueError, match="orbit_state must be"):
        hz.check_sensor_options("sentinel1", orbit_state="down")

    for sensor in ("landsat", "sentinel2", "hls"):
        with pytest.raises(ValueError, match="only for sensor='sentinel1'"):
            hz.check_sensor_options(sensor, relative_orbit=83)
        with pytest.raises(ValueError, match="only for sensor='sentinel1'"):
            hz.check_sensor_options(sensor, orbit_state="ascending")
        with pytest.raises(ValueError, match="radar index.*sensor='sentinel1'"):
            hz.check_sensor_options(sensor, indices=["RVI"])
        assert "relative_orbit" not in hz.check_sensor_options(sensor)


def test_collection_filters_masks_and_joins_slices(monkeypatch):
    fake = FakeEE(_scenes())
    monkeypatch.setattr(hz, "ee", fake)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        col = hz.get_sensor_collection("roi", "2021-06-01", "2021-07-06", sensor="sentinel1")

    assert fake.requested == ["COPERNICUS/S1_GRD_FLOAT"]
    assert fake.get_infos == 1
    message = str(caught[0].message)
    assert "156 ascending: 1 passes" in message and "83 descending: 2 passes" in message
    # end_date is included
    assert ("collection", ("2021-06-01", "2021-07-07")) in _ops(fake.calls, "filterDate")
    filters = [args for _, args in _ops(fake.calls, "filter")]
    assert filters == [("eq", "instrumentMode", "IW"),
                       ("contains", "transmitterReceiverPolarisation", "VV"),
                       ("contains", "transmitterReceiverPolarisation", "VH"),
                       ("eq", "resolution_meters", 10)]
    # the slices of 24 June are one image, in time order, with the time of the first
    assert [i.name for i in col.images] == ["a+b", "d", "c"]
    assert col.images[0].get("system:time_start") == _ms("2021-06-24T09:40:00")
    assert [(i.get("relative_orbit"), str(i.get("orbit_state"))) for i in col.images] == [
        (83, "descending"), (156, "ascending"), (83, "descending")]
    assert ("a", (["VV", "VH"],)) in _ops(fake.calls, "select")
    assert ("a", (0,)) in _ops(fake.calls, "gt")
    assert _ops(fake.calls, "updateMask")


def test_collection_orbit_auto_number_and_state(monkeypatch, capsys):
    fake = FakeEE(_scenes())
    monkeypatch.setattr(hz, "ee", fake)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        col = hz.get_sentinel1_collection("roi", "2021-06-01", "2021-07-31", relative_orbit="auto")
    assert [i.name for i in col.images] == ["a+b", "c"]
    assert fake.get_infos == 1
    assert "orbit 83 descending (2 passes, 3 of 4 images kept)" in capsys.readouterr().out

    for kw, names in (({"relative_orbit": 156}, ["d"]), ({"orbit_state": "Descending"}, ["a+b", "c"])):
        fake = FakeEE(_scenes())
        monkeypatch.setattr(hz, "ee", fake)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            col = hz.get_sentinel1_collection("roi", "2021-06-01", "2021-07-31", **kw)
        assert [i.name for i in col.images] == names
    assert ("eq", "orbitProperties_pass", "DESCENDING") in [a for _, a in _ops(fake.calls, "filter")]

    fake = FakeEE(_scenes())
    monkeypatch.setattr(hz, "ee", fake)
    col = hz.get_sentinel1_collection("roi", "2021-06-01", "2021-07-31", relative_orbit=83, merge_slices=False)
    assert [i.name for i in col.images] == ["a", "b", "c"]


def test_auto_orbit_ties(monkeypatch):
    # passes, then images, then the lowest orbit number
    assert hz._pick_s1_orbit({(9, "a"): ["x", "y"], (5, "d"): ["z", "z", "z"]}) == (9, "a")
    assert hz._pick_s1_orbit({(9, "a"): ["x", "x"], (5, "d"): ["y"]}) == (9, "a")
    assert hz._pick_s1_orbit({(9, "a"): ["x"], (5, "d"): ["y"]}) == (5, "d")


def test_empty_collection_is_an_error(monkeypatch):
    monkeypatch.setattr(hz, "ee", FakeEE(_scenes()))
    with pytest.raises(ValueError, match="No Sentinel-1 IW VV\\+VH image.*relative orbit 1, ascending"):
        hz.get_sentinel1_collection("roi", "2021-06-01", "2021-07-31", relative_orbit=1, orbit_state="ascending")


def test_compute_indices_radar():
    calls = []
    gm._compute_indices(Image("s1", calls), ["vhvv", "RVI", "vv"], sensor="sentinel1")
    assert not _ops(calls, "multiply") and not _ops(calls, "add")
    assert [a[0] for _, a in _ops(calls, "expression")] == ["VH / VV", "4 * VH / (VV + VH)"]
    assert [a for _, a in _ops(calls, "rename")] == [("VHVV",), ("RVI",)]
    assert ("s1", (["VV"],)) in _ops(calls, "select")
    assert gm._band_names(None, sensor="sentinel1") == ["VV", "VH"]
    assert gm._band_names(["vh", "rvi"], sensor="sentinel1") == ["VH", "RVI"]

    with pytest.raises(ValueError, match="radar"):
        gm._compute_indices(Image("s1", []), ["NDVI"], sensor="sentinel1")
    with pytest.raises(ValueError, match="radar index"):
        gm._compute_indices(Image("l8", []), ["VHVV"])
    with pytest.raises(ValueError, match="radar"):
        gm.compute_stm(None, ["NDVI"], ["mean"], sensor="sentinel1")


def _patch_download(monkeypatch, scenes=None):
    fake = FakeEE(_scenes() if scenes is None else scenes)
    monkeypatch.setattr(hz, "ee", fake)
    monkeypatch.setattr(gm, "initialize_gee", lambda **k: None)
    monkeypatch.setattr(gm, "resolve_roi", lambda roi, sensor=None: "geom")

    def no_medoid(*a):
        raise AssertionError("radar is not composited by the medoid")

    monkeypatch.setattr(gm, "create_annual_medoid", no_medoid)
    downloaded = []
    monkeypatch.setattr(gm, "download_gee_image",
                        lambda img, geom, fn, **kw: downloaded.append((fn, img.name, kw["scale"])))
    return fake, downloaded


def test_annual_is_the_mean_and_an_empty_year_is_skipped(monkeypatch, tmp_path):
    fake, downloaded = _patch_download(monkeypatch)
    order = []
    monkeypatch.setattr(gm, "_compute_indices",
                        lambda img, indices, sensor: order.append((img.name, tuple(indices), sensor)) or img)
    with pytest.warns(UserWarning, match="No Sentinel-1 pass in 2020"):
        gm.download_gee_timeseries("23KPQ", "2020-01-01", "2021-12-31", str(tmp_path), sensor="sentinel1",
                                   relative_orbit="auto", indices=["RVI"])
    assert downloaded == [(str(tmp_path / "sentinel1_mean_2021.tif"), "mean", 10)]
    assert _ops(fake.calls, "mean") == [("collection", ("a+b", "c"))]
    assert order == [("mean", ("RVI",), "sentinel1")]  # the index of the mean, not the mean of the index


def test_dense_stack_and_orbit_csv(monkeypatch, tmp_path):
    _, downloaded = _patch_download(monkeypatch)
    with pytest.warns(UserWarning, match="mixes Sentinel-1 orbits"):
        gm.download_gee_timeseries("23KPQ", "2021-06-01", "2021-07-31", str(tmp_path), sensor="sentinel1",
                                   composite_type="dense")
    assert downloaded == [(str(tmp_path / "sentinel1_dense_stack.tif"), "dense_stack", 10)]
    with open(tmp_path / "sentinel1_dates.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["Date"] for r in rows] == ["2021-06-24", "2021-06-28", "2021-07-06"]
    assert [r["Orbit"] for r in rows] == ["83 descending", "156 ascending", "83 descending"]
    assert list(rows[0]) == ["Date", "Ordinal_Day", "Orbit"]


def test_stm_naming(monkeypatch, tmp_path):
    _, downloaded = _patch_download(monkeypatch)
    seen = []
    monkeypatch.setattr(gm, "compute_stm",
                        lambda col, indices, metrics, sensor: seen.append((len(col.images), sensor)) or Image("stm", []))
    gm.download_gee_timeseries("23KPQ", "2021-06-01", "2021-07-31", str(tmp_path), sensor="sentinel1",
                               composite_type="stm", indices=["RVI"], metrics=["mean"], relative_orbit=83)
    assert downloaded == [(str(tmp_path / "sentinel1_stm_2021.tif"), "stm", 10)]
    assert seen == [(2, "sentinel1")]


def test_drive_exports_the_annual_mean(monkeypatch, tmp_path):
    fake, _ = _patch_download(monkeypatch)

    class Geom:
        def bounds(self):
            return "box"

    class Task:
        id = "t"

    monkeypatch.setattr(gm, "resolve_roi", lambda roi, sensor=None: Geom())
    submitted = []
    monkeypatch.setattr(gm, "submit_drive_export",
                        lambda img, prefix, *a, **k: submitted.append((img.name, prefix, k["scale"])) or Task())
    monkeypatch.setattr(gm, "wait_and_download_task", lambda task, folder, prefix, out, **k: out)
    with pytest.warns(UserWarning, match="No Sentinel-1 pass in 2020"):
        out = gm.download_gee_timeseries_drive("23KPQ", "2020-01-01", "2021-12-31", str(tmp_path), "t1",
                                               sensor="sentinel1", relative_orbit=83)
    assert submitted == [("mean", "t1_2021", 10)]
    assert out == [str(tmp_path / "t1_2021.tif")]


def test_other_sensors_do_not_get_radar_arguments(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(gm, "initialize_gee", lambda **k: None)
    monkeypatch.setattr(gm, "resolve_roi", lambda roi, sensor=None: "geom")
    monkeypatch.setattr(gm, "get_sensor_collection", lambda *a, **k: seen.append(k))
    monkeypatch.setattr(gm, "create_annual_medoid", lambda col, year: Image("medoid", []))
    downloaded = []
    monkeypatch.setattr(gm, "download_gee_image", lambda img, geom, fn, **kw: downloaded.append(fn))
    gm.download_gee_timeseries("23KPQ", "2021-01-01", "2021-12-31", str(tmp_path), sensor="hls")
    assert "relative_orbit" not in seen[0] and "orbit_state" not in seen[0]
    assert downloaded == [str(tmp_path / "hls_medoid_2021.tif")]


def test_gee_tiles_refuses_sentinel1():
    import zeit

    with pytest.raises(ValueError, match="download_gee_timeseries"):
        zeit.gee_tiles(["23KPQ"], start_year=2020, end_year=2021, sensor="sentinel1")
