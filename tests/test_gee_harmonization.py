"""zeit.gee.harmonization without an Earth Engine account: stand-in images record each call."""
import pytest

pytest.importorskip("ee")

import zeit.gee.harmonization as hz


@pytest.fixture(autouse=True)
def _scenes_apart(monkeypatch):
    """The stand-ins here do not model the join of the overpasses, which test_gee_overpass.py tests."""
    monkeypatch.setattr(hz, "_one_per_overpass", lambda col, *a: col)


class Image:
    def __init__(self, name, calls):
        self.name, self.calls = name, calls

    def _record(self, op, *args):
        self.calls.append((self.name, op, args))
        return self

    def select(self, *args): return self._record("select", *args)
    def bitwiseAnd(self, *args): return self._record("bitwiseAnd", *args)
    def eq(self, *args): return self._record("eq", *args)
    def gt(self, *args): return self._record("gt", *args)
    def And(self, *args): return self._record("And", *args)
    def updateMask(self, *args): return self._record("updateMask", *args)
    def toFloat(self): return self._record("toFloat")
    def multiply(self, *args): return self._record("multiply", *args)
    def add(self, *args): return self._record("add", *args)
    def addBands(self, *args, **kw): return self._record("addBands", *args)


class Collection:
    def __init__(self, images):
        self.images = images

    def filterBounds(self, roi): return self
    def filterDate(self, a, b): return self
    def merge(self, other): return Collection(self.images + other.images)
    def map(self, fn): return Collection([fn(i) for i in self.images])
    def select(self, *args): return Collection([i.select(*args) for i in self.images])
    def sort(self, key): return self


class FakeEE:
    class Image:   # the type hints inside get_harmonized_collection, and the constants
        @staticmethod
        def constant(values): return ("constant", tuple(values))

    def __init__(self):
        self.calls = []

    def ImageCollection(self, name):
        return Collection([Image(name.split("/")[1], self.calls)])


def test_collection_is_not_adjusted_between_sensors(monkeypatch):
    fake = FakeEE()
    monkeypatch.setattr(hz, "ee", fake)
    col = hz.get_harmonized_collection("roi", "1985-01-01", "2025-12-31")
    assert sorted(i.name for i in col.images) == ["LC08", "LC09", "LE07", "LT05"]
    assert not [c for c in fake.calls if c[1] in ("multiply", "add", "addBands")]   # reflectance as it comes
    oli = [args for name, op, args in fake.calls if name == "LC08" and op == "select"]
    etm = [args for name, op, args in fake.calls if name == "LT05" and op == "select" and len(args) == 2]
    assert (["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"],) in oli
    assert etm == [(["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"],
                    ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"])]


def test_the_old_adjustment_warns(monkeypatch):
    monkeypatch.setattr(hz.ee, "Image", type("I", (), {"constant": staticmethod(lambda v: v)}))
    with pytest.warns(DeprecationWarning, match="2.0"):
        hz.harmonize_oli_to_etm(Image("LC08", []))


OLI_BANDS = ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]


def _collection(monkeypatch, **kw):
    fake = FakeEE()
    monkeypatch.setattr(hz, "ee", fake)
    monkeypatch.setattr(hz, "_one_per_overpass", lambda col, *a: col)   # as _scenes_apart: test_qa_convention too
    hz.get_harmonized_collection("roi", "1985-01-01", "2025-12-31", **kw)
    return fake.calls


def _ops(calls, name, op):
    return [args for n, o, args in calls if n == name and o == op]


def test_default_mask_is_the_convention_of_zeit(monkeypatch):
    # 3.13.0: cloud, shadow, cirrus and snow (not water), with fill and the clear bit; it was bits 3 and 4 only
    calls = _collection(monkeypatch)
    assert [a[0] for a in _ops(calls, "LC08", "bitwiseAnd")] == [1 | 0b1010 | 16 | 4 | 32, 64]
    assert not [c for c in calls if c[1] in ("multiply", "add", "addBands")]


def test_mask_none_removes_only_the_fill(monkeypatch):
    calls = _collection(monkeypatch, mask="none")
    for name in ("LC08", "LC09", "LE07", "LT05"):
        assert [a[0] for a in _ops(calls, name, "bitwiseAnd")] == [1]
        assert not _ops(calls, name, "gt")


@pytest.mark.parametrize("mask, bad, clear_bit", [
    (("cloud", "shadow", "cirrus"), 1 | 0b1010 | 16 | 4, True),
    (("cloud", "shadow", "snow"), 1 | 0b1010 | 16 | 32, True),
    (("water",), 1 | 128, False),
    ("snow", 1 | 32, False),
])
def test_explicit_mask_bits(monkeypatch, mask, bad, clear_bit):
    calls = _collection(monkeypatch, mask=mask)
    for name in ("LC08", "LC09", "LE07", "LT05"):
        ands = [a[0] for a in _ops(calls, name, "bitwiseAnd")]
        assert ands == ([bad, 64] if clear_bit else [bad])
        assert bool(_ops(calls, name, "gt")) == clear_bit


def test_bad_mask_name_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="Unknown mask"):
        _collection(monkeypatch, mask=("fog",))


def _lines(calls, name):
    mul = _ops(calls, name, "multiply")
    add = _ops(calls, name, "add")
    assert len(mul) == len(add) == 1
    return list(mul[0][0][1]), list(add[0][0][1])


@pytest.mark.parametrize("fit", ["rma", "ols"])
@pytest.mark.parametrize("direction, adjusted, untouched", [
    ("oli_to_etm", ("LC08", "LC09"), ("LE07", "LT05")),
    ("etm_to_oli", ("LE07", "LT05"), ("LC08", "LC09")),
])
def test_harmonize_reproduces_roy_in_reflectance(monkeypatch, direction, adjusted, untouched, fit):
    from zeit._bandpass import roy_2016_lines

    calls = _collection(monkeypatch, harmonize=direction, fit=fit)
    lines = roy_2016_lines(direction, fit)
    for name in untouched:
        assert not _ops(calls, name, "multiply") and not _ops(calls, name, "add")
    for name in adjusted:
        slopes, intercepts = _lines(calls, name)
        for dn in (7000.0, 12345.0, 30000.0):
            for k, role in enumerate(("blue", "green", "red", "nir", "swir1", "swir2")):
                s_r, i_r = lines[role]
                got = 2.75e-05 * (slopes[k] * dn + intercepts[k]) - 0.2
                want = s_r * (2.75e-05 * dn - 0.2) + i_r
                assert got == pytest.approx(want, abs=1e-9)
        assert _ops(calls, name, "toFloat")


def test_harmonize_keeps_the_masks_and_bands(monkeypatch):
    calls = _collection(monkeypatch, mask=("cloud",), harmonize="oli_to_etm")
    assert [a[0] for a in _ops(calls, "LC08", "bitwiseAnd")] == [1 | 0b1010, 64]
    assert _ops(calls, "LC08", "addBands")


@pytest.mark.parametrize("kw, text", [
    (dict(harmonize="roy"), "harmonize must be"),
    (dict(harmonize="oli_to_etm", fit="lsq"), "fit must be"),
    (dict(mask=("fog",)), "Unknown mask"),
])
def test_downloads_refuse_before_earth_engine(monkeypatch, tmp_path, kw, text):
    import zeit.gee.main as gm

    def boom(*a, **k):
        raise AssertionError("Earth Engine was called")

    for name in ("initialize_gee", "resolve_roi", "get_harmonized_collection"):
        monkeypatch.setattr(gm, name, boom)
    with pytest.raises(ValueError, match=text):
        gm.download_gee_timeseries("217/076", "2000-01-01", "2001-12-31", str(tmp_path), **kw)
    with pytest.raises(ValueError, match=text):
        gm.download_gee_timeseries_drive("217/076", "2000-01-01", "2001-12-31", str(tmp_path), "t", **kw)


def test_downloads_pass_the_options_on(monkeypatch, tmp_path):
    import zeit.gee.main as gm

    seen = {}

    class Stop(Exception):
        pass

    def fake_collection(geom, a, b, **kw):
        seen.update(kw)
        raise Stop

    monkeypatch.setattr(gm, "initialize_gee", lambda **k: None)
    monkeypatch.setattr(gm, "resolve_roi", lambda roi: "geom")
    monkeypatch.setattr(gm, "get_harmonized_collection", fake_collection)
    with pytest.raises(Stop):
        gm.download_gee_timeseries("217/076", "2000-01-01", "2001-12-31", str(tmp_path),
                                  mask=("snow", "cloud"), harmonize="etm_to_oli", fit="ols")
    assert seen == dict(mask=("cloud", "snow"), harmonize="etm_to_oli", fit="ols")


def test_gee_tiles_recipe_carries_the_options():
    import zeit
    from zeit._tiles._sources import check_recipe

    plain = zeit.gee_tiles(["217/076"], start_year=1990, end_year=2000)
    assert "mask" not in plain.recipes["217_076"] and "harmonize" not in plain.recipes["217_076"]
    full = zeit.gee_tiles(["217/076"], start_year=1990, end_year=2000, mask=("snow", "cloud"),
                          harmonize="oli_to_etm", fit="ols")
    recipe = full.recipes["217_076"]
    assert recipe["mask"] == ["cloud", "snow"] and (recipe["harmonize"], recipe["fit"]) == ("oli_to_etm", "ols")
    check_recipe(recipe)
    with pytest.raises(ValueError):
        zeit.gee_tiles(["217/076"], start_year=1990, end_year=2000, harmonize="x")
    with pytest.raises(ValueError):
        check_recipe({**recipe, "fit": "x"})
