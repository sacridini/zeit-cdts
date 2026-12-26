"""Tests for Phases 28c (buffer= on GEE server) and 28d (noise= local screening on GEE dense stacks)."""
import os
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

pytest.importorskip("ee")

import zeit
import zeit.gee.harmonization as hz
import zeit.gee.main as gm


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
    def bitwiseAnd(self, *args): return self._record("bitwiseAnd", *args)
    def eq(self, *args): return self._record("eq", *args)
    def neq(self, *args): return self._record("neq", *args)
    def gt(self, *args): return self._record("gt", *args)
    def gte(self, *args): return self._record("gte", *args)
    def lte(self, *args): return self._record("lte", *args)
    def And(self, *args): return self._record("And", *args)
    def Or(self, *args): return self._record("Or", *args)
    def Not(self): return self._record("Not")
    def focalMax(self, *args, **kw): return self._record("focalMax", *args, **kw)
    def updateMask(self, *args): return self._record("updateMask", *args)
    def unmask(self, *args): return self._record("unmask", *args)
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
    def merge(self, other): return Collection(self.images + other.images, self.calls)
    def linkCollection(self, other, bands):
        self.calls.append(("collection", "linkCollection", (other.name, tuple(bands)), {}))
        return self
    def map(self, fn): return Collection([fn(i) for i in self.images], self.calls)
    def select(self, *args): return Collection([i.select(*args) for i in self.images], self.calls)
    def sort(self, key): return self
    def aggregate_array(self, key): return FakeList([i.get(key) for i in self.images])
    def toBands(self):
        self.calls.append(("collection", "toBands", (len(self.images),), {}))
        return Image("dense_stack", self.calls)


class FakeList:
    def __init__(self, items):
        self.items = list(items)

    def getInfo(self):
        return list(self.items)


class FakeEE:
    class Image:
        @staticmethod
        def constant(values):
            return ("constant", tuple(values))

    def __init__(self, images=None):
        self.calls = []
        self.collections_requested = []
        self._images = images

        class _IC:
            def __new__(_cls, name):
                self.collections_requested.append(name)
                if self._images is not None:
                    imgs = [Image(i.name, self.calls, i.props) for i in self._images]
                else:
                    imgs = [Image(name.split("/")[1], self.calls)]
                col = Collection(imgs, self.calls)
                col.name = name
                return col

        self.ImageCollection = _IC


def _ops(calls, op):
    return [(n, args, kw) for n, o, args, kw in calls if o == op]


# ---------------------------------------------------------------------------- 28c buffer=

def test_buffer_none_and_zero_emit_no_focal_max(monkeypatch):
    for buf in (None, 0):
        fake = FakeEE()
        monkeypatch.setattr(hz, "ee", fake)
        hz.get_harmonized_collection("roi", "2020-01-01", "2020-12-31", buffer=buf)
        assert not _ops(fake.calls, "focalMax")

        fake2 = FakeEE()
        monkeypatch.setattr(hz, "ee", fake2)
        hz.get_sentinel2_collection("roi", "2020-01-01", "2020-12-31", cloud="both", buffer=buf, merge_granules=False)
        assert not _ops(fake2.calls, "focalMax")

        fake3 = FakeEE()
        monkeypatch.setattr(hz, "ee", fake3)
        hz.get_hls_collection("roi", "2020-01-01", "2020-12-31", buffer=buf)
        assert not _ops(fake3.calls, "focalMax")


def test_landsat_buffer_uses_core_cloud_bit_not_dilated():
    calls = []
    img = Image("LC08", calls)
    # cloud (core bit 3 = 8, NOT bit 1 = 2) at 90 m / 30 m = 3 px, shadow (16) at 60 m / 30 m = 2 px
    hz.apply_cloud_mask(img, mask=("cloud", "shadow"), buffer={"cloud": 90, "shadow": 60}, scale=30)

    focal = _ops(calls, "focalMax")
    assert len(focal) == 2
    assert focal[0][2] == dict(radius=3, kernelType="circle", units="pixels")
    assert focal[1][2] == dict(radius=2, kernelType="circle", units="pixels")

    # Core bit masks: base cloud+shadow+fill = 1|2|8|16 = 27, clear bit = 64,
    # then cloud core = (1, 8), shadow core = (1, 16)
    bit_args = [args[0] for _, args, _ in _ops(calls, "bitwiseAnd")]
    assert bit_args == [1 | 0b1010 | 16, 64, 1, 8, 1, 16]


def test_hls_buffer_uses_core_cloud_bit_not_adjacent():
    calls = []
    img = Image("HLS", calls)
    # cloud (core bit 1 = 2, NOT bit 2 = 4) at 150 m / 30 m = 5 px
    hz.apply_hls_mask(img, mask=("cloud",), buffer={"cloud": 150}, scale=30)

    focal = _ops(calls, "focalMax")
    assert len(focal) == 1
    assert focal[0][2] == dict(radius=5, kernelType="circle", units="pixels")

    # Base mask checks bits 1|2 = 6; core dilation checks only bit 1 = 2
    bit_args = [args[0] for _, args, _ in _ops(calls, "bitwiseAnd")]
    assert bit_args == [0b110, 1 << 1]


def test_sentinel2_buffer_scl_cs_plus_and_both():
    # SCL per-class
    calls_scl = []
    hz.apply_sentinel2_mask(
        Image("S2", calls_scl), cloud="scl", mask=("cloud", "shadow"),
        buffer={"cloud": 100, "shadow": 30}, scale=10,
    )
    focal_scl = _ops(calls_scl, "focalMax")
    assert [kw for _, _, kw in focal_scl] == [
        dict(radius=10, kernelType="circle", units="pixels"),
        dict(radius=3, kernelType="circle", units="pixels"),
    ]

    # Cloud Score+ sky buffer uses max radius on cs_clear.Not()
    calls_cs = []
    hz.apply_sentinel2_mask(
        Image("S2", calls_cs), cloud="cs_plus",
        buffer={"cloud": 50, "shadow": 120}, scale=10,
    )
    assert _ops(calls_cs, "Not")
    focal_cs = _ops(calls_cs, "focalMax")
    assert len(focal_cs) == 1
    assert focal_cs[0][2] == dict(radius=12, kernelType="circle", units="pixels")

    # both: CS+ sky buffer + SCL per-class buffers
    calls_both = []
    hz.apply_sentinel2_mask(
        Image("S2", calls_both), cloud="both", mask=("cloud", "snow"),
        buffer={"cloud": 40, "snow": 20}, scale=10,
    )
    assert _ops(calls_both, "Not")
    focal_both = _ops(calls_both, "focalMax")
    assert [kw["radius"] for _, _, kw in focal_both] == [4, 4, 2]


def test_sentinel2_cs_plus_snow_water_buffer_dict_upgrades_to_both(monkeypatch):
    fake = FakeEE()
    monkeypatch.setattr(hz, "ee", fake)

    with pytest.warns(UserWarning, match="Cloud Score\\+") as caught:
        hz.get_sentinel2_collection("roi", "2023-01-01", "2023-12-31", cloud="cs_plus", buffer={"snow": 30},
                                    merge_granules=False)
    assert len(caught) == 1
    assert _ops(fake.calls, "linkCollection")
    focal = _ops(fake.calls, "focalMax")
    assert len(focal) == 1
    assert focal[0][2] == dict(radius=3, kernelType="circle", units="pixels")
    # SCL snow code 11 is checked
    assert any(args == (11,) for _, args, _ in _ops(fake.calls, "eq"))


def test_gee_tiles_buffer_recipe_round_trip():
    from zeit._tiles._sources import check_recipe

    plain = zeit.gee_tiles(["217/076"], start_year=2018, end_year=2020)
    lr = plain.recipes["217_076"]
    assert "buffer" not in lr
    check_recipe(lr)

    zero = zeit.gee_tiles(["217/076"], start_year=2018, end_year=2020, buffer=0)
    assert "buffer" not in zero.recipes["217_076"]

    buf = zeit.gee_tiles(["217/076"], start_year=2018, end_year=2020, buffer={"cloud": 90, "shadow": 60})
    br = buf.recipes["217_076"]
    assert br["buffer"] == {"cloud": 90.0, "shadow": 60.0}
    check_recipe(br)

    with pytest.raises(ValueError, match="buffer"):
        zeit.gee_tiles(["217/076"], start_year=2018, end_year=2020, buffer=-10)
    with pytest.raises(ValueError, match="mask"):
        check_recipe({**br, "mask": ["shadow"], "buffer": {"cloud": 90}})


# ---------------------------------------------------------------------------- 28d noise=

@pytest.mark.parametrize("bad_noise", [
    (3,),
    (3, 1, 2),
    (-1, 1),
    (3, float("nan")),
    (True, 1),
    "3,1",
])
def test_noise_invalid_refused_before_ee(monkeypatch, tmp_path, bad_noise):
    def boom(*a, **k):
        raise AssertionError("Earth Engine was called")

    monkeypatch.setattr(gm, "initialize_gee", boom)
    with pytest.raises(ValueError, match="noise"):
        gm.download_gee_timeseries("217/076", "2020-01-01", "2020-12-31", str(tmp_path),
                                   composite_type="dense", noise=bad_noise)


@pytest.mark.parametrize("ctype", ["annual", "stm"])
def test_noise_rejected_on_non_dense_before_ee(monkeypatch, tmp_path, ctype):
    def boom(*a, **k):
        raise AssertionError("Earth Engine was called")

    monkeypatch.setattr(gm, "initialize_gee", boom)
    with pytest.raises(ValueError, match="composite_type='dense'"):
        gm.download_gee_timeseries("217/076", "2020-01-01", "2020-12-31", str(tmp_path),
                                   composite_type=ctype, noise=(3, 1))


def _write_synthetic_dense_tif(path, dates, band_names, data, nodata=np.nan):
    """data shape: (n_dates, n_bands, H, W)"""
    n_t, n_b, h, w = data.shape
    profile = dict(
        driver="GTiff",
        height=h,
        width=w,
        count=n_t * n_b,
        dtype=str(data.dtype),
        crs="EPSG:4326",
        transform=from_origin(-48.0, -15.0, 0.001, 0.001),
        nodata=nodata,
    )
    with rasterio.open(path, "w", **profile) as dst:
        for t in range(n_t):
            for b in range(n_b):
                idx = t * n_b + b + 1
                dst.write(data[t, b], idx)
                dst.set_band_description(idx, f"{dates[t]}_{band_names[b]}")


@pytest.mark.parametrize("sensor, scale_offset", [
    ("landsat", (2.75e-5, -0.2)),
    ("sentinel2", (1e-4, 0.0)),
    ("hls", (1.0, 0.0)),
])
def test_filter_dense_stack_noise_parity_restore_drop_and_nodata(tmp_path, sensor, scale_offset):
    s, o = scale_offset
    dates = pd.date_range("2022-01-01", periods=20, freq="16D").strftime("%Y-%m-%d").tolist()
    h, w = 1, 3
    # Reflectance series with small variation so RMS noise > 0 (avoids degenerate zero-noise edge).
    base_refl = np.array(
        [0.050, 0.051, 0.049, 0.050, 0.051, 0.049, 0.050, 0.051, 0.049, 0.050] * 2,
        dtype=np.float32,
    )

    # Pixel 0: unmasked spike at t=10 (should be DROPPED with above=3.0)
    # Pixel 1: QA-masked coherent observation at t=10 (should be RESTORED with below=1.0)
    # Pixel 2: nodata (NaN) at t=10 with clear=0 (must NEVER be restored)
    refl_blue = np.repeat(base_refl[:, None], 3, axis=1).reshape(20, h, w)
    refl_blue[10, 0, 0] = 0.45
    refl_blue[10, 0, 2] = np.nan

    clear = np.ones((20, h, w), dtype=np.float32)
    clear[10, 0, 1] = 0.0
    clear[10, 0, 2] = 0.0

    raw_blue = np.where(np.isfinite(refl_blue), (refl_blue - o) / s, np.nan).astype(np.float32)
    ndvi = np.full((20, h, w), 0.75, dtype=np.float32)

    # Order: [NDVI, blue, zeit_clear] (simulating auto-added blue + zeit_clear)
    blue_band = gm._GEE_BANDS[sensor]["blue"]
    per_date = ["NDVI", blue_band, hz._CLEAR_BAND]
    keep_bands = ["NDVI"]
    stack = np.stack([ndvi, raw_blue, clear], axis=1)

    raw_path = str(tmp_path / f"{sensor}_raw.tif")
    out_path = str(tmp_path / f"{sensor}_out.tif")
    _write_synthetic_dense_tif(raw_path, dates, per_date, stack, nodata=np.nan)

    n_removed, n_restored = gm._filter_dense_stack_noise(
        raw_path, out_path, dates, per_date, blue_band, keep_bands, scale_offset, (3.0, 1.0)
    )

    # Compare bit-for-bit against zeit.screen_noise
    refl_for_ref = np.where(np.isfinite(raw_blue), raw_blue.astype(np.float64) * s + o, np.nan)
    valid_ref = (clear > 0.5) & np.isfinite(raw_blue)
    expected = zeit.screen_noise(refl_for_ref, valid_ref, above=3.0, below=1.0, scale=10000.0,
                                 dates=dates, arithmetic="force")
    assert n_removed == expected.attrs["removed"]
    assert n_restored == expected.attrs["restored"]
    assert n_removed >= 1
    assert n_restored >= 1

    with rasterio.open(out_path) as src:
        assert src.count == len(dates)  # blue and zeit_clear dropped
        out = src.read()  # (10, 1, 3)
        tags = src.tags()
        assert tags["ZEIT_NOISE"] == "above=3,below=1"
        assert int(tags["ZEIT_NOISE_REMOVED"]) == n_removed
        assert int(tags["ZEIT_NOISE_RESTORED"]) == n_restored
        got_valid = np.isfinite(out)
        np.testing.assert_array_equal(got_valid, expected.values)
        # Pixel 0 spike dropped, Pixel 1 coherent restored, Pixel 2 NaN stays NaN
        assert np.isnan(out[10, 0, 0])
        assert out[10, 0, 1] == pytest.approx(0.75)
        assert np.isnan(out[10, 0, 2])


def test_download_gee_timeseries_dense_noise_end_to_end(monkeypatch, tmp_path):
    dates = pd.date_range("2023-01-01", periods=20, freq="16D")
    timestamps = [int(d.replace(tzinfo=timezone.utc).timestamp() * 1000) for d in dates]
    calls = []
    imgs = [Image(f"img_{i}", calls, {"system:time_start": ts}) for i, ts in enumerate(timestamps)]
    seen_kw = {}

    def fake_collection(geom, a, b, **kw):
        seen_kw.update(kw)
        return Collection(imgs, calls)

    base_refl = np.array(
        [0.050, 0.051, 0.049, 0.050, 0.051, 0.049, 0.050, 0.051, 0.049, 0.050] * 2,
        dtype=np.float32,
    )
    refl_blue = np.repeat(base_refl[:, None], 2, axis=1).reshape(20, 1, 2)
    refl_blue[10, 0, 0] = 0.50  # unmasked spike
    clear = np.ones((20, 1, 2), dtype=np.float32)
    clear[10, 0, 1] = 0.0  # coherent masked obs
    raw_blue = ((refl_blue + 0.2) / 2.75e-5).astype(np.float32)
    ndvi = np.full((20, 1, 2), 0.65, dtype=np.float32)
    stack = np.stack([ndvi, raw_blue, clear], axis=1)

    def fake_download(image, geom, filename, **kw):
        date_strs = [d.strftime("%Y-%m-%d") for d in dates]
        _write_synthetic_dense_tif(filename, date_strs, ["NDVI", "SR_B2", hz._CLEAR_BAND], stack, nodata=-np.inf)

    monkeypatch.setattr(gm, "initialize_gee", lambda **k: None)
    monkeypatch.setattr(gm, "resolve_roi", lambda roi: "geom")
    monkeypatch.setattr(gm, "get_harmonized_collection", fake_collection)
    monkeypatch.setattr(gm, "download_gee_image", fake_download)

    gm.download_gee_timeseries(
        "217/076", "2023-01-01", "2023-12-31", str(tmp_path),
        composite_type="dense", indices=["NDVI"], noise=(3, 1),
    )

    assert seen_kw.get("keep_clear_band") is True
    out_tif = tmp_path / "landsat_dense_stack.tif"
    raw_tif = tmp_path / "landsat_dense_stack.tif.unfiltered.tif"
    assert out_tif.exists()
    assert not raw_tif.exists()  # cleaned up in finally

    with rasterio.open(out_tif) as src:
        assert src.count == 20  # only NDVI kept
        out = src.read()
        assert np.isnan(out[10, 0, 0])  # spike dropped
        assert out[10, 0, 1] == pytest.approx(0.65)  # coherent restored
        assert src.tags()["ZEIT_NOISE"] == "above=3,below=1"
