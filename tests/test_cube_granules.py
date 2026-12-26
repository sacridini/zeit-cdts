"""Cubes count each overpass once: the latest processing of a Sentinel-2 scene, and one date for the overlapping images of an
overpass (Sentinel-2 granules, Landsat rows, HLS tiles)."""
import json
from types import SimpleNamespace

import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import zeit.cube as cube_mod
from zeit.cube import _latest_processing, _merge_granules, _overpasses, build_spectral_temporal_metrics, build_time_series

BBOX = [13.5, 52.7, 13.6, 52.8]


def item(name, tile="33UUU", start="20230728T100556", baseline="05.09", made="2023-07-28", take="GS2B_20230728T100559_033385", **p):
    props = {"platform": "Sentinel-2B", "s2:mgrs_tile": tile, "datetime": "2023-07-28T10:05:59Z",
             "s2:datastrip_id": f"S2B_OPER_MSI_L2A_DS_2BPS_{made.replace('-', '')}T1_S{start}_N{baseline}",
             "s2:processing_baseline": baseline, "s2:generation_time": made, "s2:datatake_id": f"{take}_N{baseline}", **p}
    return SimpleNamespace(id=name, assets={}, properties=props)


def names(items):
    return [i.id for i in items]


def test_only_the_latest_processing_stays():
    old, new = item("old"), item("new", baseline="05.10", made="2024-10-12")
    again = item("again", baseline="05.10", made="2024-11-10")
    other = item("tile", tile="32UQD")
    assert names(_latest_processing([new, old, other, again])) == ["tile", "again"]


def test_an_overpass_in_two_products_of_a_tile_keeps_both():
    a, b = item("a"), item("b", start="20230728T101606")
    assert names(_latest_processing([a, b])) == ["a", "b"]


def test_items_that_do_not_say_are_kept():
    plain = [SimpleNamespace(id=n, assets={}, properties={"platform": "landsat-8"}) for n in "ab"]
    assert names(_latest_processing(plain)) == ["a", "b"]


def make_cube(values, ids, times, dtype, **coords):
    data = np.array(values, dtype=dtype)[:, None, None, :]
    return xr.DataArray(da.from_array(data, chunks=(1, 1, 1, 2)), dims=("time", "band", "y", "x"),
                        coords={"time": pd.to_datetime(times), "id": ("time", ids), "band": ["B04"], **coords})


@pytest.mark.parametrize("dtype, empty", [("float32", np.nan), ("uint16", 0)])
def test_the_granules_of_an_overpass_become_one_date(dtype, empty):
    items = [item("a"), item("b", tile="32UQD"), item("c", take="GS2A_20230730T101559_042300")]
    cube = make_cube([[1, 2, empty, empty], [empty, 5, 6, empty], [7, 8, 9, 9]], ["a", "b", "c"],
                     ["2023-07-28T10:05", "2023-07-28T10:06", "2023-07-30T10:16"], dtype)
    out = _merge_granules(cube, items)
    np.testing.assert_array_equal(out.values[:, 0, 0], np.array([[1, 5, 6, empty], [7, 8, 9, 9]], dtype=dtype))
    assert out.dtype == dtype and list(out.granules.values) == ["a,b", "c"] and list(out.id.values) == ["a", "c"]
    assert out.data.chunks[1:] == cube.data.chunks[1:]  # still lazy, band by band


def test_digital_numbers_of_other_offsets_are_not_joined():
    items = [item("a"), item("b", tile="32UQD")]
    coords = dict(scale=(("time", "band"), [[1e-4], [1e-4]]), offset=(("time", "band"), [[0.0], [-0.1]]))
    cube = make_cube([[1, 0], [2, 2]], ["a", "b"], ["2023-07-28", "2023-07-28"], "uint16", **coords)
    assert _merge_granules(cube, items).sizes["time"] == 2
    coords["offset"] = (("time", "band"), [[-0.1], [-0.1]])
    cube = make_cube([[1, 0], [2, 2]], ["a", "b"], ["2023-07-28", "2023-07-28"], "uint16", **coords)
    assert _merge_granules(cube, items).sizes["time"] == 1


@pytest.fixture
def catalog(monkeypatch):
    items = [item("a-old"), item("a", baseline="05.10", made="2024-10-12"), item("b", tile="32UQD", baseline="05.10"),
             item("c", take="GS2A_20230730T101559_042300", start="20230730T101600")]
    red = {"a-old": 3000, "a": 2000, "b": 2000, "c": 4000}

    def stack(its, assets, dtype, **k):
        data = np.array([[[[{"B04": red[i.id], "B08": 6000, "SCL": 4}[b]]] for b in assets] for i in its], dtype=dtype)
        return xr.DataArray(da.from_array(data, chunks=(1, 1, 1, 1)), dims=("time", "band", "y", "x"),
                            coords={"time": pd.to_datetime([i.properties["s2:datatake_id"][5:13] for i in its]), "band": list(assets),
                                    "id": ("time", [i.id for i in its]), "y": [0.0], "x": [0.0]})

    search = SimpleNamespace(search=lambda **k: SimpleNamespace(item_collection=lambda: list(items)))
    monkeypatch.setattr(cube_mod.Client, "open", staticmethod(lambda url: search))
    monkeypatch.setattr(cube_mod.stackstac, "stack", stack)


def test_build_time_series(catalog):
    kw = dict(collection="sentinel-2-l2a", source="https://example.org", bands=["B04", "SCL"], bbox=BBOX, apply_cloud_mask=False)
    cube = build_time_series(**kw)
    np.testing.assert_allclose(cube.sel(band="B04").values.ravel(), [0.1, 0.3], atol=1e-6)
    assert list(cube.granules.values) == ["a,b", "c"]
    assert build_time_series(merge_granules=False, **kw).sizes["time"] == 4


def test_the_annual_metrics_count_overpasses(catalog):
    kw = dict(collection="sentinel-2-l2a", source="https://example.org", bbox=BBOX, start_year=2023, end_year=2023,
              indices=["B04"], metrics=["count", "mean"], apply_cloud_mask=False)
    out = build_spectral_temporal_metrics(**kw)
    np.testing.assert_allclose(out.values.ravel(), [2, 0.2], atol=1e-6)
    assert json.loads(out.attrs["scenes"])["2023"] == ["a", "b", "c"]
    assert build_spectral_temporal_metrics(merge_granules=False, **kw).values.ravel()[0] == 4


def landsat(name, time, path="193", row="022", platform="landsat-8", **p):
    props = {"datetime": f"{time}Z", "landsat:wrs_path": path, "landsat:wrs_row": row, "platform": platform, **p}
    return SimpleNamespace(id=name, assets={}, properties=props)


def hls(tile, time, product="S30", token="20230605T101601", platform=None):
    props = {"datetime": f"{time}Z"}
    if platform:
        props["platform"] = platform
    return SimpleNamespace(id=f"HLS.{product}.T{tile}.{token.replace('20230605', '2023156')}.v2.0", assets={},
                           properties=props)


def groups(items):
    """The ids of the items, by the overpass they are part of."""
    keys, out = _overpasses(items), {}
    for i in items:
        out.setdefault(keys.get(i.id, i.id), []).append(i.id)
    return sorted(out.values())


def test_neighbouring_rows_of_a_landsat_pass_are_one_overpass():
    items = [landsat("a", "2023-06-03T10:00:00"), landsat("b", "2023-06-03T10:00:24", row="023"),
             landsat("c", "2023-06-03T10:00:48", row="024"),
             landsat("other-path", "2023-06-03T10:00:10", path="194"),
             landsat("l9", "2023-06-03T10:00:10", platform="landsat-9"),
             landsat("l9-later", "2023-06-03T10:50:00", platform="landsat-9"),
             landsat("next-orbit", "2023-06-03T11:39:00")]
    assert groups(items) == [["a", "b", "c"], ["l9"], ["l9-later"], ["next-orbit"], ["other-path"]]


def test_a_pass_over_midnight_utc_is_one_overpass():
    items = [landsat("a", "2023-06-03T23:59:50", path="090"), landsat("b", "2023-06-04T00:00:14", path="090", row="080")]
    assert groups(items) == [["a", "b"]]


def test_landsat_without_wrs_or_platform_is_known_by_its_id():
    plain = [SimpleNamespace(id=f"LC08_L2SP_19302{r}_20230603", assets={}, properties={"datetime": "2023-06-03T10:00:00Z"})
             for r in (2, 3)]
    unknown = [SimpleNamespace(id=n, assets={}, properties={"datetime": "2023-06-03T10:00:00Z"}) for n in "xy"]
    timeless = SimpleNamespace(id="z", assets={}, properties={"platform": "landsat-8", "landsat:wrs_path": "193"})
    assert groups(plain + unknown + [timeless]) == [[plain[0].id, plain[1].id], ["x"], ["y"], ["z"]]


def test_hls_tiles_of_an_overpass():
    a, b = hls("33UUV", "2023-06-05T10:16:30"), hls("32UQD", "2023-06-05T10:17:10")
    later = hls("33UUV", "2023-06-05T10:16:30", token="20230605T111601")
    assert len(groups([a, b, later])) == 2
    assert _overpasses([a, b, later])[a.id] == _overpasses([a, b, later])[b.id]
    for platform in (None, "landsat-8"):
        c = hls("33UUV", "2023-06-05T10:07:00", "L30", platform=platform)
        d = hls("32UQD", "2023-06-05T10:07:24", "L30", platform=platform)
        far = hls("33UUV", "2023-06-05T11:46:00", "L30", token="20230605T114600", platform=platform)
        s30 = hls("33UUV", "2023-06-05T10:07:00")
        keys = _overpasses([c, d, far, s30])
        assert keys[c.id] == keys[d.id] and len({keys[c.id], keys[far.id], keys[s30.id]}) == 3


@pytest.mark.parametrize("dtype, empty", [("float32", np.nan), ("uint16", 0)])
def test_the_fill_of_the_qa_bands_does_not_cover_the_scene_below(dtype, empty):
    # pixel 0: the fill value of the QA on top; pixel 1: NaN / 0; pixel 2: a valid QA on top
    for band, fill, valid in (("qa_pixel", 1, 21824), ("QA_PIXEL", 1, 64)):
        items = [landsat("a", "2023-06-03T10:00:00"), landsat("b", "2023-06-03T10:00:24", row="023")]
        cube = make_cube([[2, 2, 2], [fill, empty, valid]], ["a", "b"], ["2023-06-03T10:00", "2023-06-03T10:01"], dtype)
        cube = cube.assign_coords(band=[band]).chunk({"x": 2})
        out = _merge_granules(cube, items)
        np.testing.assert_array_equal(out.values[0, 0, 0], [2, 2, valid])
        assert out.data.chunks[1:] == cube.data.chunks[1:]


@pytest.mark.parametrize("dtype, empty", [("float32", np.nan), ("uint16", 0)])
def test_the_fill_of_fmask(dtype, empty):
    items = [hls("33UUV", "2023-06-05T10:16:30"), hls("32UQD", "2023-06-05T10:17:10")]
    # bottom scene then top scene, bands (B04, Fmask). pixel 0: Fmask 255 on top; 1: nothing on top; 2: a clear (0)
    # Fmask on top, which stays; 3: nothing on top, Fmask read as 0
    data = np.array([[[1, 1, 1, 1], [2, 2, 2, 2]],
                     [[empty, empty, 5, empty], [255, empty, 0, empty]]], dtype=dtype)[:, :, None, :]
    cube = xr.DataArray(da.from_array(data, chunks=(1, 1, 1, 2)), dims=("time", "band", "y", "x"),
                        coords={"time": pd.to_datetime(["2023-06-05T10:16", "2023-06-05T10:17"]),
                                "id": ("time", [i.id for i in items]), "band": ["B04", "Fmask"]})
    out = _merge_granules(cube, items)
    np.testing.assert_array_equal(out.values[0, :, 0], np.array([[1, 1, 5, 1], [2, 2, 0, 2]], dtype=dtype))
    assert out.data.chunks[1:] == cube.data.chunks[1:]


def test_a_cube_of_fmask_alone_in_integers():
    items = [hls("33UUV", "2023-06-05T10:16:30"), hls("32UQD", "2023-06-05T10:17:10")]
    cube = make_cube([[64, 64], [0, 255]], [i.id for i in items], ["2023-06-05T10:16", "2023-06-05T10:17"], "uint16")
    np.testing.assert_array_equal(_merge_granules(cube.assign_coords(band=["Fmask"]), items).values[0, 0, 0], [64, 64])


def fake_catalog(monkeypatch, items, values):
    """``values``: {id: {band: [pixels]}}; the search returns the items of the collection asked for."""
    def stack(its, assets, dtype, **k):
        data = np.array([[[values[i.id][b]] for b in assets] for i in its], dtype=dtype)
        times = [pd.Timestamp(i.properties["datetime"]).tz_localize(None) for i in its]
        return xr.DataArray(da.from_array(data, chunks=(1, 1, 1, 2)), dims=("time", "band", "y", "x"),
                            coords={"time": times, "band": list(assets), "id": ("time", [i.id for i in its]),
                                    "y": [0.0], "x": [0.0, 30.0]})

    def search(collections, **k):
        found = [i for i in items if not i.id.startswith("HLS.") or i.id.split(".")[1].lower() in collections[0]]
        return SimpleNamespace(item_collection=lambda: found)

    monkeypatch.setattr(cube_mod.Client, "open", staticmethod(lambda url: SimpleNamespace(search=search)))
    monkeypatch.setattr(cube_mod.stackstac, "stack", stack)


def test_a_landsat_pixel_of_one_row_survives_the_mask(monkeypatch):
    items = [landsat("a", "2023-06-03T10:00:00"), landsat("b", "2023-06-03T10:00:24", row="023")]
    fake_catalog(monkeypatch, items, {"a": {"red": [7000, 9000], "qa_pixel": [21824, 21824]},
                                      "b": {"red": [np.nan, 8000], "qa_pixel": [1, 21824]}})
    kw = dict(collection="landsat-c2-l2", source="https://example.org", bands=["red"], bbox=BBOX)
    cube = build_time_series(**kw)
    assert list(cube.granules.values) == ["a,b"]
    np.testing.assert_array_equal(cube.sel(band="red").values[:, 0], [[7000, 8000]])
    apart = build_time_series(merge_granules=False, **kw)
    assert apart.sizes["time"] == 2 and "granules" not in apart.coords


@pytest.mark.parametrize("noise", [None, (3, 1)])
def test_hls_l30_and_s30_together(monkeypatch, noise):
    l1 = hls("33UUV", "2023-06-05T10:07:00", "L30", "20230605T100700")
    l2 = hls("32UQD", "2023-06-05T10:07:24", "L30", "20230605T100724")
    s = hls("33UUV", "2023-06-05T10:16:30")   # one tile: nothing to join in S30
    pixels = {"blue": [500, 500], "red": [700, 700], "Fmask": [64, 64]}
    assets = {"B02": pixels["blue"], "B04": pixels["red"], "Fmask": pixels["Fmask"]}
    fake_catalog(monkeypatch, [l1, l2, s], {i.id: assets for i in (l1, l2, s)})
    kw = dict(collection=["hls2-l30", "hls2-s30"], source="https://example.org", bands=["red", "blue"], bbox=BBOX,
              noise=noise)
    cube = build_time_series(**kw)
    assert list(cube.granules.values) == [f"{l1.id},{l2.id}", s.id]
    assert build_time_series(merge_granules=False, **kw).sizes["time"] == 3
