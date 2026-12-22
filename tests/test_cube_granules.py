"""Sentinel-2 cubes count each overpass once: the latest processing of a scene, and one date for its overlapping granules."""
import json
from types import SimpleNamespace

import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import zeit.cube as cube_mod
from zeit.cube import _latest_processing, _merge_granules, build_spectral_temporal_metrics, build_time_series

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
