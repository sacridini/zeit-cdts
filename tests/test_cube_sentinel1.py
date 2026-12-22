"""Sentinel-1 in the STAC builders: no cloud filter or QA band, one orbit, one date per pass."""
import warnings
from types import SimpleNamespace

import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import zeit
import zeit.cube as cube_mod
from zeit.cube import (_is_sentinel1, _qa_band_for, build_annual_composites, build_spectral_temporal_metrics,
                       build_time_series)

BBOX = [13.5, 52.7, 13.6, 52.8]
NAN = np.nan


def item(name, orbit=83, state="descending", take="100", day="2021-01-01T05:00:00", platform="SENTINEL-1A",
         values=(1.0, 2.0)):
    props = {"platform": platform, "sat:relative_orbit": orbit, "sat:orbit_state": state, "s1:datatake_id": take,
             "datetime": day + "Z"}
    return SimpleNamespace(id=name, assets={}, properties=props, values=values)


def modis(name, **props):
    return SimpleNamespace(id=name, assets={}, values=(1.0, 2.0),
                           properties={"platform": "terra", "datetime": "2021-01-01T00:00:00Z", **props})


@pytest.fixture
def catalog(monkeypatch):
    """A STAC catalog of ``state.items``: it applies the ``eq`` queries and, like the real ones, finds nothing under a
    filter on eo:cloud_cover when the items do not have it. ``state.calls`` records the search arguments."""
    state = SimpleNamespace(items=[], calls=[], bands=None, opened=0)

    def search(**kwargs):
        state.calls.append(kwargs)
        found = list(state.items)
        for key, rule in kwargs.get("query", {}).items():
            if "eq" in rule:
                found = [i for i in found if i.properties.get(key) == rule["eq"]]
            if "lt" in rule:
                found = [i for i in found if key in i.properties and i.properties[key] < rule["lt"]]
        return SimpleNamespace(item_collection=lambda: found)

    def stack(its, assets, dtype, **k):
        state.bands = assets
        assets = assets or ["vv"]
        data = np.array([[[list(i.values)] for _ in assets] for i in its], dtype=dtype)
        coords = {"time": pd.to_datetime([i.properties["datetime"][:-1] for i in its]), "band": list(assets),
                  "id": ("time", [i.id for i in its]), "y": [0.0], "x": [0.0, 1.0]}
        for key in ("sat:relative_orbit", "sat:orbit_state"):   # as stackstac: a scalar when all agree
            v = [i.properties.get(key) for i in its]
            coords[key] = v[0] if len(set(v)) == 1 else ("time", v)
        return xr.DataArray(da.from_array(data, chunks=(1, 1, 1, 2)), dims=("time", "band", "y", "x"), coords=coords)

    def open_(url):
        state.opened += 1
        return SimpleNamespace(search=search)

    monkeypatch.setattr(cube_mod.Client, "open", staticmethod(open_))
    monkeypatch.setattr(cube_mod.stackstac, "stack", stack)
    return state


def build(**kw):
    args = dict(source="https://example.org", collection="sentinel-1-rtc", bbox=BBOX, bands=["vv", "vh"])
    args.update(kw)
    return build_time_series(**args)


def test_names():
    for name in ("sentinel-1-rtc", "sentinel-1-grd", "Sentinel1-GRD", "S1_GRD", "COPERNICUS/S1_GRD_FLOAT",
                 ["sentinel-1-rtc"]):
        assert _is_sentinel1(name), name
        assert _qa_band_for(name if isinstance(name, str) else name[0], "planetary_computer") is None
    for name in ("sentinel-2-l2a", "hls2-s30", "landsat-c2-l2", "modis-13Q1-061", "sentinel-10", [],
                 ["sentinel-1-rtc", "sentinel-2-l2a"]):
        assert not _is_sentinel1(name), name
    assert _qa_band_for("sentinel-2-l2a") == "scl"


def test_the_defaults_neither_filter_clouds_nor_ask_for_scl(catalog):
    catalog.items = [item("a")]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cube = build()
    assert catalog.bands == ["vv", "vh"] and "query" not in catalog.calls[0] and len(catalog.calls) == 1
    assert cube.attrs["orbit"] == "83 descending" and "mask" not in cube.attrs


def test_orbit_and_state_go_to_the_server(catalog):
    catalog.items = [item("a"), item("b", orbit=10, state="ascending", take="2")]
    cube = build(relative_orbit=10, orbit_state="Ascending")
    assert catalog.calls[0]["query"] == {"sat:relative_orbit": {"eq": 10}, "sat:orbit_state": {"eq": "ascending"}}
    assert list(cube.id.values) == ["b"] and cube.attrs["orbit"] == "10 ascending"


def test_auto_takes_the_orbit_with_the_most_passes(catalog, capsys):
    # orbit 5: one pass in three slices; orbit 90: two passes
    catalog.items = [item("a", orbit=5), item("b", orbit=5), item("c", orbit=5),
                     item("d", orbit=90, take="2"), item("e", orbit=90, take="3", day="2021-01-13T05:00:00")]
    cube = build(relative_orbit="auto")
    assert list(cube.id.values) == ["d", "e"] and cube.attrs["orbit"] == "90 descending"
    assert "orbit 90 descending (2 passes, 2 of 5 scenes kept)" in capsys.readouterr().out
    assert "query" not in catalog.calls[0]


def test_auto_ties_by_items_then_by_orbit_number(catalog):
    catalog.items = [item("a", orbit=5), item("b", orbit=90, take="2"), item("c", orbit=90, take="2")]
    assert build(relative_orbit="auto").attrs["orbit"] == "90 descending"
    catalog.items = [item("a", orbit=90), item("b", orbit=5, take="2")]
    assert build(relative_orbit="auto").attrs["orbit"] == "5 descending"


def test_mixed_orbits_warn(catalog):
    catalog.items = [item("a"), item("b", take="2", day="2021-01-13T05:00:00"),
                     item("c", orbit=10, state="ascending", take="3", day="2021-01-07T17:00:00")]
    with pytest.warns(UserWarning, match=r"10 ascending: 1 passes, 83 descending: 2 passes.*relative_orbit='auto'"):
        cube = build()
    assert cube.sizes["time"] == 3 and "orbit" not in cube.attrs


def test_the_slices_of_a_pass_become_one_date(catalog):
    catalog.items = [item("a", values=(1.0, NAN)),
                     item("b", day="2021-01-01T05:00:25", platform="sentinel-1a", values=(NAN, 3.0)),
                     item("c", platform="SENTINEL-1B", values=(5.0, 5.0))]  # same id, another satellite
    cube = build(bands=["vv"])
    assert cube.sizes["time"] == 2 and sorted(cube.granules.values) == ["a,b", "c"]
    joined = cube.isel(time=list(cube.granules.values).index("a,b"))
    np.testing.assert_array_equal(joined.values.ravel(), [1.0, 3.0])
    assert isinstance(cube.data, da.Array)
    assert build(bands=["vv"], merge_granules=False).sizes["time"] == 3


def test_one_orbit_does_not_warn_in_the_omnibus(catalog):
    catalog.items = [item("a"), item("b", take="2", day="2021-01-13T05:00:00")]
    cube = build(relative_orbit="auto")
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*mixes")
        zeit.omnibus(cube, n_jobs=1).compute()


@pytest.mark.parametrize("kw, message", [
    (dict(relative_orbit=0), "1 to 175"),
    (dict(relative_orbit=176), "1 to 175"),
    (dict(relative_orbit=True), "1 to 175"),
    (dict(relative_orbit="83"), "1 to 175"),
    (dict(orbit_state="north"), "ascending"),
    (dict(dtype="uint16"), "truncated"),
    (dict(tiles=["22LCH"]), "tiles="),
    (dict(collection="sentinel-2-l2a", relative_orbit=83), "for Sentinel-1"),
    (dict(collection="landsat-c2-l2", orbit_state="ascending"), "for Sentinel-1"),
])
def test_bad_options_are_refused_before_the_network(catalog, kw, message):
    with pytest.raises(ValueError, match=message):
        build(**kw)
    assert catalog.opened == 0


@pytest.mark.parametrize("builder", [build_annual_composites, build_spectral_temporal_metrics])
def test_the_annual_builders_refuse_radar(catalog, builder):
    kw = dict(bands=["vv"]) if builder is build_annual_composites else dict(indices=["vv"])
    with pytest.raises(ValueError, match="use build_time_series"):
        builder(source="https://example.org", collection="sentinel-1-rtc", bbox=BBOX, **kw)
    assert catalog.opened == 0


def test_raw_grd_warns(catalog):
    catalog.items = [item("a")]
    with pytest.warns(UserWarning, match="raw GRD.*sentinel-1-rtc"):
        build(collection="sentinel-1-grd")


def test_modis_is_searched_again_without_the_cloud_filter(catalog, capsys):
    catalog.items = [modis("m")]
    cube = build(collection="modis-13Q1-061", bands=["ndvi"])
    assert cube.sizes["time"] == 1
    assert catalog.calls[0]["query"] == {"eo:cloud_cover": {"lt": 30}} and "query" not in catalog.calls[1]
    assert "have no eo:cloud_cover" in capsys.readouterr().out


def test_cloudy_scenes_are_still_no_images(catalog):
    catalog.items = [modis("m", **{"eo:cloud_cover": 80})]
    with pytest.raises(ValueError, match="No images found"):
        build(collection="sentinel-2-l2a", bands=["red"])
    assert len(catalog.calls) == 2
