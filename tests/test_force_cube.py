"""zeit.to_force_cube: a Level 2 scene on a datacube grid, cut into tiles, as force-l2ps writes it (DO_REPROJ, DO_TILE).

The scenes are small and made here (no FORCE needed). What FORCE does is in the source, FORCE 3.11.00: ``tile_level2``
(cube-ll.c), ``write_brick`` (brick_io-cl.cpp), ``merge_qai_from_values`` (quality-cl.c). The comparison with the files of a
real run of ``force-l2ps`` is ``benchmarks/vs_originals/force_cube.py``; its cut-outs are in tests/data/force_cube/ when they
fit in the repository.
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest
import rasterio
import rioxarray  # noqa: F401
import xarray as xr

import zeit
from test_level2_cube import make, stub  # noqa: F401  (the stand-ins of that file: no network, no real scene)
from zeit import _force_cube
from zeit._datacube_grid import _tile_find as closed_form
from zeit._force_ard import read_datacube_definition
from zeit._level2 import BOA_BANDS

DATA = Path(__file__).parent / "data" / "force_cube"
N = 200
RES = 30.0
ULX, ULY = 501500.0, 5698500.0                # a scene of 200 x 200 cells of 30 m, in UTM 32N
GRID = dict(projection="EPSG:32632", origin=(500000.0, 5700000.0), origin_type="map", tile_size=3000, resolution=30)


def grid():
    return zeit.datacube_grid(**GRID)


def scene(offset=0, when="2023-07-28T13:22:39", cloud=None, off=None, crs="EPSG:32632", ulx=ULX, uly=ULY, n=N, res=RES):
    """A Level 2 scene: ten bands of values that grow with the cell, QAI with the chosen flags."""
    rng = np.random.default_rng(1)
    base = (rng.integers(100, 3000, (len(BOA_BANDS), n, n)) + offset).astype("int16")
    qai = np.zeros((n, n), "int16")
    for (r0, r1, c0, c1), bits in (cloud or []):
        qai[r0:r1, c0:c1] |= bits
    for r0, r1, c0, c1 in (off or []):
        qai[r0:r1, c0:c1] = 1
        base[:, r0:r1, c0:c1] = -9999
    x = ulx + res * (np.arange(n) + 0.5)
    y = uly - res * (np.arange(n) + 0.5)
    ds = xr.Dataset({
        "boa": xr.DataArray(base, dims=("band", "y", "x"), coords={"band": list(BOA_BANDS), "y": y, "x": x}),
        "qai": xr.DataArray(qai, dims=("y", "x"), coords={"y": y, "x": x}),
    }).rio.write_crs(crs)
    ds["boa"].attrs["_FillValue"] = -9999
    ds.attrs.update(sensor="SEN2B", datetime=when)
    return ds


def read(path, band=None):
    with rasterio.open(path) as f:
        return f.read() if band is None else f.read(band)


# --- the rules, from the source -------------------------------------------------------------------------------------


def test_tile_find_loops_are_the_closed_form():
    g = grid()
    rng = np.random.default_rng(0)
    pts = [(g["origin_map"][0] + 3000 * i, g["origin_map"][1] - 3000 * j) for i in (-2, -1, 0, 1, 5) for j in (-3, 0, 2)]
    pts += [(500000 + rng.uniform(-9000, 20000), 5700000 + rng.uniform(-20000, 9000)) for _ in range(200)]
    for x, y in pts:
        px, py, tx, ty = _force_cube._tile_find(x, y, g)
        assert (px, py) == closed_form(x, y, g), (x, y)
        assert (tx, ty) == (g["origin_map"][0] + px * 3000, g["origin_map"][1] - py * 3000)


def test_tile_align_puts_the_corner_on_the_cells_below_and_left():
    g = grid()
    # tile_align: the last cell edge strictly before the corner, the last strictly after it (one cell more than the corner)
    assert _force_cube._tile_align(g, 501500.0, 5698500.0, 30.0) == (501470.0, 5698530.0)
    assert _force_cube._tile_align(g, 501510.0, 5698520.0, 30.0) == (501500.0, 5698530.0)
    # a corner on the tile's own corner has no earlier cell inside it
    assert _force_cube._tile_align(g, 503000.0, 5697000.0, 30.0) == (502970.0, 5697030.0)


def test_qai_merge_follows_merge_qai_from_values():
    def q(off=0, cld=0, shd=0, snw=0, wtr=0, aod=0, sub=0, sat=0, sun=0, ill=0, slp=0, wvp=0):
        return np.array([off | cld << 1 | shd << 3 | snw << 4 | wtr << 5 | aod << 6 | sub << 8 | sat << 9 | sun << 10 |
                         ill << 11 | slp << 13 | wvp << 14], dtype="int16")

    a = q(off=1, cld=1, shd=0, snw=1, aod=3, ill=1, slp=0)
    b = q(off=0, cld=3, shd=1, snw=0, aod=1, ill=2, slp=1, wtr=1, sub=1, sat=1, sun=1, wvp=1)
    m = int(_force_cube._qai_merge(a, b)[0])
    assert m & 1 == 0                      # off: only when both are (AND)
    assert (m >> 1) & 3 == 3               # cloud: the larger
    assert (m >> 3) & 1 == 1               # shadow, snow, water, subzero, saturation, low sun, slope, vapour fill: OR
    assert (m >> 4) & 1 == 1
    assert (m >> 5) & 1 == 1
    assert (m >> 8) & 1 == 1 and (m >> 9) & 1 == 1 and (m >> 10) & 1 == 1
    assert (m >> 13) & 1 == 1 and (m >> 14) & 1 == 1
    assert (m >> 6) & 3 == 3               # aerosol: the larger
    assert (m >> 11) & 3 == 1              # illumination: the smaller
    both_off = int(_force_cube._qai_merge(q(off=1), q(off=1))[0])
    assert both_off & 1 == 1


def test_scale_of_force_warp_is_the_size_ratio():
    assert _force_cube._force_scales((100, 100), (100, 100)) == (1.0, 1.0)
    sx, sy = _force_cube._force_scales((100, 200), (110, 190))
    assert sx == pytest.approx(0.95) and sy == pytest.approx(1.1)
    assert _force_cube._force_scales((100, 100), (50, 50)) == (0.5, 0.5)


# --- the files ---------------------------------------------------------------------------------------------------


def test_tiles_names_structure_and_metadata(tmp_path):
    ds = scene(off=[(120, 200, 130, 200)])             # the lower right cells are off: tile X0002_Y0002 has no valid pixel
    res = zeit.to_force_cube(ds, tmp_path / "cube", grid=grid())
    (folder, info), = res.items()
    assert folder == str(tmp_path / "cube")
    assert sorted(info["written"]) == sorted(f"X{x:04d}_Y{y:04d}" for x in range(3) for y in range(3) if (x, y) != (2, 2))
    assert info["empty"] == ["X0002_Y0002"] and not (tmp_path / "cube" / "X0002_Y0002").exists()
    assert read_datacube_definition(tmp_path / "cube")["origin_map"] == (500000.0, 5700000.0)
    tdir = tmp_path / "cube" / "X0001_Y0001"
    assert sorted(p.name for p in tdir.iterdir()) == ["20230728_LEVEL2_SEN2B_BOA.tif", "20230728_LEVEL2_SEN2B_QAI.tif"]
    with rasterio.open(tdir / "20230728_LEVEL2_SEN2B_BOA.tif") as f:
        assert (f.count, f.height, f.width, f.dtypes[0], f.nodata) == (10, 100, 100, "int16", -9999)
        assert f.profile["tiled"] and f.compression.value == "ZSTD"
        assert f.interleaving.value == "BAND"
        assert list(f.descriptions) == list(BOA_BANDS)
        assert f.transform.a == 30.0 and f.transform.c == 503000.0 and f.transform.f == 5697000.0
        assert f.tags(1, ns="FORCE")["Wavelength"] == "0.492" and f.tags(10, ns="FORCE")["Wavelength"] == "2.186"
        assert f.tags(1, ns="FORCE")["Scale"] == "10000.000" and f.tags(1, ns="FORCE")["Domain"] == "BLUE"
        assert f.tags(1, ns="FORCE")["Date"] == "2023-07-28T13:22:39.0Z"
        assert f.tags(ns="FORCE")["FORCE_product"] == "BOA"
    with rasterio.open(tdir / "20230728_LEVEL2_SEN2B_QAI.tif") as f:
        assert (f.count, f.dtypes[0], f.nodata) == (1, "int16", 1)
        assert f.descriptions[0] == "Quality assurance information"
        assert f.tags(1, ns="FORCE")["Domain"] == "QAI" and f.tags(ns="FORCE")["FORCE_product"] == "QAI"


def test_the_values_of_a_translation_are_the_scene_cut_on_the_tiles(tmp_path):
    ds = scene()
    zeit.to_force_cube(ds, tmp_path, grid=grid())
    boa = ds["boa"].values
    qai = ds["qai"].values
    # tile X0001_Y0001 starts at x 503000, y 5697000: scene column (503000 - 501500) / 30 = 50, row (5698500 - 5697000) / 30 = 50
    got = read(tmp_path / "X0001_Y0001" / "20230728_LEVEL2_SEN2B_BOA.tif")
    np.testing.assert_array_equal(got, boa[:, 50:150, 50:150])
    np.testing.assert_array_equal(read(tmp_path / "X0001_Y0001" / "20230728_LEVEL2_SEN2B_QAI.tif", 1), qai[50:150, 50:150])
    # the tile X0000_Y0000 (500000..503000) holds the scene from column 50 on, nothing before: no data
    edge = read(tmp_path / "X0000_Y0000" / "20230728_LEVEL2_SEN2B_BOA.tif")
    assert (edge[:, :, :50] == -9999).all() and (edge[:, :50, :] == -9999).all()
    np.testing.assert_array_equal(edge[:, 50:, 50:], boa[:, :50, :50])
    q0 = read(tmp_path / "X0000_Y0000" / "20230728_LEVEL2_SEN2B_QAI.tif", 1)
    assert (q0[:, :50] == 1).all() and (q0[50:, 50:] == qai[:50, :50]).all()


def test_off_alone_in_qai(tmp_path):
    ds = scene(cloud=[((10, 20, 10, 20), 4 | 8)], off=[(60, 70, 60, 70)])
    ds["qai"].values[60:70, 60:70] |= 4 | 8 | 1
    zeit.to_force_cube(ds, tmp_path, grid=grid())
    q = read(tmp_path / "X0001_Y0001" / "20230728_LEVEL2_SEN2B_QAI.tif", 1)
    assert (q[10:20, 10:20] == 1).all()                # scene (60..70, 60..70) is off: the OFF bit alone
    assert set(np.unique(q)) <= {0, 1}


def test_warp_to_another_projection_keeps_the_valid_area_and_the_nodata(tmp_path):
    # the same scene as UTM 33N: a real warp (cubic) to the grid of UTM 32N
    from rasterio.warp import transform
    x0, y0 = transform("EPSG:32632", "EPSG:32633", [ULX], [ULY])
    ds = scene(crs="EPSG:32633", ulx=round(x0[0], -1), uly=round(y0[0], -1))
    res = zeit.to_force_cube(ds, tmp_path, grid=grid(), resampling="cubic")
    (info,) = res.values()
    assert info["written"]
    for tile in info["written"]:
        boa = read(tmp_path / tile / "20230728_LEVEL2_SEN2B_BOA.tif")
        qai = read(tmp_path / tile / "20230728_LEVEL2_SEN2B_QAI.tif", 1)
        assert ((boa == -9999).all(axis=0) == (qai == 1)).all()   # nodata of the bands is where the QAI is nodata
        assert boa.min() >= -9999 and boa[boa != -9999].min() > -500 and boa.max() < 4000


def test_resampling_names(tmp_path):
    ds = scene()
    for name in ("CC", "BL", "NN", "cubic", "bilinear", "nearest"):
        zeit.to_force_cube(ds, tmp_path / name, grid=grid(), resampling=name)
    with pytest.raises(ValueError, match="resampling"):
        zeit.to_force_cube(ds, tmp_path / "x", grid=grid(), resampling="lanczos")


def test_max_cloud_tile_counts_cloud_buffer_and_shadow_of_the_valid_pixels(tmp_path):
    # tile X0001_Y0001 is scene rows and columns 50..150: 40 % of its valid pixels are cloud (state 1), the tile X0000_Y0000 none
    qai = [((50, 90, 50, 150), 2)]
    ds = scene(cloud=qai)
    res = zeit.to_force_cube(ds, tmp_path / "a", grid=grid(), max_cloud_tile=45)
    assert "X0001_Y0001" in next(iter(res.values()))["written"]
    res = zeit.to_force_cube(ds, tmp_path / "b", grid=grid(), max_cloud_tile=39)
    info = next(iter(res.values()))
    assert "X0001_Y0001" not in info["written"] and info["cloudy"]["X0001_Y0001"] == pytest.approx(40.0)
    assert not (tmp_path / "b" / "X0001_Y0001").exists()
    # shadow counts, snow does not
    ds = scene(cloud=[((50, 90, 50, 150), 16)])
    res = zeit.to_force_cube(ds, tmp_path / "c", grid=grid(), max_cloud_tile=1)
    assert "X0001_Y0001" in next(iter(res.values()))["written"]
    ds = scene(cloud=[((50, 90, 50, 150), 8)])
    res = zeit.to_force_cube(ds, tmp_path / "d", grid=grid(), max_cloud_tile=39)
    assert "X0001_Y0001" in next(iter(res.values()))["cloudy"]
    with pytest.raises(ValueError):
        zeit.to_force_cube(ds, tmp_path / "e", grid=grid(), max_cloud_tile=0.5)


def test_the_tile_list_limits_the_tiles(tmp_path):
    res = zeit.to_force_cube(scene(), tmp_path, grid=grid(), tiles=[(1, 1), (2, 0)])
    assert sorted(next(iter(res.values()))["written"]) == ["X0001_Y0001", "X0002_Y0000"]


def test_scene_from_a_folder(tmp_path):
    ds = scene()
    folder = tmp_path / "l2"
    folder.mkdir()
    ds["boa"].rio.to_raster(folder / "boa.tif")
    ds["qai"].rio.to_raster(folder / "qai.tif")
    (folder / ".zeit-level2.json").write_text(json.dumps({"attrs": {"sensor": "SEN2B", "datetime": "2023-07-28T13:22:39"}}))
    zeit.to_force_cube(folder, tmp_path / "a", grid=grid())
    zeit.to_force_cube(ds, tmp_path / "b", grid=grid())
    for p in sorted((tmp_path / "b").glob("X*/*.tif")):
        np.testing.assert_array_equal(read(p), read(tmp_path / "a" / p.parent.name / p.name))
    (folder / ".zeit-level2.json").unlink()
    with pytest.raises(ValueError, match="sensor"):
        zeit.to_force_cube(folder, tmp_path / "c", grid=grid())
    zeit.to_force_cube(folder, tmp_path / "d", grid=grid(), sensor="SEN2B", date="2023-07-28T13:22:39")
    np.testing.assert_array_equal(read(tmp_path / "d" / "X0001_Y0001" / "20230728_LEVEL2_SEN2B_BOA.tif"),
                                  read(tmp_path / "a" / "X0001_Y0001" / "20230728_LEVEL2_SEN2B_BOA.tif"))


def test_a_force_level2_file_is_a_scene(tmp_path):
    ds = scene()
    zeit.to_force_cube(ds, tmp_path / "a", grid=grid())                 # FORCE-format tile as a scene of its own
    tile = tmp_path / "a" / "X0001_Y0001" / "20230728_LEVEL2_SEN2B_BOA.tif"
    zeit.to_force_cube(tile, tmp_path / "b", grid=grid())
    got = read(tmp_path / "b" / "X0001_Y0001" / "20230728_LEVEL2_SEN2B_BOA.tif")
    np.testing.assert_array_equal(got, read(tile))
    with rasterio.open(tmp_path / "b" / "X0001_Y0001" / "20230728_LEVEL2_SEN2B_BOA.tif") as f:
        assert f.tags(3, ns="FORCE")["Domain"] == "RED" and f.tags(3, ns="FORCE")["Wavelength"] == "0.665"


# --- two scenes of the same sensor and day --------------------------------------------------------------------------


def test_same_day_scenes_are_merged_in_the_tile(tmp_path):
    a = scene(cloud=[((50, 60, 50, 60), 2 | 1 << 6 | 1 << 11)])
    b = scene(offset=3, cloud=[((50, 60, 50, 60), 4 | 3 << 6 | 2 << 11 | 8)], off=[(60, 70, 50, 70)])
    b["qai"].values[0:10, 0:10] |= 1                   # b is off in scene (0..10, 0..10)
    b["boa"].values[:, 0:10, 0:10] = -9999
    zeit.to_force_cube(a, tmp_path, grid=grid())
    zeit.to_force_cube(b, tmp_path, grid=grid())
    t = tmp_path / "X0001_Y0001"
    boa = read(t / "20230728_LEVEL2_SEN2B_BOA.tif")
    qai = read(t / "20230728_LEVEL2_SEN2B_QAI.tif", 1)
    ba, bb = a["boa"].values[:, 50:150, 50:150].astype(np.float32), b["boa"].values[:, 50:150, 50:150].astype(np.float32)
    both = (ba != -9999) & (bb != -9999)
    np.testing.assert_array_equal(boa[both], np.trunc((ba + bb) / 2.0).astype("int16")[both])    # (a + a + 3) / 2: 1.5 cut
    only_a = (ba != -9999) & (bb == -9999)
    np.testing.assert_array_equal(boa[only_a], ba.astype("int16")[only_a])
    # the QAI of the overlap: cloud the larger (2 vs 1 -> state 2), shadow OR, aerosol the larger, illumination the smaller
    v = int(qai[0, 0])
    assert (v >> 1) & 3 == 2 and (v >> 3) & 1 == 1 and (v >> 6) & 3 == 3 and (v >> 11) & 3 == 1 and v & 1 == 0
    assert qai[10:20, 0:20].max() < 2                  # elsewhere only valid pixels of both
    assert not list(t.glob("*.part"))


def test_merge_false_writes_over(tmp_path):
    zeit.to_force_cube(scene(), tmp_path, grid=grid())
    zeit.to_force_cube(scene(offset=100), tmp_path, grid=grid(), merge=False)
    new = scene(offset=100)["boa"].values
    np.testing.assert_array_equal(read(tmp_path / "X0001_Y0001" / "20230728_LEVEL2_SEN2B_BOA.tif"), new[:, 50:150, 50:150])


# --- GLANCE7 ----------------------------------------------------------------------------------------------------------


def test_glance7_one_cube_per_continent_in_its_folder(tmp_path):
    from rasterio.warp import transform
    x, y = transform("EPSG:4326", "EPSG:32633", [13.4], [52.5])
    ds = scene(crs="EPSG:32633", ulx=round(x[0], -1), uly=round(y[0], -1), n=60, res=30.0)
    res = zeit.to_force_cube(ds, tmp_path, grid="GLANCE7", resolution=30)
    assert list(res) == [str(tmp_path / "europe")]
    assert (tmp_path / "europe" / "datacube-definition.prj").is_file()
    assert not (tmp_path / "datacube-definition.prj").exists()
    g = zeit.datacube_grid(projection="GLANCE7-EU")
    assert read_datacube_definition(tmp_path / "europe")["wkt"] == g["wkt"]
    info = next(iter(res.values()))
    assert info["written"] and all((tmp_path / "europe" / t / "20230728_LEVEL2_SEN2B_BOA.tif").is_file() for t in info["written"])
    # a continent that the scene is not in: a warning and no files
    with pytest.warns(UserWarning, match="not in"):
        res = zeit.to_force_cube(ds, tmp_path / "x", grid="GLANCE7-SA", resolution=30)
    assert res == {}
    res = zeit.to_force_cube(ds, tmp_path / "y", grid="GLANCE7-EU", resolution=30)
    assert list(res) == [str(tmp_path / "y" / "europe")]


def test_the_grid_can_be_a_definition_file(tmp_path):
    zeit.to_force_cube(scene(), tmp_path / "a", grid=grid())
    res = zeit.to_force_cube(scene(), tmp_path / "b", grid=tmp_path / "a" / "datacube-definition.prj", resolution=30)
    assert sorted(next(iter(res.values()))["written"]) == sorted(p.name for p in (tmp_path / "a").glob("X*"))


def test_tile_must_be_a_multiple_of_the_resolution(tmp_path):
    with pytest.raises(ValueError):
        zeit.to_force_cube(scene(), tmp_path, grid=grid(), resolution=70)


# --- level2_series(cube=) ---------------------------------------------------------------------------------------------


def test_load_level2_series_with_a_datacube_grid(stub, tmp_path):
    out = make(stub, tmp_path)
    g = zeit.datacube_grid(projection="EPSG:32723", origin=(500000.0, 8000000.0), origin_type="map", tile_size=80,
                           resolution=10)
    plain = zeit.load_level2_series(out)
    cube = zeit.load_level2_series(out, cube=g)
    assert cube.shape == plain.shape
    np.testing.assert_array_equal(cube.values, plain.values)
    tile = zeit.load_level2_series(out, cube=g, cube_tile=(0, 0))
    np.testing.assert_array_equal(tile.values, plain.values)
    other = zeit.load_level2_series(out, cube=g, cube_tile="X0001_Y0000")
    assert other.shape[-2:] == (8, 8) and np.isnan(other.values).all()
    coarse = zeit.load_level2_series(out, cube=g, cube_resolution=20, cube_tile=(0, 0))
    assert coarse.shape[-2:] == (4, 4) and coarse.rio.transform().a == 20
    with pytest.raises(ValueError, match="not both"):
        zeit.load_level2_series(out, cube=g, like=plain.isel(time=0, band=0))
    with pytest.raises(ValueError, match="cube="):
        zeit.load_level2_series(out, cube_tile=(0, 0))


def test_cube_like_covers_the_scenes_on_the_cells_of_the_cube():
    from zeit._level2_cube import _cube_like
    from rasterio.crs import CRS

    sc = [{"grid": (CRS.from_epsg(32632).to_wkt(), (30.0, 0.0, ULX, 0.0, -30.0, ULY), (N, N))}]
    like = _cube_like(sc, grid(), None, None)
    assert like.shape[0] >= 200 and like.shape[1] >= 200
    t = like.rio.transform()
    assert t.a == 30.0 and (t.c - 500000.0) % 30.0 == 0 and (5700000.0 - t.f) % 30.0 == 0
    assert t.c <= ULX and t.f >= ULY and t.c + like.shape[1] * 30 >= ULX + N * 30
    tile = _cube_like(sc, grid(), (1, 1), None)
    assert tile.shape == (100, 100) and tile.rio.transform().c == 503000.0 and tile.rio.transform().f == 5697000.0
    tile = _cube_like(sc, grid(), "X0001_Y0001", 60)
    assert tile.shape == (50, 50)
    eu = _cube_like(sc, "GLANCE7", None, None)                 # the scene is in one continent: that one
    assert CRS.from_user_input(eu.rio.crs).to_wkt() == CRS.from_wkt(zeit.datacube_grid(projection="GLANCE7-EU")["wkt"]).to_wkt()
    assert eu.rio.transform().a == 30.0 or eu.rio.transform().a == abs(sc[0]["grid"][1][0])
