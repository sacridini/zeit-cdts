"""zeit.datacube_grid: the grid of a FORCE datacube, read, built from parameters and the GLANCE-7 continents.

The .prj files in tests/data/datacube_grid/ are what FORCE 3.11.00's ``force-cube-init`` wrote (run in WSL, 2026-12-19):

    force-cube-init -d a -o -25,60 -t 30000,30000 "<WKT of EPSG:3035 as pyproj writes it, WKT1_GDAL>"      -> epsg3035.prj
    force-cube-init -d b -o 9,48 -t 30000,30000 "<WKT of EPSG:32632>"                                    -> utm32.prj
    force-cube-init -d c -o 5.5,55.25 -t 20000,10000 "<WKT of the PROJ string below>"                    -> laea_proj.prj
    force-cube-init -d d -o -25,60 -t 30000,30000 "<the ESRI WKT of the project's German cube>"          -> etrs89_laea_esri.prj
    force-cube-init -d e GLANCE7                                                                         -> glance7_<continent>.prj
"""
import math
import warnings
from pathlib import Path

import pytest

import zeit
from zeit._datacube_grid import _tile_find, glance7_tile_allowed
from zeit._force_ard import read_datacube_definition
from zeit._glance7_tiles import GRIDS, TILES

DATA = Path(__file__).parent / "data" / "datacube_grid"
CORE = ("wkt", "origin_geo", "origin_map", "tile_size")
PROJ = "+proj=laea +lat_0=52 +lon_0=10 +x_0=4321000 +y_0=3210000 +ellps=GRS80 +units=m +no_defs"
ESRI = ('PROJCS["ETRS89_LAEA_Europe",GEOGCS["GCS_ETRS_1989",DATUM["D_ETRS_1989",SPHEROID["GRS_1980",6378137,298.257222101]],'
        'PRIMEM["Greenwich",0],UNIT["Degree",0.017453292519943295]],PROJECTION["Lambert_Azimuthal_Equal_Area"],'
        'PARAMETER["latitude_of_origin",52],PARAMETER["central_meridian",10],PARAMETER["false_easting",4321000],'
        'PARAMETER["false_northing",3210000],UNIT["Meter",1]]')


def force(name):
    """The definition FORCE wrote, as read_datacube_definition reads it (a folder with the file under its name)."""
    return read_datacube_definition(_folder(name))


def _folder(name):
    import tempfile
    d = Path(tempfile.mkdtemp(prefix="zeit_dcg_"))
    (d / "datacube-definition.prj").write_text((DATA / f"{name}.prj").read_text(), encoding="utf-8")
    return d


def core(g):
    return {k: g[k] for k in CORE}


def same(a, b, tol=0.0):
    assert a["wkt"] == b["wkt"]
    for k in CORE[1:]:
        assert a[k] == pytest.approx(b[k], abs=tol, rel=0), k


# ---- reading ---------------------------------------------------------------------------------------------------------

def test_read_a_folder_a_file_and_a_dict(tmp_path):
    ref = force("epsg3035")
    folder = _folder("epsg3035")
    assert core(zeit.datacube_grid(folder)) == ref
    assert core(zeit.datacube_grid(folder / "datacube-definition.prj")) == ref
    assert core(zeit.datacube_grid(str(folder))) == ref
    assert core(zeit.datacube_grid(ref)) == ref
    g = zeit.datacube_grid(folder, resolution=10, block_size=3000)
    assert g["resolution"] == 10.0 and g["block_size"] == (3000.0, 3000.0)


def test_a_definition_round_trips_through_the_file(tmp_path):
    from zeit._force_tsa_io import _write_definition
    g = zeit.datacube_grid(projection="EPSG:3035")
    _write_definition(tmp_path, g)
    assert core(zeit.datacube_grid(tmp_path)) == core(g)


def test_a_file_with_another_name_and_a_missing_one_are_errors(tmp_path):
    (tmp_path / "x.prj").write_text("PROJECTION = x\n")
    with pytest.raises(ValueError, match="datacube-definition.prj"):
        zeit.datacube_grid(tmp_path / "x.prj")
    with pytest.raises(FileNotFoundError):
        zeit.datacube_grid(tmp_path)
    with pytest.raises(ValueError, match="not both"):
        zeit.datacube_grid(tmp_path, projection="EPSG:3035")
    with pytest.raises(ValueError):
        zeit.datacube_grid()


# ---- from parameters: equal to force-cube-init ---------------------------------------------------------------------

def test_german_cube_epsg3035_equals_force():
    # the project's cube: PROJECTION from EPSG:3035, ORIGIN_LON = -25, ORIGIN_LAT = 60, TILE_SIZE = 30000, BLOCK_SIZE = 3000
    g = zeit.datacube_grid(projection="EPSG:3035", origin=(-25, 60), tile_size=30000, block_size=3000, resolution=10)
    same(g, force("epsg3035"))
    assert g["resolution"] == 10.0 and g["block_size"] == (3000.0, 3000.0)
    assert zeit.datacube_grid(projection=3035)["wkt"] == g["wkt"]
    assert core(zeit.datacube_grid(projection="EPSG:3035")) == core(g)         # FORCE's own defaults


def test_utm_cube_equals_force():
    same(zeit.datacube_grid(projection="EPSG:32632", origin=(9, 48), tile_size=30000), force("utm32"))


def test_proj_string_and_a_rectangular_tile_equal_force():
    g = zeit.datacube_grid(projection=PROJ, origin=(5.5, 55.25), tile_size=(20000, 10000))
    same(g, force("laea_proj"))
    assert g["tile_size"] == (20000.0, 10000.0)


def test_a_wkt_is_kept_as_it_is_and_equals_force():
    g = zeit.datacube_grid(projection=ESRI, origin=(-25, 60), tile_size=30000)
    same(g, force("etrs89_laea_esri"))
    assert g["wkt"] == ESRI
    assert zeit.datacube_grid(projection=ESRI.replace(",GEOGCS", ",\n   GEOGCS"))["wkt"] == ESRI     # one line, as the .prj needs


def test_a_map_origin_gives_the_geographic_one():
    ref = force("etrs89_laea_esri")
    g = zeit.datacube_grid(projection=ESRI, origin=ref["origin_map"], origin_type="map")
    assert g["origin_map"] == ref["origin_map"]
    assert g["origin_geo"] == pytest.approx(ref["origin_geo"], abs=2e-6)


def test_checks_of_force():
    with pytest.raises(ValueError, match="multiple of RESOLUTION"):
        zeit.datacube_grid(projection="EPSG:3035", tile_size=30000, resolution=7)
    with pytest.raises(ValueError, match="multiple of BLOCK_SIZE"):
        zeit.datacube_grid(projection="EPSG:3035", tile_size=30000, block_size=7000)
    with pytest.raises(ValueError, match="larger than TILE_SIZE"):
        zeit.datacube_grid(projection="EPSG:3035", tile_size=30000, block_size=60000)
    with pytest.raises(ValueError, match="longitude"):
        zeit.datacube_grid(projection="EPSG:3035", origin=(200, 60))
    with pytest.raises(ValueError, match="tile_size"):
        zeit.datacube_grid(projection="EPSG:3035", tile_size=-1)
    with pytest.raises(ValueError, match="origin_type"):
        zeit.datacube_grid(projection="EPSG:3035", origin_type="utm")


# ---- GLANCE-7 --------------------------------------------------------------------------------------------------------

FOLDERS = {"AF": "africa", "AN": "antarctica", "AS": "asia", "EU": "europe", "NA": "n-america", "OC": "oceania",
           "SA": "s-america"}
# GLANCE_GRID_V01_PARAMETERS.yml of github.com/measures-glance/glance-grids (BSD-3-Clause, read 2026-12-19): the upper
# left corner, the tile (5000 cells of 30 m) and the limits of the tile IDs [rows, columns]. Its keys are in the order
# AF AN AS EU OC NA SA.
YML = {
    "AF": ((-5312270.0, 3707205.0), ((0, 60), (0, 74))),
    "AN": ((-3662210.0, 5169375.0), ((0, 56), (0, 62))),
    "AS": ((-4805840.0, 5190735.0), ((0, 66), (0, 77))),
    "EU": ((-5505560.0, 3346245.0), ((0, 38), (0, 54))),
    "OC": ((-6961010.0, 4078425.0), ((0, 78), (0, 113))),
    "NA": ((-7633670.0, 5076465.0), ((0, 64), (0, 84))),
    "SA": ((-6918770.0, 4899705.0), ((0, 68), (0, 74))),
}
NTILES = {"AF": 3623, "AN": 2909, "AS": 3040, "EU": 1248, "NA": 3853, "OC": 5359, "SA": 3648}      # ntiles7 of FORCE


@pytest.mark.parametrize("continent", list(FOLDERS))
def test_glance7_continent_equals_force(continent):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = zeit.datacube_grid(projection=f"GLANCE7-{continent}", resolution=30)
    same(g, force(f"glance7_{FOLDERS[continent]}"))
    assert g["tile_size"] == (150000.0, 150000.0)
    assert (g["name"], g["continent"], g["folder"]) == (f"GLANCE7-{continent}", continent, FOLDERS[continent])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert zeit.datacube_grid(projection=f"glance7-{continent.lower()}", resolution=30)["wkt"] == g["wkt"]


@pytest.mark.parametrize("continent", list(FOLDERS))
def test_glance7_tiles_and_wkt_agree_with_the_glance_project(continent):
    ul, (rows, cols) = YML[continent]
    assert GRIDS[continent][0].startswith(f'PROJCS["BU MEaSUREs Lambert Azimuthal Equal Area - {continent} - V01"')
    assert TILES[continent][0] == NTILES[continent]
    tiles = [(x, int(r.split(":")[0])) for r in TILES[continent][1].split(";")
             for run in r.split(":")[1].split(",") for x in range(int(run.split("-")[0]), int(run.split("-")[1]) + 1)]
    assert len(tiles) == len(set(tiles)) == NTILES[continent]
    assert all(rows[0] <= y <= rows[1] and cols[0] <= x <= cols[1] for x, y in tiles)
    assert all(glance7_tile_allowed(continent, x, y) for x, y in tiles[::37])
    assert not glance7_tile_allowed(continent, cols[1] + 1, rows[0])


def test_glance7_differences_with_the_glance_project_are_the_two_swapped_corners():
    """FORCE 3.11.00 has the upper left corners of NA and OC exchanged with those of the GLANCE project (the WKT, the
    tile size and the tile lists are the same); the other five are equal."""
    differ = sorted(c for c in YML if GRIDS[c][1] != YML[c][0])
    assert differ == ["NA", "OC"]
    assert GRIDS["NA"][1] == YML["OC"][0] and GRIDS["OC"][1] == YML["NA"][0]


def test_glance7_na_and_oc_warn():
    with pytest.warns(UserWarning, match="swapped"):
        zeit.datacube_grid(projection="GLANCE7-NA")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        zeit.datacube_grid(projection="GLANCE7-EU")


def test_glance7_ignores_origin_and_tile_size_with_a_warning():
    with pytest.warns(UserWarning, match="ignored"):
        g = zeit.datacube_grid(projection="GLANCE7-EU", origin=(0, 0), tile_size=1000)
    assert g["tile_size"] == (150000.0, 150000.0) and g["origin_map"] == (-5505560.0, 3346245.0)


def test_glance7_tile_must_be_a_multiple_of_the_resolution():
    zeit.datacube_grid(projection="GLANCE7-EU", resolution=10)
    with pytest.raises(ValueError, match="multiple of RESOLUTION"):
        zeit.datacube_grid(projection="GLANCE7-EU", resolution=7)


# ---- the continent of a scene ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("lonlat, continents", [
    ((13.4, 52.5), ["EU"]),            # Berlin
    ((37.6, 55.7), ["EU"]),            # Moscow
    ((10.0, 20.0), ["AF"]),            # Sahara
    ((31.2, 30.0), ["AF"]),            # Cairo
    ((-47.9, -15.8), ["SA"]),          # Brasilia
    ((151.2, -33.9), ["OC"]),          # Sydney
    ((-74.0, 40.7), ["NA"]),           # New York
    ((116.4, 39.9), ["AS"]),           # Beijing
    ((0.0, -89.0), ["AN"]),            # the South Pole
    ((5, 34, 15, 46), ["AF", "EU"]),   # a box over the Mediterranean
])
def test_the_continents_of_a_scene(lonlat, continents):
    assert zeit.datacube_continents("GLANCE7", like=lonlat) == continents


def test_glance7_without_a_continent_takes_it_from_the_scene(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = zeit.datacube_grid(projection="GLANCE7", like=(13.4, 52.5))
        assert g["name"] == "GLANCE7-EU"
        with pytest.raises(ValueError, match="GLANCE7-AF, GLANCE7-EU"):
            zeit.datacube_grid(projection="GLANCE7", like=(5, 34, 15, 46))
    with pytest.raises(ValueError, match="like="):
        zeit.datacube_grid(projection="GLANCE7")


def test_the_scene_can_be_a_raster_with_its_own_crs(tmp_path):
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    path = tmp_path / "scene.tif"
    # 10 km box over Berlin in UTM 33N
    with rasterio.open(path, "w", driver="GTiff", width=10, height=10, count=1, dtype="uint8", crs="EPSG:32633",
                       transform=from_origin(385000, 5825000, 1000, 1000)) as dst:
        dst.write(np.zeros((1, 10, 10), "uint8"))
    assert zeit.datacube_continents("GLANCE7", like=path) == ["EU"]
    assert zeit.datacube_continents("GLANCE7", like=(385000, 5815000, 395000, 5825000, "EPSG:32633")) == ["EU"]


def test_tile_finder_is_forces():
    g = {"origin_map": (0.0, 0.0), "tile_size": (100.0, 100.0)}
    # tile_find of cube-cl.c: the origin and the interior are tile 0; an edge belongs to the tile on its left or below
    assert _tile_find(0, 0, g) == (0, 0)
    assert _tile_find(50, -50, g) == (0, 0)
    assert _tile_find(100, -100, g) == (0, 0)
    assert _tile_find(100.001, -100.001, g) == (1, 1)
    assert _tile_find(-0.001, 0.001, g) == (-1, -1)
    assert _tile_find(-100, 100, g) == (-1, -1)
    assert _tile_find(-100.001, 100.001, g) == (-2, -2)


def test_equi7_is_refused():
    with pytest.raises(NotImplementedError, match="CC BY-NC-SA"):
        zeit.datacube_grid(projection="EQUI7-EU")
    with pytest.raises(NotImplementedError):
        zeit.datacube_grid(projection="EQUI7")
