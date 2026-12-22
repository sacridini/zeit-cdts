"""The atmospheric correction of a Landsat scene (zeit._core.l2scene: describe_landsat, prepare_landsat, run_landsat) on a
small synthetic scene: the metadata, the TOA against zeit._core.landsat_l1.run, the products, the callables and the errors."""
import numpy as np
import pytest
from test_landsat_l1_core import mtl

from zeit import _core

l2 = _core.l2scene
NX, NY = 400, 360
OFF = 1
MTL, _ = mtl(8, nx=NX, ny=NY)
NB = 9


def geography(x, y):
    """The map as an affine function: about 19 E, 52 N (path 190, row 23; late morning at the time of the MTL)."""
    return 19.0 + (x - 185685.0) / 68000.0, 52.0 + (y - 6010215.0) / 111000.0


def corners():
    ulx, uly, res, nx, ny = l2.describe_landsat(MTL, "d", 3)["geo_grid"]
    ll = [geography(ulx + j * res, uly - i * res) for i in range(ny) for j in range(nx)]
    return np.array([p[0] for p in ll]), np.array([p[1] for p in ll])


def scene():
    """The digital numbers (rmul 2^-13, radd -0.25) of a surface inside a slanted swath, zeros around it."""
    rho = [0.10, 0.10, 0.09, 0.07, 0.32, 0.002, 0.20, 0.11]
    i, j = np.mgrid[0:NY, 0:NX]
    left = 10 + (NY - i) // 5
    inside = (i >= 8) & (i < NY - 8) & (j >= left) & (j < left + NX - 90)
    tex = 1 + ((i * 3 + j * 2) % 40) / 200
    bands = [np.where(inside, (r * tex * 0.7 + 0.25) * 8192, 0) for r in rho]
    bands.append(np.where(inside, 20000, 0))
    return np.stack(bands).astype(np.uint16).reshape(-1)


def params(**kw):
    p = {k: True for k in "domulti doenv doatmo dotopo dobrdf doaod odst ovzn ohot oaod owvp".split()}
    return p | {"wvp": 2.5, "n_jobs": 4} | kw


EMPTY_FLAGS, FLAT = np.zeros(0, np.int16), np.zeros(0, np.float32)


def run(p=None, to_geo=geography, **kw):
    lon, lat = corners()
    return l2.run_landsat(MTL, "d", 3, scene(), EMPTY_FLAGS, FLAT, lon, lat, to_geo, p or params(), **kw)


def test_describe():
    d = l2.describe_landsat(MTL, "d", 3)
    assert (d["res"], d["ncols"], d["nrows"], d["ulx"], d["uly"]) == (30.0, NX, NY, 185685.0, 6010215.0)
    assert (d["sensor"], d["lid"], d["tier"], d["dtype"], d["sat"]) == ("LND08", 8, 1, 16, 65535)
    assert (d["nb"], d["b_temp"], d["b_cirrus"]) == (9, 8, 5)
    assert d["date"] == (2026, 8, 9, 9, 43, 40) and d["refsys_id"] == "190023"
    assert d["geo_grid"] == (185685.0, 6010215.0, 5000.0, 3, 3)
    assert d["domains"][5] == "CIRRUS" and d["orig_band"][8] == "10" and d["fname"][0].startswith("d/")
    assert len(d["wavelength"]) == len(d["rsr_band"]) == 9


def test_prepare_is_the_level_1_with_the_sun_of_the_cells():
    lon, lat = corners()
    a = l2.prepare_landsat(MTL, "d", 3, scene(), lon, lat, geography, {"n_jobs": 4})
    assert a["qai"].shape == (NX * NY,) and a["toa"].shape == (NB * NX * NY,)
    # the cosine of the sun zenith of the cells, as the core takes it from the angle in float radians
    zen = run()["sun_zen"]
    cz = np.cos(np.radians(zen.astype(np.float64)).astype(np.float32).astype(np.float64)).astype(np.float32)
    ref = _core.landsat_l1.run(MTL, "d", 3, False, False, scene(), cz)
    np.testing.assert_array_equal(a["toa"], ref["toa"])
    np.testing.assert_array_equal(a["qai"] & OFF, ref["qai"] & OFF)


def test_run():
    r = run()
    assert r["boa_domain"] == ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"]
    assert r["boa"].shape == (6 * NX * NY,) and r["coarse_shape"] == (3, 3)
    on = (r["qai"] & OFF) == 0
    assert 0.5 < on.mean() < 1
    boa = r["boa"].reshape(6, -1)[:, on]
    assert ((boa > 0) & (boa < 6000)).mean() > 0.9
    assert (r["wvp"][on] == 2500).all() and (r["wvp"][~on] == -9999).all()
    assert r["vzn"][on].min() >= 0 and r["vzn"][on].min() < r["vzn"][on].max() < 1000
    np.testing.assert_array_equal(run(params(n_jobs=1))["boa"], r["boa"])


@pytest.mark.parametrize("call", ["prepare", "run"])
def test_the_exception_of_to_geo_reaches_python(call):
    def fail(x, y):
        raise KeyError("no projection")

    with pytest.raises(KeyError, match="no projection"):
        if call == "run":
            run(to_geo=fail)
        else:
            lon, lat = corners()
            l2.prepare_landsat(MTL, "d", 3, scene(), lon, lat, fail, {})


def test_to_geo_without_an_answer_is_an_error():
    with pytest.raises(ValueError, match="nadir line"):
        run(to_geo=lambda x, y: (np.nan, np.nan))


def test_the_toa_hook_gets_the_bands_of_the_sensor():
    seen = []

    def hook(toa, qai):
        seen.append((toa.shape, qai.shape))
        return toa, qai

    np.testing.assert_array_equal(run(toa_hook=hook)["boa"], run()["boa"])
    assert seen == [((NB * NX * NY,), (NX * NY,))]


def test_sizes_are_checked():
    with pytest.raises(ValueError, match="BRDF table needs 9 bands|brdf needs 9 bands"):
        run(brdf=np.ones(13 * 9, np.float32))
    with pytest.raises(ValueError, match="brdf needs 9 bands"):
        run(brdf=np.ones(10, np.float32))
    lon, lat = corners()
    with pytest.raises(ValueError, match="dn has"):
        l2.run_landsat(MTL, "d", 3, scene()[:-1], EMPTY_FLAGS, FLAT, lon, lat, geography, params())
    with pytest.raises(ValueError, match="geography needs"):
        l2.run_landsat(MTL, "d", 3, scene(), EMPTY_FLAGS, FLAT, lon[:-1], lat[:-1], geography, params())
