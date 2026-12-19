"""The Landsat branch of the Fmask 4.7 port (zeit._core.fmask_run.run_fmask with ``sensor`` and ``bt``): the binding on a small
synthetic Landsat scene (TOA times 10000, BT in degrees Celsius times 100, as FORCE and zeit.read_landsat_l1). The comparison with
the original .m files in GNU Octave is benchmarks/vs_originals/fmask4_landsat.py; this tests the contract of the binding."""
import numpy as np
import pytest

from zeit import _core

fr = _core.fmask_run
fl = _core.fmask_landsat
F32 = np.float32
ROWS = COLS = 260


def scene(cirrus=True):
    """Land (warm), a bright cold cloud and its dark shadow, water, snow (a flat one: Fmask calls it cloud)."""
    rng = np.random.default_rng(3)
    shp = (ROWS, COLS)
    noise = lambda: (1 + 0.02 * rng.standard_normal(shp)).astype(F32)
    b = dict(blue=400 * noise(), green=650 * noise(), red=500 * noise(), nir=2500 * noise(), swir1=1500 * noise(), swir2=800 * noise(), cirrus=20 * noise())
    bt = (2800 + 30 * rng.standard_normal(shp)).astype(F32)
    cl = np.zeros(shp, bool)
    cl[40:90, 40:100] = True
    for k, v in dict(blue=4200, green=4400, red=4300, nir=4200, swir1=3000, swir2=2200, cirrus=600).items():
        b[k][cl] = v * noise()[cl]
    bt[cl] = 300.0
    sh = np.zeros(shp, bool)
    sh[60:110, 70:130] = True
    sh &= ~cl
    for k in ("nir", "swir1", "swir2"):
        b[k][sh] *= 0.4
    wt = np.zeros(shp, bool)
    wt[150:220, 20:120] = True
    for k, v in dict(blue=700, green=550, red=350, nir=200, swir1=80, swir2=40, cirrus=12).items():
        b[k][wt] = v
    bt[wt] = 2000.0
    sn = np.zeros(shp, bool)
    sn[150:220, 160:240] = True
    for k, v in dict(blue=5500, green=6000, red=5800, nir=5000, swir1=900, swir2=400, cirrus=20).items():
        b[k][sn] = v
    bt[sn] = -400.0
    b = {k: np.rint(v).astype(F32) for k, v in b.items()}
    if not cirrus:
        b["cirrus"] = np.empty(0, F32)
    b = {k: np.ascontiguousarray(v).ravel() for k, v in b.items()}
    z = np.zeros(ROWS * COLS, np.uint8)
    return b, np.rint(bt).ravel().astype(F32), z


def run(sensor, cirrus, **kw):
    b, bt, z = scene(cirrus)
    e = np.empty(0, F32)
    return fr.run_fmask(ROWS, COLS, b["blue"], b["green"], b["red"], b["nir"], b["swir1"], b["swir2"], b["cirrus"], z, z, z, e, e, 35.0, 150.0, True, True,
                        sensor=sensor, bt=bt, **kw)


@pytest.mark.parametrize("sensor,cirrus", [("L_OLI_TIRS", True), ("L_ETM_PLUS", False), ("L_TM", False)])
def test_landsat_run_finds_cloud_water_and_shadow(sensor, cirrus):
    r = run(sensor, cirrus)
    cs = np.asarray(r["cs_final"]).reshape(ROWS, COLS)
    assert not r["few_clear"]
    assert (cs[50:80, 50:90] == 4).mean() > 0.9           # cloud
    assert (cs[160:210, 30:110] == 1).mean() > 0.9        # water
    assert (cs == 2).sum() > 100                           # some shadow was matched


def test_landsat_results_depend_on_the_bt():
    # Landsat 5, no cirrus band: where the BT is above 27 C (bt < 2700 fails) there is no potential cloud pixel
    b, bt, z = scene(False)
    e = np.empty(0, F32)
    args = (ROWS, COLS, b["blue"], b["green"], b["red"], b["nir"], b["swir1"], b["swir2"], b["cirrus"], z, z, z, e, e, 35.0, 150.0, True, False)
    cold = fr.run_fmask(*args, sensor="L_TM", bt=bt)
    hot = fr.run_fmask(*args, sensor="L_TM", bt=np.full_like(bt, 3000.0))
    assert int(np.asarray(cold["pcloud"]).sum()) > 1000
    assert int(np.asarray(hot["pcloud"]).sum()) == 0


def test_landsat_needs_bt_and_the_sentinel_2_refuses_it():
    b, bt, z = scene(True)
    e = np.empty(0, F32)
    args = (ROWS, COLS, b["blue"], b["green"], b["red"], b["nir"], b["swir1"], b["swir2"], b["cirrus"], z, z, z, e, e, 35.0, 150.0, True, False)
    with pytest.raises(ValueError):
        fr.run_fmask(*args, sensor="L_OLI_TIRS")
    with pytest.raises(ValueError):
        fr.run_fmask(*args, sensor="S_MSI", bt=bt)
    with pytest.raises(ValueError):
        fr.run_fmask(*args, sensor="L_XX", bt=bt)


def test_landsat_without_cirrus_is_only_for_the_sensors_without_it():
    b, bt, z = scene(False)
    e = np.empty(0, F32)
    args = (ROWS, COLS, b["blue"], b["green"], b["red"], b["nir"], b["swir1"], b["swir2"], b["cirrus"], z, z, z, e, e, 35.0, 150.0, True, False)
    with pytest.raises(ValueError):
        fr.run_fmask(*args, sensor="L_OLI_TIRS", bt=bt)
    fr.run_fmask(*args, sensor="L_TM", bt=bt)


def test_the_parameters_of_the_sensors():
    assert fl.parameters("L_OLI_TIRS")[3:8] == [0.3, 17.5, 0.0, 90.0, 30.0]
    for s in ("L_TM", "L_ETM_PLUS"):
        assert fl.parameters(s)[3:8] == [0.0, 10.0, 0.0, 150.0, 30.0]
    with pytest.raises(ValueError):
        fl.parameters("nope")


def test_graythresh_and_quantile_follow_matlab():
    v = np.concatenate([np.zeros(50), np.ones(50)]).astype(F32)
    assert 0.0 < fl.graythresh(v) < 1.0
    # quantile (x, p) of MATLAB: the value at the position p * n + 0.5 of the sorted data, the ends held
    x = np.array([1, 2, 3, 4], F32)
    assert fl.quantile(x, 0.5) == pytest.approx(2.5)
    assert fl.quantile(x, 0.0) == 1.0 and fl.quantile(x, 1.0) == 4.0
