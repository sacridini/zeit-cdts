"""The cloud, shadow and snow buffers of ``level2`` (FORCE's CLOUD_BUFFER, SHADOW_BUFFER and SNOW_BUFFER) on small hand-made masks.

``zeit._core.fmask_run.to_qai`` makes the QAI flags from the Fmask layers; the buffer is FORCE's midpoint circle
(``buffer_`` of ``imagefuns-cl.c``) with the radius ``int(metres / resolution)`` in pixels.
"""
import numpy as np
import pytest

from zeit import _core
from zeit import _level2

fr = _core.fmask_run

SHD, SNW, WTR = 3, 4, 5  # bit positions of the QAI (qai.rs): the cloud state is bits 1-2
N = 61  # the 20 m grid, 61 x 61 (122 x 122 pixels of 10 m)


def layers():
    z = lambda: np.zeros(N * N, np.uint8)
    return dict(mask=np.ones(N * N, np.uint8), pcloud=z(), water=z(), psnow=z(), pshadow=z())


def qai(ly, cloud=300.0, shadow=0.0, snow=0.0, factor=2, res=20.0):
    q = fr.to_qai(N, N, factor, res, ly["mask"], ly["pcloud"], ly["water"], ly["psnow"], ly["pshadow"], cloud, 1, shadow, snow)
    n = N * factor
    return np.asarray(q).reshape(n, n)


def state(q):
    return (q >> 1) & 3


def bit(q, b):
    return ((q >> b) & 1).astype(bool)


def one(ly, key, i, j):
    ly[key].reshape(N, N)[i, j] = 1


def test_the_default_is_the_same_as_before_the_new_buffers():
    ly = layers()
    one(ly, "pcloud", 30, 30)
    one(ly, "pshadow", 30, 40)
    one(ly, "psnow", 10, 10)
    one(ly, "water", 50, 50)
    ly["mask"].reshape(N, N)[0, :3] = 0
    a = fr.to_qai(N, N, 2, 20.0, ly["mask"], ly["pcloud"], ly["water"], ly["psnow"], ly["pshadow"], 300.0, 1)
    assert np.array_equal(a, fr.to_qai(N, N, 2, 20.0, ly["mask"], ly["pcloud"], ly["water"], ly["psnow"], ly["pshadow"], 300.0, 1, 0.0, 0.0))
    # the QAI of the old code: the cloud ring of 30 pixels, the shadow, snow and water as classes, no other buffer
    q = np.asarray(a).reshape(2 * N, 2 * N)
    assert (state(q) == 2).sum() == 4
    assert bit(q, SHD).sum() == 4 and bit(q, SNW).sum() == 4 and bit(q, WTR).sum() == 4


def test_the_cloud_buffer_radius_in_pixels_is_truncated_and_zero_switches_it_off():
    ly = layers()
    one(ly, "pcloud", 30, 30)  # the 10 m block rows 60-61, cols 60-61
    ring = lambda m: (state(qai(ly, cloud=m)) == 1)
    # 100 m / 10 m = 10 pixels from the block: the axis point at distance 10 is in, 11 is out
    q = ring(100.0)
    assert q[60, 61 + 10] and not q[60, 61 + 11] and q[60, 60 - 10] and not q[60, 60 - 11]
    # 109 m truncates to 10 pixels (the old code rounded to 11)
    assert np.array_equal(ring(109.0), q)
    assert ring(110.0)[60, 61 + 11] and not ring(110.0)[60, 61 + 12]
    assert not ring(9.9).any()  # less than a pixel: off
    assert not ring(0.0).any()


def test_the_cloud_buffer_has_the_midpoint_circle_shape():
    ly = layers()
    one(ly, "pcloud", 30, 30)
    q = state(qai(ly, cloud=50.0))
    # 5 pixels of 10 m around a block of 2 x 2: the ring of FORCE's buffer, equal to zeit.buffer_mask(force=True)
    core = (state(qai(ly, cloud=0.0)) == 2)
    expected = np.asarray(_buffer(core, 5))
    assert np.array_equal(q > 0, expected)
    # a disc: not a square, the corner of the 5 x 5 square is out
    assert not q[60 - 5, 60 - 5] and q[60 - 5, 60]


def _buffer(mask, r):
    import zeit

    return zeit.buffer_mask(mask, r, units="px", force=True, n_jobs=1)


def test_the_shadow_buffer_sets_the_shadow_bit_and_zero_is_off():
    ly = layers()
    one(ly, "pshadow", 30, 30)
    base = qai(ly)
    assert bit(base, SHD).sum() == 4
    q = qai(ly, shadow=60.0)  # 6 pixels
    assert np.array_equal(bit(q, SHD), np.asarray(_buffer(_block(60, 61), 6)))
    assert bit(q, SHD)[60, 61 + 6] and not bit(q, SHD)[60, 61 + 7]
    assert not (state(q) > 0).any() and not bit(q, SNW).any()  # only the shadow bit
    assert np.array_equal(qai(ly, shadow=0.0), base)


def _block(i, j):
    m = np.zeros((2 * N, 2 * N), bool)
    m[i:i + 2, j - 1:j + 1] = True
    return m


def test_the_snow_buffer_sets_the_snow_bit_and_zero_is_off():
    ly = layers()
    one(ly, "psnow", 30, 30)
    q = qai(ly, snow=30.0)  # 3 pixels
    assert np.array_equal(bit(q, SNW), np.asarray(_buffer(_block(60, 61), 3)))
    assert bit(q, SNW)[60, 61 + 3] and not bit(q, SNW)[60, 61 + 4]
    assert not bit(q, SHD).any()
    assert np.array_equal(qai(ly, snow=0.0), qai(ly))


def test_the_buffered_shadow_and_snow_are_independent_of_the_cloud_and_of_each_other():
    ly = layers()
    one(ly, "pcloud", 30, 30)
    one(ly, "pshadow", 30, 33)
    one(ly, "psnow", 30, 33)  # snow under the shadow
    one(ly, "water", 30, 36)
    plain = qai(ly, cloud=0.0)
    # the old rule: shadow over snow over water, nothing under the confident cloud
    assert bit(plain, SHD)[60, 66] and not bit(plain, SNW)[60, 66]
    q = qai(ly, cloud=0.0, shadow=20.0, snow=20.0)
    assert bit(q, SHD)[60, 66] and bit(q, SNW)[60, 66]  # both bits with the buffers
    # the ring of the shadow reaches the confident cloud (3 pixels west of the block at 66)... and sets the bit on it as FORCE does
    q2 = qai(ly, cloud=0.0, shadow=60.0)
    assert state(q2)[60, 60] == 2 and bit(q2, SHD)[60, 60]
    # water is not buffered
    ly2 = layers()
    one(ly2, "water", 30, 30)
    assert bit(qai(ly2, shadow=100.0, snow=100.0), WTR).sum() == 4


def test_the_ring_of_the_cloud_keeps_the_buffered_shadow_and_off_pixels_get_nothing():
    ly = layers()
    one(ly, "pcloud", 30, 30)
    one(ly, "pshadow", 30, 34)
    ly["mask"].reshape(N, N)[30, 35] = 0
    q = qai(ly, cloud=100.0, shadow=20.0)
    assert state(q)[60, 68] == 1 and bit(q, SHD)[60, 68]  # the ring and the shadow
    assert q[60, 70] == 1 and q[61, 71] == 1  # the off pixel: only the off bit
    assert bit(q, SHD).sum() > 4


def test_an_edge_pixel_loses_its_buffered_shadow_as_in_force_but_not_the_core_without_a_buffer():
    ly = layers()
    one(ly, "pshadow", 1, 1)
    assert bit(qai(ly), SHD).sum() == 4
    assert bit(qai(ly, shadow=60.0), SHD).sum() == 0  # FORCE's buffer_ replaces the layer, a pixel within r of the edge is lost


def test_the_radius_follows_the_grid():
    ly = layers()
    one(ly, "psnow", 30, 30)
    a = qai(ly, snow=40.0, factor=1, res=20.0)  # 2 pixels of 20 m
    b = qai(ly, snow=40.0, factor=2, res=20.0)  # 4 pixels of 10 m
    assert bit(a, SNW)[30, 30 + 2] and not bit(a, SNW)[30, 30 + 3]
    assert bit(b, SNW)[60, 61 + 4] and not bit(b, SNW)[60, 61 + 5]


# --- the Python side ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf"), -0.5])
def test_negative_and_not_finite_buffers_are_errors(bad):
    for name in ("cloud_buffer", "shadow_buffer", "snow_buffer", "cirrus_buffer"):
        with pytest.raises(ValueError, match=name):
            _level2._buffer_m(name, bad)


@pytest.mark.parametrize("bad", ["300", None, True, [1]])
def test_a_buffer_that_is_not_a_number_is_a_type_error(bad):
    with pytest.raises(TypeError, match="cloud_buffer"):
        _level2._buffer_m("cloud_buffer", bad)


def test_integers_and_zero_are_fine():
    assert _level2._buffer_m("snow_buffer", 30) == 30.0 and _level2._buffer_m("snow_buffer", 0) == 0.0
    assert _level2._buffer_m("snow_buffer", np.float32(30)) == 30.0


def test_level2_has_the_parameters_with_their_defaults():
    import inspect

    p = inspect.signature(_level2.level2).parameters
    assert (p["cloud_buffer"].default, p["shadow_buffer"].default, p["snow_buffer"].default) == (300.0, 90.0, 30.0)
    q = inspect.signature(_level2.fmask_flags).parameters
    assert (q["cloud_buffer"].default, q["shadow_buffer"].default, q["snow_buffer"].default) == (300.0, 90.0, 30.0)
    from zeit import _level2_series as s

    assert (p["cirrus"].default, p["cirrus_buffer"].default) == (True, 0.0)
    assert list(p)[-2:] == ["cirrus", "cirrus_buffer"]
    assert s._BUFFER_DEFAULTS == {k: p[k].default for k in ("cloud_buffer", "shadow_buffer", "snow_buffer", "cirrus", "cirrus_buffer")}


def test_level2_series_accepts_the_buffers_in_level2_kw_and_the_digest_depends_on_them():
    from zeit import _level2_series as s

    s._check_level2_kw({"cloud_buffer": 150.0, "shadow_buffer": 90.0, "snow_buffer": 30.0})
    d0 = s._digest({}, "d")
    d1 = s._digest({"shadow_buffer": 60.0}, "d")
    assert d0 != d1
    # the digest has the effective buffers: the defaults spelled out are the same, the old defaults (0, 0) are not
    assert d0 == s._digest({"shadow_buffer": 90.0, "snow_buffer": 30.0, "cloud_buffer": 300.0}, "d")
    assert d0 != s._digest({"shadow_buffer": 0.0, "snow_buffer": 0.0}, "d")
    assert s._effective_kw({"topography": False}) == {"topography": False, "cloud_buffer": 300.0, "shadow_buffer": 90.0,
                                                      "snow_buffer": 30.0, "cirrus": True, "cirrus_buffer": 0.0}


def test_a_folder_written_before_the_new_defaults_is_not_reused(tmp_path):
    import hashlib
    import json

    from zeit import _level2_series as s

    old = hashlib.sha256(json.dumps({"level2_kw": {"topography": False}, "dem": "glo30"}, sort_keys=True).encode()).hexdigest()
    assert old != s._digest({"topography": False}, "glo30")
    # asking for the values of then (shadow and snow 0, cloud 300, no cirrus) takes the old folder again
    then = {"topography": False, "cirrus": False}
    assert old == s._digest({**then, "shadow_buffer": 0.0, "snow_buffer": 0}, "glo30")
    assert old == s._digest({**then, "shadow_buffer": 0, "snow_buffer": 0, "cloud_buffer": 300}, "glo30")
    assert old != s._digest({**then, "shadow_buffer": 0.0}, "glo30")       # snow 30, the new default
    assert old != s._digest({**then, "shadow_buffer": 0, "snow_buffer": 0, "cloud_buffer": 150}, "glo30")
    assert old != s._digest({"topography": False, "shadow_buffer": 0, "snow_buffer": 0}, "glo30")  # with the cirrus


def test_the_digest_without_cirrus_is_the_one_of_before_the_detection():
    from zeit import _level2_series as s

    # the values of the code before the detection existed
    before = [({}, "glo30", "646268ef8a7d3814e8a01f90c3510e9db1bb4f31268f79a56389ae86277b0470"),
              ({"topography": False}, "glo30", "99def171235169253dec521cd592bc45616b938d4488eba8c902855af9bb92b6"),
              ({"shadow_buffer": 0, "snow_buffer": 0}, "glo30", "40af359e9317e9a842d7d02e7c54579ef788fc9cc633513182cbd9d883d0d2f9"),
              ({"brdf": False}, "dem.tif", "347ac9bd23d6136403d64f57e2270943db90560fda6797ec4e01592fc7107f79")]
    for kw, dem, digest in before:
        assert s._digest({**kw, "cirrus": False}, dem) == digest
        assert s._digest({**kw, "cirrus": False, "cirrus_buffer": 120.0}, dem) == digest
        assert s._digest(kw, dem) != digest
        assert s._digest(kw, dem) == s._digest({**kw, "cirrus": True, "cirrus_buffer": 0}, dem)
        assert s._digest({**kw, "cirrus_buffer": 120.0}, dem) != s._digest(kw, dem)
