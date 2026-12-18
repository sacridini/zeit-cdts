"""zeit.screen_noise (FORCE's ABOVE_NOISE / BELOW_NOISE filter of the quality masks), against a literal Python port of
FORCE's C, against the masks FORCE's own function gave (tests/data/force_noise_c.npz, made by
benchmarks/vs_originals/force_noise.py) and on series made by hand."""
import math

import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import zeit
from zeit._tsa import _force_calendar

NODATA = -9999
DATES = pd.date_range("2020-01-01", periods=20, freq="5D")


def base(n=20):
    """1000, 1010, 1000, ...: a little noise (a series without any has the noise 0, and nothing is restored)."""
    return np.array([1000 + 10 * (i % 2) for i in range(n)], dtype=np.int16)


def screen(dat, valid=None, dates=DATES, **kw):
    """The mask of one series (int16 values, as they are: scale is not set)."""
    dat = np.asarray(dat)
    valid = np.ones(len(dat), bool) if valid is None else np.asarray(valid, bool)
    out = zeit.screen_noise(dat.reshape(-1, 1, 1), valid.reshape(-1, 1, 1), dates=dates, n_jobs=1, **kw)
    return out.values.reshape(-1), out.attrs


# ---------------------------------------------------------------------------
# A literal port of FORCE's screen_noise (quality-hl.c:156-372), the oracle
# ---------------------------------------------------------------------------

def _cdiv(a, b):
    """C's int division: truncated towards zero."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


def force_screen_noise(dat, msk, ce, above, below, nodata=NODATA):
    """FORCE's screen_noise on one series: dat int16, msk bool, ce int. Returns the new mask."""
    f32 = np.float32
    dat = [int(x) for x in np.asarray(dat, np.int16)]
    msk = [bool(x) for x in msk]
    nt = len(dat)
    above, below = f32(above), f32(below)
    if above == 0 and below == 0:
        return msk
    if nt < 3:
        return msk
    int_max = f32(2147483647)

    def y_hat_of(m, left, right):
        if ce[right] == ce[left]:
            return f32(abs(dat[m] - (dat[right] - dat[left]) / 2.0))
        return f32(float(abs(dat[m] - _cdiv(dat[right] - dat[left], ce[right] - ce[left]) * (ce[m] - ce[left])
                             - dat[left])))

    removed = [False] * nt
    rel_noise = int_max
    noise = int_max
    n = nt
    while rel_noise > above and n > 2:
        t_left = t_right = t_first = t_last = 0
        n = 0
        maxr = f32(0)
        ssqr = f32(0)
        t_maxr = 0
        for t_mid in range(1, nt - 1):
            if not msk[t_mid]:
                continue
            valid_left = valid_right = False
            t = t_left
            while t < nt:
                if msk[t]:
                    if t < t_mid:
                        t_left = t
                        if not valid_left:
                            t_first = t
                        valid_left = True
                    elif t > t_mid:
                        if not valid_right:
                            t_right = t
                            t_last = t
                            valid_right = True
                        else:
                            t_last = t
                            break
                t += 1
            if not valid_left or not valid_right:
                continue
            y_hat = y_hat_of(t_mid, t_left, t_right)
            t_max = t_mid
            if t_left == t_first and abs(dat[t_left] - dat[t_right]) > abs(dat[t_mid] - dat[t_right]):
                t_max = t_left
            elif t_right == t_last and abs(dat[t_left] - dat[t_right]) > abs(dat[t_mid] - dat[t_left]):
                t_max = t_right
            if y_hat > maxr:
                maxr = y_hat
                t_maxr = t_max
            ssqr = f32(ssqr + f32(y_hat * y_hat))
            n += 1
        if n < 2:
            continue
        noise = f32(math.sqrt(float(f32(ssqr / f32(n)))))
        with np.errstate(all="ignore"):
            rel_noise = f32(maxr / noise)
        if rel_noise > above:
            msk[t_maxr] = False
            removed[t_maxr] = True
    if noise == int_max:
        return msk
    t_left = 0
    for t_mid in range(1, nt - 1):
        if msk[t_mid] or dat[t_mid] == nodata or removed[t_mid]:
            continue
        valid_left = valid_right = False
        t = t_left
        while t < nt:
            if msk[t]:
                if t < t_mid:
                    t_left = t
                    valid_left = True
                elif t > t_mid:
                    t_right = t
                    valid_right = True
                    break
            t += 1
        if not valid_left or not valid_right:
            continue
        y_hat = y_hat_of(t_mid, t_left, t_right)
        with np.errstate(all="ignore"):
            rel_noise = f32(y_hat / noise)
        if rel_noise < below:
            msk[t_mid] = True
    return msk


def random_series(rng, nt):
    """A series with clouds, spikes, holes, no-data and repeated days: values, mask and ce."""
    ce = np.sort(rng.integers(0, 400, nt)) + 2015 * 365
    if rng.random() < 0.5:
        ce[rng.integers(0, nt, 2)] = ce[0]
        ce = np.sort(ce)
    level = rng.uniform(200, 1500)
    noise = rng.choice([0.0, 5.0, 30.0, 80.0, 200.0])
    y = level + 300 * np.sin(ce / 58.0) + rng.normal(0, noise, nt)
    y += (rng.random(nt) < rng.choice([0.0, 0.05, 0.15])) * rng.choice([-1, 1], nt) * rng.uniform(300, 3000, nt)
    cloud = rng.random(nt) < rng.choice([0.0, 0.2, 0.5])
    y = np.where(cloud, y + rng.uniform(500, 4000, nt), y)
    msk = ~(cloud & (rng.random(nt) < 0.85)) & ~(rng.random(nt) < rng.choice([0.0, 0.1, 0.4]))
    dat = np.clip(np.trunc(y), -32768, 32767).astype(np.int16)
    nd = rng.random(nt) < rng.choice([0.0, 0.0, 0.1])
    dat[nd] = NODATA
    msk &= ~nd
    return dat, msk, ce


def run_core(dat, msk, ce, above=3.0, below=1.0, arithmetic="force"):
    from zeit import _core

    out, removed, restored = _core.tsa.screen_noise_batch(
        np.ascontiguousarray(dat.reshape(1, -1)), np.ascontiguousarray(msk.reshape(1, -1)),
        np.asarray(ce, np.int32), above, below, NODATA, arithmetic, 1)
    return out.reshape(-1), removed, restored


# ---------------------------------------------------------------------------
# By hand
# ---------------------------------------------------------------------------

def test_a_spike_is_removed():
    dat = base()
    dat[5] += 2000
    out, attrs = screen(dat)
    assert not out[5] and out.sum() == 19
    assert attrs["removed"] == 1 and attrs["restored"] == 0


def test_a_dip_is_removed():
    dat = base()
    dat[11] -= 900
    out, attrs = screen(dat)
    assert not out[11] and out.sum() == 19
    assert attrs["removed"] == 1


def test_a_masked_observation_that_fits_is_restored():
    dat = base()
    dat[8] += 2000                          # a spike, which gives the noise its size
    dat[5] = 1005                           # on the line of the valid 3 and 6 (1010 and 1000)
    valid = np.ones(20, bool)
    valid[5] = False
    out, attrs = screen(dat, valid)
    assert out[5] and not out[8]
    assert attrs["removed"] == 1 and attrs["restored"] == 1


def test_a_masked_observation_that_does_not_fit_stays_masked():
    dat = base()
    dat[8] += 2000
    dat[5] = 1400                           # a cloud the QAI found
    valid = np.ones(20, bool)
    valid[5] = False
    out, attrs = screen(dat, valid)
    assert not out[5] and attrs["restored"] == 0


def test_nodata_is_never_restored():
    dat = base()
    dat[8] += 2000
    dat[5] = NODATA
    valid = np.ones(20, bool)
    valid[5] = False
    out, _ = screen(dat, valid)
    assert not out[5]


def test_nan_is_nodata_and_never_restored():
    refl = base().astype(float) / 10000
    refl[8] += 0.2
    refl[5] = np.nan
    valid = np.ones(20, bool)
    valid[5] = False
    out = zeit.screen_noise(refl.reshape(-1, 1, 1), valid.reshape(-1, 1, 1), dates=DATES, scale=10000, n_jobs=1)
    assert not out.values[5, 0, 0] and not out.values[8, 0, 0]


def test_the_first_and_the_last_can_be_the_candidate():
    dat = base()
    dat[0], dat[1] = 5000, 1200
    out, _ = screen(dat)
    assert not out[0]
    dat = base()
    dat[19], dat[18] = 5000, 1200
    out, _ = screen(dat)
    assert not out[19]


def test_the_first_and_the_last_are_never_restored():
    dat = base()
    dat[8] += 2000
    valid = np.ones(20, bool)
    valid[0] = valid[19] = False
    out, _ = screen(dat, valid)
    assert not out[0] and not out[19]


def test_both_limits_at_zero_is_the_identity():
    dat = base()
    dat[5] += 2000
    valid = np.ones(20, bool)
    valid[3] = False
    out, attrs = screen(dat, valid, above=0, below=0)
    assert (out == valid).all() and attrs["removed"] == 0 and attrs["restored"] == 0


def test_fewer_than_three_dates_change_nothing():
    out, _ = screen([1000, 5000], [True, True], dates=DATES[:2])
    assert out.tolist() == [True, True]
    out, _ = screen([1000, 5000, 1000], [True, True, True], dates=DATES[:3])
    assert out.tolist() == [True, True, True]      # one residual: no noise, nothing removed


def test_above_zero_and_below_positive_empties_the_series_as_force_does():
    rng = np.random.default_rng(3)
    dat = (1000 + rng.integers(-50, 50, 20)).astype(np.int16)
    out, attrs = screen(dat, above=0, below=1)
    assert out.sum() <= 3 and attrs["removed"] >= 15


def test_below_zero_removes_but_restores_nothing():
    dat = base()
    dat[5] += 2000
    valid = np.ones(20, bool)
    valid[10] = False
    out, attrs = screen(dat, valid, below=0)
    assert not out[5] and not out[10] and attrs["restored"] == 0


def test_the_same_day_uses_the_slip_of_force_and_the_mean_in_float():
    # three observations on one day (Sentinel-2A and 2B): E = 1000, M = 1010, D = 1000. FORCE: |M - (D - E) / 2| = 1010,
    # an outlier; the mean (D + E) / 2 gives 10, as for the rest.
    dates = list(DATES[:10]) + [DATES[10]] * 3 + list(DATES[11:])[:7]
    dat = base()
    dat[10], dat[11], dat[12] = 1000, 1010, 1000
    f, _ = screen(dat, dates=dates, arithmetic="force")
    g, _ = screen(dat, dates=dates, arithmetic="float")
    assert not f.all() and g.all()


def test_the_integer_slope_of_force_and_the_float_slope_differ():
    # a straight line of 7 per 4 days: the slope between neighbours 8 days apart is 14 / 8, which FORCE truncates to 1,
    # so every residual is 3 (the noise) and a bump of 3 hides in it; in float the line is exact and the bump stands out
    ce = np.arange(20, dtype=np.int32) * 4
    dat = (1000 + 7 * np.arange(20)).astype(np.int16)
    dat[9] += 3
    valid = np.ones(20, bool)
    _, removed_force, _ = run_core(dat, valid, ce, arithmetic="force")
    _, removed_float, _ = run_core(dat, valid, ce, arithmetic="float")
    assert (removed_force, removed_float) == (0, 1)
    assert (run_core(dat, valid, ce, arithmetic="force")[0] ==
            np.array(force_screen_noise(dat, valid, ce, 3.0, 1.0))).all()


def test_the_force_calendar():
    idx = pd.DatetimeIndex(["2020-02-28", "2020-02-29", "2020-03-01", "2020-12-30", "2020-12-31", "2021-01-01",
                            "2021-12-31", "2021-03-01"])
    ce = _force_calendar(idx)
    assert ce[0] == 2020 * 365 + 59 and ce[1] == ce[2] == 2020 * 365 + 60   # 29 February shares day 60 with 1 March
    assert ce[4] == 2020 * 365 + 365 and ce[5] - ce[4] == 1                 # 31 December of a leap year is day 365
    assert ce[6] == 2021 * 365 + 365 and ce[7] == 2021 * 365 + 60
    assert ce.dtype == np.int32


def test_the_leap_day_and_the_new_year_do_not_collide():
    # 31 December of a leap year and 1 January: consecutive days (ce differs by 1), no same-day branch
    dates = pd.date_range("2020-12-10", periods=20, freq="D")
    assert (np.diff(_force_calendar(dates)) == 1).all()
    dates = pd.DatetimeIndex(list(pd.date_range("2020-02-20", periods=12, freq="D")))
    assert len(set(_force_calendar(dates))) == 11                              # 29 February and 1 March are one day


# ---------------------------------------------------------------------------
# The oracle: a literal port of the C, in Python
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1])
def test_equals_the_literal_port_on_random_series(seed):
    rng = np.random.default_rng(seed)
    changed = 0
    n = 1100
    for _ in range(n):
        nt = int(rng.integers(3, 41))
        dat, msk, ce = random_series(rng, nt)
        for above, below in ((3.0, 1.0), (2.0, 0.5)) if rng.random() < 0.3 else ((3.0, 1.0),):
            want = np.array(force_screen_noise(dat, msk, ce, above, below))
            got, removed, restored = run_core(dat, msk, ce, above, below)
            assert (got == want).all(), (dat.tolist(), msk.tolist(), ce.tolist(), got.tolist(), want.tolist())
            assert removed == int((msk & ~want).sum()) and restored == int((~msk & want).sum())
            changed += int((want != msk).any())
    assert changed > n // 4        # the cases do exercise the filter


def test_equals_the_masks_of_forces_own_function():
    """tests/data/force_noise_c.npz: series, dates and the masks of FORCE 3.11.00's screen_noise (the harness of
    benchmarks/vs_originals/force_noise/), 2000 series."""
    from pathlib import Path

    z = np.load(Path(__file__).parent / "data" / "force_noise_c.npz")
    total = 0
    for i in range(int(z["n"])):
        dat, valid, ref, dates = z[f"dat{i}"], z[f"valid{i}"], z[f"c{i}"], pd.DatetimeIndex(z[f"dates{i}"])
        assert (z[f"ce{i}"] == _force_calendar(dates)).all()
        n_pixels, nt = dat.shape
        cube = xr.DataArray(dat.T.reshape(nt, 1, n_pixels), dims=("time", "y", "x"))
        out = zeit.screen_noise(cube, valid.T.reshape(nt, 1, n_pixels), above=float(z["above"]),
                                below=float(z["below"]), dates=dates, n_jobs=2)
        got = out.values.reshape(nt, n_pixels).T
        assert (got == ref).all(), f"case {i}: {int((got != ref).any(axis=1).sum())} series differ"
        total += n_pixels
    assert total >= 2000


# ---------------------------------------------------------------------------
# Inputs: dask, scale, the band, a one-band cube, validation
# ---------------------------------------------------------------------------

def _cube(rng, nt=24, ny=5, nx=4, bands=None):
    """Reflectance (0-1) cubes: (time, band, y, x) with spikes, and the QA mask (time, y, x)."""
    dates = pd.date_range("2021-03-01", periods=nt, freq="6D")
    shape = (nt, len(bands), ny, nx) if bands else (nt, ny, nx)
    refl = np.round(rng.uniform(0.05, 0.25, shape), 4)
    flat = refl.reshape(nt, -1)
    flat[rng.random(flat.shape) < 0.05] += 0.3
    valid = rng.random((nt, ny, nx)) < 0.8
    dims = ("time", "band", "y", "x") if bands else ("time", "y", "x")
    coords = {"time": dates, "y": np.arange(ny)[::-1] + 0.5, "x": np.arange(nx) + 0.5}
    if bands:
        coords["band"] = bands
    return xr.DataArray(refl, dims=dims, coords=coords), xr.DataArray(
        valid, dims=("time", "y", "x"), coords={k: coords[k] for k in ("time", "y", "x")})


def test_dask_input_gives_the_same_mask_and_stays_lazy():
    cube, valid = _cube(np.random.default_rng(5))
    want = zeit.screen_noise(cube, valid, scale=10000, n_jobs=2)
    lazy = zeit.screen_noise(cube.chunk({"time": 6, "y": 2, "x": 2}), valid.chunk({"time": 6, "y": 2, "x": 2}),
                             scale=10000, n_jobs=2)
    assert lazy.chunks is not None and len(lazy.chunks[0]) == 1          # time in one chunk
    assert (lazy.compute().values == want.values).all()
    assert (lazy.time.values == want.time.values).all()
    assert want.attrs["removed"] > 0 and "removed" not in lazy.attrs
    # numpy input with dates, in chunks
    arr = zeit.screen_noise(cube.values, valid.values, dates=cube.time.values, scale=10000, chunks=(-1, 2, 2),
                            n_jobs=2)
    assert (arr.compute().values == want.values).all()


def test_scale_takes_a_float_cube_to_the_scale_of_force_and_truncates():
    cube, valid = _cube(np.random.default_rng(6))
    ints = np.trunc(cube.values.astype(np.float64) * 10000).astype(np.int16)
    a = zeit.screen_noise(cube, valid, scale=10000, n_jobs=1)
    b = zeit.screen_noise(xr.DataArray(ints, dims=cube.dims, coords=cube.coords), valid, n_jobs=1)
    assert (a.values == b.values).all()
    # without scale, a float cube of 0-1 is truncated to 0: the series is flat and nothing is removed
    c = zeit.screen_noise(cube, valid, n_jobs=1)
    assert (c.values == valid.values).all()


def test_the_float_integers_pass_as_they_are():
    dat = base().astype(np.float32)
    dat[5] += 2000
    out, attrs = screen(dat)
    assert not out[5] and attrs["removed"] == 1


def test_the_band_is_chosen_by_role_name_or_position():
    rng = np.random.default_rng(7)
    cube, valid = _cube(rng, bands=["B03", "B02", "B04"])
    want = zeit.screen_noise(cube.sel(band="B02", drop=True), valid, scale=10000, n_jobs=1)
    for band in ("blue", "B02", "b02", "BLUE", 1):
        got = zeit.screen_noise(cube, valid, band=band, scale=10000, n_jobs=1)
        assert (got.values == want.values).all(), band
    assert want.attrs["removed"] > 0
    landsat, valid = _cube(rng, bands=["SR_B3", "SR_B2", "SR_B4"])
    assert (zeit.screen_noise(landsat, valid, scale=10000, n_jobs=1).values ==
            zeit.screen_noise(landsat, valid, band="SR_B2", scale=10000, n_jobs=1).values).all()
    named, valid = _cube(rng, bands=["BLUE", "RED"])
    assert zeit.screen_noise(named, valid, scale=10000, n_jobs=1).attrs["band"] == "BLUE"
    red = zeit.screen_noise(cube, valid, band="red", scale=10000, n_jobs=1)     # B04
    assert (red.values == zeit.screen_noise(cube, valid, band=2, scale=10000, n_jobs=1).values).all()


def test_a_cube_of_one_band_and_a_band_dimension_of_length_one():
    rng = np.random.default_rng(8)
    cube, valid = _cube(rng)
    one = cube.expand_dims(band=["B02"], axis=1)
    a = zeit.screen_noise(cube, valid, scale=10000, n_jobs=1)
    b = zeit.screen_noise(one, valid, scale=10000, n_jobs=1)
    assert (a.values == b.values).all()
    # a single band that is not the blue one is an error, not read in its place
    with pytest.raises(ValueError, match="not found"):
        zeit.screen_noise(cube.expand_dims(band=["nir"], axis=1), valid, scale=10000, n_jobs=1)
    assert (zeit.screen_noise(cube.expand_dims(band=["nir"], axis=1), valid, band="nir", scale=10000,
                              n_jobs=1).values == a.values).all()


def test_the_result_has_the_coordinates_and_the_parameters():
    cube, valid = _cube(np.random.default_rng(9), bands=["B02", "B03"])
    out = zeit.screen_noise(cube, valid, above=2.5, below=0.5, scale=10000, arithmetic="float", n_jobs=1)
    assert out.dims == ("time", "y", "x") and out.dtype == bool
    for c in ("time", "y", "x"):
        assert (out[c].values == cube[c].values).all()
    assert (out.attrs["above"], out.attrs["below"], out.attrs["arithmetic"]) == (2.5, 0.5, "float")
    assert out.attrs["removed"] >= 0 and out.attrs["restored"] >= 0
    # only the filter's own changes: removed come from valid, restored from not valid
    v = valid.values
    assert out.attrs["removed"] == int((v & ~out.values).sum())
    assert out.attrs["restored"] == int((~v & out.values).sum())


def test_validation():
    cube, valid = _cube(np.random.default_rng(10), bands=["B02", "B03"])
    with pytest.raises(ValueError, match="arithmetic"):
        zeit.screen_noise(cube, valid, arithmetic="exact")
    with pytest.raises(ValueError, match="valid must have the shape"):
        zeit.screen_noise(cube, valid.isel(time=slice(0, 5)))
    with pytest.raises(ValueError, match="not found"):
        zeit.screen_noise(cube, valid, band="swir")
    with pytest.raises(ValueError, match="band 'red' not found"):
        zeit.screen_noise(cube, valid, band="red")
    with pytest.raises(ValueError, match="above"):
        zeit.screen_noise(cube, valid, above=-1)
    with pytest.raises(ValueError, match="below"):
        zeit.screen_noise(cube, valid, below=float("nan"))
    with pytest.raises(ValueError, match="dates"):
        zeit.screen_noise(cube.sel(band="B02").values, valid.values)
    with pytest.raises(ValueError, match="do not decrease"):
        zeit.screen_noise(cube.sel(band="B02").values, valid.values, dates=cube.time.values[::-1])
    with pytest.raises(ValueError, match="out of the"):
        zeit.screen_noise(cube, valid, band=5)
