"""Post-processing of classifications: the Bayesian smoothing (agreeing with sits 1.5.4's outputs),
the majority filter, the sieve of small patches and the temporal consistency of class series."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy import ndimage

import zeit

DATA = Path(__file__).parent / "data"


def test_smooth_probs_agrees_with_sits_outputs():
    # The smoothing is an independent implementation of the method (written from the
    # paper, its open choices decided by comparing outputs with sits 1.5.4 and bayesEO),
    # so it agrees with sits' outputs closely but not bit for bit. Measured on these three
    # cases: largest difference 1.0e-4, 1.6e-4 and 5.5e-5 (the rounding of sits' own
    # variance and logit cut), argmax equal on every pixel; the tolerance is 5e-4.
    ref = json.loads((DATA / "smooth_probs_sits.json").read_text())
    for case in ref["cases"]:
        ny, nx, nc = case["nrows"], case["ncols"], case["nclasses"]
        probs = np.array(case["probs"], dtype=float).reshape(ny * nx, nc).T.reshape(nc, ny, nx)
        expected = np.array(case["smoothed"], dtype=float).reshape(ny * nx, nc).T.reshape(nc, ny, nx)
        got = zeit.smooth_probs(probs, window_size=case["window"], neigh_fraction=case["neigh_fraction"],
                                smoothness=case["smoothness"], n_jobs=2)
        missing = np.isnan(probs).any(axis=0)
        assert missing.sum() == len(case["missing"])
        # sits gives a missing pixel its neighbours' mean; zeit leaves it missing
        assert np.isnan(got[:, missing]).all()
        np.testing.assert_allclose(got[:, ~missing], expected[:, ~missing], rtol=0, atol=5e-4)
        assert (got[:, ~missing].argmax(0) == expected[:, ~missing].argmax(0)).all()


def test_smooth_probs_keeps_confident_pixels_and_removes_noise():
    rng = np.random.default_rng(4)
    ny, nx = 40, 40
    truth = (np.arange(nx)[None, :] >= 20).astype(int).repeat(ny, axis=0)
    p1 = np.where(truth == 1, 0.8, 0.2) + rng.normal(0, 0.25, (ny, nx))
    p1 = np.clip(p1, 0.01, 0.99)
    probs = np.stack([1 - p1, p1])
    before = (probs.argmax(0) != truth).mean()
    da = xr.DataArray(probs, dims=("class", "y", "x"), coords={"class": ["forest", "pasture"]}, attrs={"a": 1})
    smoothed = zeit.smooth_probs(da, window_size=7, smoothness=10)
    assert isinstance(smoothed, xr.DataArray) and smoothed.dims == da.dims and smoothed.attrs == {"a": 1}
    after = (smoothed.values.argmax(0) != truth).mean()
    assert after < before / 3
    # more smoothness, a smoother field
    stronger = zeit.smooth_probs(probs, window_size=7, smoothness=200)
    assert np.abs(np.diff(stronger[1], axis=0)).mean() < np.abs(np.diff(smoothed.values[1], axis=0)).mean()
    with pytest.raises(ValueError, match="in \\[0, 1\\]"):
        zeit.smooth_probs(probs * 10000)
    with pytest.raises(ValueError, match="odd"):
        zeit.smooth_probs(probs, window_size=4)
    with pytest.raises(ValueError, match="one smoothness per class"):
        zeit.smooth_probs(probs, smoothness=[1, 2, 3])


def _mode_reference(m, size):
    """The majority filter by brute force: the window cut at the edges, the pixel's own class on
    a tie, else the smallest of the most frequent."""
    ny, nx = m.shape
    leg = size // 2
    out = m.copy()
    for i in range(ny):
        for j in range(nx):
            if np.isnan(m[i, j]):
                continue
            w = m[max(0, i - leg):i + leg + 1, max(0, j - leg):j + leg + 1]
            w = w[~np.isnan(w)]
            vals, counts = np.unique(w, return_counts=True)
            top = counts.max()
            own = counts[vals == m[i, j]][0]
            out[i, j] = m[i, j] if own == top else vals[counts == top].min()
    return out


def test_majority_filter_equals_brute_force():
    rng = np.random.default_rng(1)
    m = rng.integers(1, 5, (23, 31)).astype(float)
    m[rng.random(m.shape) < 0.05] = np.nan
    for size in (3, 5):
        np.testing.assert_array_equal(zeit.apply_majority_filter(m, size), _mode_reference(m, size))
    # many classes (more than a window's pixels)
    many = rng.integers(0, 60, (15, 15)).astype(float)
    np.testing.assert_array_equal(zeit.apply_majority_filter(many, 3), _mode_reference(many, 3))
    # iterations: twice is the filter applied to its result
    once = zeit.apply_majority_filter(m, 3)
    np.testing.assert_array_equal(zeit.apply_majority_filter(m, 3, iterations=2), _mode_reference(once, 3))


def test_majority_filter_nodata_and_dtype():
    m = np.ones((6, 6), dtype=np.uint8)
    m[2, 2] = 7
    m[0, :] = 255
    da = xr.DataArray(m, dims=("y", "x")).rio.write_nodata(255)
    out = zeit.apply_majority_filter(da, 3)
    assert out.dtype == np.uint8 and out.rio.nodata == 255
    assert out.values[2, 2] == 1 and (out.values[0] == 255).all()


def _patch_sizes(m, connectivity):
    structure = ndimage.generate_binary_structure(2, 2 if connectivity == 8 else 1)
    sizes = []
    for c in np.unique(m[~np.isnan(m)]):
        lab, n = ndimage.label(m == c, structure=structure)
        sizes += list(np.bincount(lab.ravel())[1:])
    return np.array(sizes)


@pytest.mark.parametrize("connectivity", [4, 8])
def test_mmu_sieve_leaves_no_small_patch(connectivity):
    rng = np.random.default_rng(7)
    # blocky classes with salt-and-pepper
    m = np.kron(rng.integers(1, 4, (8, 8)), np.ones((6, 6))).astype(float)
    noise = rng.random(m.shape) < 0.08
    m[noise] = rng.integers(1, 6, noise.sum())
    m[:3, :3] = np.nan
    out = zeit.mmu_sieve(m, min_size=6, connectivity=connectivity)
    assert np.isnan(out[:3, :3]).all() and not np.isnan(out[~np.isnan(m)]).any()
    assert _patch_sizes(out, connectivity).min() >= 6
    # what changed was in small patches only, and big patches keep their class
    assert (out != m)[~np.isnan(m)].mean() < 0.15
    assert set(np.unique(out[~np.isnan(out)])) <= set(np.unique(m[~np.isnan(m)]))


def test_mmu_sieve_merges_into_the_longest_border():
    m = np.array([
        [1, 1, 1, 2, 2, 2],
        [1, 3, 1, 2, 2, 2],
        [1, 1, 1, 4, 2, 2],
        [1, 1, 1, 4, 2, 2],
        [1, 1, 1, 2, 2, 2],
    ])
    da = xr.DataArray(m, dims=("y", "x"), coords={"y": np.arange(5.0), "x": np.arange(6.0)})
    out = zeit.mmu_sieve(da, min_size=3, connectivity=4)
    assert isinstance(out, xr.DataArray) and out.dtype == m.dtype
    assert out.values[1, 1] == 1 and (out.values[2:4, 3] == 2).all()
    # an island alone in NoData stays
    iso = np.array([[0, 0, 0], [0, 5, 0], [0, 0, 0]], dtype=np.int16)
    np.testing.assert_array_equal(zeit.mmu_sieve(iso, 3, nodata=0), iso)
    with pytest.raises(ValueError, match="4 or 8"):
        zeit.mmu_sieve(m, 3, connectivity=6)


def test_desawtooth_classes():
    series = np.array([1, 2, 1, 1, 3, 3, 1, 5, 1])
    np.testing.assert_array_equal(zeit.desawtooth_classes(series), [1, 1, 1, 1, 3, 3, 1, 1, 1])
    np.testing.assert_array_equal(zeit.desawtooth_classes(series, max_length=2), np.ones(9))
    # a cube, time not first, NoData dates skipped
    rng = np.random.default_rng(3)
    cube = rng.integers(1, 4, (6, 5, 4)).astype(np.int16)
    cube[2, 0, 0] = -1
    da = xr.DataArray(np.moveaxis(cube, 0, -1), dims=("y", "x", "time"),
                      coords={"time": pd.date_range("2018-01-01", periods=6, freq="YS")}).rio.write_nodata(-1)
    out = zeit.desawtooth_classes(da)
    assert out.dims == ("y", "x", "time") and out.dtype == np.int16 and out.values[0, 0, 2] == -1
    for i in range(5):
        for j in range(4):
            s = cube[:, i, j]
            ok = s != -1
            np.testing.assert_array_equal(out.values[i, j][ok], zeit.desawtooth_classes(s[ok].astype(float)))


def _smooth_segments_ref(probs, segments, smoothness=20.0, neigh_fraction=0.5, eps=1e-4):
    nc, ny, nx = probs.shape
    smooth = np.broadcast_to(np.asarray(smoothness, dtype=np.float64), (nc,))
    out = np.full_like(probs, np.nan, dtype=np.float64)
    var = np.full_like(probs, np.nan, dtype=np.float64)
    valid = (segments >= 0) & np.isfinite(probs).all(axis=0)
    for seg in np.unique(segments[valid]):
        mask = valid & (segments == seg)
        n = int(mask.sum())
        t = int(np.clip(np.ceil(neigh_fraction * n), 1, n))
        for k in range(nc):
            q = np.clip(probs[k, mask].astype(np.float64), eps, 1.0 - eps)
            x = np.log(q / (1.0 - q))
            top = np.sort(x)[::-1][:t]
            m = float(top.mean())
            s2 = float(np.var(top, ddof=1)) if t >= 2 else 0.0
            post = m if (s2 < 1e-4 or t < 2) else (s2 * x + smooth[k] * m) / (s2 + smooth[k])
            out[k, mask] = 1.0 / (1.0 + np.exp(-post))
            var[k, mask] = s2
    return out, var


def _label_segments_ref(probs, segments, method="mean"):
    nc, ny, nx = probs.shape
    classes = np.full((ny, nx), -1, dtype=np.int32)
    prob_out = np.full((ny, nx), np.nan, dtype=np.float64)
    ent_out = np.full((ny, nx), np.nan, dtype=np.float64)
    valid = (segments >= 0) & np.isfinite(probs).all(axis=0)
    for seg in np.unique(segments[segments >= 0]):
        seg_mask = segments == seg
        v_mask = seg_mask & valid
        n = int(v_mask.sum())
        if n == 0:
            continue
        sub = probs[:, v_mask].astype(np.float64)
        if method == "mean":
            dist = sub.mean(axis=1)
        elif method == "median":
            dist = np.median(sub, axis=1)
        elif method == "majority":
            votes = np.bincount(np.argmax(sub, axis=0), minlength=nc)
            dist = votes / float(n)
        else:
            raise ValueError(method)
        best = int(np.argmax(dist))
        prob = float(dist[best])
        if nc <= 1:
            ent = 0.0
        else:
            pos = dist[dist > 0]
            s = float(pos.sum())
            if s <= 0:
                ent = 0.0
            else:
                p = pos / s
                ent = float(np.clip(-np.sum(p * np.log(p)) / np.log(nc), 0.0, 1.0))
        classes[seg_mask] = best
        prob_out[seg_mask] = prob
        ent_out[seg_mask] = ent
    return classes, prob_out, ent_out


def test_smooth_segments_and_variance_match_reference():
    rng = np.random.default_rng(12)
    nc, ny, nx = 3, 12, 15
    probs = rng.uniform(0.0, 1.0, (nc, ny, nx))
    probs[0, 0, 0] = 0.0
    probs[1, 0, 0] = 1.0
    segments = rng.choice([-1, 0, 2, 7, 15, 22], size=(ny, nx), p=[0.1, 0.2, 0.2, 0.2, 0.2, 0.1])
    # Force a single-pixel segment and a constant segment
    segments[1, 1] = 99
    segments[2:4, 2:4] = 88
    probs[:, 2:4, 2:4] = np.array([0.7, 0.2, 0.1])[:, None, None]
    # Add a NaN pixel inside a valid segment
    probs[1, 5, 5] = np.nan

    for frac in (0.3, 0.5, 1.0):
        for smooth in (15.0, [5.0, 20.0, 50.0]):
            ref_s, ref_v = _smooth_segments_ref(probs, segments, smooth, frac)
            got_s = zeit.smooth_segments(probs, segments, smoothness=smooth, neigh_fraction=frac, n_jobs=2)
            got_v = zeit.segment_variance(probs, segments, neigh_fraction=frac, n_jobs=2)
            bad = (segments < 0) | np.isnan(probs).any(axis=0)
            assert np.isnan(got_s[:, bad]).all()
            assert np.isnan(got_v[:, bad]).all()
            np.testing.assert_allclose(got_s[:, ~bad], ref_s[:, ~bad], rtol=0, atol=1e-12)
            np.testing.assert_allclose(got_v[:, ~bad], ref_v[:, ~bad], rtol=0, atol=1e-12)
            # Constant segment has zero variance and unchanged probabilities
            assert np.all(got_v[:, 2:4, 2:4] == 0.0)
            np.testing.assert_allclose(got_s[:, 2:4, 2:4], probs[:, 2:4, 2:4], rtol=0, atol=1e-12)
            # Single-pixel segment has zero variance
            assert np.all(got_v[:, 1, 1] == 0.0)

    # Fortran-order & int64 segments match C-order n_jobs=1
    got_f = zeit.smooth_segments(np.asfortranarray(probs), segments.astype(np.int64), n_jobs=1)
    got_c = zeit.smooth_segments(probs, segments.astype(np.int32), n_jobs=4)
    np.testing.assert_array_equal(got_f, got_c)


def test_smooth_segments_and_variance_xarray_and_float32():
    rng = np.random.default_rng(77)
    probs = rng.uniform(0.05, 0.95, (2, 8, 10)).astype(np.float32)
    segments = rng.integers(0, 4, (8, 10), dtype=np.int32)
    segments[0, :2] = -1
    da = xr.DataArray(
        probs,
        dims=("class", "y", "x"),
        coords={"class": ["forest", "other"], "y": np.arange(8.0), "x": np.arange(10.0)},
        attrs={"tag": "test"},
    ).rio.write_crs("EPSG:32621")
    seg_da = xr.DataArray(segments, dims=("y", "x"), coords={"y": da.coords["y"], "x": da.coords["x"]})

    smoothed = zeit.smooth_segments(da, seg_da, smoothness=10.0, neigh_fraction=0.5)
    variance = zeit.segment_variance(da, seg_da, neigh_fraction=0.5)
    for out in (smoothed, variance):
        assert isinstance(out, xr.DataArray)
        assert out.dtype == np.float32
        assert out.dims == da.dims
        assert out.attrs == {"tag": "test"}
        assert out.rio.crs == da.rio.crs
        assert list(out.coords["class"].values) == ["forest", "other"]
        assert np.isnan(out.values[:, 0, :2]).all()


def test_label_segments_methods_match_reference():
    # Crafted segment where Mean -> 0, Median -> 1, Majority -> 1
    probs_craft = np.array([
        [[0.9, 0.9, 0.1, 0.1, 0.1]],
        [[0.05, 0.05, 0.48, 0.48, 0.48]],
        [[0.05, 0.05, 0.42, 0.42, 0.42]],
    ], dtype=np.float64)
    segs_craft = np.zeros((1, 5), dtype=np.int32)
    for method, want_cls in (("mean", 0), ("median", 1), ("majority", 1)):
        cls, prob, ent = zeit.label_segments(probs_craft, segs_craft, method=method, n_jobs=1)
        ref_c, ref_p, ref_e = _label_segments_ref(probs_craft, segs_craft, method=method)
        assert (cls == want_cls).all()
        np.testing.assert_array_equal(cls, ref_c)
        np.testing.assert_allclose(prob, ref_p, rtol=0, atol=1e-12)
        np.testing.assert_allclose(ent, ref_e, rtol=0, atol=1e-12)

    # Random field with unsegmented (-1), NaN inside valid segment, all-NaN segment, and ties
    rng = np.random.default_rng(99)
    probs = rng.uniform(0.0, 1.0, (4, 14, 16))
    probs /= probs.sum(axis=0, keepdims=True)
    segs = rng.choice([-1, 0, 1, 2, 5, 9], size=(14, 16))
    segs[0, :3] = 100
    probs[:, 0, :3] = np.nan  # all-NaN segment -> stays -1 / NaN
    segs[1, :3] = 101
    probs[2, 1, 1] = np.nan   # one NaN inside valid segment -> gets segment's label
    # Force an exact tie in segment 102
    segs[2, :2] = 102
    probs[:, 2, :2] = np.array([[0.5, 0.5], [0.5, 0.5], [0.0, 0.0], [0.0, 0.0]])

    for method in ("mean", "median", "majority"):
        cls, prob, ent = zeit.label_segments(probs, segs, method=method, n_jobs=2)
        ref_c, ref_p, ref_e = _label_segments_ref(probs, segs, method=method)
        assert cls.dtype == np.int32
        assert prob.dtype == np.float64 and ent.dtype == np.float64
        np.testing.assert_array_equal(cls, ref_c)
        np.testing.assert_allclose(prob, ref_p, rtol=0, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(ent, ref_e, rtol=0, atol=1e-12, equal_nan=True)
        assert (cls[2, :2] == 0).all()
        assert cls[1, 1] >= 0 and np.isfinite(prob[1, 1]) and np.isfinite(ent[1, 1])
        assert (cls[0, :3] == -1).all() and np.isnan(prob[0, :3]).all() and np.isnan(ent[0, :3]).all()

    # Single class -> entropy == 0, float32 -> float32 probability & entropy
    p1 = np.full((1, 4, 4), 0.75, dtype=np.float32)
    s1 = np.ones((4, 4), dtype=np.int32)
    c1, pr1, e1 = zeit.label_segments(p1, s1)
    assert c1.dtype == np.int32 and pr1.dtype == np.float32 and e1.dtype == np.float32
    assert (c1 == 0).all() and (e1 == 0.0).all()


def test_label_segments_xarray_dataset_and_raster_path(tmp_path):
    rng = np.random.default_rng(5)
    probs = rng.uniform(0.05, 0.95, (3, 6, 8)).astype(np.float32)
    probs /= probs.sum(axis=0, keepdims=True)
    segs = rng.integers(0, 5, (6, 8), dtype=np.int32)
    segs[-1, -1] = -1

    da = xr.DataArray(
        probs,
        dims=("class", "y", "x"),
        coords={
            "class": ["forest", "pasture", "water"],
            "y": np.linspace(100.0, 50.0, 6),
            "x": np.linspace(10.0, 80.0, 8),
        },
    ).rio.write_crs("EPSG:32621")
    seg_da = xr.DataArray(segs, dims=("y", "x"), coords={"y": da.coords["y"], "x": da.coords["x"]}).rio.write_crs("EPSG:32621")

    ds = zeit.label_segments(da, seg_da, method="mean")
    assert isinstance(ds, xr.Dataset)
    assert set(ds.data_vars) == {"classes", "probability", "entropy"}
    assert ds["classes"].dtype == np.int32
    assert ds["classes"].rio.nodata == -1
    assert ds["probability"].dtype == np.float32
    assert ds["entropy"].dtype == np.float32
    assert ds["classes"].dims == ("y", "x")
    assert "class" not in ds.coords
    np.testing.assert_allclose(ds.coords["y"].values, da.coords["y"].values)
    np.testing.assert_allclose(ds.coords["x"].values, da.coords["x"].values)
    assert ds.rio.crs == da.rio.crs
    assert ds["classes"].values[-1, -1] == -1

    # Raster paths via _as_map
    probs_tif = tmp_path / "probs.tif"
    segs_tif = tmp_path / "segs.tif"
    da.rio.to_raster(probs_tif)
    seg_da.rio.to_raster(segs_tif)
    ds_path = zeit.label_segments(probs_tif, segs_tif, method="majority")
    assert isinstance(ds_path, xr.Dataset)
    assert ds_path.rio.crs == da.rio.crs
    sm_path = zeit.smooth_segments(probs_tif, segs_tif)
    var_path = zeit.segment_variance(probs_tif, segs_tif)
    assert isinstance(sm_path, xr.DataArray) and sm_path.rio.crs == da.rio.crs
    assert isinstance(var_path, xr.DataArray) and var_path.rio.crs == da.rio.crs


def test_segment_postproc_validation():
    probs = np.full((3, 4, 5), 0.25)
    segs = np.zeros((4, 5), dtype=np.int32)

    with pytest.raises(ValueError, match="class, y, x"):
        zeit.smooth_segments(probs[0], segs)
    with pytest.raises(ValueError, match="class, y, x"):
        zeit.segment_variance(probs[0], segs)
    with pytest.raises(ValueError, match="class, y, x"):
        zeit.label_segments(probs[0], segs)

    with pytest.raises(ValueError, match="2-D"):
        zeit.label_segments(probs, segs[0])
    with pytest.raises(ValueError, match="spatial shape"):
        zeit.label_segments(probs, np.zeros((4, 6), dtype=np.int32))
    with pytest.raises(ValueError, match="spatial shape"):
        zeit.smooth_segments(probs, np.zeros((3, 5), dtype=np.int32))
    with pytest.raises(ValueError, match="integer"):
        zeit.label_segments(probs, np.full((4, 5), 0.5))
    with pytest.raises(ValueError, match="integer"):
        zeit.label_segments(probs, np.zeros((4, 5), dtype=bool))
    with pytest.raises(ValueError, match="in \\[0, 1\\]"):
        zeit.smooth_segments(probs * 10000, segs)
    with pytest.raises(ValueError, match="in \\[0, 1\\]"):
        zeit.segment_variance(-probs, segs)
    with pytest.raises(ValueError, match="one smoothness per class"):
        zeit.smooth_segments(probs, segs, smoothness=[1.0, 2.0])
    with pytest.raises(ValueError, match="positive"):
        zeit.smooth_segments(probs, segs, smoothness=0.0)
    with pytest.raises(ValueError, match="positive"):
        zeit.smooth_segments(probs, segs, smoothness=[1.0, -2.0, 3.0])
    with pytest.raises(ValueError, match="neigh_fraction"):
        zeit.smooth_segments(probs, segs, neigh_fraction=0.0)
    with pytest.raises(ValueError, match="neigh_fraction"):
        zeit.segment_variance(probs, segs, neigh_fraction=1.5)
    with pytest.raises(ValueError, match="method"):
        zeit.label_segments(probs, segs, method="mode")


def test_segment_postproc_exported_in_all():
    for name in ("smooth_segments", "segment_variance", "label_segments"):
        assert name in zeit.__all__ and callable(getattr(zeit, name))
