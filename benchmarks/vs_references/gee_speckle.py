"""zeit.speckle_filter against gee_s1_ard (Mullissa et al. 2021, Remote Sensing 13:1954; MIT licence), run on Earth Engine as it
is: its Lee, refined Lee and Quegan and Yu filters on a real Sentinel-1 scene, and Zeit's on the very pixels they were given.

    git clone https://github.com/adugnag/gee_s1_ard
    python benchmarks/vs_references/gee_speckle.py --project MY_PROJECT --ref gee_s1_ard/python-api [--cache gee_speckle.npz]

The input of each filter is downloaded on the same grid as its output, so both read the same pixels; the border (16 pixels) is
left out of the comparison, because Earth Engine sees the pixels beyond it. ``--project`` and ``--ref`` are needed only to
make the cache.

The Lee filters are the same function in both. Zeit's refined Lee differs on purpose where the reference has two defects,
counted apart: its edge-aligned windows are numbered in an order that does not follow the gradients, so that it often takes
the window across the edge, and its weight ``b`` may be negative. The reference's Quegan filters ``image`` (nearest
neighbour) with the ratios of the series (bilinear, ``date_1`` being the same scene), so Zeit's result for ``date_1`` is
taken apart into the sum of the ratios and the window mean of ``image``.
"""
import argparse
import importlib.util
import io
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

N, RES, EDGE = 192, 10, 16
EPSG, X, Y = 32720, 478000, 8916000            # Rondonia, the BR-364 frontier: forest, pasture and clearings
ORBIT, DAY, DATES, WINDOW = 83, "2021-12-31", 10, 7
BANDS = ["VV", "VH"]


def pixels(ee, img):
    """``img`` as (band, y, x) float64 on the grid of the site, NaN where masked."""
    grid = dict(dimensions=dict(width=N, height=N), crsCode=f"EPSG:{EPSG}",
                affineTransform=dict(scaleX=RES, shearX=0, translateX=X, shearY=0, scaleY=-RES, translateY=Y))
    a = np.load(io.BytesIO(ee.data.computePixels(dict(expression=img.unmask(-9999).toDouble(), fileFormat="NPY", grid=grid))))
    out = np.stack([a[n] for n in a.dtype.names]).astype(np.float64)
    out[out == -9999] = np.nan
    return out


def refined_numpy(band, corrected):
    """The refined Lee filter of one band (y, x) in numpy, as the reference has it or as Zeit corrects it: the filtered
    band, the window of each pixel (0 to 7) and its weight ``b`` before any limit. Only the interior is meaningful."""
    from numpy.lib.stride_tricks import sliding_window_view

    def windows(r):
        return sliding_window_view(np.pad(band, r, mode="edge"), (2 * r + 1, 2 * r + 1))

    three, seven = windows(1), windows(3)
    m3, v3 = three.mean((2, 3)), three.var((2, 3))
    at = [(dy, dx) for dy in (-2, 0, 2) for dx in (-2, 0, 2)]
    sm = np.stack([np.roll(m3, (-dy, -dx), (0, 1)) for dy, dx in at])
    sv = np.stack([np.roll(v3, (-dy, -dx), (0, 1)) for dy, dx in at])
    pairs = [(1, 7), (6, 2), (3, 5), (0, 8)]
    k = np.stack([np.abs(sm[a] - sm[b]) for a, b in pairs]).argmax(0)
    if corrected:          # the side of the pair closer to the centre, and the window of that side
        first = np.stack([np.abs(sm[a] - sm[4]) <= np.abs(sm[b] - sm[4]) for a, b in pairs])
        j = np.where(np.take_along_axis(first, k[None], 0)[0], np.array([4, 1, 2, 3])[k], np.array([0, 5, 6, 7])[k])
    else:
        first = np.stack([(sm[a] - sm[4]) > (sm[4] - sm[b]) for a, b in pairs])
        j = np.where(np.take_along_axis(first, k[None], 0)[0], k, k + 4)
    noise = np.sort(sv / sm**2, 0)[:5].mean(0)
    rect = np.zeros((7, 7), bool)
    rect[3:] = True
    masks = [np.rot90(kernel, -i) for i in range(4) for kernel in (rect, np.tril(np.ones((7, 7), bool)))]
    out, weight = np.empty_like(band), np.empty_like(band)
    for i, mask in enumerate(masks):
        values = seven[j == i][:, mask]
        m, v = values.mean(1), values.var(1)
        b = (v - m * m * noise[j == i]) / (1 + noise[j == i]) / v
        weight[j == i] = b
        out[j == i] = m + (np.maximum(b, 0) if corrected else b) * (band[j == i] - m)
    return out, j, weight


def compare(d):
    import xarray as xr

    import zeit

    def cube(*names):
        a = np.stack([d[n] for n in names])
        coords = {"band": BANDS}
        return xr.DataArray(a if len(names) > 1 else a[0], dims=("time", "band", "y", "x")[-3 - (len(names) > 1):],
                            coords=coords)

    def crop(a):
        return np.asarray(a)[..., EDGE:-EDGE, EDGE:-EDGE]

    def check(name, ours, theirs, where=True):
        rel = np.abs(crop(ours) - crop(theirs)) / np.abs(crop(theirs))
        rel = rel[np.broadcast_to(where, rel.shape)]
        print(f"{name:55s} pixels {rel.size:6d}  max relative error {rel.max():.2e}  median {np.median(rel):.2e}")
        assert rel.max() < 1e-5, name

    image = cube("image")
    check("lee (enl=5) against the reference", zeit.speckle_filter(image, "lee", enl=5, n_jobs=8), d["lee"])

    series = cube(*(f"date_{k}" for k in range(1, DATES + 1)))

    def mean(a):       # a tiny ENL leaves the window mean alone: Lee's weight is 0
        return zeit.speckle_filter(a, "lee", enl=1e-9, n_jobs=8).values

    first = zeit.speckle_filter(series, "quegan", n_jobs=8).values[0]
    check("quegan (10 dates) against the reference", first / mean(series[0]) * mean(image), d["quegan"])

    ours = zeit.speckle_filter(image, "refined_lee", n_jobs=8).values
    old, new = ([refined_numpy(b, c) for b in d["image"]] for c in (False, True))
    old_out, old_j, old_b = (np.stack([r[i] for r in old]) for i in range(3))
    new_out, new_j, _ = (np.stack([r[i] for r in new]) for i in range(3))
    check("refined_lee: the reference's formulas in numpy", old_out, d["refined_lee"])
    check("refined_lee: Zeit against the corrected formulas", ours, new_out)
    window = crop(old_j) != crop(new_j)
    negative = ~window & (crop(old_b) < 0)
    total = window.size
    print(f"refined_lee: the reference takes another window in {window.sum()} of {total} pixels ({window.mean():.1%}) and "
          f"has b < 0 with the same window in {negative.sum()} ({negative.mean():.2%})")
    check("refined_lee against the reference, elsewhere", ours, d["refined_lee"], ~window & ~negative)


def steps():
    """Steps of 10 dB with gamma speckle of 4.4 looks: the relative RMSE of the refined Lee within 3 pixels of the edge,
    the reference's formulas and Zeit, for the four directions and both signs of the contrast."""
    import xarray as xr

    import zeit

    n = 96
    y, x = np.mgrid[:n, :n]
    rng = np.random.default_rng(0)
    errors = {"reference": [], "zeit": []}
    for side in (y - n // 2 + .5, x - n // 2 + .5, y - x + .5, y + x - n + .5):
        near = np.abs(side) < 3
        near[:8] = near[-8:] = near[:, :8] = near[:, -8:] = False
        for sign in (1, -1):
            truth = np.where(sign * side > 0, 1.0, 0.1)
            images = [truth * rng.gamma(4.4, 1 / 4.4, truth.shape) for _ in range(20)]
            for name, f in (("reference", lambda i: refined_numpy(i, False)[0]),
                            ("zeit", lambda i: zeit.speckle_filter(xr.DataArray(i, dims=("y", "x")), "refined_lee", n_jobs=8).values)):
                errors[name].append(np.mean([np.sqrt(np.mean(((f(i) - truth) / truth)[near] ** 2)) for i in images]))
    for name, e in errors.items():
        print(f"refined_lee near synthetic edges, {name:9s} relative RMSE {min(e):.2f} to {max(e):.2f}: " + " ".join(f"{v:.2f}" for v in e))
    assert max(errors["zeit"]) < 0.4


def speed():
    import zeit
    import xarray as xr

    rng = np.random.default_rng(0)
    a = rng.gamma(4.4, 1 / 4.4, (30, 2, 1000, 1000)).astype(np.float32)
    s = xr.DataArray(a, dims=("time", "band", "y", "x"), coords={"band": BANDS})
    for method in ("quegan", "lee", "refined_lee"):
        start = time.perf_counter()
        zeit.speckle_filter(s, method, n_jobs=8)
        print(f"30 dates x 2 bands x 1000 x 1000, {method:12s} 8 threads: {time.perf_counter() - start:.2f} s")


def fetch(project, ref):
    """The inputs and the outputs of the reference: ``image`` (nearest), ``series`` (bilinear, as its Quegan reads them, the
    filtered date last) and one array per filter."""
    import ee

    ee.Initialize(project=project)
    spec = importlib.util.spec_from_file_location("speckle_filter", Path(ref) / "speckle_filter.py")
    sf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sf)
    area = ee.Geometry.Rectangle([X, Y - N * RES, X + N * RES, Y], f"EPSG:{EPSG}", False)
    coll = (ee.ImageCollection("COPERNICUS/S1_GRD_FLOAT").filterBounds(area).filterDate("2021-01-01", DAY)
            .filter(ee.Filter.eq("instrumentMode", "IW")).filter(ee.Filter.eq("relativeOrbitNumber_start", ORBIT))
            .sort("system:time_start", False))
    image = ee.Image(coll.first())
    out = {"image": pixels(ee, image.select(BANDS)), "id": np.array(image.id().getInfo())}
    one = ee.ImageCollection([image])
    for name in ("BOXCAR", "LEE", "REFINED LEE"):
        out[name.lower().replace(" ", "_")] = pixels(ee, ee.Image(sf.MonoTemporal_Filter(one, WINDOW, name).first()).select(BANDS))
        print(name, "done", flush=True)
    for k in range(1, 2 * DATES + 1):           # each date apart: the reference's own choice of dates is among these
        img = ee.Image(coll.toList(2 * DATES).get(k - 1))
        out[f"date_{k}"] = pixels(ee, img.resample().select(BANDS))
        out[f"day_{k}"] = np.array(img.date().format("YYYY-MM-dd").getInfo())
    print("series done", flush=True)
    out["quegan"] = pixels(ee, ee.Image(sf.MultiTemporal_Filter(one, WINDOW, "BOXCAR", DATES).first()).select(BANDS))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--project")
    p.add_argument("--ref")
    p.add_argument("--cache", default="gee_speckle.npz")
    a = p.parse_args()
    if not Path(a.cache).exists():
        np.savez_compressed(a.cache, **fetch(a.project, a.ref))
    d = dict(np.load(a.cache))
    print(f"scene {d['id']}, {N} x {N} pixels of {RES} m, {EDGE} at the border left out")
    compare(d)
    steps()
    speed()
