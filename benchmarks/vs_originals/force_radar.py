"""Sentinel-1 (radar) ARD in the time series analysis: Zeit against FORCE 3.11.00's force-higher-level.

Two steps. ``cube`` writes a synthetic radar datacube in FORCE's format (one tile of 60 x 60 pixels, S1AID and S1BID every
12 days over 2018-2019, 2 int16 bands VV and VH in dB x 100, -9999 in patches that differ between the bands); it runs in
the Python of the ``force-ref`` conda env inside WSL (numpy + GDAL), from ``force_radar.sh``, which then runs FORCE::

    wsl -e bash -lc 'bash /mnt/c/.../benchmarks/vs_originals/force_radar.sh'

``compare`` (Windows, Zeit) runs FORCE's own ``.prm`` files with ``zeit.force_tsa`` (only the folders rewritten) and
compares every product value by value, and the TSS with ``zeit.load_force_ard`` read directly::

    python benchmarks/vs_originals/force_radar.py compare
"""
import argparse
import datetime
import os
import re
import sys
from pathlib import Path

import numpy as np

NODATA = -9999
ORIGIN = (500000.0, 5000000.0)
RES = 10.0
SENSORS = (("S1AID", 0), ("S1BID", 6))                  # first day of each, then every 12 days


def blobs(n, rng, count, rmin, rmax):
    yy, xx = np.mgrid[0:n, 0:n]
    m = np.zeros((n, n), bool)
    for _ in range(count):
        cy, cx = rng.uniform(0, n, 2)
        r = rng.uniform(rmin, rmax)
        m |= (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    return m


def make_cube(root, n=60, seed=1):
    """The datacube in ``root/ard``: a seasonal backscatter with speckle, a drop in a third of the pixels, spikes (for the
    noise filter), bright pixels with positive dB, and no data in patches, mostly of one band only."""
    from osgeo import gdal, osr

    rng = np.random.default_rng(seed)
    ard = os.path.join(root, "ard")
    tile = os.path.join(ard, "X0000_Y0000")
    os.makedirs(tile, exist_ok=True)
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32633)
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    wkt = srs.ExportToWkt()
    with open(os.path.join(ard, "datacube-definition.prj"), "w") as f:
        f.write("PROJECTION = %s\nORIGIN_GEO_X = 15.000000\nORIGIN_GEO_Y = 45.150000\n" % wkt)
        f.write("ORIGIN_MAP_X = %f\nORIGIN_MAP_Y = %f\n" % ORIGIN)
        f.write("TILE_SIZE_X = %f\nTILE_SIZE_Y = %f\n" % (n * RES, n * RES))

    obs = []
    for sensor, offset in SENSORS:
        d = datetime.date(2018, 1, 1) + datetime.timedelta(days=offset)
        while d <= datetime.date(2019, 12, 31):
            obs.append((d, sensor))
            d += datetime.timedelta(days=12)
    obs.sort()

    base = rng.uniform(-1500, -700, (n, n))
    base[:8, :8] = rng.uniform(50, 500, (8, 8))                  # bright targets: positive dB
    base[:8, 8:16] = rng.uniform(-60, 60, (8, 8))                # around zero: both signs
    amp = rng.uniform(100, 300, (n, n))
    phase = rng.uniform(0, 2 * np.pi, (n, n))
    drop = np.where(rng.random((n, n)) < 0.33, rng.uniform(200, 800, (n, n)), 0.0)
    never_vh = np.zeros((n, n), bool)
    never_vh[-3:, -3:] = True                                    # VH no data on every date
    for d, sensor in obs:
        t = (d - datetime.date(2018, 1, 1)).days
        vv = base + amp * np.sin(2 * np.pi * t / 365.0 + phase) - np.where(t > 450, drop, 0) + rng.normal(0, 80, (n, n))
        vh = vv - 700 + rng.normal(0, 90, (n, n))
        spike = rng.random((n, n)) < 0.03
        vv = vv + np.where(spike, rng.choice([-1, 1], (n, n)) * 900, 0)
        vh = vh + np.where(spike, rng.choice([-1, 1], (n, n)) * 900, 0)
        arr = np.clip(np.round(np.stack([vv, vh])), -9000, 3000).astype(np.int16)
        both = blobs(n, rng, 1, 3, 7) if rng.random() < 0.2 else np.zeros((n, n), bool)
        arr[0][both | blobs(n, rng, 2, 2, 6)] = NODATA
        arr[1][both | blobs(n, rng, 2, 2, 6) | never_vh] = NODATA
        name = "%s_LEVEL2_%s_SIG.tif" % (d.strftime("%Y%m%d"), sensor)
        ds = gdal.GetDriverByName("GTiff").Create(os.path.join(tile, name), n, n, 2, gdal.GDT_Int16,
                                                  ["COMPRESS=DEFLATE", "TILED=YES", "BLOCKXSIZE=64", "BLOCKYSIZE=64"])
        ds.SetGeoTransform((ORIGIN[0], RES, 0, ORIGIN[1], 0, -RES))
        ds.SetProjection(wkt)
        for b, label in enumerate(("VV", "VH")):
            band = ds.GetRasterBand(b + 1)
            band.WriteArray(arr[b])
            band.SetNoDataValue(NODATA)
            band.SetDescription(label)
        ds = None
    print("cube: %d dates, %d x %d pixels" % (len(obs), n, n))


def _read(path):
    import rasterio

    with rasterio.open(path) as src:
        return src.read(), list(src.descriptions), [src.tags(b) for b in src.indexes]


def _raw(ard):
    """The cube's files as ``(time, band, y, x)`` int16, the dates and the sensors, in FORCE's listing order."""
    files = sorted((Path(ard) / "X0000_Y0000").glob("*_SIG.tif"))
    return np.stack([_read(f)[0] for f in files]), [f.name[:8] for f in files], [f.name.split("_")[2] for f in files]


def _ce(stamp):
    """FORCE's continuous day of a ``YYYYMMDD``: year * 365 + day of year, no 29 February (date-cl.c)."""
    y, m, d = int(stamp[:4]), int(stamp[4:6]), int(stamp[6:8])
    return y * 365 + (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)[m - 1] + d


def _force_rbf(tss, days, grid, sigmas=(8, 16, 32), cutoff=0.95):
    """A literal port of ``interpolate_rbf`` and ``rbf_kernel`` (interpolate-hl.c, FORCE 3.11.00, GPL-3.0-or-later): float
    kernels, double sums of float products, the estimate through a float before ``(short)``."""
    nbin = 8 * sigmas[-1]
    nbin += nbin % 2 == 0
    hbin = (nbin - 1) // 2
    top = np.zeros(tss.shape[1:])
    sum_kd, sum_d = np.zeros((2, len(grid)) + tss.shape[1:])
    for sigma in sigmas:
        dce = np.arange(nbin) - hbin
        kernel = (1.0 / (np.sqrt(2 * np.pi) * sigma) * np.exp(-0.5 * dce * dce / sigma ** 2)).astype(np.float32)
        acc, max_ce, max_w = np.float32(0), 0, 0.0
        for d in range(hbin + 1):
            acc = acc + kernel[hbin + d]
            if acc <= np.float32(cutoff) / 2.0:
                max_ce, max_w = d, max_w + float(kernel[hbin + d])
        max_w *= 2
        for i, x in enumerate(grid):
            yw, w = np.zeros((2,) + tss.shape[1:])
            for t, x_ in enumerate(days):
                if abs(x_ - x) <= max_ce:
                    use = tss[t] != NODATA
                    yw += np.where(use, tss[t].astype(np.float32) * kernel[x_ - x + hbin], np.float32(0))
                    w += np.where(use, kernel[x_ - x + hbin], np.float32(0))
            has = w > 0
            sum_kd[i] += np.where(has, yw / max_w, 0)
            sum_d[i] += np.where(has, w / max_w, 0)
    with np.errstate(all="ignore"):
        y = np.where(sum_d > 0, sum_kd / sum_d, NODATA).astype(np.float32)
    return np.trunc(y).astype(np.int16)


def _explain_rbf(ref, out_root, products, ard):
    """Where the RBF run differs: FORCE's TSI is reproduced by the port of its arithmetic, and Zeit's STM and folds of
    FORCE's own TSI are FORCE's."""
    import shutil

    import pandas as pd
    import xarray as xr

    import zeit
    from zeit._force_tsa_run import _Context, _run_step

    ok = True
    plan = zeit.plan_force_tsa(out_root / "rbf.prm")
    grid_cube = zeit.load_force_ard(ard)
    w = plan.write_args
    out = out_root / "from_force_tsi"
    shutil.rmtree(out, ignore_errors=True)
    for ip in plan.indices:
        tss = products[("rbf", f"{ip.name}_TSS")][0]
        dates = _read(next((ref / "out" / "rbf" / "X0000_Y0000").glob(f"*_{ip.name}_TSS.tif")))[1]
        theirs = products[("rbf", f"{ip.name}_TSI")][0]
        first = _ce("20180101")
        port = _force_rbf(tss, [_ce(d) for d in dates], [first + 16 * i for i in range(len(theirs))])
        ours = products[("rbf", f"{ip.name}_TSI")][1]
        where = theirs != ours
        same = np.array_equal(port, theirs)
        ok &= same
        print(f"rbf {ip.name} TSI: the port of FORCE's float arithmetic equals FORCE's TSI: {same}; at the {int(where.sum())} "
              f"values where Zeit differs, |Zeit - FORCE| <= {int(np.abs(ours[where].astype(int) - theirs[where]).max(initial=0))}")
        stamps = _read(next((ref / "out" / "rbf" / "X0000_Y0000").glob(f"*_{ip.name}_TSI.tif")))[1]
        tsi = xr.DataArray(np.where(theirs == NODATA, np.nan, theirs.astype(np.float64)), dims=("time", "y", "x"),
                           coords={"time": pd.to_datetime(stamps, format="%Y%m%d"), "y": grid_cube.y, "x": grid_cube.x})
        results = {"tsi": tsi}
        for step in ip.steps:
            if step.id not in ("tss", "tsi"):
                results[step.id] = _run_step(step, results, _Context(plan, 4))
                if step.product is None:
                    continue
                zeit.save_force_tsa(results[step.id], root=out, name=step.product, index=ip.name, sensors=w["sensors"],
                                    target=w["target"], date_range=w["date_range"], doy_range=w["doy_range"],
                                    grid=grid_cube, metric=step.write.get("metric"), overwrite=True)
                got, names, _ = _read(next((out / "X0000_Y0000").glob(f"*_{ip.name}_{step.product}.tif")))
                diff = got.astype(int) - products[("rbf", f"{ip.name}_{step.product}")][0]
                bands = {names[i]: int((d != 0).sum()) for i, d in enumerate(diff) if d.any()}
                worst = int(np.abs(diff).max())
                # FORCE takes the quantiles in float32 (Q90 of the optical comparison differs by 1 as well)
                ok &= worst == 0 or (step.product == "STM" and worst == 1 and all(n.startswith("Q") for n in bands))
                print(f"rbf {ip.name} {step.product}: Zeit on FORCE's TSI against FORCE: " +
                      (f"differs by at most {worst} in {bands}" if bands else "equal"))
    return ok


def compare(ref, out_root):
    import shutil
    import warnings

    import zeit

    ref, out_root = Path(ref), Path(out_root)
    ard = ref / "ard"
    ok = True
    configs = sorted(p.stem for p in (ref / "prm").glob("*.prm"))
    products = {}
    for name in configs:
        text = (ref / "prm" / f"{name}.prm").read_text()
        out = out_root / name
        shutil.rmtree(out, ignore_errors=True)
        text = re.sub(r"^DIR_LOWER = .*$", lambda m: f"DIR_LOWER = {ard.as_posix()}", text, flags=re.M)
        text = re.sub(r"^DIR_HIGHER = .*$", lambda m: f"DIR_HIGHER = {out.as_posix()}", text, flags=re.M)
        prm = out_root / f"{name}.prm"
        out_root.mkdir(parents=True, exist_ok=True)
        prm.write_text(text)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            report = zeit.force_tsa(prm, n_jobs=4, overwrite=True)
        if not report.ok:
            print(f"{name}: Zeit failed: {report}")
            ok = False
            continue
        theirs = {p.name: p for p in (ref / "out" / name / "X0000_Y0000").glob("*.tif")}
        ours = {p.name: p for p in (out / "X0000_Y0000").glob("*.tif")}
        if set(theirs) != set(ours):
            print(f"{name}: different files; only FORCE {sorted(set(theirs) - set(ours))}, only Zeit {sorted(set(ours) - set(theirs))}")
            ok = False
        for f in sorted(set(theirs) & set(ours)):
            a, da, ta = _read(theirs[f])
            b, db, tb = _read(ours[f])
            code = "_".join(f[:-4].split("_")[-2:])
            if a.shape != b.shape or da != db:
                print(f"{name} {code}: shape or band names differ: {a.shape} {b.shape} {da[:3]} {db[:3]}")
                ok = False
                continue
            keys = sorted({k for t in ta + tb for k in t})
            meta = [k for k in keys if any(x.get(k) != y.get(k) for x, y in zip(ta, tb))]
            if meta == ["Scale"] and not any("Scale" in t for t in tb):
                meta = []                                   # expected: FORCE's 10000 is not a scale of the radar ARD
            ok &= not meta
            diff = np.abs(a.astype(int) - b.astype(int))
            nodata = int(((a == NODATA) != (b == NODATA)).sum())
            both = (a != NODATA) & (b != NODATA)
            worst = int(diff[both].max()) if both.any() else 0
            print(f"{name:11s} {code:8s} {a.shape[0]:3d} bands  values {a.size:7d}  different {int((diff != 0).sum()):6d}  "
                  f"max |diff| {worst:5d}  nodata mismatch {nodata}" + (f"  metadata differs: {meta}" if meta else ""))
            products[(name, code)] = (a, b)

    # load_force_ard read directly, against FORCE's TSS
    raw, dates, sensors = _raw(ard)
    cases = {"tss2": dict(), "tss_vv": dict(bands=["VV"]), "noise": dict(above_noise=3, below_noise=1),
             "noise_vh": dict(bands=["VH"], above_noise=3, below_noise=1)}
    for name, kw in cases.items():
        cube = zeit.load_force_ard(ard, **kw).compute()
        assert list(cube.time.dt.strftime("%Y%m%d").values) == dates and list(cube.sensor.values) == sensors
        for band in cube.band.values:
            ref_tss = products[(name, f"{band}_TSS")][0].astype(np.float32)
            ref_tss[ref_tss == NODATA] = np.nan
            same = np.array_equal(cube.sel(band=band).values, ref_tss, equal_nan=True)
            ok &= same
            print(f"load_force_ard {name:8s} {band}: equal to FORCE's TSS: {same}")

    # no data in VH alone: it drops VV when both bands are read, not when only VV is
    vh_only = (raw[:, 1] == NODATA) & (raw[:, 0] != NODATA)
    two = products[("tss2", "VV_TSS")][0]
    one = products[("tss_vv", "VV_TSS")][0]
    print(f"observations with no data in VH only: {int(vh_only.sum())}; FORCE's VV there: INDEX = VV VH "
          f"{int((two[vh_only] == NODATA).sum())} no data, INDEX = VV {int((one[vh_only] != NODATA).sum())} with the value")
    ok &= bool((two[vh_only] == NODATA).all() and (one[vh_only] == raw[:, 0][vh_only]).all())
    ok &= _explain_rbf(ref, out_root, products, ard)
    noisy = products[("noise", "VV_TSS")][0]
    print(f"with the noise filter FORCE gives VV back at {int((noisy[vh_only] != NODATA).sum())} of them")
    print(f"negative values {int(((raw < 0) & (raw != NODATA)).sum())}, positive {int((raw > 0).sum())}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    c = sub.add_parser("cube", help="write the synthetic datacube (in WSL, numpy + GDAL)")
    c.add_argument("root")
    m = sub.add_parser("compare", help="run Zeit and compare with FORCE's outputs (Windows)")
    m.add_argument("--ref", default=None, help="the folder force_radar.sh copied to (default: workdir('force_radar')/ref)")
    a = ap.parse_args()
    if a.step == "cube":
        make_cube(a.root)
        return 0
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import workdir

    base = workdir("force_radar")
    return 0 if compare(a.ref or base / "ref", base / "zeit") else 1


if __name__ == "__main__":
    sys.exit(main())
