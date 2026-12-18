"""The time of ``zeit.screen_noise`` on the 500 x 500 measurement cube of the TSA timing, against FORCE's.

FORCE does not time the filter by itself: its compute stage (``force_tsa_timing.sh``, see ``force_time_ms.c``) is the
QAI screening, the index and the TSA, and the filter is one step of it. The filter's cost is therefore the difference
between the compute stage of ``noise_on`` (``ABOVE_NOISE = 3``, ``BELOW_NOISE = 1``) and of ``baseline`` (the same run
with the filter off), the minimum of 5 runs of each with 1 and with 6 compute threads::

    wsl -e bash -lc 'REPS="1 2 3 4 5" DEST=<folder> bash .../force_tsa_timing.sh ~/force-ref-work/tsa-bench 1 baseline noise_on'
    (and the same with 6)

and Zeit's side, the filter alone on the same cube (the raw int16 blue-or-red band, the QAI mask, 1 and 8 threads, the best
of 3 after a warm-up)::

    # in WSL (needs GDAL's Python): the band and the QAI of the cube, once
    wsl -e bash -lc 'source ~/force-ref-work/env.sh; python -I .../force_noise_timing.py --extract ~/force-ref-work/tsa-bench/ard <out.npz>'
    python benchmarks/vs_originals/force_noise_timing.py --cube <out.npz> --compute <compute.tsv of the runs above>

The filter reads band 0 of the bands FORCE loads (RED with ``INDEX = NDVI``): the cost does not depend on which one.
"""
import argparse
import sys
import time
from pathlib import Path


def extract(ard, out):
    """In WSL: the first band of every BOA and the QAI of the tile, ``(dates, y, x)`` int16, and the dates."""
    import numpy as np
    from osgeo import gdal

    gdal.UseExceptions()
    tile = Path(ard) / "X0000_Y0000"
    files = sorted(tile.glob("*_BOA.tif"))
    band, qai, dates = [], [], []
    for f in files:
        ds = gdal.Open(str(f))
        band.append(ds.GetRasterBand(3).ReadAsArray())      # RED (band 3 of both the Sentinel-2A and the Landsat cubes)
        ds = gdal.Open(str(f).replace("_BOA.tif", "_QAI.tif"))
        qai.append(ds.GetRasterBand(1).ReadAsArray())
        dates.append(int(f.name[:8]))
    np.savez(out, band=np.stack(band), qai=np.stack(qai), dates=np.array(dates, np.int32))
    print(len(files), "dates ->", out)


def force_filter_seconds(compute):
    """``{ncomp: (baseline ms, noise_on ms, difference s)}`` from the timing's compute.tsv rows: the minimum of the
    compute stage of each configuration."""
    best = {}
    for line in Path(compute).read_text().splitlines()[1:]:
        c = line.split("\t")
        key = (c[0], int(c[1]))
        best[key] = min(best.get(key, 1e18), float(c[5]))
    out = {}
    for (name, nc), ms in best.items():
        if name == "noise_on" and ("baseline", nc) in best:
            out[nc] = (best[("baseline", nc)], ms, (ms - best[("baseline", nc)]) / 1000.0)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--extract", nargs=2, metavar=("ARD", "OUT"), help="(WSL) write the band and the QAI of a cube")
    p.add_argument("--cube", help="the .npz of --extract")
    p.add_argument("--compute", help="the compute.tsv of the FORCE runs (baseline and noise_on)")
    p.add_argument("--jobs", type=int, nargs="+", default=[1, 6, 8], help="Zeit's n_jobs (8 at most)")
    p.add_argument("--reps", type=int, default=3)
    args = p.parse_args(argv)
    if args.extract:
        extract(*args.extract)
        return 0
    import numpy as np
    import pandas as pd
    import xarray as xr

    import zeit
    from zeit import _core

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import no_power_throttling

    no_power_throttling()
    z = np.load(args.cube)
    band, qai, dates = z["band"], z["qai"], pd.to_datetime([str(d) for d in z["dates"]], format="%Y%m%d")
    nt, ny, nx = band.shape
    valid = np.asarray(zeit.qa_mask(xr.DataArray(qai, dims=("time", "y", "x")), "force"))
    cube = xr.DataArray(band, dims=("time", "y", "x"), coords={"time": dates})
    print(f"{ny * nx} pixels x {nt} dates; {100 * valid.mean():.1f} % valid after the QAI")
    rows = []
    for jobs in args.jobs:
        zeit.screen_noise(cube, valid, n_jobs=jobs)                       # warm-up
        best = min(_timed(lambda: zeit.screen_noise(cube, valid, n_jobs=jobs)) for _ in range(args.reps))
        out = zeit.screen_noise(cube, valid, n_jobs=jobs)
        print(f"zeit.screen_noise, {jobs} threads: {best:.3f} s (removed {out.attrs['removed']}, restored {out.attrs['restored']})")
        rows.append((jobs, best))
    ce = zeit._tsa._force_calendar(pd.DatetimeIndex(dates))
    d = np.ascontiguousarray(band.reshape(nt, -1))
    v = np.ascontiguousarray(valid.reshape(nt, -1))
    for jobs in args.jobs:
        args_core = (d, v, ce, 3.0, 1.0, -9999, "force", jobs)
        _core.tsa.screen_noise_cube(*args_core)
        best = min(_timed(lambda: _core.tsa.screen_noise_cube(*args_core)) for _ in range(args.reps))
        print(f"core only (the (time, pixels) arrays as they are), {jobs} threads: {best:.3f} s")
    if args.compute:
        print("\nFORCE's compute stage, the filter on less off (minimum of the runs):")
        for nc, (b, n, diff) in sorted(force_filter_seconds(args.compute).items()):
            print(f"  {nc} threads: baseline {b:.0f} ms, with the filter {n:.0f} ms, the filter {diff:.2f} s")
            for jobs, t in rows:
                if jobs == nc:
                    print(f"    Zeit {t:.3f} s with {jobs} threads: {diff / t:.1f}x")
    return 0


def _timed(fn):
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


if __name__ == "__main__":
    sys.exit(main())
