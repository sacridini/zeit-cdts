"""``zeit.screen_noise`` against FORCE 3.11.00's own ``screen_noise`` (``quality-hl.c``, ABOVE_NOISE and BELOW_NOISE).

FORCE runs the filter only inside ``force-higher-level``, so there is no FORCE program to feed a series to: the C
harness in ``force_noise/`` (``make_harness.sh``, WSL, gcc) is FORCE's ``screen_noise``, copied verbatim (lines 156-372)
behind shims that replace the ARD and brick types with plain arrays. It runs with one OpenMP thread::

    python benchmarks/vs_originals/force_noise.py [--pixels 20000] [--seed 1] [--save tests/data/force_noise_c.npz]

The series are made here: int16 blue reflectance (times 10000) with a seasonal course and noise of different sizes,
clouds (high values, most of them masked, some not), spikes and dips, holes (masked), no-data (-9999, masked), dates
that repeat (Sentinel-2A and 2B on the same day, 29 February and 1 March), series of 3 to 80 dates, and flat ones (a
noise of 0). Every mask is compared with ``zeit.screen_noise(..., arithmetic="force")``: the target is 100% equal.
``--save`` writes a small case (the series, the dates and the C masks) for ``tests/test_tsa_noise.py``, so that the
equality with the C stays in the tests without WSL.
"""
import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from common import workdir

HERE = Path(__file__).resolve().parent
DATA = workdir("force_noise")
NODATA = -9999
ABOVE, BELOW = 3.0, 1.0
_MD = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]


def _wsl(path):
    p = Path(path).resolve()
    return "/mnt/" + p.drive[0].lower() + p.as_posix()[2:]


def force_ce(ts):
    """date2ce of date-cl.c: year * 365 + md2doy(month, day)."""
    return ts.year * 365 + _MD[ts.month - 1] + ts.day


def make_dates(rng, nt, dup):
    """Sorted dates (with some repeated), from 2015 to 2022, including 29 February and 31 December of leap years."""
    days = pd.date_range("2015-01-01", "2022-12-31", freq="D")
    special = pd.to_datetime(["2016-02-29", "2016-03-01", "2016-12-31", "2017-01-01", "2020-02-29", "2020-03-01",
                              "2020-12-31"])
    pick = list(rng.choice(len(days), size=max(nt - len(special) * dup, 1), replace=False))
    dates = list(days[pick])
    if dup:
        dates += list(special[rng.permutation(len(special))[: min(nt - 1, len(special))]])
        # the same day twice (Sentinel-2A and 2B)
        for k in rng.choice(len(dates), size=min(3, len(dates)), replace=False):
            dates.append(dates[k])
    dates = sorted(dates)[:nt] if len(dates) >= nt else sorted(dates)
    return pd.DatetimeIndex(dates)


def make_case(n_pixels, seed):
    """One case: dates, ce, int16 data (pixels, time) and the bool mask of the same shape. All the series share
    the dates of their group; a case holds several groups of dates, so the dates come in per-group blocks."""
    rng = np.random.default_rng(seed)
    nt = int(rng.integers(3, 81))
    dup = int(rng.integers(0, 2))
    dates = make_dates(rng, nt, dup)
    nt = len(dates)
    ce = np.array([force_ce(d) for d in dates], dtype=np.int32)
    doy = np.asarray(dates.dayofyear)
    dat = np.empty((n_pixels, nt), np.int16)
    msk = np.empty((n_pixels, nt), bool)
    for p in range(n_pixels):
        level = rng.uniform(200, 1500)
        amp = rng.uniform(0, 400)
        noise = rng.choice([0.0, 5.0, 30.0, 80.0, 200.0], p=[0.1, 0.2, 0.3, 0.3, 0.1])
        y = level + amp * np.sin(2 * np.pi * (doy - 80) / 365.0) + rng.normal(0, noise, nt)
        # spikes and dips
        k = rng.random(nt) < rng.choice([0.0, 0.03, 0.1])
        y = y + k * rng.choice([-1, 1], nt) * rng.uniform(300, 3000, nt)
        m = np.ones(nt, bool)
        # clouds: bright, mostly masked
        cl = rng.random(nt) < rng.choice([0.0, 0.1, 0.3, 0.5])
        y = np.where(cl, y + rng.uniform(500, 4000, nt), y)
        m &= ~(cl & (rng.random(nt) < 0.85))
        # shadows: dark, masked or not
        sh = rng.random(nt) < rng.choice([0.0, 0.05, 0.15])
        y = np.where(sh, y * rng.uniform(0.2, 0.7, nt), y)
        m &= ~(sh & (rng.random(nt) < 0.7))
        # holes (masked, the value is fine) and no-data
        m &= ~(rng.random(nt) < rng.choice([0.0, 0.1, 0.4]))
        nd = rng.random(nt) < rng.choice([0.0, 0.0, 0.05, 0.2])
        m &= ~nd
        v = np.clip(np.trunc(y), -32768, 32767).astype(np.int16)
        v[nd] = NODATA
        if rng.random() < 0.05:                      # a flat series
            v[:] = int(level)
            v[nd] = NODATA
        dat[p], msk[p] = v, m
    return dates, ce, dat, msk


def run_c(ce, dat, msk, above, below):
    """FORCE's screen_noise on the series: the new masks (pixels, time) and its return code."""
    nt = len(ce)
    n_pixels = dat.shape[0]
    src, out = DATA / "in.bin", DATA / "out.bin"
    with open(src, "wb") as f:
        np.array([nt, n_pixels], np.int32).tofile(f)
        np.array([above, below], np.float32).tofile(f)
        np.array([NODATA], np.int16).tofile(f)
        ce.astype(np.int32).tofile(f)
        np.ascontiguousarray(dat, np.int16).tofile(f)
        np.ascontiguousarray(msk, np.uint8).tofile(f)
    exe = "$HOME/force-ref-work/noise/noise_harness"
    subprocess.run(["wsl", "-e", "bash", "-lc",
                    f"OMP_NUM_THREADS=1 {exe} {_wsl(src)} {_wsl(out)}"], check=True)
    raw = np.fromfile(out, np.uint8)
    rc = int(np.frombuffer(raw[-4:].tobytes(), np.int32)[0])
    return raw[:-4].reshape(n_pixels, nt).astype(bool), rc


def zeit_mask(dates, dat, msk, above, below, arithmetic="force"):
    import zeit

    n_pixels, nt = dat.shape
    cube = xr.DataArray(dat.T.reshape(nt, 1, n_pixels), dims=("time", "y", "x"))
    valid = msk.T.reshape(nt, 1, n_pixels)
    out = zeit.screen_noise(cube, valid, above=above, below=below, dates=dates, arithmetic=arithmetic, n_jobs=1)
    return np.asarray(out.values).reshape(nt, n_pixels).T, out.attrs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pixels", type=int, default=20000, help="series in all, in cases of 500")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--save", default=None, help="write the first cases (up to 2000 series) to this .npz")
    args = ap.parse_args()

    total = same = changed = 0
    zt = ct = 0.0
    saved = []
    n_cases = max(args.pixels // 500, 1)
    for c in range(n_cases):
        dates, ce, dat, msk = make_case(500, args.seed * 100003 + c)
        t0 = time.perf_counter()
        ref, rc = run_c(ce, dat, msk, ABOVE, BELOW)
        ct += time.perf_counter() - t0
        assert rc == 0, rc
        t0 = time.perf_counter()
        got, attrs = zeit_mask(dates, dat, msk, ABOVE, BELOW)
        zt += time.perf_counter() - t0
        eq = (got == ref).all(axis=1)
        total += len(eq)
        same += int(eq.sum())
        changed += int((ref != msk).any(axis=1).sum())
        if not eq.all():
            bad = int(np.flatnonzero(~eq)[0])
            print(f"case {c}: pixel {bad} differs\n  ce  {ce.tolist()}\n  dat {dat[bad].tolist()}\n  in  "
                  f"{msk[bad].astype(int).tolist()}\n  C   {ref[bad].astype(int).tolist()}\n  zeit "
                  f"{got[bad].astype(int).tolist()}")
        if args.save and len(saved) * 500 < 2000:
            saved.append((dates, ce, dat, msk, ref))
    print(f"{total} series in {n_cases} cases: {same} masks equal ({100.0 * same / total:.4f}%); "
          f"{changed} series changed by the filter")
    print(f"C harness (1 thread, with the file i/o and WSL start) {ct:.2f} s, zeit (1 thread) {zt:.2f} s")
    if args.save:
        arrays = {}
        for i, (dates, ce, dat, msk, ref) in enumerate(saved):
            arrays.update({f"dates{i}": dates.values.astype("datetime64[D]"), f"ce{i}": ce, f"dat{i}": dat,
                           f"valid{i}": msk, f"c{i}": ref})
        np.savez_compressed(args.save, n=len(saved), above=ABOVE, below=BELOW, nodata=NODATA, **arrays)
        print("saved", args.save)
    return 0 if same == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
