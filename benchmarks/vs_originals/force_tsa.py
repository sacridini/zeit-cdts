"""Zeit's time series analysis against FORCE 3.11.00's higher-level TSA, on the same synthetic cube.

The FORCE side (``force_tsa.sh``) wrote its outputs in ``workdir("force_tsa")/ref``; this script feeds Zeit's core
with FORCE's own series (the int16 TSI, -9999 as NaN) and compares what comes back with FORCE's int16 outputs, which
are quantized: Zeit's float result is converted the way FORCE writes it (truncation toward zero; SKW and KRT times
1000 and clamped to +-30000; the STM's IQR as trunc(q75) - trunc(q25); the standardized values times 10000).

    python benchmarks/vs_originals/force_tsa.py --part stm,fold,standardize [--jobs 4]

Parts: ``stm`` (the 16 statistics of the whole series), ``fold`` (the ten statistics by year, quarter, month, week and
day of the year), ``standardize``, ``interp`` (the linear, moving, RBF and harmonic interpolations of FORCE's own TSS
onto its 16-day grid, and the harmonic fit's NRT product; the pixels whose IRLS does not converge, which the core
reports, are left out and counted, see ``IRLS_CAP``), ``trend`` (``zeit.linear_trend`` and ``zeit.cat`` of the average folds by year and by month,
against TRY, TRM, CAY and CAM with and without the change penalty), ``cso`` (``zeit.clear_observations``' core on
FORCE's TSS and windows against cso_m1 and cso_m3: NUM, MIN, MAX, RNG and AVG equal; STD, SKW, KRT, the quantiles and IQR
differ by design, shown with a port of FORCE's own code), ``polar`` (``zeit.polar_metrics``' core on FORCE's RBF TSI
against the 39 polar metrics of rbf_polar_adapt and rbf_polar_fixed, and of the edge cases moving_polar (a MOVING TSI
with nodata) and rbf_polar_thr (other thresholds) and zero_polar (a block of zero index: season sum 0) when the
reference folder has them, and the trend and change of each against TRO and CAO; the dates converted from "days from 1 January of the band's year" to FORCE's continuous days, FORCE's in_ce
handling of TRO and CAO checked with a port of its code).

For each product and band it prints the share of pixels that are equal, within +-1, and the largest |difference|.
Where FORCE's result is undefined (a standard deviation, skewness or kurtosis of one value, a skewness or kurtosis
of a constant series: 0/0, which FORCE casts to int16 as it happens) the pixels are left out, and the count is printed.
The target is 100% equal or within +-1; the exit code is 1 when something is outside it.

``specadjust`` (``zeit.spectral_adjust``'s core against FORCE's SPECTRAL_ADJUST: the ten Sentinel-2A bands of Landsat 8, 7
and 5 cubes, FORCE's TSS of each band as an index, which is the raw int16): ``force_tsa.sh`` with ``SENSOR=LND08`` (or LND07,
LND05) and ``ONLY="spec_on spec_off"`` writes ``workdir("force_specadjust")/<sensor>``. Zeit's float output is truncated the
way FORCE's ``(short)`` does (toward zero, wrapped in 16 bits), in two modes: ``force_first_search=True`` (FORCE's literal
first search of the maximum, which skips cluster 9 and may pick the global cluster) must equal FORCE except for +-1 where
``acos`` of the C library and Rust's differ in the last bit; the default (Zeit's: the global cluster never the first pick,
cluster 9 competing) differs from FORCE where the two searches select differently, shown as the pixels beyond +-1.

``tasseled`` (``zeit.tasseled_cap`` against FORCE's TC-BRIGHT, TC-GREEN, TC-WET and TC-DI, the one matrix of Crist 1985, on the
Sentinel-2A cube and the Landsat 8, 7 and 5 ones): ``force_tsa.sh`` with ``ONLY="tasseled tasseled_src"`` (and ``SENSOR=LND08``... with
``DEST=workdir("force_specadjust")/<sensor>``); the input is FORCE's own TSS of the six bands, so that nothing but the
arithmetic is compared, and the truncation is FORCE's ``(short)``.

``noise`` (the filter of FORCE's quality screening, ``zeit.screen_noise``, in the chain: ``zeit.load_force_ard`` over the
cube FORCE made (BOA and QAI -> ``qa_mask`` -> ``screen_noise`` on the band FORCE reads -> NDVI -> ``.where(keep)`` -> TSS -> RBF TSI, the yearly and monthly folds and the 39 polar
metrics, against ``ABOVE_NOISE = 3`` ``BELOW_NOISE = 1``): ``NOISE=1 force_tsa.sh`` (a workdir and a ``DEST`` of its own,
``workdir("force_noise_tsa")/<SENSOR>``; ``SENSOR=LND08`` for the Landsat 8 cube) makes the cube with ``--noise-cases`` and
runs ``noise_off``, ``noise_tss``, ``noise_rbf`` and ``noise_rbf_off``. The TSS must keep the same observations in every pixel.

``writer`` (``zeit.save_force_tsa`` against the files of ``force-higher-level``, the ``noise_writer`` configuration of the same
``NOISE=1 force_tsa.sh``: TSI, STM, the five folds, trends and changes, the 39 polar metrics with TRO and CAO, PCT; 137 files per
sensor): Zeit's products are written to a temporary folder and each file is opened by FORCE's own file name; it compares the
shape, type, no data, CRS, geotransform, blocks, compression, interleave and band descriptions, the FORCE-domain metadata, the
datacube-definition.prj and the values (equal, within +-1, no data on one side only). The TSI is made with the public
``zeit.interpolate(..., calendar="force")`` (FORCE's 365-day calendar; ``_public_tsi`` also measures the default real-day grid,
which differs after a 29 February), the polar metrics and coordinates by the public functions on it; trends and changes read FORCE's own
folds and polar metrics. The known differences (the bands the continuous days rescale in the CAO of the nine polar dates, and the
LOSS whose offset differs by 1) are counted apart.

``--ref <folder>`` reads the outputs from another folder of the same layout: the 500 x 500 measurement cube of the timing
(``force_tsa_timing.sh`` and ``force_tsa_timing.py``), where the parts ``stm`` and ``interp`` check that the agreement
holds on a larger cube (``int_harmonic_part`` is not run there).
"""
import argparse
import sys
import collections
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import force_ref as ref
from common import no_power_throttling, workdir

# FORCE writes STM/FOLD nodata as this.
NODATA = -9999
STM_BANDS = ["MIN", "Q01", "Q10", "Q25", "Q50", "Q75", "Q90", "Q99", "MAX", "AVG", "STD", "RNG", "IQR", "SKW", "KRT", "NUM"]
FOLD_PRODUCTS = {"FBY": "year", "FBQ": "quarter", "FBM": "month", "FBW": "week", "FBD": "doy"}
FOLD_TYPES = ["AVG", "Q50", "STD", "MIN", "MAX", "SKW", "KRT", "IQR", "Q25", "NUM"]

_failed = []
VERBOSE = False


def tsi(config="int_rbf"):
    """FORCE's TSI as ``(pixels, time)`` float64 (NaN where nodata), its dates, and the cube's shape."""
    a, dates = ref.load(config, "TSI")
    nb, ny, nx = a.shape
    v = a.reshape(nb, ny * nx).T.astype(np.float64)
    v[v == NODATA] = np.nan
    return v, pd.to_datetime(dates, format="%Y%m%d"), (ny, nx)


def trunc16(x):
    """``(short)x`` of a float array as FORCE writes it: toward zero; NaN is nodata."""
    x = np.asarray(x, dtype=np.float64)
    out = np.trunc(np.nan_to_num(x, nan=NODATA))
    return np.clip(out, -32768, 32767).astype(np.int32)


def _scaled(x, scale=1000.0, limit=30000.0):
    return np.clip(x * scale, -limit, limit)


def report(title, names, got, want, skip=None, show=16):
    """Prints the agreement of ``got`` with FORCE's ``want`` (both ``(bands, ...)`` ints), band by band when there
    are at most ``show`` bands, else the worst one; ``skip`` marks the pixels left out."""
    got = np.asarray(got).reshape(len(names), -1).astype(np.int64)
    want = np.asarray(want).reshape(len(names), -1).astype(np.int64)
    keep = np.ones(got.shape, bool) if skip is None else ~np.asarray(skip).reshape(got.shape)
    diff = np.abs(got - want)
    n = keep.sum(1)
    equal = ((diff == 0) & keep).sum(1)
    near = ((diff <= 1) & keep).sum(1)
    worst = np.where(keep, diff, 0).max(1)
    pct = lambda k: np.where(n > 0, 100.0 * k / np.maximum(n, 1), 100.0)  # a band left out entirely counts as agreeing
    total_left = int((~keep).sum())
    if len(names) <= show:
        print()
    print(f"{title}   ({len(names)} bands x {got.shape[1]} pixels; {total_left} values left out: undefined in FORCE or a known, explained difference)")
    if len(names) <= show:
        print(f"  {'band':<10}{'equal %':>10}{'within 1 %':>12}{'max |dif|':>11}{'left out':>10}")
        for i, name in enumerate(names):
            print(f"  {name:<10}{pct(equal)[i]:>10.3f}{pct(near)[i]:>12.3f}{worst[i]:>11d}{int((~keep[i]).sum()):>10d}")
    else:
        i = int(np.argmin(pct(near)))
        print(f"  all bands: equal {100.0 * equal.sum() / max(n.sum(), 1):.3f} %, within 1 "
              f"{100.0 * near.sum() / max(n.sum(), 1):.3f} %, max |dif| {worst.max()}; "
              f"worst band {names[i]}: within 1 {pct(near)[i]:.3f} %, max |dif| {worst[i]}")
    if near.sum() < n.sum():
        _failed.append(title)


# ---- STM -----------------------------------------------------------------------------------------------------------

def part_stm(jobs):
    from zeit import _core

    v, _, _ = tsi()
    names = ["min", "p1", "p10", "p25", "p50", "p75", "p90", "p99", "max", "mean", "std", "skew", "kurtosis", "count"]
    t0 = time.perf_counter()
    m = dict(zip(names, np.asarray(_core.tsa.stm_batch(v, names, 1.0, jobs)).T))
    seconds = time.perf_counter() - t0
    # IQR as FORCE writes it: both quantiles truncated first
    q25, q75 = trunc16(m["p25"]), trunc16(m["p75"])
    got = np.stack([
        trunc16(m["min"]), trunc16(m["p1"]), trunc16(m["p10"]), q25, trunc16(m["p50"]), q75, trunc16(m["p90"]),
        trunc16(m["p99"]), trunc16(m["max"]), trunc16(m["mean"]), trunc16(m["std"]), trunc16(m["max"] - m["min"]),
        q75 - q25, trunc16(_scaled(m["skew"])), trunc16(_scaled(m["kurtosis"])), trunc16(m["count"]),
    ])
    want, bands = ref.load("rbf_stm", "STM")
    assert bands == STM_BANDS, bands
    n = m["count"]
    undefined_moment = (n == 1)
    constant = np.isnan(m["skew"]) & (n > 1)  # M2 = 0
    skip = np.zeros(got.shape, bool)
    for name in ("STD", "SKW", "KRT"):
        skip[STM_BANDS.index(name)] |= undefined_moment
    for name in ("SKW", "KRT"):
        skip[STM_BANDS.index(name)] |= constant
    print(f"STM: Zeit {seconds * 1000:.1f} ms for {v.shape[0]} pixels x {v.shape[1]} dates ({jobs} threads); "
          f"{int(undefined_moment.sum())} pixels with one value, {int(constant.sum())} constant")
    report("STM (rbf_stm)", STM_BANDS, got, want, skip)


# ---- fold ----------------------------------------------------------------------------------------------------------

def _fold_conversion(kind, m):
    """The int16 FORCE writes for ``FOLD_TYPE=kind`` from Zeit's fold metrics (name -> ``(groups, pixels)``)."""
    n = m["count"]
    got = {
        "AVG": lambda: trunc16(m["mean"]), "Q50": lambda: trunc16(m["p50"]), "STD": lambda: trunc16(m["std"]),
        "MIN": lambda: trunc16(m["min"]), "MAX": lambda: trunc16(m["max"]),
        "SKW": lambda: trunc16(_scaled(m["skew"])), "KRT": lambda: trunc16(_scaled(m["kurtosis"])),
        "IQR": lambda: trunc16(m["p75"] - m["p25"]), "Q25": lambda: trunc16(m["p25"]), "NUM": lambda: n.astype(np.int32),
    }[kind]()
    got = np.where(n == 0, NODATA, got)
    skip = np.zeros(got.shape, bool)
    if kind in ("STD", "SKW", "KRT"):
        skip |= n == 1
    if kind in ("SKW", "KRT"):
        skip |= np.isnan(m["skew"]) & (n > 1)
    return got, skip


def part_fold(jobs):
    from zeit import _core
    from zeit._tsa import _periods

    v, dates, _ = tsi()
    names = ["mean", "p25", "p50", "p75", "std", "min", "max", "skew", "kurtosis", "count"]
    folds = {}
    seconds = 0.0
    for product, by in FOLD_PRODUCTS.items():
        group, coord = _periods(pd.DatetimeIndex(dates), by)
        t0 = time.perf_counter()
        out = np.asarray(_core.tsa.fold_batch(v, group, len(coord), names, 1.0, jobs))  # (pixels, metrics, groups)
        seconds += time.perf_counter() - t0
        folds[product] = {name: out[:, k, :].T for k, name in enumerate(names)}  # (groups, pixels)
    print(f"fold: Zeit {seconds * 1000:.1f} ms for the five folds of {v.shape[0]} pixels x {v.shape[1]} dates "
          f"({jobs} threads)")
    for kind in FOLD_TYPES:
        for product in FOLD_PRODUCTS:
            want, bands = ref.load(f"fold_{kind}", product)
            got, skip = _fold_conversion(kind, folds[product])
            assert got.shape[0] == len(bands), (product, got.shape, len(bands))
            report(f"fold {kind:<3} {product} (fold_{kind})", bands, got, want, skip, show=12 if VERBOSE else 0)


# ---- standardize ---------------------------------------------------------------------------------------------------

def part_standardize(jobs):
    from zeit import _core

    # NORMALIZE on the TSI: FORCE's std is in units of 1e-4, the output the z-score times 10000
    v, dates, _ = tsi()
    z = np.asarray(_core.tsa.standardize_batch(v, "normalize", 1.0, jobs)).T  # (time, pixels)
    got = trunc16(np.clip(z * 10000.0, -32768, 32767))
    want, bands = ref.load("standardize", "TSI")
    skip = np.broadcast_to(np.isnan(z).all(0), z.shape)
    report("NORMALIZE of the TSI (standardize)", bands, got, want, skip, show=0)
    # CENTER on the folds of the average, from the unstandardized ones of rbf_fold
    for product in ("FBY", "FBQ", "FBM"):
        folded, bands = ref.load("rbf_fold", product)
        x = folded.reshape(len(bands), -1).T.astype(np.float64)
        x[x == NODATA] = np.nan
        c = np.asarray(_core.tsa.standardize_batch(x, "center", 1.0, jobs)).T
        want, bands = ref.load("standardize", product)
        report(f"CENTER of {product} (standardize)", bands, trunc16(c), want, None, show=12)


# ---- interpolation -------------------------------------------------------------------------------------------------

def _agreement(title, got, want, skip=None):
    """The ``report`` plus the share within +-2 and the number of pixels x dates beyond +-1 (for the harmonic fit,
    where two IRLS can stop at slightly different points)."""
    got, want = np.asarray(got).astype(np.int64), np.asarray(want).astype(np.int64)
    keep = np.ones(got.shape, bool) if skip is None else ~np.asarray(skip)
    diff = np.abs(got - want)[keep]
    n = max(int(keep.sum()), 1)
    print(f"  {title}: within 2 {100.0 * (diff <= 2).sum() / n:.4f} %, beyond 1: {int((diff > 1).sum())} of {n}, "
          f"beyond 2: {int((diff > 2).sum())}, max |dif| {int(diff.max()) if diff.size else 0}")


# Where the bisquare IRLS of a pixel does not converge (the core reports it: ``harmonic_iterations`` is 65535) it cycles
# between a few predictions and stops after the 100 iterations at the point GSL's iteration cap, rounding and the order
# of the sums happen to give, which differs among FORCE, GSL in numpy and Zeit: such a pixel's value is not reproducible
# (about 1 pixel in 100 of FORCE's cubes, most of them still within +-1 of FORCE). They are detected, not listed: the
# converged pixels must agree within +-1, and the others are only counted.
IRLS_CAP = 65535


def _not_converged(_core, v, t_in, kw, jobs):
    """Mask of the pixels whose harmonic fit ran all its iterations without converging."""
    it = np.asarray(_core.tsa.harmonic_iterations(v, t_in, modes=kw["modes"], trend=kw["trend"], fit_lo=kw["fit_lo"],
                                                  fit_hi=kw["fit_hi"], period=kw["period"], n_jobs=jobs))
    return it == IRLS_CAP


def _left_out(title, got, want, capped):
    """Marks the not-converged pixels as left out, and says how they did anyway."""
    skip = np.zeros(got.shape, bool)
    skip[:, capped] = True
    diff = np.abs(got.astype(np.int64) - np.asarray(want).reshape(got.shape).astype(np.int64))[:, capped]
    print(f"  {title}: {int(capped.sum())} pixels whose IRLS ran 100 iterations without converging are left out "
          f"(their result depends on where the cycle is cut); of them, {int((diff.max(0) > 1).sum())} have a date "
          f"beyond +-1 of FORCE, max |dif| {int(diff.max()) if diff.size else 0}")
    return skip


def part_interp(jobs):
    import zeit
    from zeit import _core

    # FORCE's TSS (int16, -9999 missing) at its own dates and calendar (365 days a year, so period 365)
    # (the measurement cube's folder has the TSS in "baseline" and only some of the configurations)
    a, dates = ref.load("int_none" if (ref.REF / "out" / "int_none").exists() else "baseline", "TSS")
    nb, ny, nx = a.shape
    v = a.reshape(nb, ny * nx).T.astype(np.float64)
    v[v == NODATA] = np.nan
    t_in = np.array([ref.ce_of(str(d)[:8]) for d in dates], dtype=np.float64)  # "20180101_SEN2A"
    first, last = ref.ce_of(20180101), ref.ce_of(20221231)
    grid = ref.tsi_grid(first, last, 16).astype(np.float64)
    fit_all = (float(first), float(last))
    fit_part = (float(ref.ce_of(20180101)), float(ref.ce_of(20201231)))
    configs = [
        ("int_linear", dict(method="linear")),
        ("int_moving", dict(method="moving", window=16.0)),
        ("int_rbf", dict(method="rbf", sigma=[8.0, 16.0, 32.0], cutoff=0.95)),
        ("int_harmonic", dict(method="harmonic", modes=3, trend=True, fit_lo=fit_all[0], fit_hi=fit_all[1],
                              period=365.0)),
        ("int_harmonic_part", dict(method="harmonic", modes=3, trend=True, fit_lo=fit_part[0], fit_hi=fit_part[1],
                                   period=365.0)),
    ]
    configs = [c for c in configs if (ref.REF / "out" / c[0]).exists()]
    # the same, as the public function takes it: zeit.interpolate(calendar="force"); the harmonic period is FORCE's 365 by default
    fits = {"int_harmonic": ("2018-01-01", "2022-12-31"), "int_harmonic_part": ("2018-01-01", "2020-12-31")}
    public = {name: {k: val for k, val in kw.items() if k in ("method", "sigma", "cutoff", "window", "modes", "trend")}
              | ({"fit": fits[name]} if name in fits else {}) for name, kw in configs}
    cube = _tss_cube(a, dates)
    print(f"interpolation: {v.shape[0]} pixels x {v.shape[1]} dates -> {len(grid)} dates ({jobs} threads), "
          f"zeit.interpolate(calendar='force')")
    for config, kw in configs:
        t0 = time.perf_counter()
        pub = zeit.interpolate(cube, step=16, start=POL_FIRST_DATE_ISO, end=POL_LAST_DATE_ISO, calendar="force", nodata=None,
                               n_jobs=jobs, **public[config])
        out = np.asarray(pub.values).reshape(len(pub), -1).T        # (pixels, grid)
        seconds = time.perf_counter() - t0
        want, bands = ref.load(config, "TSI")
        assert len(bands) == len(grid), (config, len(bands), len(grid))
        assert [t.strftime("%Y%m%d") for t in pd.DatetimeIndex(pub.time.values)] == [b[:8] for b in bands], \
            f"{config}: the dates of zeit.interpolate(calendar='force') are not FORCE's"
        print(f"{config}: Zeit {seconds * 1000:.1f} ms")
        got = trunc16(out.T)
        skip = None
        if kw["method"] == "harmonic":
            capped = _not_converged(_core, v, t_in, kw, jobs)
            skip = _left_out("TSI", got, want, capped)
        report(f"TSI ({config})", bands, got, want, skip, show=0)
        if kw["method"] == "harmonic":
            _agreement("TSI", got, want.reshape(len(bands), -1), skip)
        if config == "int_harmonic_part":
            # the NRT product: TSS - prediction for the dates after the fit, only where TSS is valid
            late = t_in > fit_part[1]
            late_dates = cube.time.values[late]
            pred = np.asarray(zeit.interpolate(cube, calendar="force", times=late_dates, nodata=None, n_jobs=jobs,
                                               **public[config]).values).reshape(len(late_dates), -1).T
            nrt = trunc16((v[:, late] - pred).T)
            want_nrt, nbands = ref.load(config, "NRT")
            assert len(nbands) == int(late.sum()), (len(nbands), int(late.sum()))
            skip = _left_out("NRT", nrt, want_nrt, capped)
            report("NRT (int_harmonic_part)", nbands, nrt, want_nrt, skip, show=0)
            _agreement("NRT", nrt, want_nrt.reshape(len(nbands), -1), skip)


# ---- trend and change (TRY, TRM, CAY, CAM) --------------------------------------------------------------------------

# FORCE's trend and CAT, in plain Python, as the C is written (H/trend-hl.c, C/stats-cl.c, GPL-3, David Frantz): the
# same recurrences and int16 casts, Hill's approximate critical t (iterated to 1e-4 in p) and, with CHANGE_PENALTY, the
# penalized change of a candidate compared with the best one's *unpenalized* change, in float32. It is the check that the
# few pixels where Zeit's result differs (the exact critical t near the limit; the corrected penalty) differ for that and
# nothing else: with it the 100x100 pixels of FORCE's outputs come out equal.
TREND_BANDS = ["MEAN", "OFFSET", "SLOPE", "PCT_GAIN", "ABS_GAIN", "RSQ", "SIG", "RMSE", "MAE", "MAXRES", "NUM", "LENGTH"]
CAT_BANDS = (["CHANGE", "LOSS", "YEAR-OF-CHANGE"]
             + [f"{part}-{name.replace('_', '-')}" for part in ("TOTAL", "BEFORE", "AFTER") for name in TREND_BANDS])
# (fold of the fold_AVG run, its trend product, its change product, the period of each fold step)
TREND_FOLDS = (("FBY", "TRY", "CAY", lambda i: 2018 + i), ("FBM", "TRM", "CAM", lambda i: 1 + i))
CONF = np.float32(0.95)


def _short(x):
    """C's ``(short)x`` of a double on x86: truncation, wrapping to 16 bits; NaN and the out of range give 0."""
    if x != x or abs(x) >= 2.0 ** 31:
        return 0
    return ((int(x) + 32768) & 0xFFFF) - 32768


def _hill_inv_t(p, df):
    import math

    a = 1.0 / (df - 0.5)
    b = 48.0 / (a * a)
    c = ((20700.0 * a / b - 98.0) * a - 16.0) * a + 96.36
    d = ((94.5 / (b + c) - 3.0) / b + 1.0) * math.sqrt(a * math.pi * 0.5) * df
    if df == 1:
        return math.cos(p * math.pi / 2) / math.sin(p * math.pi / 2)
    if df == 2:
        return math.sqrt(2.0 / (p * (2.0 - p)) - 2.0)
    y = (d * p) ** (2.0 / df)
    if y > 0.05 + a:
        pz = 0.5 * (1.0 - p)
        if pz > 0.42:
            r = math.sqrt(-math.log(0.5 - pz))
            x = (((2.3212128 * r + 4.8501413) * r - 2.2979648) * r - 2.7871893) / ((1.6370678 * r + 3.5438892) * r + 1.0)
        else:
            r = pz * pz
            x = pz * (((-25.4410605 * r + 41.3911977) * r - 18.6150006) * r + 2.5066282) / (
                (((3.1308291 * r - 21.0622410) * r + 23.0833674) * r - 8.4735109) * r + 1.0)
        y = x * x
        if df < 5:
            c = c + 0.3 * (df - 4.5) * (x + 0.6)
        c = (((0.05 * d * x - 5.0) * x - 7.0) * x - 2.0) * x + b + c
        y = (((((0.4 * y + 6.3) * y + 36.0) * y + 94.5) / c - y - 3.0) / b + 1.0) * x
        y = a * y * y
        y = math.exp(y) - 1.0 if y > 0.002 else 0.5 * y * y + y
        return math.sqrt(df * y)
    y = ((1.0 / (((df + 6.0) / (df * y) - 0.089 * d - 0.822) * (df + 2.0) * 3.0) + 0.5 / (df + 4.0)) * y - 1.0) * (
        df + 1.0) / (df + 2.0) + 1.0 / y
    return math.sqrt(df * y)


def _hill_t_p(t, df):
    import math

    abst, tsq = abs(t), t * t
    if df == 1:
        return 1.0 - 2.0 * math.atan(abst) / math.pi
    if df == 2:
        return 1.0 - abst / math.sqrt(tsq + 2.0)
    if df == 3:
        return 1.0 - 2.0 * (math.atan(abst / math.sqrt(3.0)) + abst * math.sqrt(3.0) / (tsq + 3.0)) / math.pi
    if df == 4:
        return 1.0 - abst * (1.0 + 2.0 / (tsq + 4.0)) / math.sqrt(tsq + 4.0)
    a9 = df - 0.5
    b9 = 48.0 * a9 * a9
    t9 = t * t / df
    z8 = a9 * math.log(1.0 + t9) if t9 >= 0.04 else a9 * (((1.0 - t9 * 0.75) * t9 / 3.0 - 0.5) * t9 + 1.0) * t9
    p7 = ((0.4 * z8 + 3.3) * z8 + 24.0) * z8 + 85.5
    b7 = 0.8 * z8 ** 2 + 100.0 + b9
    z = (1.0 + (-p7 / b7 + z8 + 3.0) / b9) * math.sqrt(z8)
    az = abs(z)
    q = (((((0.0000053830 * az + 0.0000488906) * az + 0.0000380036) * az + 0.0032776263) * az + 0.0211410061) * az
         + 0.0498673470) * az + 1.0
    return q ** -16


def hill_critical_t(df, p=None):
    """FORCE's critical t of the two-tailed test (``tscore``): Hill's approximation, adjusted until its p is within
    1e-4 of the level."""
    p0 = float(np.float32(1.0) - CONF) if p is None else p
    p1, diff, t = p0, 1.0, 0.0
    while abs(diff) > 0.0001:
        t = _hill_inv_t(p1, df)
        diff = _hill_t_p(t, df) - p0
        p1 -= diff
    return t


def _fit(y, lo, hi, plen, crit, whole, nf, in_ce=False):
    """FORCE's trend of the valid values of ``y[lo:hi]`` (x = the index): the 12 int16 of a trend or of a part of the
    change, NODATA where FORCE leaves them. ``whole``: trend(), not a part of cat()."""
    out = [NODATA] * 12
    k = mx = my = vx = vy = cv = 0.0
    for f in range(lo, hi):
        if y[f] != y[f]:
            continue
        k += 1.0
        if k == 1.0:
            mx, my = float(f), y[f]
        else:
            omx, omy = mx, my
            mx = omx + (f - omx) / k
            my = omy + (y[f] - omy) / k
            vx += (f - omx) * (f - mx)
            vy += (y[f] - omy) * (y[f] - my)
            cv += (k - 1.0) / k * (f - omx) * (y[f] - omy)
    if k < 1 or (whole and k < 3):
        return out
    out[0], out[10], out[11] = _short(my), _short(k), _short(plen if not whole else nf)
    if k < 3:
        return out
    cv, vx, vy = cv / (k - 1.0), vx / (k - 1.0), vy / (k - 1.0)
    slp = cv / vx
    off = my - slp * mx
    with np.errstate(all="ignore"):
        rsq = (cv * cv / (vx * vy) if vx * vy != 0 else float("nan")) * 10000.0
    ssqe = sae = sxsq = 0.0
    maxe = -32768.0
    for f in range(lo, hi):
        if y[f] != y[f]:
            continue
        e = y[f] - (off + slp * f)
        ssqe += e * e
        sae += abs(e)
        sxsq += (f - mx) * (f - mx)
        if abs(e) > maxe:
            maxe = abs(e)
    if in_ce:  # values in continuous days (the polar metrics' dates): the mean and the slope lose the 365 days a year
        my -= (365 * (nf - 1)) // 2  # C's integer arithmetic
        slp -= 365
        if not whole:  # cat() scales before the test of significance and the offset, trend() after the test
            slp *= 1000
        else:  # trend() writes the mean after the adjustment, cat() before
            out[0] = _short(my)
    seb = (1.0 / (k - 2.0) * ssqe) ** 0.5 / sxsq ** 0.5
    with np.errstate(all="ignore"):
        t = np.float32(slp) / np.float32(seb)
    tc = np.float32(crit[int(k) - 2])
    sig = -1 if t <= -tc else 1 if t >= tc else 0
    if in_ce and whole:
        slp *= 1000
    plen = nf if whole else plen
    yhat = off + slp * (0 if whole else lo)
    if whole:
        gain = _short(slp * nf / off * 100.0) if off > 0 else 0
    else:
        gain = _short(slp * plen / yhat * 100.0) if yhat > 0 else 0
    out[1], out[2] = _short(yhat if not whole else off), _short(slp)
    out[3], out[4], out[5], out[6] = gain, _short(slp * plen), _short(rsq), sig
    out[7], out[8], out[9] = _short((ssqe / k) ** 0.5), _short(sae / k), _short(maxe)
    return out


def _change_step(y, penalty, bug=True, f32=True):
    """The step of the greatest change and its change: FORCE's loop as written (``bug``: the penalized change against
    the best one's real change) or with the penalized ones compared with each other; in float32 or double."""
    ft = np.float32 if f32 else float
    best = ft(-32768.0)
    best_real, f_change = None, 0
    nf = len(y)
    for f in range(1, nf):
        if y[f] != y[f]:
            continue
        pre = next((g for g in range(f - 1, -1, -1) if y[g] == y[g]), None)
        if pre is None:
            continue
        now = real = ft(y[pre] - y[f])
        if now > 0 and penalty:
            post = next((g for g in range(f + 1, nf) if y[g] == y[g]), None)
            if post is None:
                continue
            now = ft(float(now) * (float(y[pre] - y[post]) / 1e4))
        if now > best:
            best = real if bug else now
            best_real, f_change = real, f
    return (None, 0) if best_real is None else (f_change, int(best_real))


def literal_trend(v, crit, in_ce=False):
    """FORCE's trend (12 int16 per row) of the rows of ``v`` (pixels, folds), NaN missing."""
    nf = v.shape[1]
    return np.array([_fit(row, 0, nf, nf, crit, True, nf, in_ce) for row in v.tolist()], dtype=np.int32)


def literal_cat(v, crit, penalty, period, in_ce=False):
    """FORCE's CAT (39 int16 per row) of the rows of ``v``; ``period(i)``: the YEAR_OF_CHANGE of fold step ``i``."""
    nf = v.shape[1]
    out = np.full((v.shape[0], 39), NODATA, dtype=np.int32)
    for p, y in enumerate(v.tolist()):
        f, change = _change_step(y, penalty)
        if f is None:
            continue
        out[p, 0], out[p, 2] = change, period(f)
        total = _fit(y, 0, nf, nf, crit, False, nf, in_ce)
        before = _fit(y, 0, f - 1, f - 1, crit, False, nf, in_ce)
        after = _fit(y, f, nf, nf - f, crit, False, nf, in_ce)
        out[p, 3:15], out[p, 15:27], out[p, 27:39] = total, before, after
        out[p, 1] = _short(np.float32(change) / np.float32(total[1]) * np.float32(100)) if total[1] > 0 else 0
    return out


def _to_force(a, names, scale=None):
    """Zeit's float result ``(pixels, bands)`` as the int16 FORCE writes: truncation, NaN as NODATA; R-squared times
    10000."""
    a = np.array(a, dtype=np.float64)
    for band, factor in (scale or {}).items():
        a[:, names.index(band)] *= factor
    return trunc16(a)


def part_trend(jobs):
    """Zeit's trend and CAT of FORCE's average folds (FBY, FBM of fold_AVG: the RBF TSI, AVG) against TRY/TRM and
    CAY/CAM of rbf_trend_nopen and rbf_trend_pen. A difference is "known" when it is the exact critical t against Hill's
    near the limit (SIG), or the corrected penalty (another f_change); the literal FORCE in Python must then give
    FORCE's value."""
    from zeit import _core

    for fold, tr_product, ca_product, period in TREND_FOLDS:
        a, _ = ref.load("fold_AVG", fold)
        nf = a.shape[0]
        v = a.reshape(nf, -1).T.astype(np.float64)
        v[v == NODATA] = np.nan
        crit = {df: hill_critical_t(df) for df in range(1, nf)}
        crit_list = [float("nan")] + [crit[df] for df in range(1, nf - 1)]
        from scipy import stats

        exact = {df: stats.t.ppf(1 - 0.05 / 2, df) for df in range(1, nf - 1)}
        print(f"\n== {fold}: {v.shape[0]} pixels x {nf} folds; critical t of df 1..{nf - 2}, Hill's (FORCE) | exact (Zeit): "
              + ", ".join(f"{crit[d]:.4f} | {exact[d]:.4f}" for d in range(1, nf - 1)))

        # ---- trend
        t0 = time.perf_counter()
        z = np.asarray(_core.tsa.trend_batch(v, 0.95, "two", jobs))
        seconds = time.perf_counter() - t0
        got = _to_force(z, TREND_BANDS, {"RSQ": 10000.0}).T
        want, bands = ref.load("rbf_trend_nopen", tr_product)
        assert bands == TREND_BANDS, bands
        want = want.reshape(12, -1)
        lit = literal_trend(v, crit_list).T
        print(f"{tr_product}: Zeit {seconds * 1000:.2f} ms for {v.shape[0]} pixels x {nf} folds ({jobs} threads)")
        report(f"{tr_product} literal FORCE in Python (check of the port)", bands, lit, want)
        _compare_with_known_causes(f"{tr_product} (rbf_trend_nopen)", bands, got, want, lit,
                                   pixel_cause=None, sig_rows=[bands.index("SIG")], v=v, rsq_rows=[bands.index("RSQ")])

        # ---- change, without and with the penalty
        for config, penalty in (("rbf_trend_nopen", False), ("rbf_trend_pen", True)):
            t0 = time.perf_counter()
            z = np.asarray(_core.tsa.cat_batch(v, penalty, 0.95, "two", jobs))
            seconds = time.perf_counter() - t0
            z = z.copy()
            idx = z[:, 2]
            z[:, 2] = np.where(np.isnan(idx), np.nan, [period(int(i)) if i == i else 0 for i in idx])
            got = _to_force(z, CAT_BANDS, {f"{p}-RSQ": 10000.0 for p in ("TOTAL", "BEFORE", "AFTER")}).T
            want, bands = ref.load(config, ca_product)
            assert bands == CAT_BANDS, bands
            want = want.reshape(39, -1)
            lit = literal_cat(v, crit_list, penalty, period).T
            fixed = [_change_step(row, penalty, bug=False)[0] for row in v.tolist()]
            fixed = np.array([NODATA if f is None else period(f) for f in fixed])
            print(f"{ca_product}: Zeit {seconds * 1000:.2f} ms ({config}, {jobs} threads)")
            report(f"{ca_product} literal FORCE in Python (check of the port)", bands, lit, want, show=0)
            _compare_with_known_causes(f"{ca_product} ({config})", bands, got, want, lit,
                                       pixel_cause=(penalty, fixed, period),
                                       sig_rows=[i for i, b in enumerate(bands) if b.endswith("-SIG")], v=v,
                                       rsq_rows=[i for i, b in enumerate(bands) if b.endswith("-RSQ")])


def _compare_with_known_causes(title, names, got, want, lit, pixel_cause, sig_rows, v, rsq_rows):
    """Reports ``got`` (Zeit) against ``want`` (FORCE) band by band and counts what differs beyond +-1, separating the
    values explained by a known cause: the significance where the literal FORCE (Hill) gives FORCE's value and Zeit's
    differs; whole pixels of the change where Zeit's f_change is not FORCE's because of the corrected penalty."""
    got, want, lit = (np.asarray(x, dtype=np.int64) for x in (got, want, lit))
    nb, npx = got.shape
    undefined = np.zeros(got.shape, bool)
    for r in rsq_rows:  # R-squared of a constant series: 0/0, which FORCE casts as it happens
        undefined[r] = (got[r] == NODATA) & (want[r] != NODATA)
    outside = (np.abs(got - want) > 1) & ~undefined
    # (2) the corrected penalty: the pixels whose change is another step than FORCE's (the whole pixel differs)
    pen_pixels = np.zeros(npx, bool)
    if pixel_cause is not None:
        penalty, fixed, period = pixel_cause
        year_row = names.index("YEAR-OF-CHANGE")
        differs = got[year_row] != want[year_row]
        pen_pixels = differs & (lit[year_row] == want[year_row])
        n_unexplained_step = int((differs & ~pen_pixels).sum())
        not_fixed = int((fixed != got[year_row]).sum())
        print(f"  change step differs from FORCE's in {int(differs.sum())} pixels: {int(pen_pixels.sum())} where the literal "
              f"FORCE (penalized against the best one's real change, float32) gives FORCE's step, "
              f"{n_unexplained_step} unexplained; Zeit's step is not that of the corrected comparison in float32 in "
              f"{not_fixed} pixels")
    # (1) the significance: Zeit's exact critical t against Hill's, in the pixels with the same change step
    sig_known = np.zeros(got.shape, bool)
    for r in sig_rows:
        sig_known[r] = (got[r] != want[r]) & (lit[r] == want[r]) & ~pen_pixels
    known = sig_known | pen_pixels[None, :]
    # a pixel left out entirely must be one the literal FORCE reproduces in every band
    if pen_pixels.any():
        bad = int(((lit[:, pen_pixels] != want[:, pen_pixels]).any(0)).sum())
        print(f"  of those {int(pen_pixels.sum())} pixels, {bad} differ from FORCE in some band even for the literal Python")
    n_sig = int(sig_known.sum())
    if sig_rows:
        total_sig_diff = int(sum(((got[r] != want[r]) & ~pen_pixels).sum() for r in sig_rows))
        print(f"  SIG differs from FORCE (outside the pixels of another step) in {total_sig_diff} values: {n_sig} where Hill's critical t (the literal FORCE) "
              f"gives FORCE's value and the exact one does not, {total_sig_diff - n_sig} unexplained")
    print(f"  beyond +-1 in {int(outside.sum())} values; {int((outside & known).sum())} of them from those causes, "
          f"{int((outside & ~known).sum())} left")
    report(title + ", the known causes left out", names, got, want, skip=known | undefined, show=16 if len(names) <= 16 else 0)
    off = (got != want) & ~known & ~undefined
    if off.any():
        print("  values off by 1 (the rest of the bands equal): "
              + ", ".join(f"{names[r]} {int(off[r].sum())}" for r in range(nb) if off[r].any()))


# ---- clear-sky observations (CSO) ----------------------------------------------------------------------------------

# FORCE's CSO in plain Python, as the C is written (H/cso-hl.c, C/stats-cl.c, GPL-3, David Frantz): the intervals from the
# window's start through the valid observations to its end, Pébay's recurrences over the k intervals, and then the
# observations' count n where the intervals' count k belongs: STD divides by n - 1, SKW and KRT by n, the quantiles are
# those of the first n intervals (in time order). With more observations than intervals (the same day twice) FORCE reads
# memory left over from before; those windows are marked and left out. A window without a valid observation: STD, SKW,
# KRT and the quantiles come out 0 (n = 0 leaves the skewness and kurtosis at 0, and GSL's quantile of no values is 0).
CSO_PRODUCTS = ["NUM", "MIN", "MAX", "RNG", "IQR", "AVG", "STD", "SKW", "KRT", "Q25", "Q50", "Q75"]
CSO_EXACT = ["NUM", "MIN", "MAX", "RNG", "AVG"]          # the same on both sides, except for quantization
CSO_BY_DESIGN = ["STD", "SKW", "KRT", "Q25", "Q50", "Q75", "IQR"]  # Zeit's k against FORCE's n
# Zeit's metric of each product
CSO_ZEIT = {"NUM": "count", "MIN": "min", "MAX": "max", "RNG": "range", "AVG": "mean", "STD": "std", "SKW": "skew",
            "KRT": "kurtosis", "Q25": "p25", "Q50": "p50", "Q75": "p75", "IQR": "iqr"}


def _div(a, b):
    """C's double division: x / 0 is inf or NaN, not an exception."""
    import math

    if b != 0:
        return a / b
    return math.nan if a == 0 or a != a else math.copysign(math.inf, a)


def _clamp(x):
    """FORCE's ``if (x < -30000) x = -30000; if (x > 30000) x = 30000``: a NaN stays NaN (Python's min and max would not)."""
    return -30000.0 if x < -30000 else 30000.0 if x > 30000 else x


def force_windows(first, last, step):
    """FORCE's windows ``[start, end)`` as continuous days (``ce``) for DATE_RANGE ``first``..``last`` (YYYYMMDD) and
    MONTH_STEP: counted while ``year < last year or month < last month``, so a window that starts in the last month is
    lost (December, with a range that ends then)."""
    y0, m0, y1, m1 = first // 10000, first // 100 % 100, last // 10000, last // 100 % 100
    count, year, month = 0, y0, m0
    while year < y1 or (year <= y1 and month < m1):
        count += 1
        month += step
        if month > 12:
            year, month = year + 1, month - 12
    out, year, month = [], y0, m0
    for _ in range(count):
        end_year, end_month = (year, month + step) if month + step <= 12 else (year + 1, month + step - 12)
        out.append((ref.ce_of(year * 10000 + month * 100 + 1), ref.ce_of(end_year * 10000 + end_month * 100 + 1)))
        year, month = end_year, end_month
    return out


def _force_window(obs, start, end):
    """One window of FORCE's CSO: the 12 int16 of ``CSO_PRODUCTS`` and whether it read stale memory (n > k). ``obs``:
    the ``ce`` of the valid observations in the window, in time order."""
    import math

    n = k = 0
    mean = var = skew = kurt = 0.0
    gaps = []
    left = start

    def push(d):
        nonlocal k, mean, var, skew, kurt
        k += 1
        delta = d - mean
        delta_n = delta / k
        delta_n2 = delta_n * delta_n
        tmp = delta * delta_n * (k - 1)
        mean += delta_n
        kurt += tmp * delta_n2 * (k * k - 3 * k + 3) + 6 * delta_n2 * var - 4 * delta_n * skew
        skew += tmp * delta_n * (k - 2) - 3 * delta_n * var
        var += tmp
        gaps.append(float(np.float32(d)))

    for ce in obs:
        n += 1
        if ce > left:
            push(ce - left)
            left = ce
    if end - left > 0:
        push(end - left)
    low, high = min(gaps), max(gaps)
    sk = kt = 0.0
    if n > 0:
        sd = math.sqrt(var / n)
        sk = _clamp(_div(skew, n * sd ** 3) * 1000)
        kt = _clamp((_div(kurt, (n * (var / n)) * (var / n)) - 3) * 1000)
    stale = n > k
    q = [0, 0, 0]
    if n > 0 and not stale:
        first_n = np.sort(np.array(gaps[:n], dtype=np.float64))
        for i, p in enumerate((0.25, 0.5, 0.75)):
            index = p * (n - 1)
            lhs = int(index)
            delta = index - lhs
            value = first_n[lhs] if lhs == n - 1 else (1 - delta) * first_n[lhs] + delta * first_n[lhs + 1]
            q[i] = _short(float(np.float32(value)))
    std = _short(math.sqrt(v) if (v := _div(var, n - 1)) >= 0 else math.nan)
    return [n, _short(low), _short(high), _short(high - low), q[2] - q[0], _short(mean), std, _short(sk), _short(kt),
            q[0], q[1], q[2]], stale


def literal_cso(valid, ce, windows):
    """FORCE's CSO (12 int16 per window) of the rows of ``valid`` (pixels, time; boolean) at the days ``ce``:
    ``(products, windows, pixels)``, and the ``(windows, pixels)`` mask of the windows that read stale memory."""
    spans = [(int(np.searchsorted(ce, a, "left")), int(np.searchsorted(ce, b, "left"))) for a, b in windows]
    out = np.zeros((len(CSO_PRODUCTS), len(windows), valid.shape[0]), np.int32)
    stale = np.zeros((len(windows), valid.shape[0]), bool)
    for p in range(valid.shape[0]):
        row = valid[p]
        for w, ((a, b), (lo, hi)) in enumerate(zip(windows, spans)):
            values, stale[w, p] = _force_window(ce[lo:hi][row[lo:hi]].tolist(), a, b)
            out[:, w, p] = values
    return out, stale


def _cso_prm_check():
    """The CSO's SCREEN_QAI and DATE_RANGE against those of the TSS that feeds the core (int_none)."""
    def lines(name):
        text = (ref.REF / "prm" / f"{name}.prm").read_text()
        return {k.strip(): v.strip() for k, _, v in (l.partition("=") for l in text.splitlines()
                                                      if "=" in l and not l.lstrip().startswith("#"))}

    tss = lines("int_none")
    for config in ("cso_m1", "cso_m3"):
        cso = lines(config)
        same = all(cso[key] == tss[key] for key in ("SCREEN_QAI", "DATE_RANGE", "DOY_RANGE"))
        print(f"{config}: SCREEN_QAI, DATE_RANGE and DOY_RANGE the same as int_none's (the TSS): {same}")
        assert same, (config, {key: (cso[key], tss[key]) for key in ("SCREEN_QAI", "DATE_RANGE", "DOY_RANGE")})


def part_cso(jobs):
    """Zeit's CSO of FORCE's TSS (valid where it is not -9999) on FORCE's own windows and ``ce`` against cso_m1 and
    cso_m3. NUM, MIN, MAX, RNG and AVG must agree (+-1, quantized); STD, SKW, KRT, the quantiles and the IQR differ by
    design (Zeit uses the k intervals where FORCE mixes in the n observations), shown against FORCE's own code in Python."""
    from zeit import _core

    _cso_prm_check()
    a, dates = ref.load("int_none", "TSS")
    nb, ny, nx = a.shape
    tss = a.reshape(nb, ny * nx).T
    valid = tss != NODATA
    ce = np.array([ref.ce_of(str(d)[:8]) for d in dates], dtype=np.int64)
    assert (np.diff(ce) >= 0).all()
    same_day = int((np.diff(ce) == 0).sum())
    clouds = ~ref.truth()["masked"].reshape(nb, -1).T
    print(f"CSO: {valid.shape[0]} pixels x {nb} dates; valid observations: {int(valid.sum())} "
          f"({int((valid != clouds).sum())} differ from the truth's mask: the TSS is also nodata where the index is "
          f"undefined, so the TSS is the mask used); dates on the same day: {same_day}")
    names = [CSO_ZEIT[p] for p in CSO_PRODUCTS]
    values = np.where(valid, 1.0, np.nan)
    for config, step in (("cso_m1", 1), ("cso_m3", 3)):
        windows = force_windows(20180101, 20221231, step)
        want = {p: ref.load(config, p) for p in CSO_PRODUCTS}
        nw = len(windows)
        for p, (arr, bands) in want.items():
            assert arr.shape[0] == nw, (config, p, arr.shape[0], nw)
        print(f"\n== {config}: {nw} windows of {step} month(s), {bands[0]} to {bands[-1]} (FORCE's bands); Zeit's own "
              f"calendar would make {nw + (1 if step == 1 else 0)} (the last window is not compared)")
        t0 = time.perf_counter()
        out = np.asarray(_core.tsa.cso_batch(values, ce.astype(np.float64), np.array(windows, dtype=np.float64), names,
                                             jobs))  # (pixels, metrics, windows)
        seconds = time.perf_counter() - t0
        print(f"{config}: Zeit {seconds * 1000:.1f} ms ({jobs} threads)")
        m = {p: out[:, i, :].T for i, p in enumerate(CSO_PRODUCTS)}  # (windows, pixels)
        n = m["NUM"]
        got = {
            "NUM": n.astype(np.int32), "MIN": trunc16(m["MIN"]), "MAX": trunc16(m["MAX"]), "RNG": trunc16(m["RNG"]),
            "AVG": trunc16(m["AVG"]), "STD": trunc16(m["STD"]), "SKW": trunc16(_scaled(m["SKW"])),
            "KRT": trunc16(_scaled(m["KRT"])), "Q25": trunc16(m["Q25"]), "Q50": trunc16(m["Q50"]),
            "Q75": trunc16(m["Q75"]), "IQR": trunc16(m["Q75"]) - trunc16(m["Q25"]),
        }
        report(f"CSO {config}: NUM, MIN, MAX, RNG, AVG", CSO_EXACT, np.stack([got[p] for p in CSO_EXACT]),
               np.stack([want[p][0].reshape(nw, -1) for p in CSO_EXACT]))
        t0 = time.perf_counter()
        lit, stale = literal_cso(valid, ce, windows)
        print(f"{config}: FORCE's code in Python {time.perf_counter() - t0:.1f} s; {int(stale.sum())} windows with more "
              f"observations than intervals (left out where they read stale memory), "
              f"{int((n == 0).sum())} windows without a valid observation")
        skip = np.stack([stale if p in ("Q25", "Q50", "Q75", "IQR") else np.zeros(stale.shape, bool)
                         for p in CSO_PRODUCTS])
        report(f"CSO {config}: FORCE's code in Python, the 12 products", CSO_PRODUCTS, lit,
               np.stack([want[p][0].reshape(nw, -1) for p in CSO_PRODUCTS]), skip)
        print(f"\n  by design: Zeit (k intervals) against FORCE (n), values of {nw} windows x {valid.shape[0]} pixels")
        print(f"  {'product':<9}{'Zeit = FORCE %':>16}{'values changed':>16}{'pixels changed':>16}"
              f"{'of them n=0':>13}{'FORCE = python %':>18}")
        for product in CSO_BY_DESIGN:
            w = want[product][0].reshape(nw, -1).astype(np.int64)
            lit_p = lit[CSO_PRODUCTS.index(product)].astype(np.int64)
            ok = ~stale if product in ("Q25", "Q50", "Q75", "IQR") else np.ones(w.shape, bool)
            changed = (got[product] != w) & ok
            print(f"  {product:<9}{100.0 * (1 - changed.sum() / ok.sum()):>16.3f}{int(changed.sum()):>16}"
                  f"{int(changed.any(0).sum()):>16}{int((changed & (n == 0)).sum()):>13}"
                  f"{100.0 * ((lit_p == w) & ok).sum() / ok.sum():>18.3f}")
        # the port of FORCE's code must give FORCE's own values, whatever differs from Zeit's
        for product in CSO_BY_DESIGN:
            w = want[product][0].reshape(nw, -1).astype(np.int64)
            ok = ~stale if product in ("Q25", "Q50", "Q75", "IQR") else np.ones(w.shape, bool)
            # SKW and KRT times 1000 land on exact integers for regular series (e.g. -500.0): FORCE's compiled C and
            # Python's evaluation order of the same doubles can fall either side of it, so those are allowed +-1.
            tolerance = 1 if product in ("SKW", "KRT") else 0
            if (np.abs(lit[CSO_PRODUCTS.index(product)] - w) > tolerance)[ok].any():
                _failed.append(f"CSO {config}: FORCE's code in Python does not give FORCE's {product}")


# ---- polar phenology metrics (POL, TRO, CAO) -----------------------------------------------------------------------

POL_FIRST_DATE, POL_LAST_DATE, POL_STEP = 20180101, 20221231, 16
POL_FIRST_DATE_ISO, POL_LAST_DATE_ISO = "2018-01-01", "2022-12-31"
# The date metrics: Zeit counts them from 1 January of the band's year, FORCE from 1 January of the first year (+ 365 y).
POL_DATES = ["DEM", "DLM", "DPS", "DSS", "DMS", "DES", "DEV", "DAV", "DLV", "DPY"]
POL_IN_CE = 9          # FORCE's TRO and CAO treat the first 9 metrics (not DPY) as continuous days (in_ce)


def wrap16(x):
    """``(short)x`` of a double on x86 as FORCE writes it: toward zero, then the low 16 bits (an integer past the range
    wraps); NaN is NODATA."""
    x = np.asarray(x, dtype=np.float64)
    out = np.trunc(np.nan_to_num(x, nan=NODATA, posinf=0.0, neginf=0.0))
    out = np.where(np.abs(out) >= 2.0 ** 31, 0.0, out).astype(np.int64)  # past an int, x86 gives INT_MIN: low bits 0
    return (((out + 32768) & 0xFFFF) - 32768).astype(np.int32)


def _polar_names():
    from zeit._tsa import POLAR_NAMES

    return list(POLAR_NAMES)


# The polar configurations: name -> (adaptive, the configuration whose TSI is the input, start, mid, end thresholds).
POLAR_CONFIGS = {
    "rbf_polar_adapt": (True, "int_rbf", (0.2, 0.5, 0.8)),
    "rbf_polar_fixed": (False, "int_rbf", (0.2, 0.5, 0.8)),
    "moving_polar": (True, "moving_polar", (0.2, 0.5, 0.8)),
    "rbf_polar_thr": (True, "int_rbf", (0.1, 0.4, 0.9)),
    "zero_polar": (True, "zero_polar", (0.2, 0.5, 0.8)),
    # DATE_RANGE from the middle of the first year (the TSI's first step is there): FORCE's seasons are found the same way
    # (the first step within one step after the long-term start), so the ones the series covers agree.
    "rbf_polar_feb": (True, "rbf_polar_feb", (0.2, 0.5, 0.8), 20180210),
    "rbf_polar_jun": (True, "rbf_polar_jun", (0.2, 0.5, 0.8), 20180601),
    "rbf_polar_dec": (True, "rbf_polar_dec", (0.2, 0.5, 0.8), 20181201),
}


def polar_zeit(jobs, adaptive, config="int_rbf", thresholds=(0.2, 0.5, 0.8), first=POL_FIRST_DATE, v=None):
    """``zeit.polar_metrics(..., calendar="force")`` of FORCE's own TSI (or of ``v``, ``(pixels, dates)``, Zeit's own), dated as
    FORCE prints the steps of its grid (``_ce_date``): ``(metrics, years, pixels)`` floats (NaN where Zeit has none), the TSI's
    ``ce`` relative to the first year, and the seconds."""
    import xarray as xr
    import zeit

    if v is None:
        v, _, _ = tsi(config)
    grid = ref.tsi_grid(ref.ce_of(first), ref.ce_of(POL_LAST_DATE), POL_STEP).astype(np.int64)
    assert len(grid) == v.shape[1], (len(grid), v.shape)
    ce = grid - (POL_FIRST_DATE // 10000) * 365
    # float64: the TSI is exact in int16, and for float32 input the public function returns float32 (the metrics rounded to 24 bits
    # before the truncation FORCE does: a VGM of 4999.99999 becomes 5000), which the float64 core output did not
    cube = xr.DataArray(v.T.reshape(len(grid), -1, 1).astype(np.float64), dims=("time", "y", "x"),
                        coords={"time": pd.DatetimeIndex([_ce_date(c) for c in grid])})
    t0 = time.perf_counter()
    out = zeit.polar_metrics(cube, _polar_names(), start=thresholds[0], mid=thresholds[1], end=thresholds[2], adaptive=adaptive,
                             calendar="force", nodata=None, n_jobs=jobs).values   # (metrics, years, pixels, 1)
    seconds = time.perf_counter() - t0
    return out.reshape(out.shape[0], out.shape[1], -1), ce, seconds


def force_scale(zeit_out):
    """Zeit's ``(metrics, years, pixels)`` with the dates counted as FORCE counts them (+ 365 per year)."""
    out = zeit_out.copy()
    for k, name in enumerate(_polar_names()):
        if name in POL_DATES:
            out[k] += 365 * np.arange(out.shape[1])[:, None]
    return out


def load_polar(config, suffix="POL"):
    """FORCE's ``<MET>-<suffix>`` outputs: ``(metrics, years or bands, pixels)`` int16."""
    arrays = [ref.load(config, f"{name}-{suffix}")[0] for name in _polar_names()]
    return np.stack([a.reshape(a.shape[0], -1) for a in arrays])


def summary_by_metric(title, names, got, want, skip=None):
    """The agreement per metric of ``got`` and FORCE's ``want`` (both ``(metrics, bands, pixels)``), over its bands and
    pixels: the share equal and within +-1 and the largest |difference|; ``skip`` marks the values left out."""
    got, want = np.asarray(got).astype(np.int64), np.asarray(want).astype(np.int64)
    keep = np.ones(got.shape, bool) if skip is None else ~np.asarray(skip)
    diff = np.where(keep, np.abs(got - want), 0)
    print(f"\n{title}   ({len(names)} metrics x {got.shape[1]} bands x {got.shape[2]} pixels; {int((~keep).sum())} "
          f"values left out)")
    print(f"  {'metric':<8}{'equal %':>10}{'within 1 %':>12}{'max |dif|':>11}{'left out':>10}")
    for k, name in enumerate(names):
        n = int(keep[k].sum())
        print(f"  {name:<8}{100.0 * ((diff[k] == 0) & keep[k]).sum() / max(n, 1):>10.3f}"
              f"{100.0 * ((diff[k] <= 1) & keep[k]).sum() / max(n, 1):>12.3f}{int(diff[k].max()):>11d}"
              f"{int((~keep[k]).sum()):>10d}")
    if (diff > 1).any():
        _failed.append(title)


def _wrapped(a, names, scale=None):
    """Zeit's float result ``(pixels, bands)`` as the int16 FORCE writes: R-squared times 10000, truncation, and a value past
    the range wrapping (the slope of a date times 1000 does)."""
    a = np.array(a, dtype=np.float64)
    for band, factor in (scale or {}).items():
        a[:, names.index(band)] *= factor
    return wrap16(a)


def _yearly(zeit_out, force_out, k, adaptive=True):
    """The series FORCE's trend and change read for metric ``k``, ``(pixels, years)``: its int16 POL output. From Zeit's: the
    dates from 1 January of each year for the 9 that FORCE has in continuous days (in_ce converts the result), the others
    as FORCE has them, all truncated. DPV without ``adaptive`` is FORCE's -DPY (Zeit writes 0)."""
    names = _polar_names()
    if names[k] == "DPV" and not adaptive:
        return np.ascontiguousarray(np.trunc(-force_out[names.index("DPY")].T), dtype=np.float64)
    source = zeit_out if k < POL_IN_CE else force_out
    return np.ascontiguousarray(np.trunc(source[k].T), dtype=np.float64)


def _in_ce_from_zeit(z, series):
    """FORCE's trend of a date series in continuous days (in_ce), from Zeit's ``trend_batch`` of the dates counted from
    1 January of each year: the mean without the 365 days a year (FORCE subtracts those of all the bands, whatever
    is valid), the slope times 1000, and the gains from that slope."""
    nf = series.shape[1]
    valid = np.isfinite(series)
    mean_index = (valid * np.arange(nf)).sum(1) / np.maximum(valid.sum(1), 1)
    out = np.array(z, dtype=np.float64)
    slope = z[:, 2] * 1000.0
    with np.errstate(all="ignore"):
        out[:, 0] = z[:, 0] + 365.0 * mean_index - (365 * (nf - 1)) // 2
        out[:, 2] = slope
        out[:, 3] = np.where(z[:, 1] > 0, slope * z[:, 11] / z[:, 1] * 100.0, 0.0)
        out[:, 4] = slope * z[:, 11]
    return out


def _crit_list(nf):
    crit = {df: hill_critical_t(df) for df in range(1, nf)}
    return [float("nan")] + [crit[df] for df in range(1, nf - 1)]


def polar_trend(jobs, names, zeit_out, force_out, want_pol, config, adaptive, bad):
    """TRO: ``zeit.linear_trend``'s core on each metric's yearly series against FORCE's ``<MET>-TRO``; the 9 date metrics,
    which FORCE has in continuous days, are converted as FORCE's in_ce does (see ``_in_ce_from_zeit``), and FORCE's own
    code in Python (``literal_trend``, in_ce) on FORCE's POL outputs must give FORCE's values."""
    from zeit import _core

    want = load_polar(config, "TRO")
    nf = zeit_out.shape[1]
    crit = _crit_list(nf)
    got = np.zeros_like(want, dtype=np.int32)
    t0 = time.perf_counter()
    for k, name in enumerate(names):
        series = _yearly(zeit_out, force_out, k, adaptive)
        z = np.asarray(_core.tsa.trend_batch(series, 0.95, "two", jobs))
        if k < POL_IN_CE:
            # FORCE's R-squared is that of the continuous days (365 a year added), which is not that of the dates from
            # 1 January: the trend of the continuous series gives it
            continuous = series + 365.0 * np.arange(nf)
            rsq = np.asarray(_core.tsa.trend_batch(continuous, 0.95, "two", jobs))[:, TREND_BANDS.index("RSQ")]
            z = _in_ce_from_zeit(z, series)
            z[:, TREND_BANDS.index("RSQ")] = rsq
        got[k] = _wrapped(z, TREND_BANDS, {"RSQ": 10000.0}).T
    seconds = time.perf_counter() - t0
    print(f"\nTRO ({config}): Zeit's trend of the 39 yearly series in {seconds * 1000:.1f} ms ({jobs} threads)")
    lit = np.zeros_like(want, dtype=np.int32)
    for k in range(len(names)):
        v = want_pol[k].T.astype(np.float64)
        v[v == NODATA] = np.nan
        lit[k] = literal_trend(v, crit, in_ce=k < POL_IN_CE).T
    summary_by_metric(f"TRO literal FORCE in Python on FORCE's POL ({config}; check of the port)", names, lit, want)
    # the significance, where the exact critical t of Zeit and Hill's of FORCE differ and the literal code gives FORCE's
    sig, rsq = TREND_BANDS.index("SIG"), TREND_BANDS.index("RSQ")
    known = np.zeros(got.shape, bool)
    known[:, sig] = (got[:, sig] != want[:, sig]) & (lit[:, sig] == want[:, sig])
    undefined = np.zeros(got.shape, bool)  # the R-squared of a constant series is 0/0: FORCE's int16 of a NaN is 0
    undefined[:, rsq] = (got[:, rsq] == NODATA) & (want[:, rsq] != NODATA)
    skip_bad = np.broadcast_to(bad, got.shape)  # the pixels with a season FORCE leaves undefined: its series is garbage
    summary_by_metric(f"TRO ({config}): Zeit's trend of the yearly series, in_ce applied to the dates", names,
                      got, want, known | undefined | skip_bad)
    print(f"  left out: SIG where the exact critical t differs from Hill's ({int(known.sum())} values); R-squared of "
          f"constant series ({int(undefined.sum())})")


def polar_cat(jobs, names, zeit_out, force_out, want_pol, config, adaptive, bad):
    """CAO: ``zeit.cat``'s core on each metric's yearly series against FORCE's ``<MET>-CAO``. FORCE has the 9 date metrics
    in continuous days, and its cat() then scales the slope by 1000 before the test of significance and the offset, and
    does not correct the change (a loss of dates between two years is a difference of continuous days): those are
    checked with FORCE's own code in Python (``literal_cat``, in_ce) on FORCE's POL outputs, and Zeit's result is
    compared with FORCE's for the bands in_ce leaves alone (the year of the change, the counts, R-squared and the
    errors)."""
    from zeit import _core

    want = load_polar(config, "CAO")
    nf = zeit_out.shape[1]
    crit = _crit_list(nf)
    period = lambda i: POL_FIRST_DATE // 10000 + i
    got = np.zeros_like(want, dtype=np.int32)
    lit = np.zeros_like(want, dtype=np.int32)
    t0 = time.perf_counter()
    for k, name in enumerate(names):
        series = _yearly(zeit_out, force_out, k, adaptive)
        if k < POL_IN_CE:  # in continuous days, as FORCE reads them (see above)
            series = series + 365.0 * np.arange(nf)
        z = np.asarray(_core.tsa.cat_batch(series, False, 0.95, "two", jobs)).copy()
        idx = z[:, 2]
        z[:, 2] = np.where(np.isnan(idx), np.nan, [period(int(i)) if i == i else 0 for i in idx])
        got[k] = _wrapped(z, CAT_BANDS, {f"{p}-RSQ": 10000.0 for p in ("TOTAL", "BEFORE", "AFTER")}).T
    seconds = time.perf_counter() - t0
    # FORCE's LOSS reads the offset it wrote, truncated to int16 (Zeit divides by the exact offset): from the int16 values
    change, offset, loss = (CAT_BANDS.index(b) for b in ("CHANGE", "TOTAL-OFFSET", "LOSS"))
    c, o = got[:, change].astype(np.float32), got[:, offset].astype(np.float32)
    with np.errstate(all="ignore"):
        forced = np.where(o > 0, wrap16(np.trunc(c / o * np.float32(100))), 0)
    got[:, loss] = np.where(got[:, change] == NODATA, NODATA, forced)
    print(f"\nCAO ({config}): Zeit's change of the 39 yearly series in {seconds * 1000:.1f} ms ({jobs} threads)")
    t0 = time.perf_counter()
    for k in range(len(names)):
        v = want_pol[k].T.astype(np.float64)
        v[v == NODATA] = np.nan
        lit[k] = literal_cat(v, crit, False, period, in_ce=k < POL_IN_CE).T
    print(f"  FORCE's code in Python on FORCE's POL outputs: {time.perf_counter() - t0:.1f} s")
    summary_by_metric(f"CAO literal FORCE in Python on FORCE's POL ({config}; check of the port)", names, lit, want)
    # the bands FORCE's in_ce changes for the 9 date metrics: the offset, the slope, the gains and the significance of
    # each part (the slope minus 365 and times 1000, before the offset and the test) and the loss, which reads the offset
    affected = [i for i, b in enumerate(CAT_BANDS)
                if b == "LOSS" or b.endswith(("-OFFSET", "-SLOPE", "-PCT-GAIN", "-ABS-GAIN", "-SIG"))]
    skip = np.zeros(got.shape, bool)
    skip[:POL_IN_CE][:, affected] = True
    known = np.zeros(got.shape, bool)  # the significance, where Hill's t (FORCE) and the exact one (Zeit) differ
    for r in (i for i, b in enumerate(CAT_BANDS) if b.endswith("-SIG")):
        known[POL_IN_CE:, r] = (got[POL_IN_CE:, r] != want[POL_IN_CE:, r]) & (lit[POL_IN_CE:, r] == want[POL_IN_CE:, r])
    undefined = np.zeros(got.shape, bool)  # the R-squared of a constant part: 0/0
    for r in (i for i, b in enumerate(CAT_BANDS) if b.endswith("-RSQ")):
        undefined[:, r] = (got[:, r] == NODATA) & (want[:, r] != NODATA)
    summary_by_metric(f"CAO ({config}): Zeit's change of the yearly series (the 9 date metrics in continuous days, "
                      f"without the {len(affected)} bands FORCE's in_ce alters)", names, got, want,
                      skip | known | undefined | np.broadcast_to(bad, got.shape))
    print(f"  left out: the {len(affected)} bands of the 9 date metrics that FORCE's in_ce alters ({int(skip.sum())} "
          f"values); SIG where the exact critical t differs from Hill's ({int(known.sum())}); R-squared of constant "
          f"parts ({int(undefined.sum())})")


def part_polar(jobs):
    """Zeit's polar metrics of FORCE's own TSI (the RBF's) against the 39 products of rbf_polar_adapt and rbf_polar_fixed
    (POL), and Zeit's trend and change of each of them against TRO and CAO."""
    names = _polar_names()
    for config, (adaptive, tsi_config, thresholds, *first) in POLAR_CONFIGS.items():
        if not (ref.REF / "out" / config / "X0000_Y0000").is_dir():
            print(f"\n== {config}: not in the reference folder, skipped")
            continue
        zeit_out, ce, seconds = polar_zeit(jobs, adaptive, tsi_config, thresholds, *first)
        got_f = force_scale(zeit_out)
        want = load_polar(config)
        assert want.shape == got_f.shape, (want.shape, got_f.shape)
        got = wrap16(got_f)
        nan_zeit = np.isnan(got_f)
        undefined = nan_zeit & (want != NODATA)               # NaN where FORCE converts an undefined float to int16
        overflow = ~nan_zeit & (np.abs(np.trunc(np.nan_to_num(got_f))) > 32767)
        skip = undefined | overflow
        if first:
            # A series that starts after the long-term start of the phenological year: FORCE looks for that start
            # for ever and finds no season (every metric of the pixel is a NaN written as 0, as for a season that
            # no step is in); Zeit skips it and measures the seasons whose start is in the series. Compared where
            # FORCE found a season; Zeit may not lack one that FORCE has.
            none = (want[names.index("LTS")] == 0) & (want[names.index("LGS")] == 0) & (want[names.index("DEM")] == 0)
            measured = none & ~nan_zeit
            lost = undefined & ~none
            skip = skip | measured
            print(f"\n{config}, the series from {first[0]}: of {none.size} pixels x bands FORCE finds no season in "
                  f"{int(none.sum())}; Zeit measures {int(measured[0].sum())} of those and lacks {int(lost[0].sum())} "
                  f"that FORCE has")
            if lost.any():
                _failed.append(f"POL {config}: Zeit lacks seasons that FORCE has")
        print(f"\n== {config}: Zeit {seconds * 1000:.1f} ms for {zeit_out.shape[2]} pixels x {len(ce)} dates "
              f"({jobs} threads)")
        if not adaptive:
            # Without POL_ADAPTIVE FORCE writes theta0.ce - theta.ce with theta0 = 0, that is -DPY (in continuous days);
            # Zeit writes 0.
            dpv, dpy = names.index("DPV"), names.index("DPY")
            skip[dpv] = True
            minus = np.where(want[dpy] == NODATA, NODATA, -want[dpy].astype(np.int32))
            print(f"DPV without adaptive: FORCE's value is -DPY in {100 * (want[dpv] == minus).mean():.3f} % of its "
                  f"values (Zeit: 0)")
        summary_by_metric(f"POL ({config})", names, got, want, skip)
        print(f"  left out: undefined in FORCE (NaN in Zeit) {int(undefined.sum())} values"
              + "".join(f", {names[k]} {int(undefined[k].sum())}" for k in range(len(names)) if undefined[k].any())
              + f"; int16 overflow {int(overflow.sum())} values"
              + "".join(f", {names[k]} {int(overflow[k].sum())}" for k in range(len(names)) if overflow[k].any()))
        bad = undefined.any(axis=(0, 1))[None, None, :]  # pixels with an undefined season in any metric
        if first:
            bad = bad | measured.any(axis=(0, 1))[None, None, :]  # and those whose seasons only Zeit measures
        if bad.any():
            print(f"  {int(bad.sum())} pixels have a season FORCE leaves undefined (Zeit: NaN); their TRO and CAO are left out")
        polar_trend(jobs, names, zeit_out, got_f, want, config, adaptive, bad)
        polar_cat(jobs, names, zeit_out, got_f, want, config, adaptive, bad)


# ---- spectral adjustment ---------------------------------------------------------------------------------------------

SPEC_BANDS = ["BLUE", "GREEN", "RED", "REDEDGE1", "REDEDGE2", "REDEDGE3", "BROADNIR", "NIR", "SWIR1", "SWIR2"]
SPEC_SENSORS = ["LND08", "LND07", "LND05"]


def wrap_int16(x):
    """FORCE's ``(short)x`` for a double: ``(int)`` toward zero, then the low 16 bits (what gcc does on x86-64)."""
    return np.trunc(np.asarray(x, np.float64)).astype(np.int32).astype(np.int16)


def spec_inputs(folder, sensor):
    """The cube's values ``(pixels, dates, 6)`` of ``spec_src.npz``, FORCE's ten TSS bands ``(10, pixels, dates)`` and the
    dates, checked against each other."""
    import rasterio

    src = np.load(folder / "spec_src.npz")
    assert str(src["sensor"]) == sensor, (str(src["sensor"]), sensor)
    values = src["values"]                                      # (dates, 6, y, x)
    nt, _, ny, nx = values.shape
    tss = np.zeros((len(SPEC_BANDS), nt, ny, nx), np.int16)
    out = folder / "out" / "spec_on" / "X0000_Y0000"
    for b, name in enumerate(SPEC_BANDS):
        hits = sorted(out.glob(f"*_{name}_TSS.tif"))
        assert len(hits) == 1, (name, hits)
        with rasterio.open(hits[0]) as ds:
            assert ds.count == nt, (name, ds.count, nt)
            assert [int(d.split("_")[0]) for d in ds.descriptions] == [int(d) for d in src["dates"]], name
            tss[b] = ds.read()
    to_px = lambda a: a.reshape(a.shape[:-2] + (ny * nx,))
    return to_px(values).transpose(2, 0, 1), to_px(tss).transpose(0, 2, 1), src["dates"], (ny, nx)


def part_specadjust(jobs):
    from zeit import _core

    base = SPEC_BASE or workdir("force_specadjust")
    folders = [(sn, base / sn) for sn in SPEC_SENSORS if (base / sn / "spec_src.npz").exists()]
    if not folders:
        raise SystemExit(f"no spec_src.npz under {base}: run force_tsa.sh with SENSOR=LND08 ONLY='spec_on spec_off'")
    for sensor, folder in folders:
        values, tss, dates, (ny, nx) = spec_inputs(folder, sensor)
        npx, nt, _ = values.shape
        # FORCE's mask: every band of an unprocessed observation is nodata (the QAI's nodata, clouds and shadows).
        valid = ~(tss == NODATA).all(0)                         # (pixels, dates)
        print("=" * 118)
        print(f"{sensor}: {npx} pixels x {nt} dates; FORCE processes {int(valid.sum())} of {valid.size} pixel-dates "
              f"({100 * valid.mean():.1f} %)")
        v = values[valid].astype(np.float64)                    # (n, 6)
        want = tss[:, valid]                                    # (10, n)
        edge = np.broadcast_to((np.arange(npx) < nx)[:, None], valid.shape)[valid]
        results = {}
        for mode, flag in (("FORCE's first search (force_first_search=True)", True), ("Zeit's default", False)):
            t0 = time.perf_counter()
            z = np.asarray(_core.specadjust.specadjust_batch(v, sensor, jobs, flag))
            seconds = time.perf_counter() - t0
            got = wrap_int16(z).T                               # (10, n)
            results[flag] = got
            n_failed = len(_failed)
            report(f"{sensor}, {mode}: {v.shape[0]} pixel-dates, Zeit {seconds * 1000:.0f} ms ({jobs} threads)",
                   SPEC_BANDS, got, want)
            if not flag:
                del _failed[n_failed:]                          # a known, explained difference (see below)
            d = np.abs(got.astype(np.int32) - want)
            print(f"  pixel-dates equal in all ten bands: {100 * (d == 0).all(0).mean():.3f} %; "
                  f"within 1 in all: {100 * (d <= 1).all(0).mean():.3f} %; "
                  f"values off by exactly 1: {int((d == 1).sum())} of {d.size}; beyond 1: {int((d > 1).sum())} values "
                  f"in {int((d > 1).any(0).sum())} pixel-dates")
            print(f"  the {int(edge.sum())} pixel-dates of the edge-case row (zeros, negatives, high, saturated): "
                  f"{100 * (d[:, edge] == 0).all(0).mean():.3f} % equal in all ten bands, max |dif| {int(d[:, edge].max())}")
        forced, fixed = results[True], results[False]
        d_force = np.abs(forced.astype(np.int32) - want)
        d_fixed = np.abs(fixed.astype(np.int32) - want)
        d_modes = np.abs(fixed.astype(np.int32) - forced)
        a = (d_fixed > 1).any(0)                                # Zeit's default beyond 1 of FORCE
        b = (d_modes > 1).any(0)                                # the two modes beyond 1 of each other
        c = (d_modes > 0).any(0)                                # the two modes differ at all
        print(f"\n{sensor}: where Zeit's default departs from FORCE is where the two first searches differ:")
        print(f"  pixel-dates beyond +-1 of FORCE in Zeit's default (A): {int(a.sum())} of {a.size} ({100 * a.mean():.3f} %)")
        print(f"  pixel-dates where the two modes differ beyond +-1 (B): {int(b.sum())}")
        print(f"  A and not B: {int((a & ~b).sum())}; B and not A: {int((b & ~a).sum())}; the two modes differ at all "
              f"(any band, by any amount): {int(c.sum())}, of those within +-1 of FORCE in Zeit's default: "
              f"{int((c & ~a).sum())}")
        print(f"  FORCE's literal mode beyond +-1 of FORCE: {int((d_force > 1).any(0).sum())} pixel-dates")
        if (d_force > 1).any() or (a & ~b).any():
            _failed.append(f"{sensor}: specadjust")


TC_PRODUCTS = ["TC-BRIGHT", "TC-GREEN", "TC-WET", "TC-DI"]
TC_COMPONENTS = ["brightness", "greenness", "wetness", "disturbance"]
TC_SOURCES = ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"]


def tc_read(folder, config, products):
    """FORCE's TSS of each product of a configuration, ``(products, dates, y, x)`` int16, and the dates."""
    import rasterio

    out, dates = [], None
    for name in products:
        hits = sorted((folder / "out" / config / "X0000_Y0000").glob(f"*_{name}_TSS.tif"))
        assert len(hits) == 1, (config, name, hits)
        with rasterio.open(hits[0]) as ds:
            out.append(ds.read())
            dates = [int(d.split("_")[0]) for d in ds.descriptions]
    return np.stack(out), dates


def part_tasseled(jobs):
    """``zeit.tasseled_cap`` on the int16 bands FORCE read (its ``tasseled_src`` run: the six bands as indices) against FORCE's
    TC-BRIGHT, TC-GREEN, TC-WET and TC-DI (``tasseled`` run) of the Sentinel-2A cube and of the Landsat 8, 7 and 5 ones (the
    same matrix for every sensor). The int16 input goes through ``zeit.tasseled_cap`` with a ``platform`` coordinate and the
    float32 output is truncated the way FORCE's ``(short)`` does. Only the pixel-dates FORCE computes (a band of the QAI-screened
    observation not nodata) are compared; elsewhere FORCE writes nodata."""
    import xarray as xr
    import zeit

    base = SPEC_BASE or workdir("force_specadjust")
    folders = [("SEN2A", ref.REF, "sentinel-2a")] + [(sn, base / sn, f"landsat-{sn[-1]}") for sn in SPEC_SENSORS]
    for sensor, folder, platform in folders:
        if not (folder / "out" / "tasseled").exists():
            print(f"{sensor}: no tasseled run under {folder}; run force_tsa.sh with ONLY='tasseled tasseled_src'")
            continue
        src, dates = tc_read(folder, "tasseled_src", TC_SOURCES)            # (6, dates, y, x)
        want, dates_tc = tc_read(folder, "tasseled", TC_PRODUCTS)           # (4, dates, y, x)
        assert dates == dates_tc
        nb, nt, ny, nx = src.shape
        valid = ~(src == NODATA).all(0)                                     # (dates, y, x)
        print("=" * 118)
        print(f"{sensor}: {ny * nx} pixels x {nt} dates; FORCE computes {int(valid.sum())} of {valid.size} pixel-dates "
              f"({100 * valid.mean():.1f} %)")
        cube = xr.DataArray(src.transpose(1, 0, 2, 3), dims=("time", "band", "y", "x"),
                            coords={"time": pd.to_datetime([str(d) for d in dates], format="%Y%m%d"),
                                    "band": ["blue", "green", "red", "nir08", "swir16", "swir22"],
                                    "platform": ("time", [platform] * nt)})
        t0 = time.perf_counter()
        got = zeit.tasseled_cap(cube, TC_COMPONENTS, nodata=None, n_jobs=1).values  # (dates, 4, y, x) float32
        seconds = time.perf_counter() - t0
        got = wrap_int16(got.transpose(1, 0, 2, 3))
        n_failed = len(_failed)
        report(f"{sensor}: {int(valid.sum())} pixel-dates, Zeit {seconds * 1000:.0f} ms (1 thread)", TC_COMPONENTS,
               np.where(valid[None], got, 0), np.where(valid[None], want, 0))
        d = np.abs(got.astype(np.int32) - want)
        print(f"  pixel-dates equal in all four: {100 * (d == 0).all(0)[valid].mean():.3f} %; values off by exactly 1: "
              f"{int(((d == 1) & valid[None]).sum())} of {int(valid.sum()) * 4}; beyond 1: {int(((d > 1) & valid[None]).sum())}")
        print(f"  the {int((~valid).sum())} pixel-dates FORCE leaves as nodata: "
              f"{100 * (want[:, ~valid] == NODATA).mean():.3f} % are nodata in all four products")
        if (want[:, ~valid] != NODATA).any() and n_failed == len(_failed):
            _failed.append(f"{sensor}: tasseled nodata")


# ---- the noise filter in the chain ---------------------------------------------------------------------------------------

# Per sensor of the cubes force_tsa.sh makes with NOISE=1: the bands of the BOA and the positions of the red and the NIR.
NOISE_SENSORS = {
    "SEN2A": (["BLUE", "GREEN", "RED", "REDEDGE1", "REDEDGE2", "REDEDGE3", "BROADNIR", "NIR", "SWIR1", "SWIR2"], 2, 7),
    "LND08": (["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"], 2, 3),
}
NOISE_BASE = None


def noise_read_ard(folder, bands):
    """The cube's BOA ``(dates, bands, y, x)`` int16 and QAI ``(dates, y, x)`` int16 as FORCE reads them, and the dates."""
    import rasterio

    tile = folder / "ard" / "X0000_Y0000"
    boa_files = sorted(tile.glob("*_BOA.tif"))
    boa, qai, dates = [], [], []
    for f in boa_files:
        with rasterio.open(f) as ds:
            assert ds.count == len(bands), (f.name, ds.count)
            boa.append(ds.read())
        with rasterio.open(str(f).replace("_BOA.tif", "_QAI.tif")) as ds:
            qai.append(ds.read(1))
        dates.append(f.name[:8])
    return np.stack(boa), np.stack(qai), dates


def _ndvi_ratio(boa, red, nir):
    """(NIR - red) / (NIR + red) in float32 (NaN where the sum is 0), as ``index_differenced`` computes it."""
    n, r = boa[:, nir].astype(np.int32), boa[:, red].astype(np.int32)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (n - r).astype(np.float32) / (n + r).astype(np.float32)


def noise_chain(boa, qai, dates, bands, red, nir, jobs, above, below, band="blue"):
    """Zeit's side in FORCE's order: the QAI mask, the filter on the raw blue band, the index, NaN where the mask says.
    Returns the QAI mask, the filter's mask and its attrs, the NDVI TSS as FORCE's int16 (-9999 off the mask), and the
    seconds of the filter."""
    import xarray as xr
    import zeit

    time_index = pd.to_datetime(dates, format="%Y%m%d")
    cube = xr.DataArray(boa, dims=("time", "band", "y", "x"), coords={"time": time_index, "band": bands})
    valid = np.asarray(zeit.qa_mask(xr.DataArray(qai, dims=("time", "y", "x"), coords={"time": time_index}), "force"))
    t0 = time.perf_counter()
    keep = zeit.screen_noise(cube, valid, above=above, below=below, band=band, arithmetic="force", n_jobs=jobs)
    seconds = time.perf_counter() - t0
    ratio = _ndvi_ratio(boa, red, nir)
    ndvi = ratio * np.float32(10000.0)
    ndvi = np.where((ratio >= -1) & (ratio <= 1), ndvi, np.nan)              # FORCE: nodata where |ndvi| > 1 or the sum is 0
    ndvi = xr.DataArray(ndvi, dims=("time", "y", "x")).where(xr.DataArray(keep.values, dims=("time", "y", "x")))
    return valid, keep.values, keep.attrs, trunc16(ndvi.values).astype(np.int16), seconds


def noise_chain_ard(folder, sensor, bands, above, below, jobs, noise_band=None):
    """The same chain through ``zeit.load_force_ard`` over the cube's ``ard`` folder: the reader makes the QAI mask, runs the
    filter on the raw band (``noise_band``, by default the shortest wavelength of ``bands``, as FORCE) and puts NaN where the
    mask says; then NDVI as above. Returns FORCE's int16 NDVI TSS, the seconds of the whole read-and-filter and the dates."""
    import dask
    import zeit

    t0 = time.perf_counter()
    cube = zeit.load_force_ard(folder / "ard", sensors=[sensor], bands=bands, above_noise=above, below_noise=below,
                               noise_band=noise_band)
    with dask.config.set(scheduler="threads", num_workers=jobs):
        values = cube.compute()
    seconds = time.perf_counter() - t0
    n, r = values.sel(band="NIR").values, values.sel(band="RED").values
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (n - r) / (n + r)
    ndvi = np.where((ratio >= -1) & (ratio <= 1), ratio * np.float32(10000.0), np.nan)
    dates = [d for d in values.time.dt.strftime("%Y%m%d").values]
    return trunc16(ndvi).astype(np.int16), seconds, dates


def _chain_finite(boa, red, nir):
    """Where FORCE's NDVI has a value (the sum is not 0 and the index is within -1 and 1)."""
    ratio = _ndvi_ratio(boa, red, nir)
    return (ratio >= -1) & (ratio <= 1)


def _tss_cube(tss, dates):
    """A TSS ``(dates, ...)`` int16 (-9999 missing; ``dates`` as YYYYMMDD, any suffix after them) as a float ``(time, y, x)``
    DataArray (NaN missing)."""
    import xarray as xr

    v = np.asarray(tss).reshape(len(dates), -1, 1).astype(np.float64)
    v[v == NODATA] = np.nan
    return xr.DataArray(v, dims=("time", "y", "x"), coords={"time": pd.to_datetime([str(d)[:8] for d in dates], format="%Y%m%d")})


def _tsi_public(tss, dates, jobs, calendar="force"):
    """``zeit.interpolate`` (RBF, step 16) of a TSS ``(dates, ...)`` int16 over FORCE's range, in the given calendar: the DataArray."""
    import zeit

    return zeit.interpolate(_tss_cube(tss, dates), "rbf", step=POL_STEP, start=POL_FIRST_DATE_ISO, end=POL_LAST_DATE_ISO,
                            calendar=calendar, nodata=None, n_jobs=jobs)


def _tsi_from(tss, dates, jobs):
    """The public RBF interpolation of a TSS ``(dates, y, x)`` int16 (-9999 missing) onto FORCE's 16-day grid
    (``calendar="force"``): the TSI as the int16 FORCE keeps, ``(grid, pixels)``, and the grid's size."""
    out = _tsi_public(tss, dates, jobs)
    return trunc16(out.values.reshape(len(out), -1)), len(out)


def _noise_products(sensor, config, tss, dates, jobs, label):
    """TSI, the yearly and monthly AVG folds and the 39 polar metrics from Zeit's TSS, against FORCE's run ``config``."""
    from zeit import _core
    from zeit._tsa import _periods

    got, ngrid = _tsi_from(tss, dates, jobs)
    want, bands = ref.load(config, "TSI")
    assert len(bands) == ngrid, (config, len(bands), ngrid)
    report(f"{sensor} {label}: TSI ({config})", bands, got, want, show=0)
    v = got.T.astype(np.float64)                                    # (pixels, grid), as FORCE keeps the TSI: int16
    v[v == NODATA] = np.nan
    fdates = pd.to_datetime([b[:8] for b in bands], format="%Y%m%d")
    names = ["mean", "p25", "p50", "p75", "std", "min", "max", "skew", "kurtosis", "count"]
    for product, by in (("FBY", "year"), ("FBM", "month")):
        group, coord = _periods(pd.DatetimeIndex(fdates), by)
        out = np.asarray(_core.tsa.fold_batch(v, group, len(coord), names, 1.0, jobs))
        m = {name: out[:, k, :].T for k, name in enumerate(names)}
        fold, skip = _fold_conversion("AVG", m)
        fwant, fbands = ref.load(config, product)
        report(f"{sensor} {label}: {product}, AVG ({config})", fbands, fold, fwant, skip, show=12)
    names39 = _polar_names()
    zeit_out, ce, seconds = polar_zeit(jobs, True, config, v=v)
    got_f = force_scale(zeit_out)
    pwant = load_polar(config)
    pgot = wrap16(got_f)
    nan_zeit = np.isnan(got_f)
    undefined = nan_zeit & (pwant != NODATA)
    overflow = ~nan_zeit & (np.abs(np.trunc(np.nan_to_num(got_f))) > 32767)
    n_failed = len(_failed)
    summary_by_metric(f"{sensor} {label}: POL ({config}) of Zeit's own TSI, Zeit {seconds * 1000:.0f} ms", names39, pgot, pwant,
                      undefined | overflow)
    del _failed[n_failed:]          # the +-1 of the TSI (RBF) moves a season's metric by 1 or 2 (see the next one)
    # the same metrics over FORCE's own TSI: what the polar core itself does with the same input
    zeit_out, ce, seconds = polar_zeit(jobs, True, config)
    got_f = force_scale(zeit_out)
    pgot = wrap16(got_f)
    nan_zeit = np.isnan(got_f)
    undefined = nan_zeit & (pwant != NODATA)
    overflow = ~nan_zeit & (np.abs(np.trunc(np.nan_to_num(got_f))) > 32767)
    summary_by_metric(f"{sensor} {label}: POL ({config}) of FORCE's own TSI, Zeit {seconds * 1000:.0f} ms", names39, pgot, pwant,
                      undefined | overflow)


def part_noise(jobs):
    """The noise filter in the chain: raw BOA and QAI -> ``qa_mask`` -> ``screen_noise`` on the blue band -> NDVI ->
    ``.where(keep)`` -> TSS -> RBF TSI -> folds -> POL, against ``force-higher-level`` with ``ABOVE_NOISE = 3`` and
    ``BELOW_NOISE = 1`` (``noise_tss`` and ``noise_rbf``), and, without it, ``noise_off`` and ``noise_rbf_off``. The cubes of
    ``force_tsa.sh`` with ``NOISE=1`` (one per sensor, ``<base>/<SENSOR>``: the outputs and the cube itself)."""
    base = NOISE_BASE or workdir("force_noise_tsa")
    found = [s for s in NOISE_SENSORS if (base / s / "ard").is_dir()]
    if not found:
        raise SystemExit(f"no cube under {base}: run force_tsa.sh with NOISE=1 (and SENSOR=LND08 for the Landsat one)")
    saved = ref.REF
    for sensor in found:
        folder = base / sensor
        ref.use(folder)
        bands, red, nir = NOISE_SENSORS[sensor]
        boa, qai, dates = noise_read_ard(folder, bands)
        nt = len(dates)
        print("=" * 118)
        print(f"{sensor}: {boa.shape[2] * boa.shape[3]} pixels x {nt} dates")
        want_off, d_off = ref.load("noise_off", "TSS")
        # (config, FORCE product, band the filter reads, above, below, label, bands= of load_force_ard, noise_band=)
        runs = [("noise_off", "TSS", "red", 0.0, 0.0, "filter off (noise_off)", ["RED", "NIR"], None),
                ("noise_tss", "TSS", "red", 3.0, 1.0, "ABOVE_NOISE=3 BELOW_NOISE=1, INDEX=NDVI: FORCE reads the red band (noise_tss)",
                 ["RED", "NIR"], None),
                ("noise_tss_blue", "NDVI_TSS", "blue", 3.0, 1.0,
                 "ABOVE_NOISE=3 BELOW_NOISE=1, INDEX=BLUE NDVI: FORCE reads the blue band (noise_tss_blue)",
                 ["BLUE", "RED", "NIR"], None),
                ("noise_tss", "TSS", "blue", 3.0, 1.0, "the same run (noise_tss) with Zeit reading the blue band: NOT what FORCE does",
                 ["RED", "NIR"], "BLUE")]
        for config, product, band, above, below, name, load_bands, load_noise_band in runs:
            want, d_on = ref.load(config, product)
            assert [d[:8] for d in d_on] == dates, "the dates of the cube and of FORCE's TSS differ"
            valid, keep, attrs, tss_hand, seconds = noise_chain(boa, qai, dates, bands, red, nir, jobs, above, below, band)
            tss, read_seconds, got_dates = noise_chain_ard(folder, sensor, load_bands, above, below, jobs, load_noise_band)
            assert got_dates == dates, "load_force_ard lists other dates than the files"
            same = int((tss != tss_hand).sum())
            print(f"\n{sensor}, {name}: zeit.load_force_ard (read + QAI + filter + NaN, {read_seconds * 1000:.0f} ms, {jobs} threads) "
                  f"equals the chain of the files read by hand in {tss.size - same} of {tss.size} observations")
            if same:
                _failed.append(f"{sensor} noise load_force_ard vs by hand ({name})")
            avail_f = want != NODATA
            avail_z = tss != NODATA                       # the mask and, as FORCE's index, nodata where red + NIR = 0
            diff_obs = avail_z != avail_f
            px_bad = diff_obs.any(0)
            npx = px_bad.size
            expected = band == "red" or config == "noise_tss_blue" or not above
            print(f"{sensor}, {name}: Zeit's screen_noise {seconds * 1000:.0f} ms ({jobs} threads), band {band}")
            print(f"  TSS: the same valid observations in {npx - int(px_bad.sum())} of {npx} pixels "
                  f"({100.0 * (1 - px_bad.mean()):.3f} %); observations that differ: {int(diff_obs.sum())} of {avail_z.size}; "
                  f"FORCE keeps {int(avail_f.sum())}, Zeit {int(avail_z.sum())}")
            if diff_obs.any() and expected:
                _failed.append(f"{sensor} noise TSS availability ({name})")
            both = avail_z & avail_f
            report(f"{sensor} {name}: TSS values, NDVI x 10000 (where both keep: {int(both.sum())})", d_on,
                   np.where(both, tss, 0), np.where(both, want, 0), show=0)
            if above:
                avail_off = want_off != NODATA
                fin = _chain_finite(boa, red, nir)
                removed_f = int((avail_off & ~avail_f).sum())
                restored_f = int((~avail_off & avail_f).sum())
                removed_z = int((valid & ~keep & fin).sum())            # FORCE's TSS shows only the ones with an index
                restored_z = int((~valid & keep & fin).sum())
                print(f"  QAI mask: Zeit's qa_mask (where the index has a value) equals FORCE's unfiltered TSS availability in "
                      f"{100.0 * ((valid & fin) == avail_off).mean():.4f} % of the observations ({int((valid & ~fin).sum())} "
                      f"unmasked observations have no NDVI in FORCE: the sum is 0 or |NDVI| > 1)")
                print(f"  removed (valid by the QAI, dropped by the filter): Zeit {removed_z}, FORCE {removed_f}; "
                      f"restored (masked by the QAI, kept by the filter): Zeit {restored_z}, FORCE {restored_f}  "
                      f"(Zeit's own count, with the observations without an index: {attrs['removed']} and {attrs['restored']})")
                if expected and (removed_z, restored_z) != (removed_f, restored_f):
                    _failed.append(f"{sensor} noise removed/restored ({name})")
        # the products over FORCE's runs with the filter on and off, from Zeit's own TSS
        for above, below, config, label in ((3.0, 1.0, "noise_rbf", "filter on"), (0.0, 0.0, "noise_rbf_off", "filter off")):
            tss, _, _ = noise_chain_ard(folder, sensor, ["RED", "NIR"], above, below, jobs)
            _noise_products(sensor, config, tss, dates, jobs, label)
        # how much the filter matters: FORCE's TSI with it against without it
        a, _ = ref.load("noise_rbf", "TSI")
        b, _ = ref.load("noise_rbf_off", "TSI")
        print(f"\n{sensor}: FORCE's TSI with the filter differs from the one without in "
              f"{100.0 * (a != b).any(0).mean():.1f} % of the pixels (so the comparison above is not a no-op)")
    ref.use(saved)


# ---- polar coordinates (PCT: PCX and PCY) ------------------------------------------------------------------------------

def _pct_zeit(v, dates, shape, jobs):
    """``zeit.polar_coordinates`` of a series ``(pixels, dates)`` (NaN missing), truncated as FORCE's ``(short)``:
    ``(2, dates, pixels)`` int."""
    import xarray as xr
    import zeit

    ny, nx = shape
    cube = xr.DataArray(v.T.reshape(len(dates), ny, nx).astype(np.float32), dims=("time", "y", "x"),
                        coords={"time": dates})
    out = zeit.polar_coordinates(cube, calendar="force", nodata=None, n_jobs=jobs).values.reshape(2, len(dates), -1)
    return trunc16(out)


def part_pct(jobs):
    """``zeit.polar_coordinates`` against PCX and PCY of rbf_pct (the RBF TSI) and moving_pct (a MOVING TSI with nodata and
    pixels without any value), over FORCE's own TSI and over Zeit's (its RBF of FORCE's TSS, as the int16 FORCE keeps)."""
    for config in ("rbf_pct", "moving_pct"):
        if not (ref.REF / "out" / config).exists():
            print(f"\n{config}: not in the reference folder, skipped")
            continue
        v, dates, shape = tsi(config)
        px = ref.load(config, "PCX")[0].reshape(len(dates), -1)
        py = ref.load(config, "PCY")[0].reshape(len(dates), -1)
        want = np.stack([px, py])
        empty = ~np.isfinite(v).any(1)
        print(f"\n{config}: {empty.sum()} of {len(empty)} pixels without a value in FORCE's TSI; FORCE writes "
              f"PCX/PCY values {sorted(set(np.unique(want[:, :, empty]).tolist()))[:5]} there (Zeit: NaN)")
        skip = np.broadcast_to(empty[None, None, :], want.shape)
        names = [d.strftime("%Y%m%d") for d in dates]
        t0 = time.perf_counter()
        got = _pct_zeit(v, dates, shape, jobs)
        seconds = time.perf_counter() - t0
        got = np.where(skip, want, got)
        for k, comp in enumerate(("PCX", "PCY")):
            report(f"{config} {comp} on FORCE's TSI", names, got[k], want[k], skip=skip[k])
        print(f"  Zeit {seconds:.3f} s; {100.0 * (~np.isfinite(v)).mean():.2f} % of FORCE's TSI is nodata (filled by the line)")
        if config != "rbf_pct":  # Zeit's TSI is the RBF one
            continue
        # the same over Zeit's own TSI (int16 as FORCE keeps it): the differences come from the TSI
        tss, tdates = ref.load(config, "TSS")
        tss_dates = [int(str(d)[:8]) for d in tdates]
        zt, _ = _tsi_from(tss.reshape(tss.shape[0], *tss.shape[1:]), tss_dates, jobs)
        vz = zt.T.astype(np.float64)
        vz[vz == NODATA] = np.nan
        gz = _pct_zeit(vz, dates, shape, jobs)
        emptyz = empty | ~np.isfinite(vz).any(1)
        skipz = np.broadcast_to(emptyz[None, None, :], want.shape)
        gz = np.where(skipz, want, gz)
        tsi_diff = np.abs(np.nan_to_num(vz, nan=-9999) - np.nan_to_num(v, nan=-9999)).max()
        print(f"  Zeit's TSI differs from FORCE's by at most {tsi_diff:.0f} (int16)")
        for k, comp in enumerate(("PCX", "PCY")):
            report(f"{config} {comp} on Zeit's TSI", names, gz[k], want[k], skip=skipz[k])


# ---- the writer (zeit.save_force_tsa) ---------------------------------------------------------------------------------------

STM_ZEIT = ["min", "p1", "p10", "p25", "median", "p75", "p90", "p99", "max", "mean", "std", "range", "iqr", "skew", "kurtosis",
            "count"]
FOLD_BY = {"FBY": "year", "FBQ": "quarter", "FBM": "month", "FBW": "week", "FBD": "doy"}
FOLD_TRENDS = {"FBY": ("TRY", "CAY"), "FBQ": ("TRQ", "CAQ"), "FBM": ("TRM", "CAM"), "FBW": ("TRW", "CAW"), "FBD": ("TRD", "CAD")}


def _ce_date(ce):
    """FORCE's continuous day (``year * 365 + doy``) as the date it prints: ``set_date_ce`` of ``date-cl.c`` (no 29 February)."""
    year, doy = divmod(int(ce) - 1, 365)
    doy += 1
    month = int(np.searchsorted(ref._CUM[1:], doy, side="left")) + 1
    return pd.Timestamp(year, month, doy - int(ref._CUM[month - 1]))


def _force_file(ref_dir, suffix, cube, dim):
    """One of FORCE's int16 files as a float ``(<dim>, y, x)`` DataArray (NaN for no data), labelled by the band names
    (``YEAR-2018``, ``MONTH-03``: the number)."""
    import rasterio
    import xarray as xr

    f = next(ref_dir.glob(f"*{suffix}"))
    with rasterio.open(f) as ds:
        a, names = ds.read().astype(np.float64), list(ds.descriptions)
    a[a == NODATA] = np.nan
    labels = [int(n.rsplit("-", 1)[1]) for n in names]
    return xr.DataArray(a.astype(np.float32), dims=(dim, "y", "x"),
                        coords={dim: labels, "y": cube["y"].values, "x": cube["x"].values})


def _writer_products(folder, sensor, jobs, ref_dir):
    """Zeit's side of ``noise_writer``: ``load_force_ard`` (the filter on) -> NDVI x 10000 -> TSS, and from the TSS everything FORCE
    writes through the public functions: the RBF TSI (``zeit.interpolate(..., calendar="force")``, FORCE's 365-day calendar: the
    default real-day grid differs after a 29 February, ``_public_tsi`` measures it), the STM, the five folds, the polar coordinates
    (``temporal_metrics`` and ``polar_coordinates`` of that TSI, truncated to 16 bits as FORCE keeps it) and the 39 polar metrics
    (``polar_metrics``, which reads the calendar from the TSI). The trend and the change (``linear_trend`` and ``cat``, Zeit's) read
    FORCE's own folds and polar metrics (its int16 files), as the parts ``trend`` and ``polar`` do, so that the +-1 of a mean or of a
    season does not propagate to them: what is measured there is Zeit's trend and change and the writer. Returns ``(cube, tss, [save_force_tsa kwargs])``."""
    import xarray as xr
    import zeit

    cube = zeit.load_force_ard(folder / "ard", sensors=[sensor], bands=["RED", "NIR"], above_noise=3, below_noise=1,
                               chunks=None)
    n, r = cube.sel(band="NIR", drop=True), cube.sel(band="RED", drop=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (n - r) / (n + r)
    ndvi = (ratio * np.float32(10000.0)).where((ratio >= -1) & (ratio <= 1))
    tss = np.trunc(ndvi).astype("float32")                                  # the cube keeps its time, sensor, y and x
    dates = [int(d) for d in cube.time.dt.strftime("%Y%m%d").values]
    shape = tss.shape[1:]
    pub = _tsi_public(trunc16(tss.values).astype(np.int16), dates, jobs)               # zeit.interpolate(calendar="force")
    grid = ref.tsi_grid(ref.ce_of(POL_FIRST_DATE), ref.ce_of(POL_LAST_DATE), POL_STEP)
    ngrid = len(grid)
    assert len(pub) == ngrid and list(pub.time.values) == [np.datetime64(_ce_date(c), "ns") for c in grid], \
        "the public TSI's grid or dates are not FORCE's"
    zt = trunc16(pub.values.reshape(ngrid, -1))                                         # (grid, pixels) int, as FORCE keeps it
    coords = {"time": pub.time.values, "y": cube["y"].values, "x": cube["x"].values}
    values = np.where(zt == NODATA, np.nan, zt).astype(np.float32).reshape(ngrid, *shape)
    tsi = xr.DataArray(values, dims=("time", "y", "x"), coords=coords, attrs=dict(pub.attrs))   # keeps calendar="force"
    items = [dict(product=tss, name="TSS"), dict(product=tsi, name="TSI")]
    items.append(dict(product=zeit.temporal_metrics(tsi, STM_ZEIT, n_jobs=jobs), name="STM"))
    for code, by in FOLD_BY.items():
        fold = zeit.temporal_metrics(tsi, ["mean"], by=by, n_jobs=jobs)
        items.append(dict(product=fold, name=code, metric="mean"))
        fold_f = _force_file(ref_dir, f"_{code}.tif", cube, FOLD_BY[code])            # FORCE's fold, the trend and change read it
        trend_code, cat_code = FOLD_TRENDS[code]
        items.append(dict(product=zeit.linear_trend(fold_f, n_jobs=jobs), name=trend_code))
        items.append(dict(product=zeit.cat(fold_f, penalty=False, n_jobs=jobs), name=cat_code))
    names = _polar_names()
    pol = zeit.polar_metrics(tsi, names, nodata=None, n_jobs=jobs)           # the calendar is read from tsi.attrs
    assert pol.attrs["calendar"] == "force"
    years = pol.year.values
    items.append(dict(product=pol, name="POL"))
    # FORCE's POL files: the dates in continuous days (what the change reads) and, for the trend, from 1 January of each year
    pol_ce = xr.concat([_force_file(ref_dir, f"_{m}-POL.tif", cube, "year") for m in names], dim=xr.DataArray(names, dims="metric"))
    shift = xr.DataArray(np.array([365.0 * (years - years[0]) if m in POL_DATES else np.zeros(len(years)) for m in names]),
                         dims=("metric", "year"))
    pol_jan = pol_ce - shift
    tro, cao = {}, {}
    for k, m in enumerate(names):
        tro[m] = zeit.linear_trend((pol_jan if k < POL_IN_CE else pol_ce).sel(metric=m), n_jobs=jobs)
        cao[m] = zeit.cat(pol_ce.sel(metric=m), penalty=False, n_jobs=jobs)
    items.append(dict(product=tro, name="TRO", series=pol_jan))
    items.append(dict(product=cao, name="CAO"))
    items.append(dict(product=zeit.polar_coordinates(tsi, nodata=None, n_jobs=jobs), name="PCT"))
    return cube, tss, items


def _public_tsi(tss, ref_dir, jobs):
    """The public ``zeit.interpolate(step=16)`` against FORCE's TSI, in both calendars. ``calendar="force"`` (what the products use)
    must label every date as FORCE does and agree within +-1 on all of them; ``"standard"`` (real days, the default) is measured as
    information: the dates it labels as FORCE and the share equal and within +-1 before and after the first 29 February."""
    import rasterio

    f = next(ref_dir.glob("*_TSI.tif"))
    with rasterio.open(f) as ds:
        want, bands = ds.read().astype(np.int64), list(ds.descriptions)
    raw = trunc16(tss.values).astype(np.int16)                         # the TSS as FORCE keeps it (NaN: -9999)
    dates = [d.strftime("%Y%m%d") for d in pd.DatetimeIndex(tss.time.values)]
    for calendar in ("force", "standard"):
        pub = _tsi_public(raw, dates, jobs, calendar)
        got = trunc16(pub.values).astype(np.int64).reshape(want.shape)
        same_label = np.array([d == t.strftime("%Y%m%d") for d, t in zip(bands, pd.DatetimeIndex(pub.time.values))])
        print(f"  zeit.interpolate(calendar={calendar!r}) against FORCE's TSI: {int(same_label.sum())} of {len(bands)} dates labelled "
              f"as FORCE ({len(pub)} steps)")
        before = np.array([b < "20200229" for b in bands])
        for label, sel in ((("before 29 February 2020", before), ("from 29 February 2020", ~before)) if calendar == "standard"
                           else (("all dates", np.ones(len(bands), bool)),)):
            d = np.abs(got[sel] - want[sel])
            print(f"    {label}: {int(sel.sum())} steps, equal {100.0 * (d == 0).mean():.4f} %, within +-1 {100.0 * (d <= 1).mean():.4f} %, "
                  f"max |dif| {int(d.max())}")
            if calendar == "force" and (d.max() > 1 or int(same_label.sum()) != len(bands)):
                _failed.append(f"writer: zeit.interpolate(calendar='force') differs from FORCE's TSI (max {int(d.max())}, "
                               f"{int(same_label.sum())} of {len(bands)} dates)")


def _tags(ds, bidx=0):
    return dict(ds.tags(bidx, ns="FORCE"))


def part_writer(jobs):
    """``zeit.save_force_tsa`` against the files of ``force-higher-level`` (``noise_writer`` of ``force_tsa.sh`` with ``NOISE=1``: one
    run with every product), for each sensor's cube: Zeit computes the products through its public functions, writes them in a
    folder, and each of FORCE's files is opened by the same name there: the file exists, and the shape, the type, the no data
    value, the CRS, the geotransform, the block layout, the compression, the band descriptions and the metadata are compared, then
    the values (equal, within +-1, and the pixels where one of them has no data and the other has a value)."""
    import tempfile

    import rasterio
    import zeit

    base = NOISE_BASE or workdir("force_noise_tsa")
    found = [s for s in NOISE_SENSORS if (base / s / "out" / "noise_writer" / "X0000_Y0000").is_dir()]
    if not found:
        raise SystemExit(f"no noise_writer run under {base}: run force_tsa.sh with NOISE=1 ONLY=noise_writer (force_tsa.sh)")
    for sensor in found:
        folder = base / sensor
        ref_dir = folder / "out" / "noise_writer" / "X0000_Y0000"
        files = sorted(ref_dir.glob("*.tif"))
        stem = files[0].name
        d1, d2, doy = stem[:8], stem[9:17], stem[18:25]
        date_range = (f"{d1[:4]}-{d1[4:6]}-{d1[6:]}", f"{d2[:4]}-{d2[4:6]}-{d2[6:]}")
        doy_range = (int(doy[:3]), int(doy[4:]))
        print("=" * 118)
        print(f"{sensor}: {len(files)} files of FORCE in {ref_dir}")
        t0 = time.perf_counter()
        cube, tss, items = _writer_products(folder, sensor, jobs, ref_dir)
        t_products = time.perf_counter() - t0
        with tempfile.TemporaryDirectory() as tmp:
            t0 = time.perf_counter()
            written = []
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                for kw in items:
                    written += zeit.save_force_tsa(root=tmp, index="NDVI", grid=cube, sensors=[sensor], date_range=date_range,
                                                   doy_range=doy_range, **kw)
            wraps = [str(w.message) for w in caught if "wrapped" in str(w.message)]
            t_write = time.perf_counter() - t0
            print(f"{sensor}: Zeit computed the products in {t_products:.1f} s and wrote {len(written)} files in {t_write:.1f} s "
                  f"({jobs} threads)")
            print(f"{sensor}: save_force_tsa warned of wrapped 16-bit values {len(wraps)} times (FORCE's (short) does the same; "
                  f"e.g. the nine polar dates' slopes times 1000): {wraps[0] if wraps else 'never'}"[:330])
            _public_tsi(tss, ref_dir, jobs)
            _compare_writer(sensor, ref_dir, Path(tmp), files)
            _polar_on_force_tsi(folder, sensor, jobs, Path(tmp) / "X0000_Y0000")
            prj_ref, prj_zeit = (ref_dir.parent / "datacube-definition.prj"), Path(tmp) / "datacube-definition.prj"
            same_prj = prj_zeit.is_file() and prj_ref.read_text().splitlines() == prj_zeit.read_text().splitlines()
            print(f"{sensor}: datacube-definition.prj {'identical to FORCE' if same_prj else 'DIFFERS from FORCE'}")
            if not same_prj:
                _failed.append(f"{sensor} writer: datacube-definition.prj")


def _polar_on_force_tsi(folder, sensor, jobs, zeit_dir):
    """The polar metrics of Zeit's core over FORCE's own TSI against FORCE's: the +-2 of the POL above comes from the TSI (the
    +-1 of the RBF moves a season by a step), so with the same TSI no value may be beyond +-1 (where both have one)."""
    saved = ref.REF
    ref.use(folder)
    try:
        zeit_out, _, _ = polar_zeit(jobs, True, "noise_writer")
        got = wrap16(force_scale(zeit_out))
        want = load_polar("noise_writer")
    finally:
        ref.use(saved)
    ok = ~np.isnan(force_scale(zeit_out)) & (want != NODATA)
    far = int(((np.abs(got.astype(np.int64) - want) > 1) & ok).sum())
    print(f"{sensor}: POL of FORCE's own TSI: {int(ok.sum())} values both have, beyond +-1: {far}")
    if far:
        _failed.append(f"{sensor} writer: POL on FORCE's TSI has {far} values beyond +-1")


def _group_of(name):
    stem = name[:-4].split("_NDVI_", 1)[1]
    for suffix in ("POL", "TRO", "CAO"):
        if stem.endswith("-" + suffix):
            date = stem.split("-")[0] in POL_DATES[:POL_IN_CE]
            return f"{suffix}-date" if date and suffix != "POL" else suffix
    return stem


def _compare_writer(sensor, ref_dir, zeit_root, files):
    import rasterio

    zeit_dir = zeit_root / "X0000_Y0000"
    structure = {}      # group -> list of problems
    values = {}         # group -> [n, equal, near, zeit_nodata_force_value, force_nodata_zeit_value, far, worst, worst_name]
    meta_diff = {}      # key -> [count, example (force, zeit)]
    per_band = {}       # group -> Counter(band description -> values beyond +-1 where both have a value)
    ds_diff = {}
    missing = []
    for f in files:
        g = _group_of(f.name)
        z = zeit_dir / f.name
        if not z.is_file():
            missing.append(f.name)
            continue
        with rasterio.open(f) as a, rasterio.open(z) as b:
            problems = []
            for what, x, y in (("shape", (a.count, a.height, a.width), (b.count, b.height, b.width)),
                               ("dtype", a.dtypes, b.dtypes), ("nodata", a.nodata, b.nodata), ("crs", a.crs, b.crs),
                               ("transform", tuple(a.transform)[:6], tuple(b.transform)[:6]),
                               ("blocks", a.block_shapes[0], b.block_shapes[0]),
                               ("compression", a.compression, b.compression), ("interleave", a.interleaving, b.interleaving),
                               ("descriptions", list(a.descriptions), list(b.descriptions))):
                if x != y:
                    problems.append(what)
            for key in set(_tags(a)) | set(_tags(b)):
                if _tags(a).get(key) != _tags(b).get(key):
                    entry = ds_diff.setdefault(key, [0, (str(_tags(a).get(key))[:40], str(_tags(b).get(key))[:40])])
                    entry[0] += 1
            for i in range(1, min(a.count, b.count) + 1):
                ta, tb = _tags(a, i), _tags(b, i)
                for key in set(ta) | set(tb):
                    if ta.get(key) != tb.get(key):
                        entry = meta_diff.setdefault((g, key), [0, (ta.get(key), tb.get(key))])
                        entry[0] += 1
            structure.setdefault(g, []).extend(problems)
            if (a.count, a.height, a.width) != (b.count, b.height, b.width):
                continue
            want, got = a.read().astype(np.int64), b.read().astype(np.int64)
            descs = list(a.descriptions)
        diff = np.abs(got - want)
        v = values.setdefault(g, [0, 0, 0, 0, 0, 0, 0, "", 0, 0])
        zn, fn = (got == NODATA), (want == NODATA)
        v[0] += diff.size
        v[1] += int((diff == 0).sum())
        v[2] += int((diff <= 1).sum())
        v[3] += int((zn & ~fn).sum())
        v[4] += int((fn & ~zn).sum())
        far = (diff > 1) & ~zn & ~fn
        # the bands whose value Zeit's own trend or change cannot give for the nine polar dates (FORCE's in_ce rescales the slope
        # and the offset, and the test of significance and the loss that read them; known, see part_polar's CAO) and the LOSS
        # that FORCE divides by an offset that differs by one
        if g == "CAO-date":
            for i, d in enumerate(descs):
                if d == "LOSS" or d.endswith(("-OFFSET", "-SLOPE", "-PCT-GAIN", "-ABS-GAIN", "-SIG")):
                    v[9] += int(far[i].sum())
                    far[i] = False
        if "LOSS" in descs and "TOTAL-OFFSET" in descs:
            i, o = descs.index("LOSS"), descs.index("TOTAL-OFFSET")
            explained = far[i] & (diff[o] > 0)
            v[8] += int(explained.sum())
            far[i] &= ~explained
        v[5] += int(far.sum())
        for i, d in enumerate(descs):
            if far[i].any():
                per_band.setdefault(g, collections.Counter())[d] += int(far[i].sum())
        if far.any() and diff[far].max() > v[6]:
            v[6], v[7] = int(diff[far].max()), f.name.split("_NDVI_", 1)[1]
    if missing:
        print(f"{sensor}: {len(missing)} FORCE files missing in Zeit's output: {', '.join(missing[:6])}")
        _failed.append(f"{sensor} writer: missing files")
    extra = sorted(set(p.name for p in zeit_dir.glob("*.tif")) - set(f.name for f in files))
    if extra:
        print(f"{sensor}: {len(extra)} Zeit files FORCE does not have: {', '.join(extra[:6])}")
        _failed.append(f"{sensor} writer: extra files")
    print(f"\n{sensor}: names, shape, type, no data, CRS, geotransform, blocks, compression, interleave and band descriptions "
          f"(the same name in Zeit's folder):")
    bad = {g: sorted(set(p)) for g, p in structure.items() if p}
    print("  all equal in " + str(sum(1 for g, p in structure.items() if not p)) + f" of {len(structure)} groups"
          + ("" if not bad else "; DIFFER: " + "; ".join(f"{g}: {', '.join(p)}" for g, p in bad.items())))
    if bad:
        _failed.append(f"{sensor} writer: structure {sorted(bad)}")
    print(f"\n{sensor}: values, by product (FORCE's int16 against Zeit's file, same name)")
    print(f"  {'product':<9}{'values':>10}{'equal %':>9}{'within 1 %':>11}{'Zeit nodata':>12}{'FORCE nodata':>13}{'beyond 1':>9}"
          f"{'max |dif|':>10}{'LOSS/off.':>10}{'in_ce':>8}  worst file")
    for g, v in sorted(values.items()):
        print(f"  {g:<9}{v[0]:>10d}{100.0 * v[1] / max(v[0], 1):>9.3f}{100.0 * v[2] / max(v[0], 1):>11.3f}{v[3]:>12d}{v[4]:>13d}"
              f"{v[5]:>9d}{v[6]:>10d}{v[8]:>10d}{v[9]:>8d}  {v[7]}")
        if v[5] and g not in ("POL",):
            _failed.append(f"{sensor} writer: {g} has {v[5]} values beyond +-1 of FORCE's")
    print("  (Zeit nodata: a value FORCE has and Zeit has none for; FORCE nodata: the reverse; the 'beyond 1' count is where both have "
          "a value; LOSS/off.: LOSS values beyond 1 whose offset differs by 1; in_ce: the bands of the nine polar date metrics' CAO "
          "that FORCE's in_ce rescales, left out)")
    print("  where both have a value and they are further apart than 1 (after the two notes above), the bands with most values:")
    for g, c in sorted(per_band.items()):
        print(f"    {g:<9}" + ", ".join(f"{k} {v}" for k, v in c.most_common(6)))
    if not per_band:
        print("    none")
    print(f"\n{sensor}: GDAL metadata (domain FORCE) that differs, dataset level (files that differ; FORCE | Zeit):")
    for key, (k, (x, y)) in sorted(ds_diff.items()):
        print(f"  {key:<20}{k:>5} files   {x!r} | {y!r}")
    print(f"{sensor}: GDAL metadata (domain FORCE) that differs, band level (bands that differ; FORCE | Zeit):")
    if not meta_diff:
        print("  none: Domain, Wavelength, Wavelength_unit, Scale, Sensor and Date equal in every band")
    for (g, key), (k, (x, y)) in sorted(meta_diff.items()):
        print(f"  {g:<6}{key:<18}{k:>7} bands   {x!r} | {y!r}")


# The parts.
PARTS = {"stm": part_stm, "fold": part_fold, "standardize": part_standardize, "interp": part_interp,
         "trend": part_trend, "cso": part_cso, "polar": part_polar, "pct": part_pct,
         "specadjust": part_specadjust, "tasseled": part_tasseled, "noise": part_noise, "writer": part_writer}
SPEC_BASE = None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--part", default="stm,fold,standardize", help=f"comma-separated parts of {list(PARTS)}")
    p.add_argument("--jobs", type=int, default=4, help="Zeit's threads (the machine's cap is 8 in all)")
    p.add_argument("--verbose", action="store_true", help="every band of the folds with at most 12 bands")
    p.add_argument("--ref", help="read FORCE's outputs from this folder instead of workdir('force_tsa')/ref: the "
                                 "measurement cube's bench folder (parts stm and interp: the configurations it has)")
    p.add_argument("--spec-ref", help="the parent folder of the LND08/LND07/LND05 folders of the specadjust part "
                                      "(default: workdir('force_specadjust'))")
    p.add_argument("--noise-ref", help="the parent folder of the SEN2A/LND08 folders of the noise part "
                                       "(default: workdir('force_noise_tsa'))")
    args = p.parse_args(argv)
    if args.noise_ref:
        global NOISE_BASE
        NOISE_BASE = Path(args.noise_ref)
    if args.ref:
        ref.use(args.ref)
    if args.spec_ref:
        global SPEC_BASE
        SPEC_BASE = Path(args.spec_ref)
    global VERBOSE
    VERBOSE = args.verbose
    parts = [s.strip() for s in args.part.split(",") if s.strip()]
    unknown = [s for s in parts if s not in PARTS]
    if unknown:
        p.error(f"unknown part {unknown}; choose from {list(PARTS)}")
    no_power_throttling()
    for name in parts:
        PARTS[name](args.jobs)
    if _failed:
        print(f"\nOUTSIDE +-1: {len(_failed)} product(s):", *_failed, sep="\n  ")
        return 1
    print("\nEvery compared value equal or within +-1.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
