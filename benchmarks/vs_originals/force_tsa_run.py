"""``zeit.force_tsa`` (a FORCE TSA parameter file run by Zeit) against FORCE 3.11.00's ``force-higher-level`` on the same files.

``force_tsa.sh`` ran each ``.prm`` of ``workdir("force_tsa")/ref/prm`` (and ``NOISE=1 force_tsa.sh`` those of
``workdir("force_noise_tsa")/<SENSOR>/prm``) and kept FORCE's products in ``.../out/<name>/X0000_Y0000``; the ARD it read is the
``ard`` folder next to ``prm``. This script reads each ``.prm`` as FORCE ran it, changes only ``DIR_LOWER``, ``DIR_HIGHER`` and
``DIR_PROVENANCE`` to this machine's folders, runs ``zeit.force_tsa`` and opens every file of FORCE by its name in Zeit's folder:

* the names: the files only FORCE wrote, the files only Zeit wrote;
* the structure: shape, type, no data, CRS, geotransform, band descriptions and the FORCE-domain tags of the bands;
* the values: equal, within +-1 and beyond (where both have a value), and the pixels where only one side has a value.

The known differences are counted apart as in ``force_tsa.py``: the bands of the CAO of the nine polar dates that FORCE's ``in_ce``
rescales, and the LOSS whose total offset differs by 1. The ``cso_*`` files are ``++PARAM_CSO_START++`` and not run.
The time of ``zeit.force_tsa`` (the whole run: reading the ARD, the products and the files) is printed next to FORCE's, from
``times.tsv`` and ``times_only.tsv`` (FORCE's seconds of the whole ``force-higher-level`` call; ``NTHREAD_COMPUTE`` threads).

    python benchmarks/vs_originals/force_tsa_run.py [--jobs 4] [--only rbf_pct,int_none] [--noise SEN2A,LND08] [--peak]

The exit code is 1 when a value is beyond +-1 or has no data on one side only (after the known differences) or a file is on one side only.

How the values beyond +-1 (and the values with no data on one side only) of the products derived from the TSI are classified, per
pixel, after all the runs of the invocation have run:

* the TSI pixels of a set: the pixels where Zeit's TSI differs at all from FORCE's (the RBF's known rounding), taken from the runs
  of the same ARD set that write a TSI and have the same TSI parameters (the INTERPOLATE-related keys, ``TSI_KEYS``); a run that
  writes no TSI borrows them (the sets of the runs not run now are read from ``pix_<name>.npz`` of the last time). A value beyond
  +-1 or with no data on one side only, in a product other than TSS and TSI, in such a pixel is known: the +-1 of the TSI
  propagates (a threshold crossing of the POL, the folds, the trends). Without such a run nothing is classified this way.
* the undefined-season pixels of a run: the pixels where some POL file has a value in FORCE and no data in Zeit (FORCE writes 0 where
  it finds no season, Zeit no data). A value of the POL, TRO or CAO in such a pixel is known: FORCE's TRO and CAO fit over those zeros.
* the other differences by design are in ``KNOWN`` and ``known_reason``. TSS and TSI stay within +-1 everywhere.

Each group prints the counts of both known kinds and the unexplained ones; a pixel in neither set stays beyond and fails.
"""
import argparse
import collections
import hashlib
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import no_power_throttling, workdir  # noqa: E402

NODATA = -9999
POL_DATES9 = ["DEM", "DLM", "DPS", "DSS", "DMS", "DES", "DEV", "DAV", "DLV"]
_failed = []


def _tags(ds, i=0):
    return dict(ds.tags(i, ns="FORCE"))


def local_prm(src, ard, out, dest):
    """The text of FORCE's ``.prm`` with this machine's folders, written to ``dest``."""
    text = src.read_text()
    for key, path in (("DIR_LOWER", ard), ("DIR_HIGHER", out), ("DIR_PROVENANCE", out)):
        text = re.sub(rf"^{key}\s*=.*$", f"{key} = {Path(path).as_posix()}", text, flags=re.M)
    dest.write_text(text)
    return dest


# What is known and by design (docs/benchmarks/vs-originals.md): the group -> why a value beyond +-1 is not a failure here.
KNOWN = {
    "rbf_trend_pen": {"CAM": "the penalty: the corrected comparison picks another step (by design)",
                      "CAY": "the penalty: the corrected comparison picks another step (by design)"},
    "int_harmonic_part": {"NRT": "the pixels whose IRLS does not converge", "TSI": "the pixels whose IRLS does not converge"},
    "standardize": {"TSI": "the standardization multiplies the +-1 of the RBF TSI by 10000 / std"},
    "fold_SKW": {g: "skewness and kurtosis times 1000 amplify the +-1 of the RBF TSI" for g in ("FBM", "FBQ", "FBW", "FBY")},
    "fold_KRT": {g: "skewness and kurtosis times 1000 amplify the +-1 of the RBF TSI" for g in ("FBM", "FBQ", "FBW", "FBY")},
}


def known_reason(name, text, group):
    """Why the values beyond +-1 of ``group`` are known and not a failure (or None)."""
    if group in KNOWN.get(name, {}):
        return KNOWN[name][group]
    if group not in ("POL", "TRO", "CAO", "CAO-date"):
        return None
    m = re.search(r"^DATE_RANGE\s*=\s*(\S+)", text, flags=re.M)
    if m and not m.group(1).endswith("-01-01"):
        return "FORCE finds no season in a series that does not start on 1 January (documented, by design)"
    adaptive = re.search(r"^POL_ADAPTIVE\s*=\s*TRUE", text, flags=re.M) is not None
    if group == "POL" and not adaptive:
        return "DPV without POL_ADAPTIVE is FORCE's -DPY, Zeit writes 0 (documented)"
    return None


# The keys of the .prm that decide the TSI (the ARD, the index, the screening, the interpolation): the same values, the same TSI.
TSI_KEYS = ("SENSORS", "TARGET_SENSOR", "SPECTRAL_ADJUST", "RESOLUTION", "SCREEN_QAI", "ABOVE_NOISE", "BELOW_NOISE", "DATE_RANGE",
            "DOY_RANGE", "INDEX", "FILE_ENDMEM", "SMA_SUM_TO_ONE", "SMA_NON_NEG", "SMA_SHD_NORM", "SMA_ENDMEMBER", "STANDARDIZE_TSS",
            "INTERPOLATE", "MOVING_MAX", "RBF_SIGMA", "RBF_CUTOFF", "HARMONIC_TREND", "HARMONIC_MODES", "HARMONIC_FIT_RANGE",
            "INT_DAY", "STANDARDIZE_TSI")
NOT_DERIVED = ("TSS", "TSI")


def tsi_key(text):
    out = []
    for k in TSI_KEYS:
        m = re.search(rf"^{k}\s*=\s*(.*?)\s*$", text, flags=re.M)
        out.append(f"{k}={m.group(1) if m else ''}")
    return "|".join(out)


def pixel_sets(force_dir, zeit_dir):
    """(tsi, undef): the pixels where Zeit's TSI differs at all from FORCE's (None: no TSI on both sides) and the pixels where some
    POL file has a value in FORCE and no data in Zeit."""
    import rasterio

    tsi = undef = None
    for p in sorted(force_dir.glob("*.tif")):
        g = _group(p.name)
        q = zeit_dir / p.name
        if g not in ("TSI", "POL") or not q.is_file():
            continue
        with rasterio.open(p) as a, rasterio.open(q) as b:
            if (a.count, a.height, a.width) != (b.count, b.height, b.width):
                continue
            want, got = a.read().astype(np.int64), b.read().astype(np.int64)
        if g == "TSI":
            m = ((want != got) | ((want == NODATA) != (got == NODATA))).any(axis=0)
            tsi = m if tsi is None else tsi | m
        else:
            m = ((want != NODATA) & (got == NODATA)).any(axis=0)
            undef = m if undef is None else undef | m
    return tsi, undef


def _group(name):
    stem = name[:-4]
    tail = stem.rsplit("_", 1)[-1]
    if tail.endswith("-POL"):
        return "POL"
    if tail.endswith("-TRO"):
        return "TRO"
    if tail.endswith("-CAO"):
        return "CAO-date" if tail.split("-")[0] in POL_DATES9 else "CAO"
    return tail


def compare(force_dir, zeit_dir, name, tsi=None, undef=None):
    """One ``.prm``: the lines of the table. Returns (n_only_force, n_only_zeit, beyond)."""
    import rasterio

    f_files = {p.name: p for p in force_dir.glob("*.tif")}
    z_files = {p.name: p for p in zeit_dir.glob("*.tif")}
    only_f, only_z = sorted(set(f_files) - set(z_files)), sorted(set(z_files) - set(f_files))
    structure, meta = collections.defaultdict(set), collections.defaultdict(int)
    values = collections.defaultdict(lambda: [0] * 13)   # n eq near zeit_nd force_nd far explained(LOSS) in_ce worst far-by-TSI far-by-undefined one-side-known one-side-unexplained
    for fname, f in sorted(f_files.items()):
        if fname not in z_files:
            continue
        g = _group(fname)
        with rasterio.open(f) as a, rasterio.open(z_files[fname]) as b:
            for what, x, y in (("shape", (a.count, a.height, a.width), (b.count, b.height, b.width)), ("dtype", a.dtypes, b.dtypes),
                               ("nodata", a.nodata, b.nodata), ("crs", a.crs, b.crs),
                               ("transform", tuple(a.transform)[:6], tuple(b.transform)[:6]),
                               ("descriptions", list(a.descriptions), list(b.descriptions))):
                if x != y:
                    structure[g].add(what)
            for i in range(1, min(a.count, b.count) + 1):
                ta, tb = _tags(a, i), _tags(b, i)
                meta[g] += sum(1 for k in set(ta) | set(tb) if ta.get(k) != tb.get(k))
            if (a.count, a.height, a.width) != (b.count, b.height, b.width):
                continue
            want, got, descs = a.read().astype(np.int64), b.read().astype(np.int64), list(a.descriptions)
        diff = np.abs(got - want)
        v = values[g]
        zn, fn = got == NODATA, want == NODATA
        v[0] += diff.size
        v[1] += int((diff == 0).sum())
        v[2] += int((diff <= 1).sum())
        collide = (zn & np.isin(want, (NODATA - 1, NODATA + 1))) | (fn & np.isin(got, (NODATA - 1, NODATA + 1)))
        # a value within 1 of the no data value that lands on it (-9999 for FORCE's -10000 or -9998) is a value, within 1
        v[3] += int((zn & ~fn & ~collide).sum())
        v[4] += int((fn & ~zn & ~collide).sum())
        far = (diff > 1) & ~zn & ~fn
        one = (zn != fn) & ~collide
        if g == "CAO-date":
            # the bands FORCE's in_ce rescales: a value of them beyond 1, or no data on one side only (the rescaled value can
            # land on -9999), is that rescaling
            for i, d in enumerate(descs):
                if d == "LOSS" or d.endswith(("-OFFSET", "-SLOPE", "-PCT-GAIN", "-ABS-GAIN", "-SIG")):
                    v[7] += int(far[i].sum()) + int(one[i].sum())
                    far[i] = False
                    one[i] = False
        if "LOSS" in descs and "TOTAL-OFFSET" in descs:
            i, o = descs.index("LOSS"), descs.index("TOTAL-OFFSET")
            explained = far[i] & (diff[o] > 0)
            v[6] += int(explained.sum())
            far[i] &= ~explained
        derived = g not in NOT_DERIVED
        tsi_b = tsi[None] if derived and tsi is not None and tsi.shape == far.shape[1:] else np.zeros_like(far)
        und_b = (undef[None] & ~tsi_b if g in ("POL", "TRO", "CAO", "CAO-date") and undef is not None and undef.shape == far.shape[1:]
                 else np.zeros_like(far))
        v[9] += int((far & tsi_b).sum())
        v[10] += int((far & und_b).sum())
        far &= ~(tsi_b | und_b)
        v[11] += int((one & (tsi_b | und_b)).sum())
        v[12] += int((one & ~(tsi_b | und_b)).sum())
        v[5] += int(far.sum())
        if far.any():
            v[8] = max(v[8], int(diff[far].max()))
    return only_f, only_z, structure, meta, values


def run_one(name, prm_path, ref_out, work, jobs, peak):
    """Run Zeit on one .prm. Returns a dict for ``report_one`` (None if it raised)."""
    import zeit

    zeit_out = work / "out" / name
    shutil.rmtree(zeit_out, ignore_errors=True)
    ard = prm_path.parent.parent / "ard"
    prm = local_prm(prm_path, ard, zeit_out, work / f"{name}.prm")
    import warnings

    t0 = time.perf_counter()
    mem = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if peak:
                import psutil

                proc = psutil.Process()
                before = proc.memory_info().rss
            rep = zeit.force_tsa(prm, n_jobs=jobs)
            if peak:
                mem = proc.memory_info().peak_wset if hasattr(proc.memory_info(), "peak_wset") else proc.memory_info().rss
    except Exception as e:  # noqa: BLE001
        print(f"{name}: zeit.force_tsa raised {type(e).__name__}: {str(e)[:300]}")
        _failed.append(f"{name}: raised {type(e).__name__}")
        return None
    secs = time.perf_counter() - t0
    tile = "X0000_Y0000"
    text = prm.read_text()
    tsi, undef = pixel_sets(ref_out / name / tile, zeit_out / tile)
    np.savez_compressed(work / f"pix_{name}.npz", key=tsi_key(text), tsi=tsi if tsi is not None else np.zeros(0, bool),
                        has_tsi=tsi is not None)
    return dict(name=name, rep=rep, secs=secs, mem=mem, text=text, zeit_dir=zeit_out / tile, force_dir=ref_out / name / tile,
                tsi=tsi, undef=undef)


def borrowed_tsi(base_prm_dir, work, key):
    """The union of the TSI pixels of the runs of this set with the TSI key (from ``pix_<name>.npz``) and their names."""
    mask, names = None, []
    for f in sorted(work.glob("pix_*.npz")):
        if not (base_prm_dir / (f.stem[4:] + ".prm")).is_file():
            continue
        z = np.load(f)
        if str(z["key"]) != key or not bool(z["has_tsi"]):
            continue
        names.append(f.stem[4:])
        mask = z["tsi"] if mask is None else mask | z["tsi"]
    return mask, names


def report_one(r, base, work, times, tsi_sets, borrowed=None):
    """``borrowed``: (tsi pixels, names of their runs) given by the caller (force_prm_real.py) instead of ``borrowed_tsi``."""
    name, rep, secs, mem, text = r["name"], r["rep"], r["secs"], r["mem"], r["text"]
    tile = "X0000_Y0000"
    key = tsi_key(text)
    tsi, srcs = borrowed if borrowed is not None else borrowed_tsi(base / "prm", work, key)
    undef = r["undef"]
    only_f, only_z, structure, meta, values = compare(r["force_dir"], r["zeit_dir"], name, tsi, undef)
    tsi_sets.append((name, srcs, None if tsi is None else int(tsi.sum()), None if undef is None else int(undef.sum())))
    total = sum(v[0] for v in values.values())
    eq = sum(v[1] for v in values.values())
    near = sum(v[2] for v in values.values())
    known = {}
    for g, v in values.items():
        if v[5] or v[12]:
            reason = known_reason(name, text, g)
            if reason:
                known[g] = reason
    beyond = sum(v[5] for g, v in values.items() if g not in known)
    f_secs = times.get(name)
    peak_txt = f", peak working set {mem / 2**20:.0f} MiB" if mem else ""
    print(f"\n{name}: {len(rep.files)} files in {secs:.2f} s (FORCE {f_secs if f_secs else '-'} s{peak_txt}); "
          f"{'tile ok' if rep.ok else 'TILE FAILED: ' + str(rep.runs[tile].error)}")
    if tsi is None:
        print("  no run of this set writes a TSI with the same TSI parameters: the values beyond +-1 are not classified by pixel")
    else:
        print(f"  TSI pixels ({', '.join(srcs)}): {int(tsi.sum())}; undefined-season pixels: {0 if undef is None else int(undef.sum())}")
    if only_f:
        print(f"  only FORCE wrote ({len(only_f)}): {', '.join(only_f[:6])}")
        _failed.append(f"{name}: {len(only_f)} files only in FORCE's folder")
    if only_z:
        print(f"  only Zeit wrote ({len(only_z)}): {', '.join(only_z[:6])}")
        _failed.append(f"{name}: {len(only_z)} files only in Zeit's folder")
    bad = {g: sorted(s) for g, s in structure.items() if s}
    if bad:
        print("  structure differs: " + "; ".join(f"{g}: {', '.join(s)}" for g, s in bad.items()))
        _failed.append(f"{name}: structure {sorted(bad)}")
    md = {g: n for g, n in meta.items() if n}
    if md:
        print("  band tags differ (bands): " + ", ".join(f"{g} {n}" for g, n in sorted(md.items())))
    if total:
        print(f"  values {total}: equal {100.0 * eq / total:.3f} %, within 1 {100.0 * near / total:.3f} %, beyond 1 {beyond}" + (f" (+ {sum(values[g][5] for g in known)} known)" if known else ""))
    for g, v in sorted(values.items()):
        flag = "" if not v[5] else ("  (known: " + known[g] + ")" if g in known else "  <-- beyond")
        print(f"    {g:<9}{v[0]:>10d} equal {100.0 * v[1] / max(v[0], 1):8.3f} %  within 1 {100.0 * v[2] / max(v[0], 1):8.3f} %  "
              f"only-Zeit-nodata {v[3]:>6d}  only-FORCE-nodata {v[4]:>6d}  beyond {v[5]:>5d} (max {v[8]})"
              f"{'  LOSS/off. ' + str(v[6]) if v[6] else ''}{'  in_ce ' + str(v[7]) if v[7] else ''}{flag}")
        if v[9] or v[10] or v[11] or v[12]:
            print(f"             known by TSI propagation {v[9]}, known undefined season {v[10]}, unexplained beyond {v[5]}; "
                  f"values with no data on one side only: known {v[11]}, unexplained {v[12]}")
        if v[5] and g not in known:
            _failed.append(f"{name}: {g} has {v[5]} values beyond +-1")
        if v[12] and g not in known:
            _failed.append(f"{name}: {g} has {v[12]} values with no data on one side only, unexplained")
    if not rep.ok:
        _failed.append(f"{name}: tile failed")


def read_times(base):
    out = {}
    for f in ("times.tsv", "times_only.tsv"):
        p = base / f
        if p.is_file():
            for line in p.read_text().splitlines()[1:]:
                parts = line.split("\t")
                if len(parts) >= 2 and parts[0] not in out:
                    out[parts[0]] = parts[1]
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--jobs", type=int, default=4, help="Zeit's threads (the machine's cap is 8 in all)")
    p.add_argument("--only", default=None, help="comma-separated names of the .prm files (default: all)")
    p.add_argument("--noise", default="SEN2A,LND08", help="the sensors of force_noise_tsa to run ('' for none)")
    p.add_argument("--no-ref", action="store_true", help="skip the ref folder of force_tsa")
    p.add_argument("--peak", action="store_true", help="print the peak working set of the process after each run (Windows)")
    args = p.parse_args(argv)
    no_power_throttling()
    only = None if not args.only else set(args.only.split(","))
    jobs = min(args.jobs, 8)
    work = workdir("force_tsa_run")
    sets = []
    if not args.no_ref:
        sets.append(("ref", workdir("force_tsa") / "ref"))
    for s in [x for x in args.noise.split(",") if x]:
        sets.append((s, workdir("force_noise_tsa") / s))
    # First pass: run Zeit on every .prm (and keep the TSI and undefined-season pixels); second pass: compare and classify.
    done = []
    for label, base in sets:
        times = read_times(base)
        print(f"\n===== {label}: {base}")
        for prm in sorted((base / "prm").glob("*.prm")):
            name = prm.stem
            if only and name not in only:
                continue
            if "++PARAM_CSO_START++" in prm.read_text()[:200] or name.startswith("cso_"):
                continue
            if not (base / "out" / name / "X0000_Y0000").is_dir():
                print(f"{name}: no FORCE output, skipped")
                continue
            wd = work / label
            wd.mkdir(exist_ok=True)
            r = run_one(name, prm, base / "out", wd, jobs, args.peak)
            if r is not None:
                done.append((label, base, wd, times, r))
                print(f"{label}/{name}: run in {r['secs']:.1f} s")
    sizes = []
    for label, base, wd, times, r in done:
        print(f"\n===== {label}")
        report_one(r, base, wd, times, sizes_l := [])
        sizes += [(label,) + x for x in sizes_l]
    print("\nPixels per run (TSI differing from FORCE's, undefined season of the POL):")
    for label, name, srcs, nt, nu in sizes:
        print(f"  {label}/{name}: TSI {'-' if nt is None else nt} (from {', '.join(srcs) or '-'}), undefined season {'-' if nu is None else nu}")
    if _failed:
        print(f"\nOUTSIDE +-1 or different structure: {len(_failed)}:", *_failed, sep="\n  ")
        return 1
    print("\nEvery file of FORCE is in Zeit's folder with the same structure, every value equal or within +-1.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
