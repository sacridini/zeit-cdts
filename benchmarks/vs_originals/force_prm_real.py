"""The acceptance of part A of the FORCE TSA runner (phase 29g): the project's own five TSA ``.prm`` files, run by FORCE 3.11.00 and by
``zeit.force_tsa`` on the synthetic noise cubes (``force_tsa.sh`` with ``NOISE=1``), compared product by product.

    python benchmarks/vs_originals/force_prm_real.py prepare <folder-with-the-prm-files>   # reads them, writes the adapted copies
    wsl -e bash -lc 'bash /mnt/c/.../benchmarks/vs_originals/force_prm_real.sh'             # FORCE on each copy (one at a time)
    python benchmarks/vs_originals/force_prm_real.py compare [--jobs 8] [--only name,...]  # Zeit on each copy and the comparison

``<folder>`` is searched recursively for ``*.prm`` that are ``++PARAM_TSA_START++`` (the Level 2 ones are ignored); nothing of it is
copied except the adapted ``.prm`` text, and the folder, its paths and the users' names are never written to the repository.

``prepare`` first reads each ORIGINAL with ``zeit.read_force_prm`` and prints accepted or refused, with the reasons and the warnings.
Then, for each file, it writes to ``workdir("force_prm_real")/<name>/`` an adapted copy that changes only what must change to run on the
cube, and prints every changed key (old -> new): ``DIR_LOWER`` (the noise cube of its sensors: Landsat -> LND08, Sentinel-2 -> SEN2A),
``DIR_HIGHER``, ``DIR_PROVENANCE``, ``FILE_TILE`` (a .til with ``X0000_Y0000``), the tile ranges (0 0, the cube's one tile), ``NTHREAD_*``
(1, 6, 1) and ``RESOLUTION`` when it differs from the cube's pixel size (30 m). The files are of a FORCE before 3.11, and FORCE
3.11.00 refuses a file that lacks a key of its template ("parameter X was not set"; Zeit reads them with the template's defaults and a
warning): the 22 keys they lack are added with the value of ``force-parameter``'s template, except ``CHUNK_SIZE`` (the template's
``0 0`` is refused by FORCE: the cube's 3000 3000) and ``TARGET_SENSOR`` (what Zeit derives from ``SENSORS``, so that the file names
agree). ``zeit.prm`` has Windows paths, ``force.prm`` the WSL ones, otherwise identical. A file that does not write the TSI gets a companion ``<name>_tsi`` (``OUTPUT_TSI = TRUE``, every other product off,
the same TSI parameters) whose TSI gives the pixels of the classification (``force_tsa_run.py``).

``compare`` runs ``zeit.force_tsa`` and compares every file with FORCE's through ``force_tsa_run.report_one`` (the same report and the
same classification); exit code 1 for anything unexplained.
"""
import argparse
import re
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import no_power_throttling, workdir  # noqa: E402
import force_tsa_run as ftr  # noqa: E402

TILE = "X0000_Y0000"
PIXEL = 30
CUBES = {"LND": "LND08", "SEN": "SEN2A"}
NOT_PRODUCT = {"OUTPUT_FORMAT", "OUTPUT_EXPLODE"}


def wsl_path(p):
    p = Path(p).resolve().as_posix()
    return f"/mnt/{p[0].lower()}{p[2:]}" if re.match(r"^[A-Za-z]:/", p) else p


def get(text, key):
    m = re.search(rf"^{key}\s*=\s*(.*?)\s*$", text, flags=re.M)
    return m.group(1) if m else None


def setkey(text, key, value, changes):
    old = get(text, key)
    new = f"{key} = {value}"
    if old is None:
        end = "++PARAM_TSA_END++"
        text = text.replace(end, new + "\n" + end, 1) if end in text else text.rstrip("\n") + f"\n{new}\n"
    else:
        text = re.sub(rf"^{key}\s*=.*$", lambda m: new, text, count=1, flags=re.M)
    if (old or "") != value:
        changes.append((key, old if old is not None else "(absent)", value))
    return text


def tsa_prms(folder):
    out = []
    for p in sorted(Path(folder).rglob("*.prm")):
        if "++PARAM_TSA_START++" in p.read_text(errors="replace")[:300]:
            out.append(p)
    return out


def verdict(p):
    import zeit
    from zeit._force_prm import ForcePrmError

    print(f"\n{p.name}: zeit.read_force_prm")
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            prm = zeit.read_force_prm(p)
        print("  ACCEPTED")
        for x in sorted({str(i.message) for i in w}):
            print("  warning: " + re.sub(r"\S*[/\\]\S*", "<path>", x).replace("\n", "\n    "))
        return True
    except ForcePrmError as e:
        print("  REFUSED")
        for line in re.sub(r"^.*?(?=\d+ )", "", str(e), count=1).splitlines():
            print("    " + line)
        return False


def template(work):
    """FORCE's TSA template (``force-parameter``, run in WSL once): {key: value} of its uncommented lines."""
    t = work / "tsa-template.prm"
    if not t.is_file():
        r = subprocess.run(["wsl", "-e", "bash", "-lc", f"source ~/force-ref-work/env.sh; force-parameter {wsl_path(t)} TSA"],
                           capture_output=True, text=True)
        if r.returncode or not t.is_file():
            sys.exit("force-parameter failed: " + (r.stderr or r.stdout)[-500:])
    return {m.group(1): m.group(2) for m in re.finditer(r"^([A-Z][A-Z0-9_]*)\s*=\s*(.*?)\s*$", t.read_text(), flags=re.M)}


def adapt(text, sensors_cube, work, name, wsl):
    """The text of the copy for Windows (``wsl=False``) or WSL, and the list of changed keys."""
    ch = []
    cube = workdir("force_noise_tsa") / sensors_cube
    fix = wsl_path if wsl else (lambda q: Path(q).as_posix())
    d = work / name
    out = d / ("out_force" if wsl else "out_zeit")
    text = setkey(text, "DIR_LOWER", fix(cube / "ard"), ch)
    text = setkey(text, "DIR_HIGHER", fix(out), ch)
    text = setkey(text, "DIR_PROVENANCE", fix(out), ch)
    text = setkey(text, "FILE_TILE", fix(d / f"{TILE}.til"), ch)
    text = setkey(text, "X_TILE_RANGE", "0 0", ch)
    text = setkey(text, "Y_TILE_RANGE", "0 0", ch)
    text = setkey(text, "NTHREAD_READ", "1", ch)
    text = setkey(text, "NTHREAD_COMPUTE", "6", ch)
    text = setkey(text, "NTHREAD_WRITE", "1", ch)
    if (get(text, "RESOLUTION") or "").split()[:1] != [str(PIXEL)]:
        text = setkey(text, "RESOLUTION", str(PIXEL), ch)
    # FORCE 3.11.00 refuses a file that lacks a key of its template ("parameter X was not set"): they are added with the template's
    # value, except TARGET_SENSOR, which is what Zeit derives from SENSORS (the template's LNDLG would only rename the files)
    from zeit._force_tsa_io import target_sensor

    for key, value in template(work).items():
        if get(text, key) is None:
            text = setkey(text, key, value, ch)
    if get(text, "CHUNK_SIZE") == "0 0":      # the template's value is refused by FORCE ("CHUNK_SIZE must be positive"): the cube's tile
        text = setkey(text, "CHUNK_SIZE", "3000 3000", [])
        ch[:] = [(k, o, v if k != "CHUNK_SIZE" else "3000 3000") for k, o, v in ch]
    if "TARGET_SENSOR" in [k for k, o, v in ch]:
        text = setkey(text, "TARGET_SENSOR", target_sensor((get(text, "SENSORS") or "").split()), [])
        ch[:] = [(k, o, v if k != "TARGET_SENSOR" else get(text, k)) for k, o, v in ch]
    return text, ch


def companion(text):
    """OUTPUT_TSI = TRUE and every other product off: the same TSI parameters."""
    for k in set(re.findall(r"^(OUTPUT_[A-Z]{3})\s*=", text, flags=re.M)) - NOT_PRODUCT:
        text = re.sub(rf"^{k}\s*=.*$", f"{k} = {'TRUE' if k == 'OUTPUT_TSI' else 'FALSE'}", text, flags=re.M)
    return text


def prepare(folder):
    work = workdir("force_prm_real")
    files = tsa_prms(folder)
    if not files:
        sys.exit("no ++PARAM_TSA_START++ file in the folder")
    print(f"{len(files)} TSA parameter files: {', '.join(p.name for p in files)}")
    for p in files:
        verdict(p)
    names = []
    for p in files:
        text = p.read_text(errors="replace")
        name = p.stem
        sens = (get(text, "SENSORS") or "").split()
        kinds = {s[:3] for s in sens}
        if len(kinds) != 1 or not kinds <= set(CUBES):
            sys.exit(f"{p.name}: SENSORS {sens} are not all Landsat or all Sentinel-2")
        cube = CUBES[kinds.pop()]
        d = work / name
        d.mkdir(exist_ok=True)
        (d / f"{TILE}.til").write_text(f"1\n{TILE}\n")
        variants = [(name, text)]
        if (get(text, "OUTPUT_TSI") or "").upper() != "TRUE":
            variants.append((name + "_tsi", companion(text)))
        for n, t in variants:
            (work / n).mkdir(exist_ok=True)
            (work / n / f"{TILE}.til").write_text(f"1\n{TILE}\n")
            for wsl, fname in ((False, "zeit.prm"), (True, "force.prm")):
                new, ch = adapt(t, cube, work, n, wsl)
                (work / n / fname).write_text(new)
                if not wsl:
                    print(f"\n{n}: cube {cube}; changed keys (Windows copy; the WSL copy has the same values with /mnt paths):")
                    for k, o, v in ch:
                        if k in ("DIR_LOWER", "DIR_HIGHER", "DIR_PROVENANCE", "FILE_TILE"):
                            o = "<server path>" if o not in ("", "NULL", "(absent)") else (o or "(empty)")
                            v = "<workdir>"
                        print(f"  {k}: {o} -> {v}")
                    if n.endswith("_tsi"):
                        print("  (companion: OUTPUT_TSI = TRUE, every other OUTPUT_* FALSE)")
            names.append(n)
    (work / "names.txt").write_text("\n".join(names) + "\n")
    print(f"\nprepared {len(names)} runs in {work}: {', '.join(names)}")
    return 0


def run_zeit(name, work, jobs):
    import zeit
    import shutil

    zeit_out = work / name / "out_zeit"
    shutil.rmtree(zeit_out, ignore_errors=True)
    zeit_out.mkdir()
    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            rep = zeit.force_tsa(work / name / "zeit.prm", n_jobs=jobs)
    except Exception as e:  # noqa: BLE001
        print(f"{name}: zeit.force_tsa raised {type(e).__name__}: {str(e)[:600]}")
        ftr._failed.append(f"{name}: zeit raised {type(e).__name__}")
        return None
    secs = time.perf_counter() - t0
    text = (work / name / "zeit.prm").read_text()
    force_dir = work / name / "out_force" / TILE
    tsi, undef = ftr.pixel_sets(force_dir, zeit_out / TILE)
    return dict(name=name, rep=rep, secs=secs, mem=None, text=text, zeit_dir=zeit_out / TILE, force_dir=force_dir, tsi=tsi, undef=undef,
                warns=sorted({str(i.message) for i in w}))


def compare(jobs, only):
    work = workdir("force_prm_real")
    no_power_throttling()
    names = (work / "names.txt").read_text().split()
    times = {}
    tt = work / "times.tsv"
    if tt.is_file():
        for line in tt.read_text().splitlines()[1:]:
            parts = line.split("\t")
            if len(parts) >= 3:
                times[parts[0]] = parts[1] if parts[2] == "0" else None
                if parts[2] != "0":
                    print(f"FORCE exit {parts[2]} for {parts[0]}: see {work / parts[0] / 'force.log'}")
    done = []
    for n in names:
        if only and n not in only and n.removesuffix("_tsi") not in only:
            continue
        fd = work / n / "out_force" / TILE
        if not fd.is_dir():
            print(f"{n}: no FORCE output")
            ftr._failed.append(f"{n}: no FORCE output")
            continue
        r = run_zeit(n, work, jobs)
        if r:
            done.append(r)
            print(f"{n}: Zeit run in {r['secs']:.1f} s (FORCE {times.get(n)} s)")
            for x in r["warns"]:
                print("  zeit warning: " + re.sub(r"\S*[/\\]\S*", "<path>", x)[:300].replace("\n", " "))
    sizes = []
    for r in done:
        print(f"\n===== {r['name']}")
        own, srcs = r["tsi"], [r["name"]]
        comp = next((q for q in done if q["name"] == r["name"] + "_tsi"), None)
        if comp is not None:
            own, srcs = comp["tsi"], [comp["name"]]
        ftr.report_one(r, work, work, times, sizes_l := [], borrowed=(own, srcs))
        sizes += sizes_l
    print("\nPixels per run (TSI differing from FORCE's, undefined season of the POL):")
    for name, srcs, nt, nu in sizes:
        print(f"  {name}: TSI {'-' if nt is None else nt} (from {', '.join(srcs) or '-'}), undefined season {'-' if nu is None else nu}")
    print("\nTimes (s of the whole run, FORCE with 6 compute threads, Zeit with n_jobs=%d):" % jobs)
    for r in done:
        print(f"  {r['name']:<28} FORCE {times.get(r['name'], '-'):>8}  Zeit {r['secs']:8.2f}")
    if ftr._failed:
        print(f"\nOUTSIDE +-1 or different structure: {len(ftr._failed)}:", *ftr._failed, sep="\n  ")
        return 1
    print("\nEvery file of FORCE is in Zeit's folder with the same structure, every value equal or within +-1 (after the known ones).")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("folder")
    b = sub.add_parser("compare")
    b.add_argument("--jobs", type=int, default=8)
    b.add_argument("--only", default=None)
    args = p.parse_args(argv)
    if args.cmd == "prepare":
        return prepare(args.folder)
    return compare(min(args.jobs, 8), set(args.only.split(",")) if args.only else None)


if __name__ == "__main__":
    sys.exit(main())
