"""``zeit.to_force_cube`` against ``force-l2ps`` of FORCE 3.11.00: the reprojection, the tiling and the writing of the Level 2
products to a datacube (``DO_REPROJ = TRUE``, ``DO_TILE = TRUE``), separated from the atmospheric correction.

One synthetic Sentinel-2 L1C granule (``force_cube_scene.py``: no real L1C scene was on disk) goes through ``force-l2ps`` twice,
with the same parameters but the datacube step: ``plain`` (``DO_REPROJ = DO_TILE = FALSE``, FORCE's own BOA and QAI in the
UTM grid of the scene) and ``<name>`` (``DO_REPROJ = DO_TILE = TRUE`` with ``PROJECTION = GLANCE7`` or an EPSG:3035 grid
of 30 km tiles, ``RESAMPLING``, ``MAX_CLOUD_COVER_TILE``). ``zeit.to_force_cube`` on ``plain`` must give ``<name>``: the same
tiles, file names, structure, metadata and values. FORCE runs in WSL (``force_cube/run_force.sh``, NPROC 1, NTHREAD 8) and
Zeit afterwards, never together; both write under ``%TEMP%\\zeit-vs-force_cube``.

    python benchmarks/vs_originals/force_cube.py scene            # the synthetic granule
    python benchmarks/vs_originals/force_cube.py force plain      # FORCE, no reprojection (once; ~90 s)
    python benchmarks/vs_originals/force_cube.py force glance     # FORCE, GLANCE7, CC (~4 min)
    python benchmarks/vs_originals/force_cube.py compare glance   # Zeit on plain, then the comparison with FORCE's
    python benchmarks/vs_originals/force_cube.py force eu3035 && python benchmarks/vs_originals/force_cube.py compare eu3035

Runs: ``glance`` (GLANCE7, CC), ``glance_nn`` (GLANCE7, NN), ``eu3035`` (EPSG:3035, origin -25 60, tiles of 30 km, CC),
``eu3035_bl`` (BL), ``cloud`` (as ``eu3035`` with ``MAX_CLOUD_COVER_TILE`` set from the clouds of ``eu3035``: ``--maxtc``).
For each tile: the profile, the band descriptions and metadata, ``datacube-definition.prj`` and every value; the pixels that
differ are classified.
"""
import argparse
import json
import subprocess
import sys
import time
import xml.etree.ElementTree  # noqa: F401  (before rasterio: DLL clash on Windows)
from pathlib import Path

import numpy as np
import rasterio

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))  # the clone's zeit, not an installed one
sys.path.insert(0, str(HERE))

from common import workdir  # noqa: E402

WORK = workdir("force_cube")
RUN_SH = HERE / "force_cube" / "run_force.sh"
# name: (PROJECTION, RESAMPLING)
RUNS = {
    "glance": ("GLANCE7", "CC"), "glance_nn": ("GLANCE7", "NN"), "glance_bl": ("GLANCE7", "BL"),
    "eu3035": ("EPSG3035", "CC"), "eu3035_nn": ("EPSG3035", "NN"), "eu3035_bl": ("EPSG3035", "BL"),
    "cloud": ("EPSG3035", "CC"),
}
# FORCE's parameter file takes the WKT of the datacube; the one force-cube-init wrote for EPSG:3035 (tests/data/datacube_grid)
PROJ_3035 = (REPO / "tests" / "data" / "datacube_grid" / "epsg3035.prj").read_text(encoding="utf-8").splitlines()[0].split(" = ", 1)[1]


def wsl(path):
    p = Path(path).resolve()
    return "/mnt/" + p.drive[0].lower() + p.as_posix()[2:]


def granule():
    return next((WORK / "scene").glob("*.SAFE/GRANULE/*"))


def run_force(name, maxtc="100", ovv="FALSE"):
    """force-l2ps on the granule (``plain``: no reprojection and no tiling), in WSL; the log goes to ``<name>.log``."""
    if name == "plain":
        args = ["FALSE", "FALSE", "GLANCE7", "CC"]
    else:
        proj, rs = RUNS[name]
        args = ["TRUE", "TRUE", f"'{PROJ_3035}'" if proj == "EPSG3035" else proj, rs]
    out = WORK / ("force_" + name)
    cmd = " ".join(["bash", wsl(RUN_SH), wsl(granule()), wsl(out)] + args + [str(maxtc), ovv])
    log = WORK / f"{name}.log"
    t0 = time.time()
    r = subprocess.run(["wsl", "-e", "bash", "-lc", cmd], capture_output=True, text=True)
    log.write_text(r.stdout + r.stderr, encoding="utf-8")
    print(r.stdout.strip().splitlines()[-2:] if r.stdout.strip() else r.stderr[-400:], f"({time.time() - t0:.0f} s)")
    if r.returncode != 0:
        raise RuntimeError(f"force-l2ps failed, see {log}")


def tiles_of(folder):
    return sorted(p.name for p in Path(folder).iterdir() if p.is_dir() and p.name.startswith("X"))


def cubes_of(root):
    """The folders with a datacube-definition.prj under root (root itself, or the continents' folders)."""
    root = Path(root)
    found = [root] if (root / "datacube-definition.prj").is_file() else []
    found += sorted(p for p in root.iterdir() if p.is_dir() and (p / "datacube-definition.prj").is_file())
    return found


def profile(path):
    with rasterio.open(path) as d:
        return dict(dtype=d.dtypes[0], count=d.count, shape=d.shape, transform=tuple(d.transform)[:6], crs=d.crs.to_wkt(),
                    nodata=d.nodatavals, block=d.block_shapes[0], compression=str(d.compression), interleave=str(d.interleaving),
                    tiled=d.profile.get("tiled"), descriptions=d.descriptions, structure=d.tags(ns="IMAGE_STRUCTURE"),
                    tags=d.tags(), bandtags=[d.tags(i, ns="FORCE") for i in range(1, d.count + 1)],
                    filetags={k: v for k, v in d.tags(ns="FORCE").items()})


SKIP_TAGS = ("Sys_", "FORCE_version", "Zeit_version")


def compare_files(fp, zp, block=2048):
    """(number of differences in the structure, values, differing values, valid on one side only, max |d|, classes)."""
    pf, pz = profile(fp), profile(zp)
    notes = []
    for k in ("dtype", "count", "shape", "nodata", "block", "compression", "interleave", "tiled", "descriptions", "structure",
              "tags", "bandtags"):
        if pf[k] != pz[k]:
            notes.append(f"{k}: FORCE {pf[k]!r} Zeit {pz[k]!r}")
    if not np.allclose(pf["transform"], pz["transform"], rtol=0, atol=1e-9):
        notes.append(f"transform: FORCE {pf['transform']} Zeit {pz['transform']}")
    from rasterio.crs import CRS
    if CRS.from_wkt(pf["crs"]) != CRS.from_wkt(pz["crs"]):
        notes.append("crs differs")
    ff = {k: v for k, v in pf["filetags"].items() if not k.startswith(SKIP_TAGS)}
    zf = {k: v for k, v in pz["filetags"].items() if not k.startswith(SKIP_TAGS)}
    if ff != zf:
        notes.append(f"file tags: FORCE {ff} Zeit {zf}")
    nvals = ndiff = n_one = 0
    dmax = 0
    where = {}
    with rasterio.open(fp) as a, rasterio.open(zp) as b:
        nd = a.nodatavals[0]
        for r in range(0, a.height, block):
            w = rasterio.windows.Window(0, r, a.width, min(block, a.height - r))
            x, y = a.read(window=w), b.read(window=w)
            ne = x != y
            nvals += x.size
            if ne.any():
                ndiff += int(ne.sum())
                one = ne & ((x == nd) ^ (y == nd))
                n_one += int(one.sum())
                both = ne & ~one
                if both.any():
                    dmax = max(dmax, int(np.abs(x[both].astype(np.int32) - y[both]).max()))
                for band in range(x.shape[0]):
                    idx = np.argwhere(ne[band])
                    for (i, j) in idx[:3]:
                        where.setdefault(band, []).append((r + int(i), int(j), int(x[band, i, j]), int(y[band, i, j])))
    return notes, nvals, ndiff, n_one, dmax, where


def compare(name, root_force, root_zeit, only=None):
    ok = True
    cf, cz = cubes_of(root_force), cubes_of(root_zeit)
    if [c.relative_to(root_force) for c in cf] != [c.relative_to(root_zeit) for c in cz]:
        print(f"cubes differ: FORCE {[c.name for c in cf]} Zeit {[c.name for c in cz]}")
        ok = False
    total = diff = one = 0
    for a, b in zip(cf, cz):
        da, db = (a / "datacube-definition.prj").read_text(), (b / "datacube-definition.prj").read_text()
        print(f"{a.name or 'root'}: datacube-definition.prj {'identical' if da == db else 'DIFFERS'}")
        ok &= da == db
        ta, tb = tiles_of(a), tiles_of(b)
        if only is not None:      # Zeit was asked for these tiles only (tiles=): FORCE's list is cut to them too
            ta = [t for t in ta if t in only]
        print(f"  tiles: FORCE {ta} Zeit {tb}")
        ok &= ta == tb
        for t in sorted(set(ta) & set(tb)):
            fa = sorted(p.name for p in (a / t).iterdir() if p.suffix == ".tif")
            fb = sorted(p.name for p in (b / t).iterdir() if p.suffix == ".tif")
            if fa != fb:
                print(f"  {t}: files FORCE {fa} Zeit {fb}")
                ok = False
            for f in sorted(set(fa) & set(fb)):
                notes, n, nd, n1, dmax, where = compare_files(a / t / f, b / t / f)
                total += n
                diff += nd
                one += n1
                print(f"  {t}/{f}: {n} values, {nd} differ ({n1} valid on one side only), max |d| {dmax}"
                      + ("" if not notes else "\n    " + "\n    ".join(notes)))
                if where:
                    print("    first differences (band, row, col, FORCE, Zeit):",
                          {k: v[:3] for k, v in list(where.items())[:3]})
                ok &= not notes and nd == 0
    print(f"{name}: {total} values, {diff} differ ({one} valid on one side only): {'EQUAL' if ok else 'DIFFERENT'}")
    return ok


def run_zeit(name, root_plain, root_out, maxtc=None, n_jobs=8, tiles=None):
    import zeit
    proj, rs = RUNS[name]
    grid = "GLANCE7" if proj == "GLANCE7" else zeit.datacube_grid(projection=PROJ_3035, origin=(-25, 60), tile_size=30000)
    method = {"CC": "cubic", "BL": "bilinear", "NN": "nearest"}[rs]
    t0 = time.time()
    res = zeit.to_force_cube(root_plain, root_out, grid=grid, resampling=method, max_cloud_tile=maxtc, tiles=tiles,
                              n_jobs=n_jobs, verbose=True)
    print(json.dumps({k: {kk: (vv if kk != "files" else len(vv)) for kk, vv in v.items()} for k, v in res.items()}, indent=1),
          f"({time.time() - t0:.0f} s)")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["scene", "force", "compare", "zeit"])
    ap.add_argument("name", nargs="?", default="glance")
    ap.add_argument("--maxtc", default=None, help="MAX_CLOUD_COVER_TILE for FORCE and Zeit (percent)")
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--tiles", default=None, help='only these tiles in Zeit, e.g. "31,24;32,25" (FORCE\'s list is cut to them)')
    a = ap.parse_args()
    tiles = None if a.tiles is None else [tuple(int(v) for v in t.split(",")) for t in a.tiles.split(";")]
    only = None if tiles is None else {f"X{x:04d}_Y{y:04d}" for x, y in tiles}
    if a.stage == "scene":
        from force_cube_scene import make_scene
        print(make_scene(WORK / "scene"))
    elif a.stage == "force":
        run_force(a.name, a.maxtc or "100")
    else:
        plain = next((WORK / "force_plain").glob("T*"))
        out = WORK / ("zeit_" + a.name)
        import shutil
        shutil.rmtree(out, ignore_errors=True)
        run_zeit(a.name, plain, out, None if a.maxtc is None else float(a.maxtc), a.n_jobs, tiles)
        if a.stage == "compare":
            sys.exit(0 if compare(a.name, WORK / ("force_" + a.name), out, only) else 1)
