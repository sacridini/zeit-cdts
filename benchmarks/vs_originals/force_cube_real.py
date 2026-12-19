"""``zeit.to_force_cube`` against ``force-l2ps`` of FORCE 3.11.00 on two real, overlapping Sentinel-2 L1C granules of the same day
(the same orbit, neighbouring tiles), including the merge of the same day in the tiles of the datacube.

FORCE (WSL, ``force_cube/run_force.sh``, NPROC 1, NTHREAD 8) runs on each granule with ``DO_REPROJ = DO_TILE = FALSE`` (the flat
Level 2, the input of Zeit) and then on the two granules, one after the other, with ``DO_REPROJ = DO_TILE = TRUE``,
``PROJECTION = GLANCE7``, ``RESAMPLING = CC``, ``MAX_CLOUD_COVER_TILE = 75``, the default buffers, into the same folder
(``KEEP_OUT=1``): where the two overlap, FORCE merges the second into the tile of the first. Zeit runs ``to_force_cube`` on the two
flat outputs, in the same order and into the same folder, and once for each scene alone, which gives the pixels of the merge:
where both scenes have a valid BOA. FORCE and Zeit never run together. Everything goes under ``%TEMP%\\zeit-vs-force_cube_real``.

    python benchmarks/vs_originals/force_cube_real.py prep SAFE1 SAFE2     # JPEG 2000 to GeoTIFF (FORCE's GDAL has no JP2 driver)
    python benchmarks/vs_originals/force_cube_real.py force               # the 4 runs of FORCE in WSL (see force_all.sh below)
    python benchmarks/vs_originals/force_cube_real.py zeit                # Zeit: the merged cube and the two single-scene cubes
    python benchmarks/vs_originals/force_cube_real.py compare             # tile by tile, merge pixels apart from the rest
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree  # noqa: F401  (before rasterio: DLL clash on Windows)
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

from common import workdir  # noqa: E402
from force_cube import cubes_of, tiles_of, wsl  # noqa: E402

WORK = workdir("force_cube_real")
RUN_SH = HERE / "force_cube" / "run_force.sh"
TILES = ("UUU", "UVU")     # the order of the runs (FORCE and Zeit)
BOA_ND, QAI_ND = -9999, 1
FORCE_SH = """set -eu
R={run}
W={work}
export OMP_NUM_THREADS=8 GDAL_NUM_THREADS=8 RAYON_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
for t in {tiles}; do
  G=$(ls -d $W/safe/*T33${{t}}_*.SAFE/GRANULE/*)
  bash $R $G $W/force_plain_$t FALSE FALSE GLANCE7 CC 100 FALSE > $W/plain_$t.log 2>&1
  echo plain $t; tail -1 $W/plain_$t.log
done
rm -rf $W/force_cube
for t in {tiles}; do
  G=$(ls -d $W/safe/*T33${{t}}_*.SAFE/GRANULE/*)
  KEEP_OUT=1 bash $R $G $W/force_cube TRUE TRUE GLANCE7 CC 75 FALSE 300 90 30 > $W/cube_$t.log 2>&1
  echo cube $t; tail -1 $W/cube_$t.log
done
"""


def plain_of(t):
    return next((WORK / f"force_plain_{t}").glob("T*"))


def run_force():
    script = WORK / "force_all.sh"
    script.write_text(FORCE_SH.format(run=wsl(RUN_SH), work=wsl(WORK), tiles=" ".join(TILES)), encoding="utf-8", newline="\n")
    t0 = time.time()
    r = subprocess.run(["wsl", "-e", "bash", "-lc", f"bash {wsl(script)}"], capture_output=True, text=True)
    print(r.stdout, r.stderr[-400:], f"({time.time() - t0:.0f} s)")


def run_zeit(n_jobs=8):
    import zeit
    runs = {"zeit_cube": TILES, **{f"zeit_{t}": (t,) for t in TILES}}
    times = {}
    for out, scenes in runs.items():
        shutil.rmtree(WORK / out, ignore_errors=True)
        for t in scenes:
            t0 = time.time()
            res = zeit.to_force_cube(plain_of(t), WORK / out, grid="GLANCE7", resampling="cubic", max_cloud_tile=75.0,
                                     n_jobs=n_jobs, verbose=True)
            times[f"{out}/{t}"] = round(time.time() - t0, 1)
            print(out, t, json.dumps({k: {kk: (vv if kk != "files" else len(vv)) for kk, vv in v.items()}
                                      for k, v in res.items()}), f"({times[f'{out}/{t}']} s)", flush=True)
    (WORK / "zeit_times.json").write_text(json.dumps(times, indent=1))


def compare_values(fp, zp, scene_paths, kind, block=512):
    """Counts by where the pixel comes from, by the two single-scene cubes of Zeit: ``merge`` (valid in both), ``first`` and
    ``second`` (valid in one only: ``TILES[0]``, ``TILES[1]``) and ``none``. For each: pixels, values, differing values, values valid
    on one side only, histogram of |d| over the values valid on both (the last bin, 3, is 3 or more)."""
    nd = BOA_ND if kind == "BOA" else QAI_ND
    keys = ("merge", "first", "second", "none")
    acc = {k: dict(n=0, diff=0, one=0, hist={}, pixels=0) for k in keys}
    with rasterio.open(fp) as a, rasterio.open(zp) as b:
        ms = [rasterio.open(p) if p else None for p in scene_paths]
        try:
            for r in range(0, a.height, block):
                w = Window(0, r, a.width, min(block, a.height - r))
                x, y = a.read(window=w), b.read(window=w)
                ok = []
                for m in ms:
                    if m is None:
                        ok.append(np.zeros(x.shape[-2:], bool))
                    else:
                        v = m.read(1, window=w)
                        ok.append((v != BOA_ND) if kind == "BOA" else ((v & 1) == 0))
                sels = {"merge": ok[0] & ok[1], "first": ok[0] & ~ok[1], "second": ~ok[0] & ok[1], "none": ~ok[0] & ~ok[1]}
                for key, sel in sels.items():
                    xs, ys = x[..., sel], y[..., sel]
                    s = acc[key]
                    s["n"] += xs.size
                    s["pixels"] += int(sel.sum())
                    ne = xs != ys
                    if ne.any():
                        s["diff"] += int(ne.sum())
                        one = ne & ((xs == nd) ^ (ys == nd))
                        s["one"] += int(one.sum())
                        d = np.abs(xs[ne & ~one].astype(np.int32) - ys[ne & ~one])
                        for v, c in zip(*np.unique(np.minimum(d, 3), return_counts=True)):
                            s["hist"][int(v)] = s["hist"].get(int(v), 0) + int(c)
        finally:
            for m in ms:
                if m is not None:
                    m.close()
    return acc


def compare():
    root_f, root_z = WORK / "force_cube", WORK / "zeit_cube"
    ok = True
    cf, cz = cubes_of(root_f), cubes_of(root_z)
    print("cubes: FORCE", [c.name for c in cf], "Zeit", [c.name for c in cz])
    ok &= [c.name for c in cf] == [c.name for c in cz]
    rows = []
    for a, b in zip(cf, cz):
        da, db = (a / "datacube-definition.prj").read_text(), (b / "datacube-definition.prj").read_text()
        print(f"{a.name}: datacube-definition.prj {'identical' if da == db else 'DIFFERS'}")
        ok &= da == db
        ta, tb = tiles_of(a), tiles_of(b)
        print(f"  tiles: FORCE {ta} Zeit {tb}")
        ok &= ta == tb
        for t in sorted(set(ta) & set(tb)):
            fa = sorted(p.name for p in (a / t).iterdir() if p.suffix == ".tif")
            fb = sorted(p.name for p in (b / t).iterdir() if p.suffix == ".tif")
            if fa != fb:
                print(f"  {t}: files FORCE {fa} Zeit {fb}")
                ok = False
            for f in sorted(set(fa) & set(fb)):
                kind = "BOA" if f.endswith("_BOA.tif") else "QAI"
                mp = []
                for s in TILES:
                    cs = [x / t / f for x in cubes_of(WORK / f"zeit_{s}") if x.name == a.name and (x / t / f).is_file()]
                    mp.append(cs[0] if cs else None)
                acc = compare_values(a / t / f, b / t / f, mp, kind)
                n_notes = _structure_notes(a / t / f, b / t / f)
                ok &= not n_notes
                rows.append((a.name, t, kind, acc, n_notes))
                for key in ("merge", "first", "second", "none"):
                    s = acc[key]
                    if not s["pixels"]:
                        continue
                    print(f"  {t}/{kind} {key}: {s['pixels']} pixels, {s['n']} values, {s['diff']} differ ({s['one']} valid on one side only), "
                          f"|d| histogram (3 = 3 or more) {dict(sorted(s['hist'].items()))}")
                if n_notes:
                    print("    structure:", n_notes)
    (WORK / "compare.json").write_text(json.dumps(rows, default=str, indent=1))
    print("structure, names, files and tile list:", "EQUAL" if ok else "DIFFERENT")


def rule(block=512):
    """The merge rule on FORCE's own files: ``force_cc1`` (the first scene alone, with the datacube) and ``force_cc1_uvu`` (the second
    alone) combined as ``brick_io-cl.cpp`` does (BOA: both valid, the mean truncated; QAI: ``merge_qai_from_values``; one valid, that
    one) must give FORCE's two-scene ``force_cube``. No PROJ, no resampling and no correction enter: it is the rule alone."""
    from zeit._force_cube import _qai_merge
    a, b, m = (WORK / n / "europe" for n in ("force_cc1", "force_cc1_uvu", "force_cube"))
    for t in sorted(set(tiles_of(a)) | set(tiles_of(b))):
        for kind, nd in (("BOA", BOA_ND), ("QAI", QAI_ND)):
            pa = next((a / t).glob(f"*_{kind}.tif"), None) if (a / t).is_dir() else None
            pb = next((b / t).glob(f"*_{kind}.tif"), None) if (b / t).is_dir() else None
            pm = next((m / t).glob(f"*_{kind}.tif"))
            fa, fb = (rasterio.open(p) if p else None for p in (pa, pb))
            with rasterio.open(pm) as fm:
                both = diff = nvals = 0
                for r in range(0, fm.height, block):
                    w = Window(0, r, fm.width, min(block, fm.height - r))
                    got = fm.read(window=w)
                    ref = [f.read(window=w) if f is not None else np.full_like(got, nd) for f in (fa, fb)]
                    old, new = ref                    # the first scene was in the tile, the second one is merged into it
                    if kind == "BOA":
                        v_old, v_new = old != nd, new != nd
                        mean = np.trunc((new.astype(np.float32) + old.astype(np.float32)) / 2.0).astype(np.int16)
                    else:
                        v_old, v_new = (old & 1) == 0, (new & 1) == 0
                        mean = _qai_merge(new, old)
                    exp = np.where(v_old & v_new, mean, np.where(v_old, old, new)).astype(np.int16)
                    if kind == "QAI":
                        exp = np.where(v_old | v_new, exp, np.int16(nd))
                    mk = v_old & v_new
                    both += int(mk.sum()) * (got.shape[0] if kind == "BOA" else 1)
                    diff += int((exp != got).sum())
                    nvals += got.size
            print(f"{t}/{kind}: {nvals} values, {both} from the merge of two valid, {diff} differ from the rule")
            for f in (fa, fb):
                if f is not None:
                    f.close()


def _structure_notes(fp, zp):
    from force_cube import profile, SKIP_TAGS
    from rasterio.crs import CRS
    pf, pz = profile(fp), profile(zp)
    notes = []
    for k in ("dtype", "count", "shape", "nodata", "block", "compression", "interleave", "tiled", "descriptions", "structure",
              "tags", "bandtags"):
        if pf[k] != pz[k]:
            notes.append(f"{k}: FORCE {pf[k]!r} Zeit {pz[k]!r}")
    if not np.allclose(pf["transform"], pz["transform"], rtol=0, atol=1e-5):
        notes.append(f"transform: FORCE {pf['transform']} Zeit {pz['transform']}")
    if CRS.from_wkt(pf["crs"]) != CRS.from_wkt(pz["crs"]):
        notes.append("crs differs")
    ff = {k: v for k, v in pf["filetags"].items() if not k.startswith(SKIP_TAGS)}
    zf = {k: v for k, v in pz["filetags"].items() if not k.startswith(SKIP_TAGS)}
    if ff != zf:
        notes.append(f"file tags: FORCE {ff} Zeit {zf}")
    return notes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "force", "zeit", "compare", "rule"])
    ap.add_argument("safes", nargs="*")
    a = ap.parse_args()
    if a.stage == "prep":
        for s in a.safes:
            subprocess.run([sys.executable, str(HERE / "force_l2ps_real" / "safe_to_tiff.py"), s, str(WORK / "safe")], check=True)
    elif a.stage == "force":
        run_force()
    elif a.stage == "zeit":
        run_zeit()
    elif a.stage == "rule":
        rule()
    else:
        compare()
