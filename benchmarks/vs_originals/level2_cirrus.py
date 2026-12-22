"""The cirrus of ``zeit.level2`` (state 3 of the cloud bits of the QAI) against FORCE 3.11.00's ``force-l2ps``.

The rule in the Zeit core (a threshold of the cirrus band that rises with the elevation, ``CIRRUS_BUFFER`` and what wins over
cirrus) was found with runs like these, from what ``force-l2ps`` writes and not from its cloud detection code. Here it is checked:
``force-l2ps`` runs on synthetic scenes whose cirrus band covers 0 to 0.2 of reflectance at every elevation from 0 to 5000 m,
with several ``CLOUD_BUFFER`` and ``CIRRUS_BUFFER``. Zeit gets the flags of the same run with the cirrus taken out (and, for
Landsat, FORCE's sun angles), puts its own in, and the cloud bits are compared pixel by pixel.

* ``L8``: a Landsat 8 scene of ``force_l2ps_landsat.py`` (2300 x 2000 at 30 m) with patches of snow; the cirrus is noise in the upper half (every
  pixel its own value) and sparse patches of 20 pixels in the lower half.
* ``S2``: the Sentinel-2 granule of ``force_cube_scene.py`` (10980 x 10980 at 10 m) with another band 10 and a DEM.

    python benchmarks/vs_originals/level2_cirrus.py [--scenes L8,S2] [--reuse]

Exits 1 if any pixel differs.
"""
import argparse
import subprocess
import sys
import xml.etree.ElementTree  # noqa: F401  (before rasterio: DLL clash on Windows)
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine

import force_l2ps_landsat as fl
from force_cube_scene import EPSG, SAFE_NAME, ULX, ULY, make_scene

from common import no_power_throttling, workdir
from force_atmo import _wsl
from force_l1_landsat import BANDS, group_of, is_thermal, refl_coef
from force_l2ps_real import read, sh

DATA = workdir("level2_cirrus")
RUNS = {"L8": ((300, 0), (300, 150), (0, 0), (0, 150)), "S2": ((300, 0), (300, 100))}   # CLOUD_BUFFER, CIRRUS_BUFFER
MAX_CIRRUS = 2000.0


class Stop(Exception):
    """The flags are known: the correction does not have to run."""


def cirrus_field(ny, nx, patch):
    """Cirrus reflectance x 10000: noise in the upper half, patches of ``patch`` pixels (one in eight) in the lower half."""
    r = np.random.default_rng(1)
    big = lambda a: np.kron(a, np.ones((patch, patch)))[:ny, :nx]  # noqa: E731
    shape = (ny // patch + 1, nx // patch + 1)
    v = r.uniform(0, MAX_CIRRUS, (ny, nx))
    p = np.where(big(r.uniform(0, 1, shape)) > 0.875, big(r.uniform(0, MAX_CIRRUS, shape)), 20.0)
    v[ny // 2:] = p[ny // 2:]
    return v


def elevation(ny, nx, scale):
    """0 to 5000 m from left to right with hills, whole metres."""
    hills = fl.smooth(np.random.default_rng(2), ny, nx, scale)
    return np.clip(np.rint(np.linspace(0, 5000, nx)[None, :] + 30 * hills + 50), 1, 5200).astype(np.int16)


def landsat():
    """The files of the Landsat 8 scene, and the function that gives Zeit's QAI."""
    from zeit import _core

    sc, base_ground, base_dn = fl.SCENES["L8"], fl.ground, fl.digital_numbers

    def ground(rng):
        cover, shadow, _, swath = base_ground(rng)
        ii, jj = np.mgrid[0:fl.NY, 0:fl.NX]
        place = np.random.default_rng(3)
        for _ in range(60):
            ci, cj, r = place.uniform(0, fl.NY), place.uniform(0, fl.NX), place.uniform(2, 45)
            cover[((ii - ci) ** 2 + (jj - cj) ** 2 < r * r) & (cover != 3)] = 4
        return cover, shadow, elevation(fl.NY, fl.NX, 40.0), swath

    def numbers(rng, sc, desc, cos_sun):
        dn, dem = base_dn(rng, sc, desc, cos_sun)
        k = list(desc["domains"]).index("CIRRUS")
        refl = [b for b in BANDS[group_of(8)] if not is_thermal(8, b)]
        rmul, radd = (float(x) for x in refl_coef(8, "9", refl.index("9")))
        d = np.rint((cirrus_field(fl.NY, fl.NX, 20) / 1e4 * cos_sun - radd) / rmul)
        dn[k] = np.where(dn[k] == 0, 0, np.clip(d, 1, 65534))
        return dn, dem

    # a fifth cover: snow (reflectance, and kelvin)
    snow = dict(ULTRABLUE=0.75, BLUE=0.75, GREEN=0.74, RED=0.72, NIR=0.62, CIRRUS=0.003, SWIR1=0.08, SWIR2=0.06, TEMP=270.0)
    fl.SPECTRA = {k: v[:4] + (snow[k],) for k, v in fl.SPECTRA.items()}
    fl.DATA, fl.ground, fl.digital_numbers = DATA, ground, numbers
    scene, dem_file, mtl, desc, dn, dem = fl.lay_out("L8", sc)
    fl.sh(["wsl", "-e", "bash", "-lc", f"bash {_wsl(fl.HERE / 'force_l2ps_real' / 'make_sunproj.sh')}"])
    lon, lat, zen, azi = fl.force_geo(scene / Path(desc["fname"][0]).name, desc, DATA / "sunproj.bin")
    lon, lat = lon.copy(), lat.copy()
    # the TOA of Landsat has the sun in it: FORCE's own angles (Zeit's sun moves a few values by 1)
    side, cells = desc["geo_grid"][3], [int(np.ceil(n * 30 / desc["geo_grid"][2])) for n in (fl.NX, fl.NY)]
    pick = (np.arange(cells[1])[:, None] * side + np.arange(cells[0])).ravel()
    zen, azi = zen[pick], azi[pick]

    def zeit(flags, params, hook):
        params = dict(params, impulse=True)
        return _core.l2scene.run_landsat(mtl, _wsl(scene), 1, dn.ravel(), flags.ravel(), dem.astype(np.float32).ravel(), lon, lat,
                                         fl.to_geo, params, sun_zen=zen, sun_azi=azi, toa_hook=hook)

    return scene, dem_file, zeit


def sentinel2(reuse):
    from zeit import _core, _level2

    dem_file, gran = DATA / "S2" / "dem.tif", None
    safe = DATA / "S2" / SAFE_NAME
    n, size = 1830, 10980
    if not (reuse and dem_file.exists()):
        gran = make_scene(DATA / "S2")
        with rasterio.open(next(gran.glob("IMG_DATA/*_B10.jp2")), "r+") as d:
            old = d.read(1)
            new = np.clip(np.rint(cirrus_field(n, n, 10) + 1000), 1, 65534).astype(np.uint16)
            d.write(np.where(old == 0, 0, new).astype(np.uint16), 1)
        dem = np.repeat(np.repeat(elevation(n, n, 40.0), 6, 0), 6, 1)
        with rasterio.open(dem_file, "w", driver="GTiff", height=size, width=size, count=1, dtype="int16", crs=f"EPSG:{EPSG}",
                           transform=Affine(10, 0, ULX, 0, -10, ULY), compress="deflate") as d:
            d.write(dem, 1)
    s = _level2.Safe(safe)
    desc = s.describe()
    lon, lat = _level2.geo_tables(s, desc)
    dn = np.empty((13, size, size), np.uint16)
    for k, b in enumerate(_level2.BAND_NAMES):
        with rasterio.open(next(s.granule.glob(f"IMG_DATA/*_B{b}.jp2"))) as d:
            a = d.read(1)
        f = size // a.shape[0]
        dn[k] = np.repeat(np.repeat(a, f, 0), f, 1) if f > 1 else a
    with rasterio.open(dem_file) as d:
        dem = d.read(1).astype(np.float32)

    def zeit(flags, params, hook):
        return _core.l2scene.run(s.product.read_bytes(), s.tile.read_bytes(), s.granule.name, dn.ravel(), flags.ravel(), dem.ravel(),
                                 np.ascontiguousarray(lon, np.float64), np.ascontiguousarray(lat, np.float64), params, toa_hook=hook)

    return s.granule, dem_file, zeit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="L8,S2")
    ap.add_argument("--reuse", action="store_true", help="keep the runs of FORCE already in the work folder")
    a = ap.parse_args()
    no_power_throttling()
    total = bad = 0
    for key in a.scenes.split(","):
        (DATA / key).mkdir(exist_ok=True)
        scene, dem_file, zeit = landsat() if key == "L8" else sentinel2(a.reuse)
        for cloud, cirrus in RUNS[key]:
            out = DATA / key / f"force_{cloud}_{cirrus}"
            if not (a.reuse and list(out.glob("*/*_QAI.tif"))):
                log = sh(["wsl", "-e", "bash", "-lc", f"bash {_wsl(fl.HERE / 'force_l2ps_real' / 'run_force.sh')} {_wsl(scene)} "
                          f"{_wsl(dem_file)} {_wsl(out)} FALSE NONE 8 {cloud} {cirrus}"])
                if "Success" not in log:
                    raise RuntimeError(f"force-l2ps on {key}: {log}")
            force = read(next(out.glob("*/*_QAI.tif")))[0].astype(np.int16)
            state = (force >> 1) & 3
            flags = (force & fl.FLAG_MASK).astype(np.int16)
            flags[state == 3] &= ~np.int16(6)
            seen = {}

            def hook(toa, qai):
                seen["qai"] = qai.reshape(force.shape).copy()
                raise Stop

            params = dict(domulti=True, doenv=True, doatmo=True, dotopo=True, dobrdf=False, doaod=True, odst=False, ovzn=False,
                          ohot=False, oaod=False, owvp=False, dem_nodata=-32767, buffer_nodata=False, n_jobs=8,
                          cirrus_buffer=float(cirrus))
            try:
                zeit(flags, params, hook)
            except Stop:
                pass
            except Exception:
                if not seen:
                    raise
            z = seen["qai"]
            on = (force & 1) == 0
            differ = int(((z & 63) != (force & 63)).sum())
            total, bad = total + z.size, bad + differ
            count = np.bincount(state[on], minlength=4)
            print(f"{key} CLOUD_BUFFER {cloud} CIRRUS_BUFFER {cirrus}: FORCE clear {count[0]}, ring {count[1]}, cloud {count[2]}, cirrus "
                  f"{count[3]}; Zeit cirrus {int((((z >> 1) & 3) == 3).sum())}; pixels whose no-data, cloud, shadow, snow or water "
                  f"bits differ {differ}", flush=True)
    print(f"\n{total} pixels compared, {bad} differ")
    return 1 if bad else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as e:
        sys.exit(f"{e}\n{e.stdout}\n{e.stderr}")
