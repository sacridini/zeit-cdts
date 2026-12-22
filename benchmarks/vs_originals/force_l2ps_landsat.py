"""The atmospheric correction of a Landsat Level 1 scene of zeit-core (``zeit._core.l2scene.run_landsat``) against FORCE
3.11.00's ``force-l2ps``, from the digital numbers to the Level 2 products, on synthetic scenes.

No real Landsat Level 1 is on this machine (it needs an account), so the scenes are made here as USGS lays them out: a
Collection 2 ``MTL.txt`` (``force_l1_landsat.mtl_c2``) and one GeoTIFF per band (UTM 23N, 30 m), a tilted swath in a frame of
zeros with lakes, dark vegetation, soil, clouds and their shadows, the digital numbers computed from a TOA reflectance and a
temperature with the constants of the MTL. The DEM is a file of whole metres on the grid of the scene, so that FORCE's warp of
it is the identity. FORCE is the real program (``force_l2ps_real/run_force.sh``: no reprojection, no tiles, every correction
and optional product on), and ``l2ps_dump`` (``force_l2ps_real/l2ps_dump.c``) gives its intermediate results: the QAI and TOA
of Level 1, the topography, the flags of its cloud detection, the angles and its BRDF factors.

Two runs of Zeit per scene:

* ``force``: with the cloud flags, the longitude and latitude, the sun angles and the BRDF factors of FORCE. What is compared is
  the port, and every value must be equal: the exit status is 1 if any is not.
* ``zeit``: with only the cloud flags of FORCE; the sun, the BRDF model and the projection are Zeit's. The differences are
  printed (they are those of the clean room sun and of the other BRDF model), and do not count.

The scenes avoid what Zeit fixes on purpose in the Level 1 (``force_l1_landsat.py`` covers it): no reflectance above 3.2767 and
no pixel where the two rules of the impulse noise disagree.

    python benchmarks/vs_originals/force_l2ps_landsat.py [--scenes L8,L9,L7,L5] [--no-brdf] [--reuse]
"""
import argparse
import subprocess
import sys
import xml.etree.ElementTree  # noqa: F401  (before rasterio: DLL clash on Windows)
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))  # the clone's zeit, not an installed one

from common import no_power_throttling, workdir  # noqa: E402
from force_atmo import _wsl  # noqa: E402
from force_l1_landsat import BANDS, RADIANCE, THERMAL_K, group_of, is_thermal, mtl_c2, refl_coef, scene  # noqa: E402
from force_l2ps_real import QAI_FIELDS, read, read_dump, sh  # noqa: E402

DATA = workdir("force_l2ps_landsat")
SUNPROJ = "$HOME/force-ref-work/real/sunproj"
EPSG = 32623
FLAG_MASK = 0b111110
NX, NY = 2300, 2000

SCENES = {
    "L8": scene("L8", 8, nx=NX, ny=NY),
    "L9": scene("L9", 9, nx=NX, ny=NY, date="2026-02-17", time="13:31:02.5Z", uly=4200015.0),
    "L7": scene("L7", 7, nx=NX, ny=NY, date="2026-06-02"),
    "L5": scene("L5", 5, nx=NX, ny=NY, date="2011-03-21", time="13:12:40.25Z"),
}

# TOA reflectance by domain: water, dense vegetation, soil, cloud (and the temperature in kelvin)
SPECTRA = {
    "ULTRABLUE": (0.115, 0.105, 0.150, 0.55), "BLUE": (0.090, 0.082, 0.140, 0.55), "GREEN": (0.060, 0.070, 0.145, 0.55),
    "RED": (0.036, 0.040, 0.180, 0.56), "NIR": (0.018, 0.300, 0.270, 0.58), "CIRRUS": (0.002, 0.002, 0.003, 0.03),
    "SWIR1": (0.008, 0.140, 0.330, 0.42), "SWIR2": (0.005, 0.055, 0.270, 0.32), "TEMP": (296.0, 298.0, 306.0, 268.0),
}


def smooth(rng, ny, nx, scale):
    """A smooth random field of mean 0 and standard deviation 1 (a sum of sines)."""
    ii, jj = np.mgrid[0:ny, 0:nx]
    f = np.zeros((ny, nx))
    for _ in range(14):
        a, w, p = rng.uniform(0, 2 * np.pi), rng.uniform(0.4, 1.6) / scale, rng.uniform(0, 2 * np.pi)
        f += np.sin(w * (np.cos(a) * ii + np.sin(a) * jj) + p)
    return (f - f.mean()) / f.std()


def ground(rng):
    """The land cover (0 water, 1 vegetation, 2 soil, 3 cloud), the shadow of the clouds, the DEM and the swath."""
    ii, jj = np.mgrid[0:NY, 0:NX]
    f = smooth(rng, NY, NX, 60.0)
    cover = np.where(f < -1.1, 0, np.where(f < 0.5, 1, 2))
    cloud = np.zeros((NY, NX), bool)
    shadow = np.zeros((NY, NX), bool)
    for _ in range(9):
        ci, cj, r = rng.uniform(150, NY - 150), rng.uniform(500, NX - 500), rng.uniform(15, 60)
        cloud |= (ii - ci) ** 2 + ((jj - cj) / 1.4) ** 2 < r * r
        shadow |= (ii - ci - 45) ** 2 + ((jj - cj + 35) / 1.4) ** 2 < r * r
    cover[cloud] = 3
    dem = np.rint(500 + 260 * smooth(rng, NY, NX, 90.0) + 25 * smooth(rng, NY, NX, 12.0))
    dem[cover == 0] = np.rint(dem[cover == 0] * 0 + 300)
    shift = (np.arange(NY) * 0.2126).astype(int)[:, None]
    swath = (jj >= shift + 25) & (jj < shift + NX * 4 // 5)
    return cover, shadow & ~cloud, np.clip(dem, 1, 3000).astype(np.int16), swath


def digital_numbers(rng, sc, desc, cos_sun):
    """The digital numbers of the bands of FORCE (``desc["orig_band"]``), from the TOA reflectance and the temperature."""
    lid, g = sc["lid"], group_of(sc["lid"])
    cover, shadow, dem, swath = ground(rng)
    top = 65535 if lid >= 8 else 255
    texture = 1 + 0.06 * smooth(rng, NY, NX, 9.0)
    refl = [b for b in BANDS[g] if not is_thermal(lid, b)]
    dn = np.zeros((desc["nb"], NY, NX), np.uint16)
    for k, (domain, orig) in enumerate(zip(desc["domains"], desc["orig_band"])):
        v = np.array(SPECTRA[domain])[cover]
        if domain == "TEMP":
            name = next(b for b in BANDS[g] if b in (orig, orig + "_VCID_1"))
            k1, k2 = THERMAL_K[g][name]
            lmax, lmin = RADIANCE[g][name]
            t = v - 0.0065 * (dem - 500.0) + rng.normal(0, 0.15, v.shape)
            d = (k1 / (np.exp(k2 / t) - 1) - lmin) * (top - 1) / (lmax - lmin) + 1
        else:
            rmul, radd = (float(x) for x in refl_coef(lid, orig, refl.index(orig)))
            r = v * texture * np.where(shadow, 0.35 if domain in ("NIR", "SWIR1", "SWIR2") else 0.8, 1.0)
            d = (r * cos_sun - radd) / rmul + rng.normal(0, 0.4 if lid < 8 else 20.0, v.shape)
        dn[k] = np.clip(np.rint(d), 1, top - 1)
    dn[:, 700:712, 900:920] = 0        # a hole in the swath
    dn[2, 1200:1206, 1000:1010] = top  # saturated in one band
    dn[:, ~swath] = 0
    return dn, dem


def write_tif(path, a, sc):
    t = from_origin(sc["ulx"] - 15, sc["uly"] + 15, 30, 30)
    with rasterio.open(path, "w", driver="GTiff", height=NY, width=NX, count=1, dtype=a.dtype, crs=EPSG, transform=t) as d:
        d.write(a, 1)


def lay_out(key, sc):
    """The scene directory and the DEM; returns them with the MTL bytes, the metadata of the core and the digital numbers."""
    from zeit import _core

    d = DATA / key / sc["prefix"]
    d.mkdir(parents=True, exist_ok=True)
    mtl = mtl_c2(sc).encode()
    desc = _core.l2scene.describe_landsat(mtl, _wsl(d), 1)
    dn, dem = digital_numbers(np.random.default_rng(sc["lid"]), sc, desc, 0.8)
    for k, f in enumerate(desc["fname"]):
        write_tif(d / Path(f).name, dn[k].astype(np.uint16 if sc["lid"] >= 8 else np.uint8), sc)
    write_tif(DATA / key / "dem.tif", dem, sc)
    # after the bands: GDAL takes the MTL for a part of the Landsat image and deletes it when it writes over a band file
    (d / f"{sc['prefix']}_MTL.txt").write_bytes(mtl)
    return d, DATA / key / "dem.tif", mtl, desc, dn, dem


def force_geo(band, desc, out):
    """FORCE's longitude, latitude and sun angles of the corners of the coarse grid (``sunproj.c``)."""
    ulx, uly, res, nx, ny = desc["geo_grid"]
    y, mo, dd, hh, mm, ss = desc["date"]
    sh(["wsl", "-e", "bash", "-lc", f"source ~/force-ref-work/env.sh; {SUNPROJ} {_wsl(band)} {y} {mo} {dd} {hh} {mm} {ss} "
        f"{nx} {ulx!r} {uly!r} {res!r} {_wsl(out)}"])
    raw, n = out.read_bytes(), nx * ny
    return (np.frombuffer(raw, np.float64, n, 0), np.frombuffer(raw, np.float64, n, 8 * n),
            np.frombuffer(raw, np.float32, n, 16 * n), np.frombuffer(raw, np.float32, n, 20 * n))


def to_geo(x, y):
    lon, lat = transform(EPSG, 4326, [x], [y])
    return lon[0], lat[0]


def run_force(key, d, dem, brdf, reuse):
    """``force-l2ps`` and ``l2ps_dump`` on the scene: the products and the intermediate results."""
    out = DATA / key / f"force_{'brdf' if brdf else 'nobrdf'}"
    dump = out / "dump.bin"
    if not (reuse and dump.exists()):
        real = HERE / "force_l2ps_real"
        log = sh(["wsl", "-e", "bash", "-lc", f"bash {_wsl(real / 'run_force.sh')} {_wsl(d)} {_wsl(dem)} {_wsl(out)} {'TRUE' if brdf else 'FALSE'}"])
        if "Success" not in log:
            raise RuntimeError(f"force-l2ps on {key}: {log}")
        print("  FORCE:", " ".join(s.strip() for s in log.splitlines() if "AOD" in s or "wall" in s or "Success" in s)[:300])
        sh(["wsl", "-e", "bash", "-lc", f"bash {_wsl(real / 'run_dump.sh')} {_wsl(d)} {_wsl(out)} {_wsl(dump)}"])
    ref = {}
    for p in out.glob("*/*.tif"):
        k = p.stem.split("_")[-1].lower()
        if k in ("boa", "qai", "dst", "hot", "aod", "vzn", "wvp"):
            ref[k] = read(p) if k == "boa" else read(p)[0]
    return ref, read_dump(dump)


class Count:
    def __init__(self):
        self.n = self.bad = 0

    def line(self, name, a, b, counts=True):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            raise RuntimeError(f"{name}: {a.shape} in FORCE, {b.shape} in Zeit")
        if a.dtype.kind == "f":
            ne = int((a.astype(np.float32).view(np.uint32) != b.astype(np.float32).view(np.uint32)).sum())
        else:
            ne = int((a != b).sum())
        mx = float(np.abs(a.astype(np.float64) - b).max()) if ne else 0.0
        if counts:
            self.n += a.size
            self.bad += ne
        print(f"  {name:34s} {a.size:10d} values, {ne:9d} differ, max |diff| {mx:g}{'  <--' if counts and ne else ''}")


def compare(ref, z, desc, count, counts):
    for k, dom in enumerate(z["boa_domain"]):
        count.line(f"BOA {dom}", ref["boa"][k], z["boa"].reshape(-1, NY, NX)[k], counts)
        if not counts:
            f, b = ref["boa"][k].astype(np.int64), z["boa"].reshape(-1, NY, NX)[k].astype(np.int64)
            ok = (f != -9999) & (b != -9999)
            e, lit = np.abs(f - b), z["top_ill"].reshape(NY, NX) >= 2000
            print(f"      mean |diff| {e[ok].mean():.3f}, above 10 in {(e[ok] > 10).mean() * 100:.4f}% of the pixels; "
                  f"max where the cosine of the incidence is 0.2 or more: {e[ok & lit].max()}")
    for k in ("aod", "wvp", "hot", "dst", "vzn"):
        count.line(k.upper(), ref[k], z[k].reshape(NY, NX), counts)
    q = z["qai"].reshape(NY, NX)
    count.line("QAI", ref["qai"], q, counts)
    if (ref["qai"] != q).any():
        for name, (s, m) in QAI_FIELDS.items():
            print(f"    {name:12s} {int((((ref['qai'] >> s) & m) != ((q >> s) & m)).sum())} differ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="L8,L9,L7,L5")
    ap.add_argument("--no-brdf", action="store_true", help="DO_BRDF = FALSE")
    ap.add_argument("--reuse", action="store_true", help="keep the runs of FORCE already in the work folder")
    ap.add_argument("--n-jobs", type=int, default=8)
    a = ap.parse_args()
    no_power_throttling()
    from zeit import _core

    print("zeit._core:", _core.__file__)
    for f in ("make_sunproj.sh", "make_l2ps_dump.sh"):
        sh(["wsl", "-e", "bash", "-lc", f"bash {_wsl(HERE / 'force_l2ps_real' / f)}"])
    count = Count()
    brdf = not a.no_brdf
    for key in a.scenes.split(","):
        sc = SCENES[key]
        d, dem_file, mtl, desc, dn, dem = lay_out(key, sc)
        print(f"\n===== {key}: {NX} x {NY}, {desc['nb']} bands, DO_BRDF {brdf} =====")
        ref, dmp = run_force(key, d, dem_file, brdf, a.reuse)
        lon, lat, zen, azi = force_geo(d / Path(desc["fname"][0]).name, desc, DATA / key / "sunproj.bin")
        flags = (np.asarray(dmp["qai_cloud"]) & FLAG_MASK).astype(np.int16)
        params = dict(domulti=True, doenv=True, doatmo=True, dotopo=True, dobrdf=brdf, doaod=True, odst=True, ovzn=True,
                      ohot=True, oaod=True, owvp=True, dem_nodata=-32767, buffer_nodata=False, impulse=True, n_jobs=a.n_jobs)
        args = (mtl, _wsl(d), 1, dn.ravel(), flags.ravel(), dem.astype(np.float32).ravel())
        # the coarse cells of FORCE's grid come first in each row of the square grid of corners
        gnx, gny, side = dmp["gnx"], dmp["gny"], desc["geo_grid"][3]
        cells = (np.arange(gny)[:, None] * side + np.arange(gnx)).ravel()
        seen = {}

        def look(toa, qai):
            seen["toa"] = toa.reshape(-1, NY, NX).copy()
            return toa, qai

        z = _core.l2scene.run_landsat(*args, lon.copy(), lat.copy(), to_geo, params, sun_zen=zen[cells], sun_azi=azi[cells],
                                      brdf=np.asarray(dmp["brdf"]).ravel().copy(), toa_hook=look)
        fl = [int(((flags >> s) & m > 0).sum()) for s, m in ((1, 3), (3, 1), (4, 1), (5, 1))]
        print(f"  cloud, shadow, snow, water pixels {fl}; AOD targets {list(z['n_targets'])}, AOD map {z['aodmap']}, core {z['ms'] / 1e3:.1f} s")
        print(" mode force (the inputs of FORCE): every value must be equal")
        for k, dom in enumerate(desc["domains"]):
            count.line(f"TOA {dom}", dmp["toa"][k], seen["toa"][k])
        count.line("QAI before the correction", dmp["qai_cloud"], z["qai_in"].reshape(NY, NX))
        for k in ("dem", "slope", "aspect", "ill", "sky"):
            count.line(f"topography: {k}", dmp[k], z[f"top_{k}"].reshape(NY, NX))
        count.line("view zenith (cells)", dmp["view_zen"], z["view_zen"])
        count.line("view azimuth (cells)", dmp["view_azi"], z["view_azi"])
        compare(ref, z, desc, count, True)

        ulx, uly, res, gx, gy = desc["geo_grid"]
        jj, ii = np.meshgrid(np.arange(gx), np.arange(gy))
        lon_z, lat_z = transform(EPSG, 4326, (ulx + jj.ravel() * res).tolist(), (uly - ii.ravel() * res).tolist())
        z = _core.l2scene.run_landsat(*args, np.array(lon_z), np.array(lat_z), to_geo, params)
        print(" mode zeit (its own sun, BRDF and projection): for information")
        compare(ref, z, desc, count, False)
    print(f"\n{count.n} values compared in mode force, {count.bad} differ")
    return 1 if count.bad else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as e:
        sys.exit(f"{e}\n{e.stdout}\n{e.stderr}")
