"""The cirrus of ``zeit.level2`` against FORCE 3.11.00's ``force-l2ps`` on a real Sentinel-2 scene (``level2_cirrus.py`` has the
synthetic ones).

1. The rule alone: Zeit gets the flags of FORCE's own QAI with the cirrus taken out, puts its own in, and the no-data, cloud,
   shadow, snow and water bits are compared pixel by pixel.
2. The whole mask: Zeit's Fmask, without and with the cirrus, against FORCE's QAI: the agreement and the IoU of "cloud or
   shadow" (cirrus counted as cloud or not) over the pixels both observe.

The scene and the DEM are those of ``force_l2ps_real.py``; the GeoTIFF copy, in ``tif_force/`` of the data folder, is made by
``safe_to_tiff.py``. Both read the DEM already on the 10 m grid, so its warp is not part of the comparison.

    python benchmarks/vs_originals/level2_cirrus_real.py [--scene 2023] [--cirrus-buffer 0] [--reuse]

Exits 1 if any pixel of the first comparison differs.
"""
import argparse
import sys
import xml.etree.ElementTree  # noqa: F401  (before rasterio: DLL clash on Windows)

import numpy as np
import rasterio

from force_l2ps_real import DATA, DEM, FLAG_MASK, HERE, SCENES, _wsl, read, sh

from common import no_power_throttling


class Stop(Exception):
    """The flags are known: the correction does not have to run."""


def agreement(z, f):
    return 100 * float((z == f).mean()), float((z & f).sum() / max(1, (z | f).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", choices=sorted(SCENES), default="2023")
    ap.add_argument("--cirrus-buffer", type=int, default=0)
    ap.add_argument("--reuse", action="store_true", help="keep the run of FORCE already in the data folder")
    a = ap.parse_args()
    no_power_throttling()
    from zeit import _core, _level2

    s = _level2.Safe(DATA / "tif_force" / (SCENES[a.scene] + ".SAFE"))
    desc = s.describe()
    dem = _level2.dem_on_grid(DEM, s)
    dem_file = DATA / f"cirrus_dem_{a.scene}.tif"
    if not dem_file.exists():
        with rasterio.open(next(s.granule.glob("IMG_DATA/*_B02.jp2"))) as d:
            prof = dict(driver="GTiff", height=d.height, width=d.width, count=1, dtype="float32", crs=d.crs,
                        transform=d.transform, nodata=-32767, compress="deflate", tiled=True)
        with rasterio.open(dem_file, "w", **prof) as o:
            o.write(dem, 1)
    out = DATA / f"force_cirrus_{a.scene}_{a.cirrus_buffer}"
    if not (a.reuse and list(out.glob("*/*_QAI.tif"))):
        log = sh(["wsl", "-e", "bash", "-lc", f"bash {_wsl(HERE / 'force_l2ps_real' / 'run_force.sh')} {_wsl(s.granule)} "
                  f"{_wsl(dem_file)} {_wsl(out)} FALSE NONE 8 300 {a.cirrus_buffer}"])
        if "Success" not in log:
            raise RuntimeError(f"force-l2ps: {log}")
    force = read(next(out.glob("*/*_QAI.tif")))[0].astype(np.int16)
    dn = _level2.read_bands(s, desc, n_jobs=8)
    if force.shape != dn.shape[1:]:
        raise RuntimeError(f"FORCE's QAI is {force.shape}, the scene {dn.shape[1:]}")
    lon, lat = _level2.geo_tables(s, desc)

    def with_cirrus(flags):
        seen = {}

        def hook(toa, qai):
            seen["qai"] = qai.reshape(force.shape).copy()
            raise Stop

        params = dict(domulti=True, doenv=True, doatmo=True, dotopo=True, dobrdf=False, doaod=True, odst=False, ovzn=False,
                      ohot=False, oaod=False, owvp=False, dem_nodata=-32767, buffer_nodata=False, n_jobs=8,
                      cirrus_buffer=float(a.cirrus_buffer))
        try:
            _core.l2scene.run(s.product.read_bytes(), s.tile.read_bytes(), s.granule.name, dn.ravel(), flags.ravel(), dem.ravel(),
                              np.ascontiguousarray(lon, np.float64), np.ascontiguousarray(lat, np.float64), params, toa_hook=hook)
        except Stop:
            pass
        except Exception:
            if not seen:
                raise
        return seen["qai"]

    state = (force >> 1) & 3
    flags = (force & FLAG_MASK).astype(np.int16)
    flags[state == 3] &= ~np.int16(6)
    z = with_cirrus(flags)
    on = (force & 1) == 0
    count = np.bincount(state[on], minlength=4)
    zstate = (z >> 1) & 3
    differ = int(((z & 63) != (force & 63)).sum())
    print(f"observed {on.sum()}; elevation {dem[on].min():.0f} to {dem[on].max():.0f} m")
    print(f"FORCE clear {count[0]}, cloud buffer {count[1]}, cloud {count[2]}, cirrus {count[3]}")
    print(f"1. rule on FORCE's flags: Zeit cirrus {int((zstate == 3).sum())}; cirrus state differs in "
          f"{int(((zstate == 3) != (state == 3)).sum())}, any of the flag bits in {differ}", flush=True)

    own, _ = _level2.fmask_flags(s, desc, dn, dem=DEM, n_jobs=8)
    own_cirrus = with_cirrus(own.astype(np.int16))
    print("2. Zeit's Fmask against FORCE (percent of pixels equal, IoU)")
    for name, q in (("without cirrus", own), ("with cirrus", own_cirrus)):
        zs = (q >> 1) & 3
        for what, zc, fc in (("cloud or shadow, cirrus included", zs > 0, state > 0),
                             ("cloud or shadow, cirrus left out", (zs == 1) | (zs == 2), (state == 1) | (state == 2))):
            pct, iou = agreement((zc | ((q & 8) > 0))[on], (fc | ((force & 8) > 0))[on])
            print(f"   {name:14s} {what}: {pct:.2f} %, IoU {iou:.3f}")
    pct, iou = agreement(((own_cirrus >> 1) & 3)[on] == 3, state[on] == 3)
    print(f"   cirrus state alone: {pct:.2f} %, IoU {iou:.3f}")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
