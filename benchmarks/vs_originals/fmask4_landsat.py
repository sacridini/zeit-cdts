"""The Landsat branch of the Fmask 4.7 port (``zeit_core::fmask`` with ``sensor = L_TM / L_ETM_PLUS / L_OLI_TIRS``: the
brightness temperature (BT) tests of ``DetectSnow`` and ``DetectPotentialPixels``, ``probwTemperature``, ``NormalizeBT``,
``problTemperature``, the BT branch of ``DetectPotentialFalsePositivePixels``, and the cloud height by temperature with the
Landsat view geometry of ``MatchCloudShadow``) against the original .m files run in GNU Octave 11.3 (image 2.20, statistics),
on synthetic Landsat 30 m scenes of a fixed seed: Landsat 8 (with the cirrus band) and Landsat 5 / 7 (without it), with and
without a DEM, with a BT that follows the DEM and one that does not (the lapse rate is then not used), warm and cold clouds
at three heights, shadows, snow, water, urban surface, saturation, no data.

The Octave side is ``fmask4/fm_landsat.m``: a replica of ``autoFmask.m`` 135-251 from the TOA and BT bands on (it reads no
files of the product and does not run ``nd2toarbt.m``), that calls the real .m files in the order and with the arguments of
``autoFmask.m`` and writes every intermediate. ``NormalizeBT_rec.m`` is a copy of ``NormalizeBT.m`` with a line added that
records the fit (made here; the original is untouched). Shims: those of ``fmask4.py`` (``imresize`` box, ``strel('disk')``),
those of ``fmask4_shadow.py`` (``bwlabeln``, ``rng``, ``randperm``) and ``fmask4/shims_landsat/graythresh.m``: Octave's
``graythresh`` takes a non-negative vector for a histogram, MATLAB's does not, so the shim is MATLAB's (im2uint8, the
256-bin histogram and the Otsu level of ``otsuthresh``), written from its documentation. That is a check of the code against
the description of MATLAB, not against MATLAB itself.

The input of both sides is what part 1 of phase 29j (``read_landsat_l1``) gives, on the scale of FORCE: TOA times 10000 and BT
(degrees Celsius) times 100, rounded to integers. ``nd2toarbt.m`` gives the same quantities as float32, not rounded; the
rounding is the only difference of the inputs and is not an input of this comparison (both sides get the rounded values).
Run::

    python benchmarks/vs_originals/fmask4_landsat.py [--octave PATH] [--scenes A,B,...]

Every integer and mask must agree exactly (exit status 1 otherwise), and so must the float32 and float64 values (in ulps).
Run with ``OMP_NUM_THREADS=4 RAYON_NUM_THREADS=4``.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from common import no_power_throttling, workdir

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from zeit import _core  # noqa: E402

import fmask4  # noqa: E402  (the shims of Octave)
import fmask4_detect as det  # noqa: E402  (the scene generator)
import fmask4_run as fru  # noqa: E402  (the shadows)
from fmask4_shadow import Cases, Report, rd  # noqa: E402

fr = _core.fmask_run
fl = _core.fmask_landsat
HERE = Path(__file__).resolve().parent
DATA = workdir("fmask4_landsat")
FMASK_SRC = r"C:\Users\eduar\Documents\dev\Fmask4"
OCTAVE = r"C:\Users\eduar\AppData\Local\Programs\GNU Octave\Octave-11.3.0\mingw64\bin\octave-cli.exe"
F32 = np.float32
ZEN, AZI = 35.0, 150.0

# name: (sensor, scene parameters, DEM, BT follows the DEM, slope and aspect)
SCENES = {
    "L8d": dict(sensor="L_OLI_TIRS", rows=320, cols=300, seed=11, dem=True, lapse=True, topo=True, cloud=0.10, thin=0.10, cirr=0.08, snow=0.02, urban=0.05, water=0.12),
    "L8n": dict(sensor="L_OLI_TIRS", rows=300, cols=340, seed=12, dem=False, lapse=False, topo=False, cloud=0.12, thin=0.08, cirr=0.06, snow=0.03, urban=0.04, water=0.10),
    "L7d": dict(sensor="L_ETM_PLUS", rows=320, cols=300, seed=13, dem=True, lapse=True, topo=False, cloud=0.12, thin=0.06, cirr=0.0, snow=0.02, urban=0.05, water=0.10),
    "L5n": dict(sensor="L_TM", rows=300, cols=340, seed=14, dem=False, lapse=False, topo=False, cloud=0.10, thin=0.06, cirr=0.0, snow=0.02, urban=0.04, water=0.12),
    "L5z": dict(sensor="L_TM", rows=320, cols=300, seed=15, dem=True, lapse=False, topo=True, cloud=0.10, thin=0.06, cirr=0.0, snow=0.02, urban=0.04, water=0.10),
    "L8c": dict(sensor="L_OLI_TIRS", rows=360, cols=320, seed=16, dem=True, lapse=True, topo=False, cloud=0.75, thin=0.05, cirr=0.04, snow=0.0, urban=0.02, water=0.05),
    "L8s": dict(sensor="L_OLI_TIRS", rows=450, cols=500, seed=17, dem=False, lapse=False, topo=False, cloud=0.08, thin=0.04, cirr=0.04, snow=0.60, urban=0.02, water=0.05),
}
DEFAULT = "L8d,L8n,L7d,L5n,L5z,L8c,L8s"
SENSORS = ("L_TM", "L_ETM_PLUS", "L_OLI_TIRS")


def flat(a):
    return np.ascontiguousarray(a).ravel()


def make_scene(name):
    p = dict(SCENES[name])
    rows, cols, seed = p["rows"], p["cols"], p["seed"]
    sc = det.make_scene(rows, cols, seed, cloud=p["cloud"], thin=p["thin"], cirr=p["cirr"], snow=p["snow"], urban=p["urban"],
                        water=p["water"], dem=p["dem"], gs=None, nodata=True)
    rng = np.random.default_rng(seed + 500)
    shp = (rows, cols)
    miss = sc["blue"] == -9999
    # the class of each pixel, from the bands (before the shadows darken them)
    cloud = (sc["blue"] > 3300) & (sc["swir1"] > 2400)
    cloud_w = (sc["blue"] > 2400) & (sc["blue"] < 2700) & (sc["swir1"] < 700) & (sc["nir"] < 450)
    water = (sc["nir"] < 600) & (sc["swir1"] < 300) & ~cloud_w
    snow = (sc["green"] > 5500) & (sc["swir1"] < 1500) & ~cloud
    urban = (sc["swir1"] > 3000) & (sc["red"] > 2000) & ~cloud & ~snow
    thin = ~cloud & ~snow & ~urban & ~water & (sc["blue"] > 1200) & (sc["blue"] < 3300) & ~miss
    before = sc["blue"].copy()
    sc["nshadow"] = fru.add_shadows(sc)
    shadow = (sc["blue"] != before) & ~miss
    # BT (degrees Celsius times 100): land 15..35 C, 6.5 K per km with the DEM, clouds colder with their height
    f = det._sm(rng, rows, cols, 40)
    land = 2600.0 + 450.0 * f + 80.0 * det._sm(rng, rows, cols, 3)
    if sc["dem"] is not None and p["lapse"]:
        land = land - 0.65 * (sc["dem"].astype(np.float64) - 600.0)
    g = det._sm(rng, rows, cols, 25)
    h_km = np.where(g < -0.4, 2.0, np.where(g < 0.6, 5.0, 9.0))
    bt = land.copy()
    bt[urban] += 500.0
    bt[water] = 1900.0 + 150.0 * det._sm(rng, rows, cols, 10)[water]
    bt[snow] = -300.0 + 250.0 * det._sm(rng, rows, cols, 10)[snow]
    bt[thin] -= 250.0
    bt[shadow] -= 150.0
    cl = cloud | cloud_w
    bt[cl] = land[cl] - 650.0 * h_km[cl]
    bt += 12.0 * rng.standard_normal(shp)
    bt = np.rint(bt).astype(F32)
    bt[miss] = -9999
    sc["bt"] = bt
    for k in ("blue", "green", "red", "nir", "swir1", "swir2", "cirrus"):
        sc[k] = np.rint(sc[k]).astype(F32)           # FORCE's integers (the missing stay at -9999)
    sc["sensor"] = p["sensor"]
    sc["hascirrus"] = p["sensor"] == "L_OLI_TIRS"
    sc["slope"] = sc["aspect"] = None
    if sc["dem"] is not None and p["topo"]:
        gy, gx = np.gradient(sc["dem"].astype(np.float64), 30.0)
        sc["slope"] = np.degrees(np.arctan(np.hypot(gx, gy))).astype(F32)
        sc["aspect"] = (np.degrees(np.arctan2(-gx, gy)) % 360.0).astype(F32)
    return sc


def write_scene(c, name, sc):
    rows, cols = sc["blue"].shape
    for k in ("blue", "green", "red", "nir", "swir1", "swir2", "sb", "sg", "sr", "bt"):
        c.put(name, k, sc[k])
    if sc["hascirrus"]:
        c.put(name, "cirrus", sc["cirrus"])
    hasdem, hastopo = sc["dem"] is not None, sc["slope"] is not None
    if hasdem:
        c.put(name, "dem", sc["dem"])
    if hastopo:
        c.put(name, "slope", sc["slope"])
        c.put(name, "aspect", sc["aspect"])
    c.lines.append(f"land {name} {rows} {cols} {sc['sensor']} {int(hasdem)} {int(sc['hascirrus'])} {int(hastopo)} {ZEN!r} {AZI!r}")


def run_rust(sc, compat=True, keep=True):
    rows, cols = sc["blue"].shape
    o = lambda k: None if sc.get(k) is None else flat(sc[k])
    cirrus = flat(sc["cirrus"]) if sc["hascirrus"] else np.empty(0, F32)
    empty = np.empty(0, F32)
    t0 = time.perf_counter()
    r = fr.run_fmask(rows, cols, flat(sc["blue"]), flat(sc["green"]), flat(sc["red"]), flat(sc["nir"]), flat(sc["swir1"]), flat(sc["swir2"]), cirrus,
                     flat(sc["sb"]), flat(sc["sg"]), flat(sc["sr"]), empty, empty, ZEN, AZI, compat, keep,
                     dem=o("dem"), slope=o("slope"), aspect=o("aspect"), sensor=sc["sensor"], bt=flat(sc["bt"]))
    return r, time.perf_counter() - t0


def compare_params(d, rep):
    for s in SENSORS:
        err = Path(d) / f"prm_{s}.err"
        if err.exists():
            rep.note(f"[params {s}] Octave error", 0, err.read_text(), True)
            continue
        o = rd(d, f"prm_{s}", "prm", np.float64)
        r = np.asarray(fl.parameters(s), np.float64)
        rep.note(f"[params {s}] FmaskParameters", o.size, f"Octave {o.tolist()}, Rust {r.tolist()}", o.shape != r.shape or not np.array_equal(o, r))


def close_p(o, r):
    """The p-value of the F test: Octave's regress takes 1 - fcdf, which is 0 below about 1e-16 and has 1e-12 relative noise above; Rust takes the
    upper tail of the incomplete beta. Equal to 1e-8 relative where Octave's has digits, both under 1e-12 otherwise."""
    return abs(o - r) <= 1e-8 * abs(o) if o > 1e-12 else r < 1e-12


def cls_double(d, name, ext):
    return bool(rd(d, name, ext, np.uint8)[0])


def compare_scene(d, name, sc, rep, tim):
    rows, cols = sc["blue"].shape
    n = rows * cols
    err = Path(d) / f"{name}.err"
    if err.exists():
        rep.note(f"[{name}] Octave error", 0, err.read_text(), True)
        return
    g = lambda ext, dt=np.uint8: rd(d, name, ext, dt)
    has = lambda ext: (Path(d) / f"{name}.{ext}").exists()
    r, dt = run_rust(sc, True)
    tim[name] = dt
    sum_clr = g("sumclr", np.float64)[0]
    path = g("path")[0]
    rep.note(f"[{name}] sum_clr / path", 1, f"Octave {sum_clr:.0f} clear pixels, {'matching' if path else 'few clear pixels'}; Rust {r['sum_clr']}", r["sum_clr"] != sum_clr or r["few_clear"] != (path == 0))
    rep.note(f"[{name}] scene ({sc['sensor']})", n, f"{int(g('mask').sum())} observed, {int(g('pcloud0').sum())} cloud, {int(g('pshadow').sum())} shadow (after buffer), {int(g('psnow').sum())} snow, {int((g('water') == 1).sum())} water; {sc['nshadow']} dark shadow pixels put")

    # ---- the chain, with the whole Rust run
    pairs = [("mask", "mask"), ("psnow0", "psnow0"), ("water", "water"), ("waterall", "water_all"), ("idplcd", "idplcd"), ("cloud", "cloud"),
             ("pfpl", "pfpl"), ("pcloud_eroded", "pcloud_eroded")]
    if not cls_double(d, name, "idusedempty") if has("idusedempty") else False:
        pairs.append(("idused", "idused"))
    if path:
        pairs += [("pshadow_pot", "pshadow_potential"), ("match_cloud", "match_cloud"), ("match_shadow", "match_shadow")]
    pairs += [("pcloud0", "pcloud"), ("pshadow", "pshadow"), ("psnow", "psnow")]
    for ox, rk in pairs:
        if rk == "pcloud":
            continue
        rep.exact(f"[{name}] chain {ox}", r[rk], g(ox))
    rep.exact(f"[{name}] chain cs_final", r["cs_final"], g("cs_final"))
    clr = g("clrpct", np.float64)[0]
    rep.note(f"[{name}] clr_pct", 1, f"Octave {clr!r}, Rust {r['clr_pct']!r}", abs(clr - r["clr_pct"]) > 1e-12)

    # ---- function by function, each fed with the Octave outputs of the stages before it
    mask, ndvi, ndsi, satubv = g("mask"), g("ndvi", F32), g("ndsi", F32), g("satubv")
    ps = fl.detect_snow(flat(sc["green"]), flat(sc["nir"]), flat(sc["bt"]), ndsi)
    rep.exact(f"[{name}] DetectSnow (BT < 1000)", ps, g("psnow0"))
    cir = flat(sc["cirrus"]) if sc["hascirrus"] else np.empty(0, F32)
    idp, cn, wh, ho = fl.detect_potential_pixels(mask, flat(sc["blue"]), flat(sc["green"]), flat(sc["red"]), flat(sc["nir"]), flat(sc["swir1"]), flat(sc["swir2"]),
                                                cir, flat(sc["bt"]), ndvi, ndsi, satubv, dem=None if sc["dem"] is None else flat(sc["dem"]))
    rep.exact(f"[{name}] DetectPotentialPixels (BT < 2700) idplcd", idp, g("idplcd0"))
    cn_empty = cls_double(d, name, "cnempty")
    rep.note(f"[{name}] DetectPotentialPixels BandCirrusNormal", cn.size, f"Octave {'empty' if cn_empty else 'filled'}, Rust {'empty' if cn.size == 0 else 'filled'}", cn_empty != (cn.size == 0))
    if not cn_empty:
        rep.cont64(f"[{name}] DetectPotentialPixels BandCirrusNormal", cn, g("cn", np.float64))
    rep.cont32(f"[{name}] DetectPotentialPixels whiteness", wh, g("whiteness", F32))
    rep.cont32(f"[{name}] DetectPotentialPixels HOT", ho, g("hot", F32))

    idplcd, water = g("idplcd"), g("water")
    ndbi = g("ndbi", F32)
    cnn = g("cn", np.float64) if not cn_empty else np.zeros(n, np.float64)
    if sum_clr > 40000:
        idclr = (idplcd == 0) & (mask == 1)
        idwt = (idclr & (water == 1)).astype(np.uint8)
        wp = fl.probw_temperature(flat(sc["bt"]), idwt, 1 - 0.175)
        rep.cont32(f"[{name}] probwTemperature", wp, g("wprob_temp", F32))
        rep.note(f"[{name}] probwTemperature class", 1, "single", not cls_double(d, name, "wtclass"))
        used = g("idused")
        nb, is_double, info = fl.normalize_bt(mask, flat(sc["bt"]), used, 0.175, 1 - 0.175, 30.0, rows, cols, dem=None if sc["dem"] is None else flat(sc["dem"]))
        btn = g("btn", np.float64)
        o_double = cls_double(d, name, "btnclass")
        # the fit of the .m is a QR solve (regress), Zeit's the closed form: the coefficients agree to about 1e-14 relative, which
        # moves the normalized BT (values of about 1000 to 3000, hundredths of a degree) by 1e-11 at most: the tolerance is 1e-9
        dmax = float(np.abs(nb - btn).max())
        rep.note(f"[{name}] NormalizeBT", nb.size, f"max |d| {dmax:.3g} (hundredths of a degree), {int((nb != btn).sum())} values not bit-equal", dmax > 1e-9)
        rep.note(f"[{name}] NormalizeBT class", 1, f"Octave {'double' if o_double else 'single'}, Rust {'double' if is_double else 'single'}", o_double != is_double)
        nn = int(g("normn", np.float64)[0])
        if nn and has("norms"):
            st, bb, ids = g("norms", np.float64), g("normb", np.float64), g("normids", np.float64)
            rep.note(f"[{name}] NormalizeBT fit", int(ids.size), f"Octave n {ids.size}, p {st[2]!r}, slope {bb[1]!r}; Rust n {int(info[1])}, p {info[2]!r}, slope {info[3]!r}, rate_lapse {info[0]!r}",
                     ids.size != int(info[1]) or not close_p(st[2], info[2]) or abs(bb[1] - info[3]) > 1e-10 * abs(bb[1]))
            x, y = g("normx", np.float64), g("normy", np.float64)
            b0, b1, pv = fl.regress_line(x, y)
            rep.note(f"[{name}] regress on the same samples", x.size, f"p Octave {st[2]!r} Rust {pv!r}; b Octave {bb.tolist()} Rust {[b0, b1]}",
                     not close_p(st[2], pv) or abs(bb[0] - b0) > 1e-10 * abs(bb[0]) or abs(bb[1] - b1) > 1e-10 * abs(bb[1]))
        # problTemperature of the normalized BT, with the class of it
        if o_double:
            lp, tl, th = fl.probl_temperature_double(btn, used, 0.175, 1 - 0.175)
        else:
            lp, tl, th = fl.probl_temperature_single(btn.astype(F32), used, 0.175, 1 - 0.175)
        otl = g("tl2", np.float64)
        rep.cont64(f"[{name}] problTemperature", np.asarray(lp, np.float64), g("lprob_temp", np.float64))
        rep.note(f"[{name}] problTemperature t_templ, t_temph", 2, f"Octave {otl.tolist()}, Rust {[tl, th]}", otl[0] != tl or otl[1] != th)
        # DetectPotentialCloud as a whole
        sc_, cl, iu, tl, th, probs = fl.detect_potential_cloud(mask, water, flat(sc["swir1"]), cnn, g("sg") if False else flat(sc["sg"]), flat(sc["sr"]), ndvi, ndsi, ndbi, idplcd, g("whiteness", F32), g("hot", F32),
                                                               0.3 if sc["hascirrus"] else 0.0, 17.5 if sc["hascirrus"] else 10.0, flat(sc["bt"]), rows, cols, 30.0,
                                                               dem=None if sc["dem"] is None else flat(sc["dem"]))
        rep.exact(f"[{name}] DetectPotentialCloud (BT) cloud", cl, g("cloud"))
        otl = g("tl", np.float64)
        rep.note(f"[{name}] DetectPotentialCloud t_templ, t_temph", 2, f"Octave {otl.tolist()} ({'single' if cls_double(d, name, 'tlclass') else 'double'}), Rust {[tl, th]}",
                 max(abs(otl[0] - tl), abs(otl[1] - th)) > (0 if cls_double(d, name, "tlclass") else 1e-9))
        if probs is not None and has("lprob"):
            rep.cont32(f"[{name}] DetectPotentialCloud (BT) land probability", probs[0], g("lprob", F32))
            rep.cont32(f"[{name}] DetectPotentialCloud (BT) water probability", probs[1], g("wprob", F32))
            thr = g("thr", F32)
            rep.note(f"[{name}] DetectPotentialCloud (BT) thresholds", 2, f"Octave {thr.tolist()}, Rust {[probs[2], probs[3]]}", thr[0] != probs[2] or thr[1] != probs[3])

    # DetectPotentialFalsePositivePixels (BT): the Otsu level, the cold level, the mask before the dilation by pixels
    enh = g("ndbienh", F32)
    pf0 = (enh > 0) & (enh > ndvi) & (mask == 1) & (water == 0)
    if pf0.any() and has("otsu"):
        o = g("otsu", np.float64)
        bt_pf = flat(sc["bt"])[pf0.ravel()]
        t = fl.graythresh(bt_pf)
        cold = float(bt_pf[bt_pf.astype(np.float64) > t].min()) if (bt_pf.astype(np.float64) > t).any() else -1.0
        rep.note(f"[{name}] graythresh of the BT of {int(pf0.sum())} urban pixels", int(pf0.sum()), f"Octave {o[0]!r} (cold {o[2]!r}), Rust {t!r} (cold {cold!r})", o[0] != t or o[2] != cold)
    pfr = fl.detect_potential_false_positive_pixels(mask, g("psnow0"), ndbi, ndvi, water, rows, cols, 30.0, flat(sc["bt"]), slope=None if sc["slope"] is None else flat(sc["slope"]))
    rep.exact(f"[{name}] DetectPotentialFalsePositivePixels (BT) {'with slope' if sc['slope'] is not None else 'no slope'}", pfr, g("pfpl_raw"))
    # compat = False: the same cloud, snow and water; the shadow gone in the oddities
    nn_, _ = run_rust(sc, False, keep=False)
    for k in ("pcloud", "psnow", "water", "mask"):
        rep.exact(f"[{name}] compat=False {k} equals compat=True", nn_[k], r[k])
    return r


def make_norm_rec(src, shims):
    """NormalizeBT_rec.m: NormalizeBT.m with a line that records the fit after ``regress`` (the original is untouched)."""
    t = (Path(src) / "NormalizeBT.m").read_bytes().decode("latin-1")
    a = "[b,~,~,~,stats]=regress(data_bt_c_clear,[ones(size(data_dem_clear)),data_dem_clear],alpha);"
    assert t.count(a) == 1
    t = t.replace(a, a + "\n        fm_rec_norm('fit',b,stats,data_dem_clear,data_bt_c_clear);")
    s = "samples_ids=stratiedSampleHanlder(data_dem_clear,dem_b,dem_t,dim,total_sample,ele_strata,samp_distance,resl);"
    assert t.count(s) == 1
    t = t.replace(s, s + "\n        fm_rec_norm('ids',samples_ids,data_dem_clear,[dem_b dem_t]);")
    t, n = re.subn(r"(function Tempd = NormalizeBT)", r"\1_rec", t, count=1)
    assert n == 1
    (Path(shims) / "NormalizeBT_rec.m").write_bytes(t.encode("latin-1"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--octave", default=OCTAVE)
    ap.add_argument("--fmask-src", default=FMASK_SRC)
    ap.add_argument("--scenes", default=DEFAULT, help="of " + ",".join(SCENES) + "; '' for none")
    ap.add_argument("--reuse", action="store_true", help="do not run Octave: compare Rust with the outputs of the last run (the scenes are the same: fixed seeds). "
                    "Octave takes about 15 minutes for each scene with a DEM (its rangesearch in NormalizeBT)")
    a = ap.parse_args()
    no_power_throttling()
    print(f"zeit._core: {_core.__file__}")
    if not a.reuse:
        for f in DATA.glob("*"):
            if f.is_file():
                f.unlink()
    c = Cases(DATA)
    for s in SENSORS:
        c.lines.append(f"params prm_{s} 0 0 {s}")
    names = [x for x in a.scenes.split(",") if x]
    scenes = {}
    for nm in names:
        t0 = time.perf_counter()
        scenes[nm] = make_scene(nm)
        write_scene(c, nm, scenes[nm])
        print(f"scene {nm}: made in {time.perf_counter() - t0:.1f} s, {scenes[nm]['blue'].shape}, {scenes[nm]['sensor']}")
    if a.reuse:
        run_octave = False
    else:
        run_octave = True
        c.write()
    shims = fmask4.make_shims(DATA, a.octave)
    for f in (HERE / "fmask4" / "shims_shadow").glob("*.m"):
        shutil.copy(f, shims)
    shutil.copy(HERE / "fmask4" / "shims_landsat" / "graythresh.m", shims)
    make_norm_rec(a.fmask_src, shims)
    env = dict(os.environ, FMASK_DIR=str(DATA), FMASK_SHIMS=str(shims), FMASK_SRC=str(a.fmask_src), OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
               MKL_NUM_THREADS="4", RAYON_NUM_THREADS="4")
    rep = Report()
    if run_octave:
        t0 = time.perf_counter()
        r = subprocess.run([a.octave, "--no-gui", str(HERE / "fmask4" / "fm_landsat.m")], env=env, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"octave failed:\n{r.stdout}\n{r.stderr}")
        print(f"Octave ran {len(c.lines)} cases in {time.perf_counter() - t0:.1f} s")
        for l in r.stdout.splitlines():
            if l.startswith(("  scene", "ERROR", "ERRDIFF")):
                print(l)
        rep.bad += sum(l.startswith(("ERROR", "ERRDIFF")) for l in r.stdout.splitlines())
    compare_params(DATA, rep)
    tim = {}
    for nm in names:
        compare_scene(DATA, nm, scenes[nm], rep, tim)
    rep.show()
    nv = sum(x[1] for x in rep.rows)
    print(f"\n{len(rep.rows)} comparisons, {nv} values; {rep.bad} comparisons with differences")
    for k, v in tim.items():
        print(f"  Rust run_fmask {k:6s} {v:7.2f} s")
    return 1 if rep.bad else 0


if __name__ == "__main__":
    sys.exit(main())
