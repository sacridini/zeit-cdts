"""The Landsat Level 1 steps of zeit-core (``zeit_core::landsat_l1``, a port of FORCE 3.11.00's ``parse_metadata_landsat`` /
``parse_metadata_band`` / ``check_metadata`` of ``meta-ll.c`` and of the Landsat branches of ``bounds_level1``,
``impulse_noise_level1`` and ``convert_level1`` of ``read-ll.c``) against FORCE's own functions, on synthetic Landsat
scenes (an MTL file and the digital numbers of each).

The C side is ``force_l1/main_landsat.c`` (``make_harness.sh``, WSL), a second harness next to the Sentinel-2 one of
``force_l1.py``, compiled against FORCE's headers and linked with the object files FORCE's ``make`` built for
``force-l2ps``, so that ``parse_metadata`` (the real one: it finds the ``*MTL.txt`` of the scene directory this script lays
out, reads it, and opens the first band file, a small GeoTIFF in EPSG:32623 under the USGS name, for the projection),
``bounds_level1`` (with ``impulse_noise_level1``), ``sun_target_view`` (the cosine of the sun zenith ``cZEN`` of the coarse
grid, and the low sun flag) and ``convert_level1`` run as the L2PS runs them. ``read_level1`` (the reading of the band
rasters) is not run: the digital numbers are given, in a brick of the size the MTL says. Zeit's side is
``zeit._core.landsat_l1.run`` (the clone's, checked below), on the same MTL bytes and digital numbers, run twice: without
``cos_zen`` (the QAI after the bounds) and with ``cos_zen`` = FORCE's ``cZEN`` (so that ``convert_level1`` is compared on its
own; the sun geometry of Landsat is compared in ``force_l2.py``).

Scenes (the MTL files are written here, with the layout of the USGS files: the groups, the duplicated tags, ``END_GROUP``):
Collection 2 Landsat 8 and 9 (OLI/TIRS, 16 bit, cirrus and thermal bands), Landsat 7 (ETM+, 8 bit, ``B6_VCID_1``), 5 and 4
(TM; Landsat 4 without ``K1``/``K2``, so their default constants), Collection 1 style files (the old tag names
``BAND1_FILE_NAME``, ``LMAX_BAND1``, ``QCALMAX_BAND1``, ``END_GROUP = L1_METADATA_FILE``; Landsat 5 without ``K1``/``K2``,
Landsat 7 with the ``BAND61`` names), the tiers (a T2 scene with the maximum tier 1, which FORCE refuses with ``exit(1)``
and Zeit with an error, and with 2; an RT scene; a ``L1GT`` file), a scene of the north in December (low sun: the
reflectance of the saturated pixels overflows the ``short``), and a scene with a thermal band of zeros (both refuse). Each
runs with and without the buffer of the no-data and with and without the impulse noise detection (which only the 8 bit
sensors do). The digital numbers are synthetic: a Landsat swath (a tilted parallelogram of valid pixels in a frame of
0s), smooth in space with noise, with holes, blocks that are 0 in one band, in the thermal band or in the cirrus band only
(which is not no-data), saturated blobs (also in the thermal band), impulse noise spikes in the blue, green and red
bands, a region of random values, and low values that make the reflectance negative.
Zeit fixes four bugs of FORCE's C instead of reproducing them, so the two are not equal everywhere; every difference is
turned into an EXPECTED, explained one, and anything else fails:

* metadata: ``tier`` differs only where the MTL is Collection 2 with ``COLLECTION_CATEGORY`` T1 (FORCE leaves -32768, Zeit
  says 1). A scene without ``RADIANCE_MINIMUM`` of one band is accepted by FORCE (``check_metadata`` tests ``lmax`` twice
  and never ``lmin``) and refused by Zeit ("Lmin"): expected.
* QAI after the bounds: differences only in the 8 bit runs with the impulse noise detection (FORCE updates the second
  largest standard deviation only when a new maximum is found, Zeit takes the true second largest). Both rules are
  replicated here in Python on the same input (the QAI before the scan, the blue, green and red DN; the scan is sequential
  because the QAI changes during it): the rule of the C must reproduce FORCE's QAI exactly and the fixed rule Zeit's, and
  the number of pixels each flags and how many differ are printed.
* final QAI and TOA: the remaining differences must follow from (a) the pixels whose off flag differs after the bounds
  (nodata in every band on the side that is off) and (b) the clamp: FORCE's ``(short)(tmp * 10000)`` wraps where the
  reflectance times 10000 exceeds the ``short`` (recomputed here in float32 from the DN, the MTL constants and FORCE's
  ``cZEN``: the value of FORCE must be the wrapped one), Zeit says 32767 as FORCE does for the temperature.

    python benchmarks/vs_originals/force_l1_landsat.py [--skip-build]

Prints, per scene and field, the number of values compared, how many are equal bit for bit, the expected differences by
class and the unexplained ones (must be 0); exits with 1 if any is not 0.
"""
import argparse
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))  # the clone's zeit, not an installed one

from common import no_power_throttling, workdir  # noqa: E402
from force_atmo import _wsl  # noqa: E402
from force_l1 import tiny_geotiff  # noqa: E402

DATA = workdir("force_l1_landsat")
EXE = "$HOME/force-ref-work/l1/l1_landsat_harness"
TOA_SCALE = 10000.0
LOWSUN = 1 << 10  # the low sun flag of the QAI (qai.rs, BIT_SUN): sun_target_view sets it, Zeit's run does not call it

# the original band names of the files, in the order of the MTL file, and which are the thermal ones
BANDS = {
    8: ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11"],
    7: ["1", "2", "3", "4", "5", "6_VCID_1", "6_VCID_2", "7", "8"],
    5: ["1", "2", "3", "4", "5", "6", "7"],
}
# radiance maximum and minimum, quantized maximum of each band (the values of real files, rounded)
RADIANCE = {
    8: {"1": (755.82, -62.41), "2": (773.9, -63.9), "3": (713.2, -58.9), "4": (601.4, -49.7), "5": (368.1, -30.4),
        "6": (91.5, -7.56), "7": (30.8, -2.54), "8": (677.6, -55.96), "9": (143.2, -11.8), "10": (22.0018, 0.10033),
        "11": (22.0018, 0.10033)},
    7: {"1": (191.6, -6.2), "2": (196.5, -6.4), "3": (152.9, -5.0), "4": (241.1, -5.1), "5": (31.06, -1.0),
        "6_VCID_1": (17.04, 0.0), "6_VCID_2": (12.65, 3.2), "7": (10.8, -0.35), "8": (243.1, -4.7)},
    5: {"1": (193.0, -1.52), "2": (365.0, -2.84), "3": (264.0, -1.17), "4": (221.0, -1.51), "5": (30.2, -0.37),
        "6": (15.303, 1.2378), "7": (16.5, -0.15)},
}
THERMAL_K = {  # K1, K2 of the thermal band
    8: {"10": (774.8853, 1321.0789), "11": (480.8883, 1201.1442)},
    7: {"6_VCID_1": (666.09, 1282.71), "6_VCID_2": (666.09, 1282.71)},
    5: {"6": (607.76, 1260.56)},
    4: {"6": (671.62, 1284.30)},
}


def is_thermal(lid, b):
    return b in ("10", "11") if lid >= 8 else b.startswith("6")


def nb_of(lid):
    return 9 if lid >= 8 else 7


def group_of(lid):
    return 8 if lid >= 8 else (7 if lid == 7 else 5)


def refl_coef(lid, b, n):
    """REFLECTANCE_MULT / ADD of a reflective band (OLI: 2e-5 and -0.1, the real ones; TM and ETM+: made up)."""
    if lid >= 8:
        return "2.0000E-05", "-0.100000"
    return f"{1.2e-3 * (1 + 0.15 * n):.7f}", f"{-0.03 - 0.005 * n:.6f}"


def mtl_c2(sc):
    """A Collection 2 Level 1 MTL file: the layout of the USGS files, the file names listed in two groups."""
    lid, nx, ny = sc["lid"], sc["nx"], sc["ny"]
    g = group_of(lid)
    bs = BANDS[g]
    qmax = 65535 if lid >= 8 else 255
    prefix = sc["prefix"]
    s = "GROUP = LANDSAT_METADATA_FILE\n  GROUP = PRODUCT_CONTENTS\n"
    s += f"    ORIGIN = \"Image courtesy of the U.S. Geological Survey\"\n    LANDSAT_PRODUCT_ID = \"{prefix}\"\n"
    s += f"    PROCESSING_LEVEL = \"L1TP\"\n    COLLECTION_NUMBER = 02\n    COLLECTION_CATEGORY = \"{sc['category']}\"\n    OUTPUT_FORMAT = \"GEOTIFF\"\n"
    for b in bs:
        s += f"    FILE_NAME_BAND_{b} = \"{prefix}_B{b}.TIF\"\n"
    s += f"    FILE_NAME_ANGLE_COEFFICIENT = \"{prefix}_ANG.txt\"\n    FILE_NAME_MTL = \"{prefix}_MTL.txt\"\n  END_GROUP = PRODUCT_CONTENTS\n"
    sensor = "OLI_TIRS" if lid >= 8 else ("ETM" if lid == 7 else "TM")
    s += f"  GROUP = IMAGE_ATTRIBUTES\n    SPACECRAFT_ID = \"LANDSAT_{lid}\"\n    SENSOR_ID = \"{sensor}\"\n    WRS_TYPE = 2\n"
    s += f"    WRS_PATH = {sc['path']}\n    WRS_ROW = {sc['row']}\n    NADIR_OFFNADIR = \"NADIR\"\n    TARGET_WRS_PATH = {sc['path']}\n    TARGET_WRS_ROW = {sc['row']}\n"
    s += f"    DATE_ACQUIRED = {sc['date']}\n    SCENE_CENTER_TIME = \"{sc['time']}\"\n    CLOUD_COVER = 1.90\n    SUN_AZIMUTH = 112.3\n    SUN_ELEVATION = 51.7\n  END_GROUP = IMAGE_ATTRIBUTES\n"
    s += "  GROUP = PROJECTION_ATTRIBUTES\n    MAP_PROJECTION = \"UTM\"\n    DATUM = \"WGS84\"\n    ELLIPSOID = \"WGS84\"\n    UTM_ZONE = 23\n"
    s += "    GRID_CELL_SIZE_PANCHROMATIC = 15.00\n    GRID_CELL_SIZE_REFLECTIVE = 30.00\n    GRID_CELL_SIZE_THERMAL = 30.00\n"
    s += f"    REFLECTIVE_LINES = {ny}\n    REFLECTIVE_SAMPLES = {nx}\n    THERMAL_LINES = {ny}\n    THERMAL_SAMPLES = {nx}\n"
    s += f"    CORNER_UL_PROJECTION_X_PRODUCT = {sc['ulx']:.3f}\n    CORNER_UL_PROJECTION_Y_PRODUCT = {sc['uly']:.3f}\n    CORNER_UR_PROJECTION_X_PRODUCT = {sc['ulx'] + 30 * nx:.3f}\n  END_GROUP = PROJECTION_ATTRIBUTES\n"
    s += f"  GROUP = LEVEL1_PROCESSING_RECORD\n    PROCESSING_LEVEL = \"L1TP\"\n    COLLECTION_CATEGORY = \"{sc['category']}\"\n    OUTPUT_FORMAT = \"GEOTIFF\"\n"
    for b in bs:
        s += f"    FILE_NAME_BAND_{b} = \"{prefix}_B{b}.TIF\"\n"
    s += "    EPHEMERIS_TYPE = \"SPACECRAFT\"\n  END_GROUP = LEVEL1_PROCESSING_RECORD\n  GROUP = LEVEL1_MIN_MAX_RADIANCE\n"
    for b in bs:
        lmax, lmin = RADIANCE[g][b]
        s += f"    RADIANCE_MAXIMUM_BAND_{b} = {lmax:.5f}\n"
        if b != sc["drop_lmin"]:
            s += f"    RADIANCE_MINIMUM_BAND_{b} = {lmin:.5f}\n"
    s += "  END_GROUP = LEVEL1_MIN_MAX_RADIANCE\n  GROUP = LEVEL1_MIN_MAX_REFLECTANCE\n"
    for b in bs:
        if not is_thermal(lid, b):
            s += f"    REFLECTANCE_MAXIMUM_BAND_{b} = 1.210700\n    REFLECTANCE_MINIMUM_BAND_{b} = -0.099\n"
    s += "  END_GROUP = LEVEL1_MIN_MAX_REFLECTANCE\n  GROUP = LEVEL1_MIN_MAX_PIXEL_VALUE\n"
    for b in bs:
        s += f"    QUANTIZE_CAL_MAX_BAND_{b} = {qmax}\n    QUANTIZE_CAL_MIN_BAND_{b} = 1\n"
    s += "  END_GROUP = LEVEL1_MIN_MAX_PIXEL_VALUE\n  GROUP = LEVEL1_RADIOMETRIC_RESCALING\n"
    for b in bs:
        s += f"    RADIANCE_MULT_BAND_{b} = 1.2216E-02\n"
    for b in bs:
        s += f"    RADIANCE_ADD_BAND_{b} = -61.07758\n"
    refl = [b for b in bs if not is_thermal(lid, b)]
    for n, b in enumerate(refl):
        s += f"    REFLECTANCE_MULT_BAND_{b} = {refl_coef(lid, b, n)[0]}\n"
    for n, b in enumerate(refl):
        s += f"    REFLECTANCE_ADD_BAND_{b} = {refl_coef(lid, b, n)[1]}\n"
    s += "  END_GROUP = LEVEL1_RADIOMETRIC_RESCALING\n"
    if sc["k"]:
        s += "  GROUP = LEVEL1_THERMAL_CONSTANTS\n"
        for b in bs:
            if is_thermal(lid, b):
                k1, k2 = THERMAL_K[g][b]
                s += f"    K1_CONSTANT_BAND_{b} = {k1:.4f}\n    K2_CONSTANT_BAND_{b} = {k2:.4f}\n"
        s += "  END_GROUP = LEVEL1_THERMAL_CONSTANTS\n"
    s += "  GROUP = LEVEL1_PROJECTION_PARAMETERS\n    MAP_PROJECTION = \"UTM\"\n    DATUM = \"WGS84\"\n    UTM_ZONE = 23\n"
    s += "    GRID_CELL_SIZE_REFLECTIVE = 30.00\n  END_GROUP = LEVEL1_PROJECTION_PARAMETERS\nEND_GROUP = LANDSAT_METADATA_FILE\nEND\n"
    return s


def mtl_c1(sc):
    """A Collection 1 (or older) MTL file: the old tag names, which FORCE still reads, and ``END_GROUP = L1_METADATA_FILE``."""
    lid, nx, ny = sc["lid"], sc["nx"], sc["ny"]
    g = group_of(lid)
    bs = [b for b in BANDS[g] if b not in ("6_VCID_2", "8")] if g == 7 else BANDS[g]
    old = {b: (b.replace("_VCID_", "") if g == 7 else b) for b in bs}  # 6_VCID_1 -> 61
    prefix = sc["prefix"]
    s = "GROUP = L1_METADATA_FILE\n  GROUP = METADATA_FILE_INFO\n    ORIGIN = \"Image courtesy of the U.S. Geological Survey\"\n"
    s += f"    LANDSAT_SCENE_ID = \"{prefix}\"\n    FILE_DATE = 2016-11-22T09:11:42Z\n  END_GROUP = METADATA_FILE_INFO\n"
    s += f"  GROUP = PRODUCT_METADATA\n    {sc['typetag']} = \"{sc['type']}\"\n    SPACECRAFT_ID = \"LANDSAT_{lid}\"\n    SENSOR_ID = \"{'ETM' if lid == 7 else 'TM'}\"\n"
    s += f"    WRS_PATH = {sc['path']}\n    STARTING_ROW = {sc['row']}\n    ENDING_ROW = {sc['row']}\n"
    s += f"    ACQUISITION_DATE = {sc['date']}\n    SCENE_CENTER_SCAN_TIME = \"{sc['time']}\"\n"
    s += f"    PRODUCT_UL_CORNER_MAPX = {sc['ulx']:.3f}\n    PRODUCT_UL_CORNER_MAPY = {sc['uly']:.3f}\n"
    s += f"    PRODUCT_SAMPLES_REF = {nx}\n    PRODUCT_LINES_REF = {ny}\n    GRID_CELL_SIZE_REF = 30.000\n"
    for b in bs:
        s += f"    BAND{old[b] if g == 7 else b}_FILE_NAME = \"{prefix}_B{b}.TIF\"\n"
    s += "  END_GROUP = PRODUCT_METADATA\n  GROUP = MIN_MAX_RADIANCE\n"
    for b in bs:
        lmax, lmin = RADIANCE[g][b]
        s += f"    LMAX_BAND{old[b]} = {lmax:.3f}\n    LMIN_BAND{old[b]} = {lmin:.3f}\n"
    s += "  END_GROUP = MIN_MAX_RADIANCE\n  GROUP = MIN_MAX_PIXEL_VALUE\n"
    for b in bs:
        s += f"    QCALMAX_BAND{old[b]} = 255.0\n    QCALMIN_BAND{old[b]} = 1.0\n"
    s += "  END_GROUP = MIN_MAX_PIXEL_VALUE\n  GROUP = RADIOMETRIC_RESCALING\n"
    refl = [b for b in bs if not is_thermal(lid, b)]
    for n, b in enumerate(refl):
        s += f"    REFLECTANCE_MULT_BAND_{b} = {refl_coef(lid, b, n)[0]}\n    REFLECTANCE_ADD_BAND_{b} = {refl_coef(lid, b, n)[1]}\n"
    s += "  END_GROUP = RADIOMETRIC_RESCALING\n  GROUP = PROJECTION_PARAMETERS\n    MAP_PROJECTION = \"UTM\"\n    UTM_ZONE = 23\n"
    s += "  END_GROUP = PROJECTION_PARAMETERS\nEND_GROUP = L1_METADATA_FILE\nEND\n"
    return s


def scene(name, lid, style="c2", category="T1", k=True, tiers=(3,), ulx=500085.0, uly=1500015.0, date="2026-08-09",
          time="13:30:15.1234567Z", typetag="PRODUCT_TYPE", type_="L1T", zero_thermal=False, nx=520, ny=440, drop_lmin=None):
    cc = {8: "LC08", 9: "LC09", 7: "LE07", 5: "LT05", 4: "LT04"}[lid]
    ymd = date.replace("-", "")
    if style == "c2":
        prefix = f"{cc}_L1TP_190023_{ymd}_{ymd}_02_{category}"
    else:
        prefix = f"{cc[:1]}{'O' if lid >= 8 else ('E' if lid == 7 else 'T')}{lid}1900232010124CUB00"
    return dict(name=name, lid=lid, style=style, category=category, k=k, tiers=tiers, ulx=ulx, uly=uly, date=date,
                time=time, typetag=typetag, type=type_, zero_thermal=zero_thermal, nx=nx, ny=ny, path=190, row=23,
                prefix=prefix, drop_lmin=drop_lmin)


SCENES = [
    scene("L8 C2 OLI/TIRS", 8),
    scene("L9 C2 OLI/TIRS", 9, date="2026-02-17", time="13:31:02.5Z"),
    scene("L7 C2 ETM+ (B6_VCID_1)", 7, date="2026-06-02"),
    scene("L5 C2 TM", 5, date="2011-03-21"),
    scene("L4 C2 TM, default K1/K2", 4, k=False, date="1990-10-11"),
    scene("L5 C1 TM (old tags), default K1/K2", 5, style="c1", k=False, date="2010-05-04", time="13:18:07.5Z"),
    scene("L7 C1 ETM+ (BAND61), default K1/K2", 7, style="c1", k=False, type_="L1TP", typetag="DATA_TYPE", date="2012-01-30"),
    scene("L8 C2 T2, max tier 2", 8, category="T2", tiers=(2,)),
    scene("L8 C2 T2, max tier 1", 8, category="T2", tiers=(1,)),
    scene("L7 C2 RT, max tier 3", 7, category="RT", tiers=(3,)),
    scene("L5 C1 L1GT, max tier 1", 5, style="c1", k=False, type_="L1GT", tiers=(1,)),
    scene("L5 C1 L1GT, max tier 2", 5, style="c1", k=False, type_="L1GT", tiers=(2,)),
    scene("L8 C2 north, December (low sun)", 8, uly=5800015.0, date="2026-12-15"),
    scene("L5 C2 north, December (low sun)", 5, uly=5800015.0, date="2010-12-15"),
    scene("L8 C2 thermal band all 0", 8, zero_thermal=True),
    scene("L8 C2 no RADIANCE_MINIMUM_BAND_3", 8, drop_lmin="3"),
]


def synthetic_dn(rng, sc):
    """The digital numbers of the scene: a Landsat swath with every case of bounds_level1, impulse_noise_level1 and
    convert_level1."""
    lid, nx, ny = sc["lid"], sc["nx"], sc["ny"]
    assert nx >= 480 and ny >= 440
    nb = nb_of(lid)
    sat = 65535 if lid >= 8 else 255
    scale = 38000.0 if lid >= 8 else 150.0
    sd = 250.0 if lid >= 8 else 1.5
    tb = nb - 1
    cb = 5 if lid >= 8 else None
    first = 1 if lid >= 8 else 0  # the blue, green and red bands are first..first+2
    ii, jj = np.mgrid[0:ny, 0:nx]
    grad = 0.25 + 0.4 * (0.5 + 0.5 * np.sin(ii / 37.0) * np.cos(jj / 53.0))
    dn = np.empty((nb, ny, nx))
    for b in range(nb):
        dn[b] = grad * (0.8 + 0.05 * b) * scale + rng.normal(0, sd, (ny, nx))
    dn[tb] = (0.5 + 0.3 * grad) * scale + rng.normal(0, sd, (ny, nx))
    if cb is not None:
        dn[cb] = grad * 0.15 * scale + rng.normal(0, sd, (ny, nx))
    dn = np.clip(np.rint(dn), 1, sat - 1).astype(np.uint16)
    refl = [b for b in range(nb) if b != tb]
    # a region of random values (random impulse noise decisions in the 8 bit case)
    dn[:, 300:350, 200:260] = rng.integers(1, sat - 1, size=(nb, 50, 60))
    # low values: negative reflectance (the pixel is set off by the first reflective band that comes out negative)
    dn[np.ix_(refl, range(60, 100), range(150, 200))] = rng.integers(1, int(sat * 0.04), size=(len(refl), 40, 50))
    dn[first + 1, 120:140, 300:330] = 1  # one band only
    if cb is not None:
        dn[cb, 150:170, 150:180] = 1  # cirrus below zero: 0, the pixel is kept
        dn[cb, 200:240, 220:260] = 0  # the cirrus band alone: not no-data
    # spikes of impulse noise in one of blue, green, red (in the smooth part), single and in neighbouring pairs
    big = 110 if lid < 8 else 25000
    for (i, j, b) in [(30, 120, 2), (30, 200, 0), (30, 300, 1), (250, 140, 2), (250, 143, 0), (251, 143, 1), (380, 300, 2),
                      (380, 301, 2), (381, 120, 1), (1, 120, 2), (2, 121, 0), (400, 200, 0), (402, 202, 1), (402, 203, 2)]:
        dn[first + b, i, j] = min(int(dn[first + b, i, j]) + big, sat - 1)
    # saturated blobs: one band, all the bands, the thermal band alone
    dn[first + 1, 240:270, 280:310] = sat
    dn[:, 380:390, 150:190] = sat
    dn[tb, 90:105, 330:345] = sat  # the thermal band is not tested for saturation
    dn[first + 2, 230:235, 120:125] = sat - 1
    # the order of the tests inside the loop over the bands: a 0 after the saturated band: the saturation is found first
    dn[0, 410, 100] = sat
    dn[nb - 2, 410, 100] = 0
    dn[1, 411, 100] = 0
    dn[3, 411, 100] = sat  # a 0 before the saturated: off only
    # no-data: a hole in every band, a block in one band, the thermal band, single pixels (inside and at the border of the swath)
    dn[:, 180:210, 300:350] = 0
    dn[3, 100:120, 240:270] = 0
    dn[tb, 320:345, 150:185] = 0
    dn[:, 20, 140] = 0
    dn[:, 21, 141] = 0
    dn[:, 25, 150] = 0
    # the frame of 0s around the swath: a parallelogram leaning 12 degrees
    shift = (np.arange(ny) * 0.2126).astype(int)
    outside = (jj < shift[:, None]) | (jj >= shift[:, None] + nx * 3 // 4)
    dn[:, outside] = 0
    if sc["zero_thermal"]:
        dn[tb] = 0
    return np.ascontiguousarray(dn)


def lay_out(sc):
    """The scene directory: the MTL file and the band files (small GeoTIFFs of EPSG:32623); returns it and the MTL bytes."""
    d = DATA / sc["name"].replace(" ", "_").replace("/", "").replace(",", "").replace("(", "").replace(")", "")
    d.mkdir(exist_ok=True)
    mtl = (mtl_c2(sc) if sc["style"] == "c2" else mtl_c1(sc)).encode()
    (d / f"{sc['prefix']}_MTL.txt").write_bytes(mtl)
    tif = tiny_geotiff(32623)
    for b in BANDS[group_of(sc["lid"])]:
        (d / f"{sc['prefix']}_B{b}.TIF").write_bytes(tif)
    return d, mtl


def parse_out(raw, with_pixels):
    """The dump of main_landsat.c."""
    o = {}
    pos = 0

    def take(fmt):
        nonlocal pos
        v = struct.unpack_from("<" + fmt, raw, pos)
        pos += struct.calcsize("<" + fmt)
        return v

    def arr(dtype, n):
        nonlocal pos
        a = np.frombuffer(raw, dtype=dtype, count=n, offset=pos).copy()
        pos += a.nbytes
        return a

    def s(b):
        return b.split(b"\0")[0].decode()

    (o["status"],) = take("i")
    if o["status"] != 0:
        return o
    (nb,) = take("i")
    rows = [take("i9f1024s16s") for _ in range(nb)]
    o["rsr_band"] = np.array([r[0] for r in rows], np.int32)
    for k, name in enumerate(("lmax", "lmin", "qmax", "qmin", "rmul", "radd", "k1", "k2", "wavelength")):
        o[name] = np.array([r[1 + k] for r in rows], np.float32)
    o["fname"] = [s(r[10]) for r in rows]
    o["domain"] = [s(r[11]) for r in rows]
    o["sensor"] = s(take("8s")[0])
    o["dtype"], o["sat"], o["tier"], o["b_temp"], o["b_cirrus"] = take("5i")
    o["refsys_id"] = s(take("8s")[0])
    o["date"] = np.array(take("8i"), np.int32)
    o["res"], o["ulx"], o["uly"] = take("3d")
    o["nx"], o["ny"] = take("2i")
    o["atc_nx"], o["atc_ny"], o["atc_res"] = take("iid")
    if with_pixels:
        (st,) = take("i")
        o["pixel_status"] = st
        if st == 0:
            nx, ny = take("2i")
            o["qai_bounds"] = arr(np.int16, nx * ny)
            o["cos_zen"] = arr(np.float32, o["atc_nx"] * o["atc_ny"])
            o["qai"] = arr(np.int16, nx * ny)
            o["toa"] = arr(np.int16, nb * nx * ny).reshape(nb, nx * ny)
    assert pos == len(raw), (pos, len(raw))
    return o


def build_harness():
    r = subprocess.run(["wsl", "-e", "bash", "-lc", f"bash {_wsl(HERE / 'force_l1' / 'make_harness.sh')}"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"harness build failed: {r.stdout}{r.stderr}")


def run_force(tag, d, max_tier, impulse, buf, dn):
    fout = DATA / f"{tag}.out.bin"
    fin = DATA / f"{tag}.dn.bin"
    fin.write_bytes(struct.pack("<ii", dn.shape[2], dn.shape[1]) + dn.tobytes())
    args = f"{_wsl(d)} {_wsl(fout)} {max_tier} {int(impulse)} {int(buf)} {_wsl(fin)}"
    r = subprocess.run(["wsl", "-e", "bash", "-lc", f"source ~/force-ref-work/env.sh; OMP_NUM_THREADS=1 GDAL_NUM_THREADS=1 {EXE} {args}"],
                       capture_output=True, text=True)
    if r.returncode == 1 and "Unacceptable tier" in r.stdout:
        return {"status": 3}
    if r.returncode != 0:
        raise RuntimeError(f"harness failed ({r.returncode}): {r.stdout}{r.stderr}")
    return parse_out(fout.read_bytes(), True)


def run_zeit(mtl, d, max_tier, impulse, buf, dn, c):
    """Zeit's run: the metadata and the QAI after the bounds (no cos_zen), then with FORCE's cZEN the final QAI and TOA."""
    from zeit._core import landsat_l1

    d_level1 = _wsl(d)
    flat = dn.reshape(-1)
    try:
        z = dict(landsat_l1.run(mtl, d_level1, max_tier, buf, impulse, flat))
    except ValueError as e:
        if "Unacceptable tier" in str(e):
            return {"status": 3}
        return {"status": 2 if "zero-filled" in str(e) else 1, "error": str(e)}
    z["status"], z["pixel_status"] = 0, 0
    z["qai_bounds"] = np.asarray(z.pop("qai"))
    if "cos_zen" in c:
        z2 = landsat_l1.run(mtl, d_level1, max_tier, buf, impulse, flat, np.ascontiguousarray(c["cos_zen"]), 1)
        z["qai"], z["toa"] = np.asarray(z2["qai"]), np.asarray(z2["toa"]).reshape(dn.shape[0], -1)
    z["b_cirrus"] = -1 if z["b_cirrus"] is None else z["b_cirrus"]
    return z


class Report:
    """The counts of the comparison: per row the values compared, the equal ones, the expected differences by class (the
    differences that follow from the bugs of FORCE's C that Zeit fixes) and the unexplained ones (must be 0)."""

    def __init__(self):
        self.n = self.equal = self.unexplained = 0
        self.classes = {}
        self.groups = {}  # per kind of field: [compared, equal, expected, unexplained]

    def row(self, title, field, n, equal, expected=None, unexplained=0, note="", quiet=False):
        expected = {k: v for k, v in (expected or {}).items() if v}
        self.n += n
        self.equal += equal
        self.unexplained += unexplained
        for k, v in expected.items():
            self.classes[k] = self.classes.get(k, 0) + v
        key = field if field in ("tier", "QAI (bounds)", "QAI (final)", "TOA", "both refuse", "metadata (lmin)", "status") else "metadata"
        g = self.groups.setdefault(key, [0, 0, 0, 0])
        g[0] += n
        g[1] += equal
        g[2] += sum(expected.values())
        g[3] += unexplained
        if quiet and not expected and not unexplained:
            return
        exp = ", ".join(f"{k} {v}" for k, v in expected.items())
        print(f"{title:50s} {field:14s} {n:10d} {equal:10d}  expected [{exp or '-'}]  unexplained {unexplained}"
              f"{'  <-- UNEXPLAINED' if unexplained else ''}{note}")

    @property
    def bad(self):
        return self.unexplained > 0


def same(a, b):
    """Bit for bit equality of two arrays (floats by their bits): (values compared, equal)."""
    if isinstance(a, np.ndarray) and a.dtype == np.float32:
        a, b = np.asarray(a).view(np.uint32), np.asarray(b).view(np.uint32)
    a, b = np.atleast_1d(np.asarray(a)), np.atleast_1d(np.asarray(b))
    if a.shape != b.shape:
        return max(a.size, b.size), 0
    return a.size, int((a == b).sum())


def _recurrence_sd(dn3, off, idx, nx):
    """The standard deviations of blue, green and red in the 3 x 3 neighbourhood of the pixels `idx` (interior pixels),
    the pixels that are off left out, by FORCE's one-pass recurrence in double precision and in the order of the C
    (ii, jj); NaN where only one pixel is left. Returns an array (3, len(idx))."""
    k = np.zeros(len(idx), np.int64)
    mx = np.zeros((3, len(idx)))
    vx = np.zeros((3, len(idx)))
    for ii in (-1, 0, 1):
        for jj in (-1, 0, 1):
            q = idx + ii * nx + jj
            ok = ~off[q]
            k = np.where(ok, k + 1, k)
            for b in range(3):
                x = dn3[b][q].astype(np.float64)
                first = ok & (k == 1)
                rest = ok & (k > 1)
                nk = np.maximum(k, 1).astype(np.float64)
                newm = mx[b] + (x - mx[b]) / nk
                newv = vx[b] + (x - mx[b]) * (x - newm)
                mx[b] = np.where(first, x, np.where(rest, newm, mx[b]))
                vx[b] = np.where(rest, newv, vx[b])
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(vx / (k - 1.0))


def rule_c(sd):
    """The rule of FORCE's C: the second largest is updated only when a new largest is found."""
    maxsd, max2sd = sd[0].copy(), sd[0].copy()
    for b in (1, 2):
        new = sd[b] > maxsd
        max2sd = np.where(new, maxsd, max2sd)
        maxsd = np.where(new, sd[b], maxsd)
    with np.errstate(invalid="ignore"):
        return (maxsd - max2sd) > 15.0


def rule_fixed(sd):
    """Zeit's rule: the true largest and second largest of the three."""
    s = np.sort(sd, axis=0)
    with np.errstate(invalid="ignore"):
        return (s[2] - s[1]) > 15.0


def impulse_scan(pre, dn3, nx, ny, rule):
    """The scan of impulse_noise_level1 on the QAI before it (`pre`), with `rule` deciding from the three standard
    deviations. The scan is sequential, because the QAI changes during it (a pixel set off leaves the neighbourhood of the
    later ones); it is done with numpy where the neighbourhood is as at the start, and pixel by pixel where an earlier
    pixel of the neighbourhood was flagged. Returns the off flags after the scan and the number of pixels flagged."""
    import heapq

    off = (pre & 1).astype(bool)
    interior = np.zeros((ny, nx), bool)
    interior[1:-1, 1:-1] = True
    interior = interior.reshape(-1)
    cand = np.flatnonzero(interior & ~off)
    sd0 = _recurrence_sd(dn3, off, cand, nx)
    flag0 = np.zeros(len(off), bool)
    flag0[cand] = rule(sd0)
    heap = [int(p) for p in np.flatnonzero(flag0)]
    heapq.heapify(heap)
    done = set()
    dirty = set()
    flagged = 0
    while heap:
        p = heapq.heappop(heap)
        if p in done:
            continue
        done.add(p)
        if off[p]:
            continue
        if p in dirty:
            f = bool(rule(_recurrence_sd(dn3, off, np.array([p]), nx))[0])
        else:
            f = bool(flag0[p])
        if f:
            off[p] = True
            flagged += 1
            i, j = divmod(p, nx)
            for q in (p + 1, p + nx - 1, p + nx, p + nx + 1):  # the later pixels that see p
                qi, qj = divmod(q, nx)
                if 1 <= qi < ny - 1 and 1 <= qj < nx - 1 and q not in done and abs(qi - i) <= 1 and abs(qj - j) <= 1:
                    dirty.add(q)
                    heapq.heappush(heap, q)
    return off, flagged


def wrap_short(v):
    """gcc's `(short)v` of a float out of the range of a short on x86-64: cvttss2si (32 bit) and the low 16 bits."""
    v = np.asarray(v, np.float32)
    big = ~(np.abs(v) < np.float32(2.0 ** 31))  # includes NaN: cvttss2si gives INT_MIN
    i = np.where(big, -2 ** 31, np.trunc(np.where(big, 0, v))).astype(np.int64)
    return (((i + 32768) & 0xFFFF) - 32768).astype(np.int16)


def compare(rep, title, sc, c, z, dn, pre, impulse, quiet=False):
    """Compares everything. `pre` is the QAI after the bounds of the same scene, buffer flag and no impulse noise (FORCE's,
    which is compared equal to Zeit's on its own run) or None. The metadata rows are printed only with the first run of a
    scene (`quiet`) unless they differ."""
    if sc["drop_lmin"]:
        # FORCE's check_metadata tests Lmax twice and never Lmin: it accepts a file without RADIANCE_MINIMUM of a band; Zeit
        # refuses it. The pixels of FORCE's run use the fill value of Lmin and mean nothing.
        ok = c["status"] == 0 and z["status"] == 1 and "Lmin" in z.get("error", "")
        rep.row(title, "metadata (lmin)", 1, 0, {"lmin missing: FORCE accepts, Zeit refuses": int(ok)}, int(not ok),
                f" (FORCE status {c['status']}, Zeit {z['status']}: {z.get('error', '')})")
        return
    if c["status"] != 0 or z["status"] != 0:
        if c["status"] == 0 and c.get("pixel_status", 0) != 0:
            c["status"] = 2  # the parse worked, bounds_level1 did not
        if c["status"] != z["status"]:
            rep.row(title, "status", 1, 0, None, 1, f" FORCE {c['status']} Zeit {z['status']} {z.get('error', '')}")
        else:
            why = {1: "metadata refused", 2: "zero-filled temperature", 3: "Unacceptable tier"}[c["status"]]
            rep.row(title, "both refuse", 1, 1, None, 0, f" {why} ({z.get('error', '')})")
        return
    if c.get("pixel_status", 0) != 0:
        c["status"] = 2
        rep.row(title, "status", 1, 0, None, 1, f" FORCE {c['pixel_status']} (bounds) Zeit {z['status']}")
        return

    def T(f, a, b, note=""):
        n, e = same(a, b)
        rep.row(title, f, n, e, None, n - e, note, quiet)

    T("rsr_band", c["rsr_band"], z["rsr_band"], f" ({c['sensor']})")
    for k in ("lmax", "lmin", "qmax", "qmin", "rmul", "radd", "k1", "k2", "wavelength"):
        T(k, c[k], z[k])
    T("fname, domain", np.array(c["fname"] + c["domain"]), np.array(list(z["fname"]) + list(z["domain"])),
      f" ({c['domain'][c['b_temp']]} is band {c['b_temp']})")
    T("sensor, dtype, sat", np.array([c["sensor"], c["dtype"], c["sat"], c["b_temp"], c["b_cirrus"], c["refsys_id"]]),
      np.array([z["sensor"], z["dtype"], z["sat"], z["b_temp"], z["b_cirrus"], z["refsys_id"]]), f" ({c['refsys_id']})")
    # the tier: FORCE leaves a Collection 2 T1 file at the fill value, Zeit says 1
    if c["tier"] == z["tier"]:
        rep.row(title, "tier", 1, 1, None, 0, f" (tier {c['tier']})", quiet)
    elif sc["style"] == "c2" and sc["category"] == "T1" and (c["tier"], z["tier"]) == (-32768, 1):
        rep.row(title, "tier", 1, 0, {"tier of C2 T1: FORCE -32768, Zeit 1": 1}, 0, "", quiet)
    else:
        rep.row(title, "tier", 1, 0, None, 1, f" FORCE {c['tier']} Zeit {z['tier']}", quiet)
    zd = np.array([z[k] for k in ("year", "month", "day", "doy", "hh", "mm", "ss", "tz")], np.int32)
    T("date", c["date"], zd, f" ({c['date'][:3].tolist()} {c['date'][4:7].tolist()})")
    T("res, ulx, uly", np.array([c["res"], c["ulx"], c["uly"]]).view(np.uint64),
      np.array([z["res"], z["ulx"], z["uly"]]).view(np.uint64))
    T("size", np.array([c["nx"], c["ny"], c["atc_nx"], c["atc_ny"]]), np.array([z["nx"], z["ny"], z["atc_nx"], z["atc_ny"]]),
      f" (image {c['nx']}x{c['ny']}, grid {c['atc_nx']}x{c['atc_ny']})")
    T("atc res", np.array([c["atc_res"]]).view(np.uint64), np.array([z["atc_res"]]).view(np.uint64))

    nx, ny, nb = c["nx"], c["ny"], len(c["fname"])
    qc, qz = c["qai_bounds"], z["qai_bounds"]
    n = qc.size
    diff = qc != qz
    bits_other = int(((qc ^ qz) & ~np.int16(1))[diff].astype(bool).sum())  # differences in a bit other than off
    if not (c["dtype"] == 8 and impulse):
        rep.row(title, "QAI (bounds)", n, n - int(diff.sum()), None, int(diff.sum()),
                f" (off {int((qc & 1).sum())}, saturated {int(((qc >> 9) & 1).sum())})")
    else:
        domains = c["domain"]
        dn3 = [dn[domains.index(d)].reshape(-1) for d in ("BLUE", "GREEN", "RED")]
        pre = pre.astype(np.int16)
        off_c, n_c = impulse_scan(pre, dn3, nx, ny, rule_c)
        off_z, n_z = impulse_scan(pre, dn3, nx, ny, rule_fixed)
        pred_c = (pre & ~np.int16(1)) | off_c.astype(np.int16)
        pred_z = (pre & ~np.int16(1)) | off_z.astype(np.int16)
        bad_c = int((pred_c != qc).sum())  # the C rule must reproduce FORCE's QAI exactly
        bad_z = int((pred_z != qz).sum())  # the fixed rule must reproduce Zeit's QAI exactly
        nd = int(diff.sum())
        explained = nd if (bad_c == 0 and bad_z == 0 and bits_other == 0) else 0
        rep.row(title, "QAI (bounds)", n, n - nd, {"impulse noise: second largest sd": explained}, nd - explained + bad_c + bad_z,
                f" (C rule flags {n_c}, fixed rule flags {n_z}, differ {nd}; replication misses: C rule {bad_c}, fixed {bad_z})")

    # the final QAI and the TOA
    d_off = (qc & 1) != (qz & 1)  # (a) the pixels whose off flag differs after the bounds
    qf, zf = c["qai"] & ~np.int16(LOWSUN), z["qai"]
    dq = qf != zf
    xor = (qf ^ zf)
    explained_q = dq & d_off & ((xor & ~np.int16(1)) == 0)
    # the side that is off after the bounds is off in the end
    off_side = np.where((qc & 1) == 1, qf, zf) & 1
    explained_q &= off_side == 1
    rep.row(title, "QAI (final)", n, n - int(dq.sum()), {"off differs after bounds": int(explained_q.sum())},
            int((dq & ~explained_q).sum()),
            f" (off {int((qf & 1).sum())} FORCE, {int((zf & 1).sum())} Zeit, low sun {int(((c['qai'] >> 10) & 1).sum())} not compared)")

    tc, tz = c["toa"], z["toa"]
    nodata = -9999
    cz = np.asarray(c["cos_zen"], np.float32)
    ii, jj = np.divmod(np.arange(n), nx)
    g = (np.floor(ii * c["res"] / c["atc_res"]).astype(np.int64) * c["atc_nx"]
         + np.floor(jj * c["res"] / c["atc_res"]).astype(np.int64))  # ji2p
    n_a = n_b = un = tot_diff = 0
    for b in range(nb):
        dt = tc[b] != tz[b]
        tot_diff += int(dt.sum())
        # (a) the pixel is off after the bounds in one of the runs: that one says nodata in every band
        side_ok = np.where((qc & 1) == 1, (tc == nodata).all(axis=0), (tz == nodata).all(axis=0))
        a = dt & d_off & side_ok
        # (b) FORCE's value wrapped, Zeit's is SHRT_MAX: tmp * 10000 in float32 from the DN, the constants and cZEN
        wrapped = np.zeros(n, bool)
        if b != c["b_temp"]:
            tmp = ((np.float32(c["radd"][b]) + np.float32(c["rmul"][b]) * dn[b].reshape(-1).astype(np.float32)) / cz[g]).astype(np.float32)
            with np.errstate(invalid="ignore", over="ignore"):
                v = (tmp * np.float32(TOA_SCALE)).astype(np.float32)
                big = (tmp >= np.float32(np.finfo(np.float32).tiny)) & (v >= np.float32(32767.0))
            wrapped = big & (tz[b] == 32767) & (tc[b] == wrap_short(v))
        bcls = dt & ~d_off & wrapped
        n_a += int(a.sum())
        n_b += int(bcls.sum())
        un += int((dt & ~a & ~bcls).sum())
    tot = n * nb
    rep.row(title, "TOA", tot, tot - tot_diff,
            {"off differs after bounds": n_a, "reflectance over SHRT_MAX: C wraps, Zeit clamps": n_b}, un,
            f" ({int((tc == nodata).sum())} no-data, {int((tc == 32767).sum())} SHRT_MAX FORCE, {int((tz == 32767).sum())} Zeit)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-build", action="store_true")
    args = ap.parse_args()
    no_power_throttling()
    import zeit

    print("zeit from", Path(zeit.__file__).resolve().parent)
    assert REPO in Path(zeit.__file__).resolve().parents, "not the clone's zeit"
    if not args.skip_build:
        build_harness()
    rep = Report()
    print(f"{'scene':50s} {'field':14s} {'compared':>10s} {'equal':>10s}  expected differences by class, unexplained")
    for n_, sc in enumerate(SCENES):
        d, mtl = lay_out(sc)
        dn = synthetic_dn(np.random.default_rng(3110 + n_), sc)
        first = True
        for max_tier in sc["tiers"]:
            for buf in (False, True):
                pre = None
                for impulse in (False, True):
                    label = f"{sc['name']}, buf={int(buf)}, imp={int(impulse)}"
                    if max_tier < 3:
                        label += f", tier<={max_tier}"
                    c = run_force(f"s{n_}_{int(buf)}{int(impulse)}", d, max_tier, impulse, buf, dn)
                    z = run_zeit(mtl, d, max_tier, impulse, buf, dn, c)
                    compare(rep, label, sc, c, z, dn, pre, impulse, quiet=not first)
                    if c["status"] == 0 and not impulse:
                        pre = c["qai_bounds"]  # the QAI before the impulse noise scan (equal to Zeit's, compared above)
                    first = False
                    if c["status"] == 3 or sc["drop_lmin"]:
                        break  # a refused scene is the same for every flag
                if c["status"] == 3 or sc["drop_lmin"]:
                    break
    print(f"{'total':50s} {'':14s} {rep.n:10d} {rep.equal:10d}")
    print(f"{'by kind of field':20s} {'compared':>12s} {'equal':>12s} {'expected':>10s} {'unexplained':>12s}")
    for k, (a, b, c_, d_) in rep.groups.items():
        print(f"{k:20s} {a:12d} {b:12d} {c_:10d} {d_:12d}")
    print("expected differences by class (the bugs of FORCE's C that Zeit fixes):")
    for k, v in rep.classes.items():
        print(f"  {k}: {v}")
    print(f"unexplained differences: {rep.unexplained}")
    sys.exit(1 if rep.bad else 0)


if __name__ == "__main__":
    main()
