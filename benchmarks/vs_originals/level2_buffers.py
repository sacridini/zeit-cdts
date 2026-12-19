"""The cloud, shadow and snow buffers of ``zeit.level2`` against ``force-l2ps`` (FORCE 3.11.00), apart from the detection.

FORCE is run on one Sentinel-2 L1C granule with ``DO_REPROJ = FALSE`` and ``DO_TILE = FALSE`` (``force_cube/run_force.sh``,
whose arguments 9 to 11 are ``CLOUD_BUFFER``, ``SHADOW_BUFFER`` and ``SNOW_BUFFER``), once with ``300 0 0`` (the masks before
the shadow and snow buffers: the confident cloud is state 2 of the QAI) and once or more with other buffers. Zeit's buffer
(``to_qai`` of the core, the one ``zeit.level2`` calls) is applied to the masks of the first run and compared, bit by bit,
with the QAI of each other run.

    python benchmarks/vs_originals/level2_buffers.py CORE_RUN RUN:CLOUD/SHADOW/SNOW [RUN:CLOUD/SHADOW/SNOW ...]

Each ``RUN`` is the output folder of ``run_force.sh`` (its ``*/*_QAI.tif`` is read). Exits 1 if any pixel differs.
"""

import glob
import os
import sys

import numpy as np
import rasterio

from zeit import _core


def qai(folder: str) -> np.ndarray:
    files = glob.glob(os.path.join(folder, "*", "*_QAI.tif"))
    if len(files) != 1:
        raise SystemExit(f"{folder}: expected one QAI file, found {len(files)}")
    with rasterio.open(files[0]) as src:
        return src.read(1).astype(np.int32)


def main(argv):
    if len(argv) < 2:
        raise SystemExit(__doc__)
    core = qai(argv[0])
    off = (core & 1).astype(bool)
    cld, shd, snw = ((core >> 1) & 3) == 2, ((core >> 3) & 1).astype(bool), ((core >> 4) & 1).astype(bool)
    print(f"masks before the buffers: cloud {cld.sum()}, shadow {shd.sum()}, snow {snw.sum()}")
    rows, cols = core.shape
    u8 = lambda x: np.ascontiguousarray(x, np.uint8).ravel()
    zero = u8(np.zeros_like(off))
    bad = 0
    for spec in argv[1:]:
        folder, bufs = spec.rsplit(":", 1)
        cb, sb, nb = (float(v) for v in bufs.split("/"))
        force = qai(folder)
        if not np.array_equal(((force >> 1) & 3) == 2, cld):
            raise SystemExit(f"{folder}: the confident cloud differs from that of {argv[0]}")
        z = np.asarray(_core.fmask_run.to_qai(rows, cols, 1, 10.0, u8(~off), u8(cld), zero, u8(snw), u8(shd), cb, 8, sb, nb))
        z = z.reshape(rows, cols).astype(np.int32)
        checks = (("no data bit", force & 1, z & 1), ("cloud ring (state 1)", ((force >> 1) & 3) == 1, ((z >> 1) & 3) == 1),
                  ("shadow bit", (force >> 3) & 1, (z >> 3) & 1), ("snow bit", (force >> 4) & 1, (z >> 4) & 1))
        for name, f, zz in checks:
            n = int((f != zz).sum())
            bad += n
            print(f"{os.path.basename(folder)} {cb:g}/{sb:g}/{nb:g} {name}: FORCE {int(np.count_nonzero(f))}, "
                  f"Zeit {int(np.count_nonzero(zz))}, differ {n}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
