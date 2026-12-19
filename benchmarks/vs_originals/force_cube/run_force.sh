#!/bin/bash
# Runs FORCE 3.11.00's force-l2ps (the conda env `force-ref`, built in WSL) on one Sentinel-2 L1C granule directory, once, with
# the reprojection and the tiling of the Level 2 products on or off, to compare what FORCE's datacube step writes with
# zeit.to_force_cube (force_cube.py). The atmospheric correction is the same in both: only DO_REPROJ, DO_TILE, PROJECTION,
# RESAMPLING and MAX_CLOUD_COVER_TILE change. No DEM (DO_TOPO = FALSE), no BRDF, no resolution merge; NPROC 1, NTHREAD 8.
#
#   wsl -e bash -lc 'bash /mnt/c/.../force_cube/run_force.sh GRANULE_DIR OUT_DIR REPROJ(TRUE|FALSE) TILE(TRUE|FALSE) PROJECTION RESAMPLING(NN|BL|CC) MAXTC OVV(TRUE|FALSE) [CLOUD_BUFFER SHADOW_BUFFER SNOW_BUFFER]' (KEEP_OUT=1 in the environment keeps OUT)
#
# Prints the stdout of force-l2ps and the wall time.
set -eu
GRANULE=$1
OUT=$2
REPROJ=$3
TILE=$4
PROJECTION=$5
RESAMPLING=$6
MAXTC=${7:-100}
OVV=${8:-FALSE}
CLDBUF=${9:-300}
SHDBUF=${10:-90}
SNWBUF=${11:-30}
HERE=$(cd "$(dirname "$0")" && pwd)
source ~/force-ref-work/env.sh
export OMP_NUM_THREADS=8 GDAL_NUM_THREADS=1 CARGO_BUILD_JOBS=8 RUST_TEST_THREADS=8 RAYON_NUM_THREADS=8
# KEEP_OUT=1: do not erase OUT, so that a second granule goes to the same output (the merge of the same day)
if [ "${KEEP_OUT:-0}" != 1 ]; then rm -rf "$OUT"; fi
mkdir -p "$OUT/log" "$OUT/prov" "$OUT/tmp"
sed -e 's/\r$//' -e "s#@OUT@#$OUT#g" -e "s#@REPROJ@#$REPROJ#g" -e "s#@TILE@#$TILE#g" -e "s#@PROJECTION@#$PROJECTION#g" \
    -e "s#@RESAMPLING@#$RESAMPLING#g" -e "s#@MAXTC@#$MAXTC#g" -e "s#@OVV@#$OVV#g" \
    -e "s#@CLDBUF@#$CLDBUF#g" -e "s#@SHDBUF@#$SHDBUF#g" -e "s#@SNWBUF@#$SNWBUF#g" "$HERE/l2.prm.in" > "$OUT/l2.prm"
start=$(date +%s.%N)
force-l2ps "$GRANULE" "$OUT/l2.prm" 2>&1 | tee "$OUT/force-l2ps.log"
end=$(date +%s.%N)
echo "wall seconds: $(echo "$end - $start" | bc)" | tee -a "$OUT/force-l2ps.log"
