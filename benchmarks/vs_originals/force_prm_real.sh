#!/bin/bash
# The FORCE side of force_prm_real.py: runs force-higher-level on each adapted copy (force.prm) that
# `force_prm_real.py prepare` wrote, one at a time, timed, the products into <name>/out_force of the same (Windows-visible) folder.
#
#   wsl -e bash -lc 'bash /mnt/c/.../benchmarks/vs_originals/force_prm_real.sh [name ...]'
#
# WORK defaults to the Windows temp folder zeit-vs-force_prm_real (as /mnt/c/...). NTHREAD_READ = NTHREAD_WRITE = 1 and
# NTHREAD_COMPUTE = 6 are in the copies; the OpenMP team must be at least read + compute + write or nothing is written
# (see force_tsa.sh): OMP_NUM_THREADS=8, so the total stays <= 8. Each FORCE log goes to <name>/force.log.
set -u
WORK=${WORK:-/mnt/c/Users/eduar/AppData/Local/Temp/zeit-vs-force_prm_real}
source ~/force-ref-work/env.sh
export OMP_NUM_THREADS=8 GDAL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=8
if [ $# -gt 0 ]; then NAMES="$*"; else NAMES=$(tr -d "\r" < "$WORK/names.txt"); fi
TIMES=$WORK/times.tsv
if [ $# -eq 0 ]; then : > "$TIMES"; printf 'config\tseconds\texit\n' >> "$TIMES"; fi
FAILED=0
for name in $NAMES; do
    rm -rf "$WORK/$name/out_force"; mkdir -p "$WORK/$name/out_force"
    t0=$(date +%s.%N)
    force-higher-level "$WORK/$name/force.prm" > "$WORK/$name/force.log" 2>&1
    rc=$?
    t1=$(date +%s.%N)
    printf '%s\t%.3f\t%d\n' "$name" "$(echo "$t1 - $t0" | bc -l)" "$rc" >> "$TIMES"
    [ $rc -eq 0 ] || { echo "run $name failed ($rc), see $WORK/$name/force.log"; FAILED=1; }
    echo "done $name ($rc)"
done
cat "$TIMES"
exit $FAILED
