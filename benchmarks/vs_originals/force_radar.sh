#!/bin/bash
# The FORCE side of the radar comparison: makes the synthetic Sentinel-1 ARD cube (force_radar.py cube), runs FORCE
# 3.11.00's higher-level TSA on it, one configuration per run, and copies the cube, the parameter files and the outputs
# to the Windows folder `force_radar.py compare` reads (workdir("force_radar")/ref).
#
#   wsl -e bash -lc 'bash /mnt/c/.../benchmarks/vs_originals/force_radar.sh'
#
# NTHREAD_READ = NTHREAD_WRITE = 1, NTHREAD_COMPUTE = 4; the OpenMP team must be at least their sum or nothing is
# written (see force_tsa.sh).
set -u
WORK=$(mkdir -p "${1:-$HOME/force-ref-work/radar-ref}" && cd "${1:-$HOME/force-ref-work/radar-ref}" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
DEST=${DEST:-/mnt/c/Users/eduar/AppData/Local/Temp/zeit-vs-force_radar/ref}
source ~/force-ref-work/env.sh
export OMP_NUM_THREADS=6 GDAL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=4 NUMBA_NUM_THREADS=4

mkdir -p "$WORK/prm" "$WORK/out" "$WORK/logs"
rm -rf "$WORK/ard"
python -I "$HERE/force_radar.py" cube "$WORK" || exit 1
force-parameter "$WORK/tsa-template.prm.new" TSA >/dev/null 2>&1
[ -f "$WORK/tsa-template.prm.new" ] && mv -f "$WORK/tsa-template.prm.new" "$WORK/tsa-template.prm"

cat > "$WORK/mkprm.py" <<'EOF'
import re, sys
tpl, out, *kv = sys.argv[1:]
text = open(tpl).read()
for item in kv:
    k, v = item.split("=", 1)
    text, n = re.subn(r"^%s\s*=.*$" % re.escape(k), lambda m: "%s = %s" % (k, v), text, flags=re.M)
    if n != 1:
        sys.exit("key %s found %d times in %s" % (k, n, tpl))
open(out, "w").write(text)
EOF

COMMON=(DIR_LOWER="$WORK/ard" NTHREAD_READ=1 NTHREAD_WRITE=1 NTHREAD_COMPUTE=4 PRETTY_PROGRESS=FALSE
        RESOLUTION=10 CHUNK_SIZE="600 600" SENSORS="S1AID S1BID" TARGET_SENSOR=S1AID
        PRODUCT_TYPE_MAIN=SIG PRODUCT_TYPE_QUALITY=NULL DATE_RANGE="2018-01-01 2019-12-31"
        OUTPUT_TSS=TRUE INT_DAY=16 ABOVE_NOISE=0 BELOW_NOISE=0)
FAILED=0

# run <name> KEY=VALUE...
run() {
    local name=$1; shift
    local o=$WORK/out/$name
    rm -rf "$o"; mkdir -p "$o"
    python -I "$WORK/mkprm.py" "$WORK/tsa-template.prm" "$WORK/prm/$name.prm" "${COMMON[@]}" DIR_HIGHER="$o" \
        DIR_PROVENANCE="$o" "$@" || { echo "mkprm failed for $name"; FAILED=1; return; }
    force-higher-level "$WORK/prm/$name.prm" > "$WORK/logs/$name.log" 2>&1
    local rc=$?
    [ $rc -eq 0 ] || { echo "run $name failed ($rc), see $WORK/logs/$name.log"; FAILED=1; }
    echo "done $name ($rc)"
}

# a setting given twice (the override after COMMON) is applied twice by mkprm, the last one staying
run tss2     INDEX="VV VH" INTERPOLATE=NONE
run tss_vv   INDEX=VV INTERPOLATE=NONE
run rbf      INDEX="VV VH" INTERPOLATE=RBF RBF_SIGMA="8 16 32" RBF_CUTOFF=0.95 OUTPUT_TSI=TRUE FOLD_TYPE=AVG \
    OUTPUT_FBM=TRUE OUTPUT_FBY=TRUE OUTPUT_STM=TRUE STM="MIN Q10 Q25 Q50 Q75 Q90 MAX AVG STD RNG IQR SKW KRT NUM"
run noise    INDEX="VV VH" INTERPOLATE=NONE ABOVE_NOISE=3 BELOW_NOISE=1
run noise_vh INDEX=VH INTERPOLATE=NONE ABOVE_NOISE=3 BELOW_NOISE=1

rm -rf "$DEST"
mkdir -p "$DEST/out"
cp -r "$WORK/ard" "$WORK/prm" "$WORK/logs" "$DEST/"
for d in "$WORK"/out/*/; do
    n=$(basename "$d")
    mkdir -p "$DEST/out/$n"
    cp -r "$d"X0000_Y0000 "$DEST/out/$n/" 2>/dev/null || { echo "no output of $n"; FAILED=1; }
done
exit $FAILED
