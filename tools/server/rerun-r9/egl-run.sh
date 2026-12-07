#!/bin/bash
# egl-run.sh <outdir> [case regex]: dEQP-EGL (aosp main mustpass) through the ecd19a7 shim in-process, on $DISPLAY (as ~/r15-suites/egl-run.sh;
# deqp-egl binary ~/r15-suites/egl-build). One deqp-egl process per group; a crashed group resumes after the crashing case.
export TMPDIR=$HOME/rerun-r9/tmp
O=$1; F=${2:-.}
mkdir -p $O; rm -f $O/*.qpa $O/*.list $O/*.out $O/crashes.csv
M=~/rerun-r2/cts/external/openglcts/data/gl_cts/data/mustpass/egl/aosp_mustpass/main/egl-main.txt
B=~/r15-suites/egl-build/modules/egl
. ~/wgpu2ogl-cts/nvenv.sh
GPU_LD=$LD_LIBRARY_PATH; unset LD_LIBRARY_PATH
export WGPU2OGL_NATIVE_MODE=inproc WGPU2OGL_ROOT=$HOME/baseline/ecd19a7/repo
SHIM=$HOME/baseline/ecd19a7/shim; G1=$HOME/baseline/ecd19a7/gles1
if [ -f "$F" ]; then cp "$F" $O/all.list; else grep -E "$F" $M > $O/all.list; fi
# chunks of ${CHUNK:-40} cases per deqp-egl process, each capped at MemoryMax=4G (in-process EGL grows ~60 MB per case, pre-existing)
split -d -a 3 -l ${CHUNK:-40} $O/all.list $O/chunk
for c in $O/chunk[0-9][0-9][0-9]; do g=$(basename $c); mv $c $O/$g.list
  todo=$O/$g.list; n=0
  while [ -s $todo ] && [ $n -lt 3000 ]; do
    n=$((n+1)); q=$O/$g.$n.qpa
    ( cd $B; LD_LIBRARY_PATH=$SHIM:$GPU_LD:$G1 timeout ${TO:-1800} systemd-run --user --slice=builds.slice --scope -q -p MemoryMax=4G -p MemorySwapMax=0 taskset -c 0,1,12-23 ~/hosttools/enter ./deqp-egl --deqp-caselist-file=$todo --deqp-log-filename=$q \
        --deqp-gl-config-name=rgba8888d24s8ms0 --deqp-screen-rotation=unspecified --deqp-surface-width=256 --deqp-surface-height=256 \
        --deqp-watchdog=disable --deqp-egl-display-type=x11 --deqp-egl-window-type=window --deqp-log-images=disable --deqp-log-shader-sources=disable ) > $O/$g.$n.out 2>&1
    rc=$?
    grep -o '^#endTestCaseResult\|^#beginTestCaseResult .*' $q | awk '/^#begin/{c=$2} /^#end/{print c}' > $O/$g.$n.done
    last=$(grep -o '^#beginTestCaseResult .*' $q | tail -1 | cut -d' ' -f2)
    if [ $rc -eq 0 ]; then break; fi
    if [ -n "$last" ] && ! grep -qx "$last" $O/$g.$n.done; then echo "$last,Crash,rc=$rc" >> $O/crashes.csv; fi
    awk -v l="$last" 'f{print} $0==l{f=1}' $todo > $O/$g.rest; mv $O/$g.rest $O/$g.todo.$n; todo=$O/$g.todo.$n
  done
done
for q in $O/*.qpa; do
  awk '/^#beginTestCaseResult/{c=$2} /<Result StatusCode=/{match($0,/StatusCode="[^"]*"/); s=substr($0,RSTART+12,RLENGTH-13); d=$0; sub(/.*StatusCode="[^"]*">/,"",d); sub(/<\/Result>.*/,"",d); print c "," s ",\"" d "\""}' $q
done > $O/results.csv
cat $O/crashes.csv >> $O/results.csv 2>/dev/null
cut -d, -f2 $O/results.csv | sort | uniq -c > $O/summary.txt
echo EGL-RUN-DONE >> $O/summary.txt
