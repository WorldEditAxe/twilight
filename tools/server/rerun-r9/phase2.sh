#!/bin/bash
# phase 2 (after launch.sh): ES suites via glcts (6 jobs; aosp dEQP 256x256, khronos KHR-GLES* 64x64), KHR-NoContext, KHR-Single-GL46
# (dvec3/dvec4 subgroups cases excluded, lists/single46-excluded.txt), WebGL 1 conformance, dEQP-EGL (in-process, Xvfb :181),
# Piglit glx@ (server mode, Xvfb :99 started by piglit-glx.sh). Each step's wall time -> phase2.times
cd ~/rerun-r9
export TMPDIR=$HOME/rerun-r9/tmp
until grep -q "all suites done" full/suites.log 2>/dev/null; do sleep 30; done
t() { local s=$(date +%s); "$@"; echo "$(date -u +%FT%TZ) $(( $(date +%s) - s )) s: $*" >> ~/rerun-r9/phase2.times; }
mkdir -p es khrx lists
t bash g.sh ~/rerun-r9/es/gles2 gles2-main 'dEQP-GLES2.*' 256 6
t bash g.sh ~/rerun-r9/es/gles3 gles3-main 'dEQP-GLES3.*' 256 6
t bash g.sh ~/rerun-r9/es/gles31 gles31-main 'dEQP-GLES31.*' 256 6
for l in gles2-khr-main:KHR-GLES2 gles3-khr-main:KHR-GLES3 gles31-khr-main:KHR-GLES31 gles32-khr-main:KHR-GLES32 gles32-khr-glesext:KHR-GLESEXT; do
  n=${l%%:*}; g=${l#*:}; t bash g.sh ~/rerun-r9/es/$n $n "$g.*" 64 6
done
cp ~/r15-suites/noctx.txt lists/noctx.txt
cp ~/r15-suites/single46.txt lists/single46-all.txt
grep -E 'dvec[34]' lists/single46-all.txt > lists/single46-excluded.txt
grep -vE 'dvec[34]' lists/single46-all.txt > lists/single46.txt
t bash g.sh ~/rerun-r9/khrx/noctx ~/rerun-r9/lists/noctx.txt '*' 64 2
t bash g.sh ~/rerun-r9/khrx/single ~/rerun-r9/lists/single46.txt '*' 64 6
t bash webgl1.sh webgl1
# dEQP-EGL on our own Xvfb
~/hosttools/enter Xvfb :181 -screen 0 1280x1024x24 -nolisten tcp > ~/rerun-r9/xvfb181.log 2>&1 &
XP=$!; sleep 3
export DISPLAY=:181; t bash egl-run.sh ~/rerun-r9/egl; unset DISPLAY
kill $(pgrep -P $XP) $XP 2>/dev/null
# Piglit glx@ (server mode)
( cd ~/baseline/ecd19a7/repo; unset DISPLAY; export PATH=$HOME/wgpu2ogl-cts/bin:$PATH
  t env SHIM_LIB=$HOME/baseline/ecd19a7/shim PIGLIT_BUILD=$HOME/r13-platform/piglit-build POOL_DIR=$HOME/rerun-r9/tmp/glxpool MODE=server \
    systemd-run --user --slice=builds.slice --scope -q --setenv=TMPDIR=$TMPDIR sh tools/native/piglit-glx.sh ~/rerun-r9/glx > ~/rerun-r9/glx.log 2>&1 < /dev/null )
echo PHASE2-DONE >> phase2.times
