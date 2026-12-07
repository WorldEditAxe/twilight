#!/bin/bash
# phase 3 (r8 phase3.sh + phase3b.sh merged, absolute list paths): waits for PHASE2-DONE, then non-pass reruns alone (no concurrent
# suite load) -> alone/, plus the KHR-Single enhanced_layouts dvec supplement (khrx/single-supp). Wall times -> phase3.times
cd ~/rerun-r9
export TMPDIR=$HOME/rerun-r9/tmp
until grep -q PHASE2-DONE phase2.times 2>/dev/null; do sleep 30; done
L=$HOME/rerun-r9/lists
t() { local s=$(date +%s); "$@"; echo "$(date -u +%FT%TZ) $(( $(date +%s) - s )) s: $*" >> ~/rerun-r9/phase3.times; }
mkdir -p alone lists
python3 - <<PY
import csv, json
OK = (Pass, NotSupported, QualityWarning, CompatibilityWarning)
def nonpass(p):
    return [r[0] for r in csv.reader(open(p)) if r and r[0] != case and r[1] not in OK]
for s in [gles2, gles3, gles31, gles2-khr-main, gles3-khr-main, gles31-khr-main, gles32-khr-main, gles32-khr-glesext]:
    open(flists/es-{s}-nonpass.txt, w).write(.join(c + n for c in nonpass(fes/{s}/results.csv)))
open(lists/khr-nonpass.txt, w).write(.join(c + n for c in nonpass(full/khr/results.csv)))
open(lists/noctx-nonpass.txt, w).write(.join(c + n for c in nonpass(khrx/noctx/results.csv)))
open(lists/single-nonpass.txt, w).write(.join(c + n for c in nonpass(khrx/single/results.csv)))
open(lists/egl-nonpass.txt, w).write(.join(c + n for c in nonpass(egl/results.csv)))
T = /home/agent/wgpu2ogl-cts/cts/WebGL/sdk/tests/
for n, f in ((gles3, full/webgl/gles3.json), (conf2, full/webgl/conf2.json), (webgl1, full/webgl/webgl1.json)):
    bad = [r[file].replace(T, ) for r in json.load(open(f)) if not (r.get(done) and r[fail] == 0 and not r.get(errors))]
    open(flists/webgl-{n}-nonpass.txt, w).write(.join(b + n for b in bad))
PY
python3 an/ana.py nonpass full/piglit.tsv lists/piglit-nonpass.txt
wc -l lists/*nonpass.txt > lists/nonpass-counts.txt
# --- Piglit (pool 2, -j 2, 300 s); bitonic_sort without fast skip as r8
[ -s lists/piglit-nonpass.txt ] && t sh ~/baseline/ecd19a7/piglit.sh ~/baseline/ecd19a7/repo ~/baseline/ecd19a7/shim ~/rerun-r9/alone/piglit --test-list $L/piglit-nonpass.txt --timeout 300
echo spec@khr_shader_subgroup@execution@bitonic_sort > lists/bitonic.txt
PIGLIT_NO_FAST_SKIP=1 t sh ~/baseline/ecd19a7/piglit.sh ~/baseline/ecd19a7/repo ~/baseline/ecd19a7/shim ~/rerun-r9/alone/piglit-bitonic --test-list $L/bitonic.txt --timeout 300
# --- KHR-Single supplement (r8 lists/single46-supp.txt, 352 enhanced_layouts dvec cases) at 6 jobs
cp ~/rerun-r8/lists/single46-supp.txt lists/single46-supp.txt
t bash g.sh ~/rerun-r9/khrx/single-supp $L/single46-supp.txt * 64 6
python3 -c "
import csv
OK = (Pass, NotSupported, QualityWarning, CompatibilityWarning)
open(lists/single-supp-nonpass.txt,w).write(.join(r[0]+n for r in csv.reader(open(khrx/single-supp/results.csv)) if r and r[0]!=case and r[1] not in OK))"
cat lists/single-nonpass.txt lists/single-supp-nonpass.txt > lists/single-all-nonpass.txt
# --- glcts non-pass alone (1 job, 300 s case timeout)
[ -s lists/khr-nonpass.txt ] && t env EXTRA="--case-timeout 300" bash g.sh ~/rerun-r9/alone/khr $L/khr-nonpass.txt * 64 1
[ -s lists/noctx-nonpass.txt ] && t env EXTRA="--case-timeout 300" bash g.sh ~/rerun-r9/alone/noctx $L/noctx-nonpass.txt * 64 1
[ -s lists/single-all-nonpass.txt ] && t env EXTRA="--case-timeout 300" bash g.sh ~/rerun-r9/alone/single $L/single-all-nonpass.txt * 64 1
for s in gles2 gles3 gles31; do [ -s lists/es-$s-nonpass.txt ] && t env EXTRA="--case-timeout 300" bash g.sh ~/rerun-r9/alone/es-$s $L/es-$s-nonpass.txt * 256 1; done
for s in gles2-khr-main gles3-khr-main gles31-khr-main gles32-khr-main gles32-khr-glesext; do
  [ -s lists/es-$s-nonpass.txt ] && t env EXTRA="--case-timeout 300" bash g.sh ~/rerun-r9/alone/es-$s $L/es-$s-nonpass.txt * 64 1
done
# --- WebGL pages alone
t sh webgl-alone.sh ~/rerun-r9/alone/webgl2 $L/webgl-gles3-nonpass.txt
t sh webgl-alone.sh ~/rerun-r9/alone/webgl2 $L/webgl-conf2-nonpass.txt
t sh webgl-alone.sh ~/rerun-r9/alone/webgl1 $L/webgl-webgl1-nonpass.txt --webgl-version=1.0.4
# --- dEQP-EGL non-pass in mustpass (execution) order (egl-run.sh resumes after the last started case in list order)
M=~/rerun-r2/cts/external/openglcts/data/gl_cts/data/mustpass/egl/aosp_mustpass/main/egl-main.txt
grep -Fxf lists/egl-nonpass.txt $M > lists/egl-nonpass-ordered.txt
if [ -s lists/egl-nonpass-ordered.txt ]; then
  ~/hosttools/enter Xvfb :181 -screen 0 1280x1024x24 -nolisten tcp > ~/rerun-r9/xvfb181b.log 2>&1 &
  XP=$!; sleep 3
  export DISPLAY=:181; t bash egl-run.sh ~/rerun-r9/alone/egl $L/egl-nonpass-ordered.txt; unset DISPLAY
  kill $(pgrep -P $XP) $XP 2>/dev/null
fi
echo PHASE3-DONE >> phase3.times
