#!/bin/bash
# phase3b.sh: phase 3 continued (phase3.sh's inline Python was mangled by shell quoting when written; it ran only the Piglit
# alone + bitonic steps). Non-pass lists, KHR-Single dvec supplement, glcts/WebGL/EGL non-pass reruns alone -> alone/.
cd ~/rerun-r9
export TMPDIR=$HOME/rerun-r9/tmp
L=$HOME/rerun-r9/lists
t() { local s=$(date +%s); "$@"; echo "$(date -u +%FT%TZ) $(( $(date +%s) - s )) s: $*" >> ~/rerun-r9/phase3.times; }
mkdir -p alone lists
python3 - <<'PY'
import csv, json
OK = ('Pass', 'NotSupported', 'QualityWarning', 'CompatibilityWarning')
def nonpass(p):
    return [r[0] for r in csv.reader(open(p)) if r and r[0] != 'case' and r[1] not in OK]
def w(n, l): open(n, 'w').write(''.join(c + '\n' for c in l))
for s in ['gles2', 'gles3', 'gles31', 'gles2-khr-main', 'gles3-khr-main', 'gles31-khr-main', 'gles32-khr-main', 'gles32-khr-glesext']:
    w(f'lists/es-{s}-nonpass.txt', nonpass(f'es/{s}/results.csv'))
w('lists/khr-nonpass.txt', nonpass('full/khr/results.csv'))
w('lists/noctx-nonpass.txt', nonpass('khrx/noctx/results.csv'))
w('lists/single-nonpass.txt', nonpass('khrx/single/results.csv'))
w('lists/egl-nonpass.txt', nonpass('egl/results.csv'))
T = '/home/agent/wgpu2ogl-cts/cts/WebGL/sdk/tests/'
for n, f in (('gles3', 'full/webgl/gles3.json'), ('conf2', 'full/webgl/conf2.json'), ('webgl1', 'full/webgl/webgl1.json')):
    w(f'lists/webgl-{n}-nonpass.txt', [r['file'].replace(T, '') for r in json.load(open(f)) if not (r.get('done') and r['fail'] == 0 and not r.get('errors'))])
PY
wc -l lists/*nonpass.txt > lists/nonpass-counts.txt
cp ~/rerun-r8/lists/single46-supp.txt lists/single46-supp.txt
t bash g.sh ~/rerun-r9/khrx/single-supp $L/single46-supp.txt '*' 64 6
python3 - <<'PY'
import csv
OK = ('Pass', 'NotSupported', 'QualityWarning', 'CompatibilityWarning')
open('lists/single-supp-nonpass.txt', 'w').write(''.join(r[0] + '\n' for r in csv.reader(open('khrx/single-supp/results.csv')) if r and r[0] != 'case' and r[1] not in OK))
PY
cat lists/single-nonpass.txt lists/single-supp-nonpass.txt > lists/single-all-nonpass.txt
[ -s lists/khr-nonpass.txt ] && t env EXTRA="--case-timeout 300" bash g.sh ~/rerun-r9/alone/khr $L/khr-nonpass.txt '*' 64 1
[ -s lists/noctx-nonpass.txt ] && t env EXTRA="--case-timeout 300" bash g.sh ~/rerun-r9/alone/noctx $L/noctx-nonpass.txt '*' 64 1
[ -s lists/single-all-nonpass.txt ] && t env EXTRA="--case-timeout 300" bash g.sh ~/rerun-r9/alone/single $L/single-all-nonpass.txt '*' 64 1
for s in gles2 gles3 gles31; do [ -s lists/es-$s-nonpass.txt ] && t env EXTRA="--case-timeout 300" bash g.sh ~/rerun-r9/alone/es-$s $L/es-$s-nonpass.txt '*' 256 1; done
for s in gles2-khr-main gles3-khr-main gles31-khr-main gles32-khr-main gles32-khr-glesext; do
  [ -s lists/es-$s-nonpass.txt ] && t env EXTRA="--case-timeout 300" bash g.sh ~/rerun-r9/alone/es-$s $L/es-$s-nonpass.txt '*' 64 1
done
[ -s lists/webgl-gles3-nonpass.txt ] && t sh webgl-alone.sh ~/rerun-r9/alone/webgl2 $L/webgl-gles3-nonpass.txt
[ -s lists/webgl-conf2-nonpass.txt ] && t sh webgl-alone.sh ~/rerun-r9/alone/webgl2 $L/webgl-conf2-nonpass.txt
[ -s lists/webgl-webgl1-nonpass.txt ] && t sh webgl-alone.sh ~/rerun-r9/alone/webgl1 $L/webgl-webgl1-nonpass.txt --webgl-version=1.0.4
M=~/rerun-r2/cts/external/openglcts/data/gl_cts/data/mustpass/egl/aosp_mustpass/main/egl-main.txt
grep -Fxf lists/egl-nonpass.txt $M > lists/egl-nonpass-ordered.txt
if [ -s lists/egl-nonpass-ordered.txt ]; then
  ~/hosttools/enter Xvfb :181 -screen 0 1280x1024x24 -nolisten tcp > ~/rerun-r9/xvfb181b.log 2>&1 &
  XP=$!; sleep 3
  export DISPLAY=:181; t bash egl-run.sh ~/rerun-r9/alone/egl $L/egl-nonpass-ordered.txt; unset DISPLAY
  kill $(pgrep -P $XP) $XP 2>/dev/null
fi
echo PHASE3-DONE >> phase3.times
