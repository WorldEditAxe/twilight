#!/bin/sh
# Builds both versions, runs each with small counts (-n 200 -r 2), and checks that
#   - drawcalls-mesa links the system libEGL and drawcalls-twilight links Twilight's libEGL / libGL (and, through them,
#     Dawn);
#   - both got an OpenGL 4.6 core context from their own implementation;
#   - every test ran: exit status 0, so no test was UNSUPPORTED (no GL error, no missing entry point).
# Usage: ./check.sh
here=$(cd "$(dirname "$0")" && pwd)
cd "$here" || exit 2
fail=0
bad() { echo "FAIL: $*"; fail=1; }
mkdir -p out

make -s all || exit 2

echo "== linkage"
mesa_egl=$(ldd drawcalls-mesa | awk '/libEGL.so.1/ {print $3}')
tw_egl=$(ldd drawcalls-twilight | awk '/libEGL.so.1|libGL.so.1/ {print $3}' | head -1)
tw_dawn=$(ldd "$tw_egl" 2>/dev/null | awk '/libwebgpu_dawn/ {print $3}')
echo "drawcalls-mesa     -> $mesa_egl"
echo "drawcalls-twilight -> $tw_egl -> $tw_dawn"
case $mesa_egl in /usr/lib/*) ;; *) bad "drawcalls-mesa does not use the system libEGL" ;; esac
case $tw_egl in */target/*) ;; *) bad "drawcalls-twilight does not use Twilight's libEGL" ;; esac
[ -n "$tw_dawn" ] || bad "Twilight's library is not linked to Dawn"

echo "== drawcalls-mesa"
./run-mesa.sh -n 200 -r 2 -j > out/mesa.json 2> out/mesa.log || { cat out/mesa.log; bad "drawcalls-mesa failed"; }
cat out/mesa.log
echo "== drawcalls-twilight"
./run-twilight.sh -n 200 -r 2 -j > out/twilight.json 2> out/twilight.log || { cat out/twilight.log; bad "drawcalls-twilight failed"; }
cat out/twilight.log

grep -q '^GL_VERSION:  4\.6.*Mesa' out/mesa.log || bad "the Mesa run did not get an OpenGL 4.6 Mesa context"
grep -q '^GL_VERSION:  4\.6.*Twilight' out/twilight.log || bad "the Twilight run did not get an OpenGL 4.6 Twilight context"
grep -Eq '^GL_RENDERER: Twilight \[[0-9.]+\] <-> ' out/twilight.log || bad "the Twilight run's renderer is not Twilight"
grep -q '"unsupported"' out/mesa.json && bad "a Mesa test is UNSUPPORTED"
grep -q '"unsupported"' out/twilight.json && bad "a Twilight test is UNSUPPORTED"

echo "== comparison"
python3 -I compare.py out/mesa.json out/twilight.json || bad "compare.py failed"

[ $fail = 0 ] && echo "ALL PASSED" || { echo "FAILURES"; exit 1; }
