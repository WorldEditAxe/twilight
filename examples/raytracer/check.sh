#!/bin/sh
# Builds both versions, renders with each, and checks that
#   - raytracer-mesa links the system libEGL and ran on Mesa, raytracer-twilight links Twilight's libEGL / libGL and
#     (through them) Dawn, and ran on Twilight;
#   - both got an OpenGL 4.6 core context;
#   - both images are the Cornell box (compare.py --check) and agree with each other (compare.py a b).
# Usage: ./check.sh        SPP=<samples> (default 64) WIDTH / HEIGHT (default 512)
here=$(cd "$(dirname "$0")" && pwd)
cd "$here" || exit 2
spp=${SPP:-64}
size="-w ${WIDTH:-512} -h ${HEIGHT:-512}"
fail=0
bad() { echo "FAIL: $*"; fail=1; }
mkdir -p out

make -s all || exit 2

echo "== linkage"
mesa_egl=$(ldd raytracer-mesa | awk '/libEGL.so.1/ {print $3}')
tw_egl=$(ldd raytracer-twilight | awk '/libEGL.so.1|libGL.so.1/ {print $3}' | head -1)
tw_dawn=$(ldd "$tw_egl" 2>/dev/null | awk '/libwebgpu_dawn/ {print $3}')
echo "raytracer-mesa     -> $mesa_egl"
echo "raytracer-twilight -> $tw_egl -> $tw_dawn"
case $mesa_egl in /usr/lib/*) ;; *) bad "raytracer-mesa does not use the system libEGL" ;; esac
case $tw_egl in */target/*) ;; *) bad "raytracer-twilight does not use Twilight's libEGL" ;; esac
[ -n "$tw_dawn" ] || bad "Twilight's library is not linked to Dawn"

echo "== raytracer-mesa"
./run-mesa.sh -q $size -s "$spp" > out/mesa.log 2>&1 || { cat out/mesa.log; bad "raytracer-mesa failed"; }
cat out/mesa.log
echo "== raytracer-twilight"
./run-twilight.sh -q $size -s "$spp" > out/twilight.log 2>&1 || { cat out/twilight.log; bad "raytracer-twilight failed"; }
cat out/twilight.log

grep -q '^GL_VERSION:  4\.6.*Mesa' out/mesa.log || bad "the Mesa run did not get an OpenGL 4.6 Mesa context"
grep -q '^GL_VERSION:  4\.6.*Twilight' out/twilight.log || bad "the Twilight run did not get an OpenGL 4.6 Twilight context"
grep -Eq '^GL_RENDERER: Twilight \[[0-9.]+\] <-> ' out/twilight.log || bad "the Twilight run's renderer is not Twilight"

echo "== images"
python3 -I compare.py --check out/mesa.png || bad "the Mesa image"
python3 -I compare.py --check out/twilight.png || bad "the Twilight image"
python3 -I compare.py out/mesa.png out/twilight.png --min-psnr 30 || bad "the images differ"

[ $fail = 0 ] && echo "ALL PASSED" || { echo "FAILURES"; exit 1; }
