#!/bin/sh
# Writes the WGSL Twilight generates from the two GLSL compute shaders: out/raytrace.wgsl and out/resolve.wgsl,
# and copies the GLSL they come from next to them (out/raytrace.comp, out/resolve.comp).
# TWILIGHT_DUMP_WGSL=1 makes the library print every shader module it builds to stderr (gl-core/src/programs/stage_module.rs);
# the program creates raytrace.comp's program first, resolve.comp's second.
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$here/out"
TWILIGHT_DUMP_WGSL=1 "$here/run-twilight.sh" -q -w 16 -h 16 -s 1 -o /dev/null > /dev/null 2> "$here/out/dump.stderr" || { cat "$here/out/dump.stderr"; exit 1; }
awk -v dir="$here/out" '
    /^Twilight: module wgsl / { n++; out = dir "/" (n == 1 ? "raytrace" : "resolve") ".wgsl"; printf "" > out; next }
    out { print > out }
' "$here/out/dump.stderr"
cp "$here/raytrace.comp" "$here/resolve.comp" "$here/out/"
wc -l "$here/out/raytrace.comp" "$here/out/raytrace.wgsl" "$here/out/resolve.comp" "$here/out/resolve.wgsl"
