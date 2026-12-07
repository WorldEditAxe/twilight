#!/bin/sh
# Builds the desktop libraries on the Rust engine and the names programs load them under.
#
#   <out>/libtwilight.so            the one library: gl*, egl*, glX*, twilight_* (soname libGL.so.1: every name below
#                                   is a symlink to it, so the dynamic linker loads one copy, see tools/native/build.sh)
#   <out>/libEGL.so.1 libEGL.so libGL.so.1 libGL.so libOpenGL.so.0 libOpenGL.so libGLESv2.so.2 libGLESv2.so libGLESv1_CM.so.1 libGLESv1_CM.so
#   <out>/libGLX.so.0 libGLX.so     symlinks to it
#   <out>/twilight-gpu              the GPU process the library starts (crates/gpu-remote; without it, or with
#                                   TWILIGHT_GPU_PROCESS=0, Dawn runs in the program's process)
#   <out>/libtwilight_vklayer.so    the Vulkan layer that keeps the driver from inlining explosive call graphs
#                                   (crates/vk-inline-guard), loaded by whichever process runs Dawn
#   <out>/glvnd/libGLX_twilight.so.0, libEGL_twilight.so.0, 50_twilight.json
#                                   the libglvnd vendor library (a second build of the library with TWILIGHT_GLVND=1,
#                                   when the glvnd headers exist; see tools/native/README.md for its use)
#
# Usage: native/build-libs.sh [out-dir]    (default: <target dir>/native)
# Environment: CARGO_TARGET_DIR, DAWN_DIR (libwebgpu_dawn.so, found through the rpath), TWILIGHT_NATIVE_PREFIX
# (a `dpkg -x` prefix with the X11 / wayland / glvnd headers; ~/hosttools/root/usr is tried too), NO_GLVND=1.
set -e
here=$(cd "$(dirname "$0")" && pwd)
crate=$(cd "$here/.." && pwd)
tgt=${CARGO_TARGET_DIR:-$crate/../../target}
out=${1:-$tgt/native}
mkdir -p "$out"
out=$(cd "$out" && pwd)

(cd "$crate" && cargo build -p platform-desktop -p gpu-remote -p vk-inline-guard --release)
cp "$tgt/release/libGL.so" "$out/libtwilight.so"
cp "$tgt/release/twilight-gpu" "$tgt/release/libtwilight_vklayer.so" "$out/"
for l in libEGL.so.1 libEGL.so libGL.so.1 libGL.so libOpenGL.so.0 libOpenGL.so libGLESv2.so.2 libGLESv2.so libGLESv1_CM.so.1 libGLESv1_CM.so libGLX.so.0 libGLX.so; do
    ln -sf libtwilight.so "$out/$l"
done
echo "built $out/libtwilight.so (+ library names)"

[ -z "$NO_GLVND" ] || exit 0
if (cd "$crate" && TWILIGHT_GLVND=1 CARGO_TARGET_DIR="$tgt-glvnd" cargo build -p platform-desktop --release) 2>"$out/glvnd-build.log"; then
    mkdir -p "$out/glvnd"
    cp "$tgt-glvnd/release/libGL.so" "$out/glvnd/libtwilight-glvnd.so"
    cp "$out/twilight-gpu" "$out/libtwilight_vklayer.so" "$out/glvnd/"
    ln -sf libtwilight-glvnd.so "$out/glvnd/libGLX_twilight.so.0"
    ln -sf libtwilight-glvnd.so "$out/glvnd/libEGL_twilight.so.0"
    cat > "$out/glvnd/50_twilight.json" <<EOF
{
    "file_format_version" : "1.0.0",
    "ICD" : {
        "library_path" : "$out/glvnd/libEGL_twilight.so.0"
    }
}
EOF
    echo "built $out/glvnd (libGLX_twilight.so.0, libEGL_twilight.so.0, 50_twilight.json)"
else
    echo "build-libs.sh: no glvnd vendor library (see $out/glvnd-build.log)" >&2
fi
