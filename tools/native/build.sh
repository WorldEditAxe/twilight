#!/bin/sh
# Builds the native shim: <out>/libtwilight-native.so plus the library names programs load
# (libEGL.so.1, libGL.so.1, libOpenGL.so.0, libGLESv2.so.2) as symlinks to it, the in-process
# engine <out>/libtwilight-inproc.so (when libnode is available) and the libglvnd vendor libraries
# <out>/glvnd/libGLX_twilight.so.0 / libEGL_twilight.so.0 with their EGL vendor file (when the
# glvnd headers are available).
# Usage: tools/native/build.sh [out-dir]   (default: tools/native/build)
# Generates gen/glstubs.inc and gen/commands.json from gl.xml first when they are missing
# (gl.xml: $GL_XML, or downloaded to gen/gl.xml at the revision tools/glcts uses).
# GLX (src/glx.cpp) needs the Xlib, MIT-SHM and Xlib-XCB headers (libx11-dev, libxext-dev, libx11-xcb-dev); without them the
# library has EGL only.
set -e
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${1:-$here/build}
GL_XML_URL=https://raw.githubusercontent.com/KhronosGroup/OpenGL-Registry/7d0cb181dace7461bc4f26650fec71efeacc18a5/xml/gl.xml
if [ ! -f "$here/gen/glstubs.inc" ] || [ ! -f "$here/gen/commands.json" ] || [ "$here/gen.mjs" -nt "$here/gen/glstubs.inc" ]; then
    xml=${GL_XML:-$here/gen/gl.xml}
    if [ ! -f "$xml" ]; then
        mkdir -p "$here/gen"
        curl -sSfL -o "$xml" "$GL_XML_URL"
    fi
    node "$here/gen.mjs" "$xml"
fi
mkdir -p "$out"
CXX=${CXX:-g++}
CXXFLAGS="-std=c++17 -O2 -g -fPIC -fvisibility=hidden -Wall -Wno-unused-function -Wno-unused-parameter"
srcs="$here/src/bridge.cpp $here/src/egl.cpp $here/src/present.cpp"
libs="-lpthread -ldl"
xlibs="-lX11 -lXext -lX11-xcb -lxcb"
if printf '#include <X11/Xlib.h>\n#include <X11/extensions/XShm.h>\n#include <X11/Xlib-xcb.h>\nint main(void){return 0;}\n' | $CXX -x c++ - -o /dev/null $xlibs >/dev/null 2>&1; then
    srcs="$srcs $here/src/glx.cpp"
    libs="$libs $xlibs"
    CXXFLAGS="$CXXFLAGS -DWB_HAVE_GLX"
else
    echo "build.sh: no Xlib / MIT-SHM headers: building without GLX" >&2
fi
# EGL Wayland window surfaces (libwayland-dev).
if printf '#include <wayland-client.h>\nint main(void){return 0;}\n' | $CXX -x c++ - -o /dev/null -lwayland-client >/dev/null 2>&1; then
    libs="$libs -lwayland-client"
    xlibs="$xlibs -lwayland-client"
    CXXFLAGS="$CXXFLAGS -DWB_HAVE_WAYLAND"
else
    echo "build.sh: no Wayland headers: EGL without the Wayland platform" >&2
fi
$CXX $CXXFLAGS -shared -Wl,-soname,libtwilight-native.so -Wl,--no-undefined -Wl,--version-script,"$here/src/exports.map" \
    -o "$out/libtwilight-native.so" $srcs $libs
for l in libEGL.so.1 libEGL.so libGL.so.1 libGL.so libOpenGL.so.0 libOpenGL.so libGLESv2.so.2 libGLESv2.so libGLX.so.0 libGLX.so; do
    ln -sf libtwilight-native.so "$out/$l"
done
echo "built $out/libtwilight-native.so"

# In-process engine: Node embedded in the program (libnode).
nodeinc=${NODE_INCLUDE:-/usr/include/node}
if [ -f "$nodeinc/node.h" ] && printf 'int main(void){return 0;}\n' | $CXX -x c++ - -o /dev/null -lnode -luv >/dev/null 2>&1; then
    $CXX $CXXFLAGS -shared -I"$nodeinc" -DTWILIGHT_ROOT_DEFAULT="\"$root\"" -Wl,-soname,libtwilight-inproc.so -Wl,--no-undefined \
        -o "$out/libtwilight-inproc.so" "$here/src/inproc.cpp" -lnode -luv -lpthread
    echo "built $out/libtwilight-inproc.so"
else
    echo "build.sh: no libnode headers / library: no in-process engine (server mode only)" >&2
fi

# libglvnd vendor libraries.
if [ -f /usr/include/glvnd/libglxabi.h ] && [ -f /usr/include/glvnd/libeglabi.h ] && [ -f "$here/src/glvnd.cpp" ]; then
    mkdir -p "$out/glvnd"
    gsrcs="$here/src/bridge.cpp $here/src/egl.cpp $here/src/present.cpp $here/src/glvnd.cpp"
    gflags="$CXXFLAGS -DWB_GLVND"
    glibs="-lpthread -ldl"
    case "$srcs" in *glx.cpp*) gsrcs="$gsrcs $here/src/glx.cpp"; gflags="$gflags -DWB_HAVE_GLX"; glibs="$glibs $xlibs";; esac
    $CXX $gflags -shared -Wl,-Bsymbolic -Wl,-soname,libtwilight-glvnd.so -Wl,--no-undefined -Wl,--version-script,"$here/src/glvnd.map" \
        -o "$out/glvnd/libtwilight-glvnd.so" $gsrcs $glibs
    ln -sf libtwilight-glvnd.so "$out/glvnd/libGLX_twilight.so.0"
    ln -sf libtwilight-glvnd.so "$out/glvnd/libEGL_twilight.so.0"
    if [ -f "$out/libtwilight-inproc.so" ]; then ln -sf ../libtwilight-inproc.so "$out/glvnd/libtwilight-inproc.so"; fi
    cat > "$out/glvnd/50_twilight.json" <<EOF
{
    "file_format_version" : "1.0.0",
    "ICD" : {
        "library_path" : "$out/glvnd/libEGL_twilight.so.0"
    }
}
EOF
    echo "built $out/glvnd (libGLX_twilight.so.0, libEGL_twilight.so.0, 50_twilight.json)"
fi
