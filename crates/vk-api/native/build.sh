#!/bin/sh
# Builds the window system presenters of the guest driver, each from the GL front ends' present.cpp
# (crates/platform-desktop/native/src, the one source of both) and a glue file of its own:
#
#   <out>/libvulkan_twilight_x11.so      X11 windows, through Xlib and xcb (x11.cpp; libX11, libXext, libxcb)
#   <out>/libvulkan_twilight_wayland.so  Wayland surfaces (wayland.cpp; libwayland-client)
#
# The driver opens them when the first frame is presented to a window of that system (src/present.rs), so neither is
# something it depends on: a program that presents to no window, or to one of the other system, needs neither library.
#
# Usage: native/build.sh <out-dir>
# Environment: CXX, CXXFLAGS, LDFLAGS (the target's, as a recipe has them); WAYLAND_ROOT, a root with wayland-dev in it
# when the system's headers are not the ones to use.
set -e
here=$(cd "$(dirname "$0")" && pwd)
gl=$here/../../platform-desktop/native/src
out=${1:?usage: build.sh <out-dir>}
mkdir -p "$out"
: "${CXX:=c++}"

# <name> <macro that selects the system in present.cpp> <compiler flags> <linker flags> <libraries>
build() {
	name=$1 macro=$2 cflags=$3 ldflags=$4
	shift 4
	for src in "$gl/present.cpp" "$here/$name.cpp"; do
		$CXX $CXXFLAGS $cflags -std=c++17 -O2 -fPIC -fvisibility=hidden -I"$gl" -D"$macro" -c "$src" -o "$out/$name-$(basename "$src" .cpp).o"
	done
	$CXX $LDFLAGS $ldflags -shared -Wl,-soname,libvulkan_twilight_$name.so -o "$out/libvulkan_twilight_$name.so" \
		"$out/$name-present.o" "$out/$name-$name.o" "$@"
}

build x11 WB_HAVE_GLX "" "" -lX11 -lXext -lxcb
if [ -n "${WAYLAND_ROOT:-}" ]; then
	build wayland WB_HAVE_WAYLAND "-idirafter $WAYLAND_ROOT/usr/include" "-L$WAYLAND_ROOT/usr/lib" -lwayland-client
else
	build wayland WB_HAVE_WAYLAND "" "" -lwayland-client
fi
