#!/usr/bin/env bash
# Builds SDL2 for a program running in a web page on Twilight: a static libSDL2.a (wasm32, wasi-libc) with this
# folder's video and audio drivers (src/), no threads, no dynamic API, into $PREFIX/{include/SDL2,lib}.
#
#   build-sdl2.sh WORK PREFIX CC
#
# WORK holds the download and the objects; CC is wasi-sdk's clang. Used by the ports' build.sh (prboom-plus, ioquake3, glmark2).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="$1"
PREFIX="$2"
CC="$3"
JOBS="${JOBS:-$(nproc)}"

SDL2_VERSION=2.32.10
SDL2_URL=https://github.com/libsdl-org/SDL/releases/download/release-$SDL2_VERSION/SDL2-$SDL2_VERSION.tar.gz
SDL2_SHA=5f5993c530f084535c65a6879e9b26ad441169b3e25d789d83287040a9ca5165

# Up to date when newer than every file of this folder.
if [ -f "$PREFIX/lib/libSDL2.a" ] && [ -z "$(find "$HERE" -type f -newer "$PREFIX/lib/libSDL2.a" | head -1)" ]; then exit 0; fi

mkdir -p "$WORK/dl"
if [ ! -f "$WORK/dl/SDL2.tar.gz" ] || ! echo "$SDL2_SHA  $WORK/dl/SDL2.tar.gz" | sha256sum -c --quiet - 2>/dev/null; then
	curl -fsSL -o "$WORK/dl/SDL2.tar.gz" "$SDL2_URL"
fi
echo "$SDL2_SHA  $WORK/dl/SDL2.tar.gz" | sha256sum -c --quiet -

S="$WORK/SDL2"
rm -rf "$S" "$WORK/sdl2-obj"
mkdir -p "$S" "$WORK/sdl2-obj"
tar xzf "$WORK/dl/SDL2.tar.gz" -C "$S" --strip-components=1
patch -s -d "$S" -p1 < "$HERE/patches/0001-twilight-drivers.patch"
mkdir -p "$S/src/video/twilight" "$S/src/audio/twilight" "$S/src/timer/twilight"
cp "$HERE/src/SDL_twilightvideo.c" "$S/src/video/twilight/"
cp "$HERE/src/SDL_twilightaudio.c" "$S/src/audio/twilight/"
cp "$HERE/src/SDL_twilighttimer.c" "$S/src/timer/twilight/"

# SDL_config.h: the Emscripten configuration's C library part (musl, like wasi-libc), then this platform's drivers.
python3 - "$S/include/SDL_config_emscripten.h" "$S/include/SDL_config.h" <<'EOF'
import sys
src = open(sys.argv[1]).read()
libc = src[src.index('#ifdef __LP64__'):src.index('/* SDL internal assertion support */')]
# wasi-libc lacks these (or has them only as stubs that fail).
for name in ['HAVE_MPROTECT', 'HAVE_SIGACTION', 'HAVE_SA_SIGACTION', 'HAVE_SETJMP', 'HAVE_NANOSLEEP', 'HAVE_SYSCONF',
             'HAVE_SYSCTLBYNAME', 'HAVE_GETAUXVAL', 'HAVE_POLL', 'HAVE_SEM_TIMEDWAIT', 'HAVE_SIGNAL_H', 'HAVE_ALLOCA_H',
             'HAVE_LIBUNWIND_H', 'HAVE_GETPAGESIZE', 'HAVE_DLOPEN', 'HAVE_PTHREAD_SETNAME_NP', 'HAVE_SYS_TYPES_H',
             'HAVE_LINUX_INPUT_H', 'HAVE_MALLOC']:
    libc = libc.replace('#define %s 1' % name, '/* #undef %s */' % name)
out = '''/* SDL_config.h for a program in a web page on Twilight (wasm32, wasi-libc): ports/sdl2/build-sdl2.sh. */
#ifndef SDL_config_h_
#define SDL_config_h_

#include "SDL_platform.h"

''' + libc + '''
#define SDL_CPUINFO_DISABLED 1
#define SDL_HAPTIC_DISABLED 1
#define SDL_HIDAPI_DISABLED 1
#define SDL_JOYSTICK_DISABLED 1
#define SDL_SENSOR_DISABLED 1
#define SDL_THREADS_DISABLED 1
#define SDL_LOADSO_DISABLED 1
#define SDL_POWER_DISABLED 1
#define SDL_FILESYSTEM_DUMMY 1
#define SDL_TIMER_TWILIGHT 1

#define SDL_AUDIO_DRIVER_TWILIGHT 1
#define SDL_AUDIO_DRIVER_DUMMY 1
#define SDL_VIDEO_DRIVER_TWILIGHT 1
#define SDL_VIDEO_DRIVER_DUMMY 1
#define SDL_VIDEO_OPENGL 1
#define SDL_VIDEO_OPENGL_ES2 1
#define SDL_VIDEO_RENDER_OGL 0
#define SDL_VIDEO_RENDER_OGL_ES2 0

#endif /* SDL_config_h_ */
'''
open(sys.argv[2], 'w').write(out)
EOF

CFLAGS=(-O2 -g0 -DNDEBUG -D_GNU_SOURCE -D_WASI_EMULATED_SIGNAL -D_WASI_EMULATED_PROCESS_CLOCKS -D_WASI_EMULATED_MMAN
	-DUSING_GENERATED_CONFIG_H -I"$S/include" -I"$S/src" -I"$HERE/include" -Wno-everything)

SOURCES=$(cd "$S" && ls src/*.c src/atomic/*.c src/audio/*.c src/audio/dummy/*.c src/audio/twilight/*.c \
	src/cpuinfo/*.c src/dynapi/*.c src/events/*.c src/file/*.c src/filesystem/dummy/*.c src/haptic/*.c \
	src/haptic/dummy/*.c src/joystick/*.c src/joystick/dummy/*.c src/loadso/dummy/*.c src/locale/*.c \
	src/locale/dummy/*.c src/misc/*.c src/misc/dummy/*.c src/power/*.c src/render/*.c src/render/software/*.c \
	src/sensor/*.c src/sensor/dummy/*.c src/stdlib/*.c src/thread/*.c src/thread/generic/*.c src/timer/*.c \
	src/timer/twilight/*.c src/video/*.c src/video/dummy/*.c src/video/twilight/*.c src/video/yuv2rgb/*.c)

compile() { # source
	local o="$WORK/sdl2-obj/$(echo "$1" | tr / _).o"
	"$CC" "${CFLAGS[@]}" -c "$S/$1" -o "$o"
}
export -f compile
export CC S WORK
export CFLAGS_STR="${CFLAGS[*]}"
printf '%s\n' $SOURCES | xargs -P "$JOBS" -I{} bash -c 'CFLAGS=($CFLAGS_STR); compile "$@"' _ {}

mkdir -p "$PREFIX/lib" "$PREFIX/include/SDL2"
rm -f "$PREFIX/lib/libSDL2.a"
"$(dirname "$CC")/llvm-ar" rcs "$PREFIX/lib/libSDL2.a" "$WORK"/sdl2-obj/*.o
cp "$S"/include/*.h "$PREFIX/include/SDL2/"
cp "$HERE/include/web.h" "$PREFIX/include/SDL2/twilight_web.h"
cp "$HERE/src/malloc_web.c" "$PREFIX/lib/twilight_malloc.c"
echo "SDL2 $SDL2_VERSION: $PREFIX/lib/libSDL2.a"
