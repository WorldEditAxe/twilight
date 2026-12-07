#!/bin/bash
# fetch.sh DEST: builds the test program (SDL2 headers and library of the vkQuake tree: TWB_SDL_PREFIX)
set -eu
dest=$1
here=$(cd "$(dirname "$0")" && pwd)
sdl=${TWB_SDL_PREFIX:-/home/agent/vkq/sdl2dev}
gcc -O2 -o "$dest/sdlgl" "$here/../../probe/test/sdlgl.c" -I"$sdl/include/SDL2" -L"$sdl/lib" -lSDL2 -Wl,-rpath,"$sdl/lib" -lm
