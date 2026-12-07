# drawcalls: a benchmark of OpenGL call overhead, built twice from one source (as examples/raytracer is):
#
#   make mesa       drawcalls-mesa      linked to the system libEGL / libGL (glvnd + Mesa)
#   make twilight   drawcalls-twilight  linked to Twilight's libEGL.so.1 / libGL.so.1, with an rpath to them (TWILIGHT_LIB)
#   make run-mesa / run-twilight / check
#
# The Khronos headers are those of examples/raytracer (third_party/include); the GL entry points are loaded with
# eglGetProcAddress, so neither build links against a GL loader.

CC       ?= cc
CFLAGS   ?= -O2 -g -std=gnu11 -Wall -Wextra -Wno-unused-parameter
INCLUDES ?= -I../raytracer/third_party/include

# Twilight's libraries: the directory libGL.so.1 and its symlinks (libEGL.so.1, ...) are in. build-twilight.sh makes it.
TWILIGHT_LIB ?= $(abspath ../../target/release)

all: drawcalls-mesa drawcalls-twilight

drawcalls-mesa: drawcalls.c
	$(CC) $(CFLAGS) $(INCLUDES) -o $@ drawcalls.c -l:libEGL.so.1 -l:libGL.so.1

drawcalls-twilight: drawcalls.c
	$(CC) $(CFLAGS) $(INCLUDES) -o $@ drawcalls.c -L$(TWILIGHT_LIB) -Wl,--disable-new-dtags -Wl,-rpath,$(TWILIGHT_LIB) \
	    -l:libEGL.so.1 -l:libGL.so.1

# One binary without an rpath, for comparing implementations on one GPU (run-gpu.sh picks the libraries with
# LD_LIBRARY_PATH): NVIDIA's own OpenGL, or a Twilight library directory.
drawcalls-gl: drawcalls.c
	$(CC) $(CFLAGS) $(INCLUDES) -o $@ drawcalls.c -l:libEGL.so.1 -l:libGL.so.1

mesa: drawcalls-mesa
twilight: drawcalls-twilight
gl: drawcalls-gl

run-mesa: drawcalls-mesa
	./run-mesa.sh

run-twilight: drawcalls-twilight
	./run-twilight.sh

check: all
	./check.sh

clean:
	rm -f drawcalls-mesa drawcalls-twilight drawcalls-gl out/*

.PHONY: all gl mesa twilight run-mesa run-twilight check clean
