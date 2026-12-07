# The OpenGL 4.6 raytracer, built twice from one source:
#
#   make mesa       raytracer-mesa      linked to the system libEGL / libGL (glvnd + Mesa)
#   make twilight   raytracer-twilight  linked to Twilight's libEGL.so.1 / libGL.so.1 (OpenGL 4.6 on WebGPU: Dawn),
#                                       with an rpath to them (TWILIGHT_LIB), so it needs no wrapper
#   make run-mesa / run-twilight / check
#
# The Khronos headers are in third_party/include; the GL entry points are loaded with eglGetProcAddress, so neither
# build links against a GL loader.

CC       ?= cc
CFLAGS   ?= -O2 -g -std=gnu11 -Wall -Wextra -Wno-unused-parameter
INCLUDES  = -Ithird_party/include

# Twilight's libraries: the directory libGL.so.1 and its symlinks (libEGL.so.1, ...) are in. build-twilight.sh makes it.
TWILIGHT_LIB ?= $(abspath ../../target/release)

all: raytracer-mesa raytracer-twilight

shaders.h: raytrace.comp resolve.comp
	( for f in raytrace resolve; do \
	    echo "static const char $${f}_comp_src[] ="; \
	    sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' -e 's/^/"/' -e 's/$$/\\n"/' $$f.comp; \
	    echo ";"; \
	  done ) > $@

raytracer-mesa: raytracer.c shaders.h
	$(CC) $(CFLAGS) $(INCLUDES) -o $@ raytracer.c -l:libEGL.so.1 -l:libGL.so.1 -lm

raytracer-twilight: raytracer.c shaders.h
	$(CC) $(CFLAGS) $(INCLUDES) -o $@ raytracer.c -L$(TWILIGHT_LIB) -Wl,--disable-new-dtags -Wl,-rpath,$(TWILIGHT_LIB) \
	    -l:libEGL.so.1 -l:libGL.so.1 -lm

mesa: raytracer-mesa
twilight: raytracer-twilight

run-mesa: raytracer-mesa
	./run-mesa.sh

run-twilight: raytracer-twilight
	./run-twilight.sh

check: all
	./check.sh

clean:
	rm -f raytracer-mesa raytracer-twilight shaders.h out/*.png

.PHONY: all mesa twilight run-mesa run-twilight check clean
