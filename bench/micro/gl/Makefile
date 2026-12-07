# glbench: C++17, EGL only (the GL entry points are loaded with eglGetProcAddress, nothing links a GL loader).
#   make            build/glbench, and ../../../examples/drawcalls/drawcalls-gl (the call-overhead tests `twb run micro/gl` merges in)
# The Khronos headers are those of examples/raytracer (third_party/include).
CXX      ?= g++
CXXFLAGS ?= -O2 -g0
INCLUDES ?= -I../../../examples/raytracer/third_party/include
CXXFLAGS += -std=c++17 -Wall -Wno-unused-function $(INCLUDES)
LIBS      = -l:libEGL.so.1 -lpthread

SRC := $(wildcard src/*.cpp)
OBJ := $(patsubst src/%.cpp,build/obj/%.o,$(SRC))

all: build/glbench drawcalls

build/glbench: $(OBJ)
	$(CXX) -o $@ $(OBJ) $(LIBS)

build/obj/%.o: src/%.cpp src/bench.h src/gl_funcs.inc
	@mkdir -p build/obj
	$(CXX) $(CXXFLAGS) -c -o $@ $<

drawcalls:
	$(MAKE) -C ../../../examples/drawcalls gl

# src/gl_funcs.inc is generated from the Khronos header
src/gl_funcs.inc: ../../../examples/raytracer/third_party/include/GL/glcorearb.h tools/gen_gl_funcs.py
	python3 -I tools/gen_gl_funcs.py $< > $@

clean:
	rm -rf build

.PHONY: all clean drawcalls
