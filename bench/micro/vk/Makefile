# vkbench: C++17, the Vulkan loader only. `make` builds build/vkbench and build/shaders/*.spv.
#   make VKINC=/path/to/include GLSLANG=/path/to/glslangValidator
# VKINC holds vulkan/vulkan_core.h (Vulkan headers 1.3.2xx or newer); libvulkan.so.1 is dlopened at run time (VKBENCH_LOADER).
VKINC    ?= $(firstword $(wildcard inc) $(wildcard $(HOME)/hosttools/root/usr/include) /usr/include)
GLSLANG  ?= $(firstword $(wildcard tools/glslangValidator) glslangValidator)
CXX      ?= g++
CXXFLAGS ?= -O2 -g0
CXXFLAGS += -std=c++17 -Wall -Wno-unused-function -I$(VKINC)
LIBS      = -ldl -lpthread   # no -lvulkan: the loader is dlopened (src/vkload.h says why)

SRC     := $(wildcard src/*.cpp)
OBJ     := $(patsubst src/%.cpp,build/obj/%.o,$(SRC))
SHADERS := $(wildcard shaders/*.comp shaders/*.vert shaders/*.frag shaders/*.mesh shaders/*.task)
SPV     := $(patsubst shaders/%,build/shaders/%.spv,$(SHADERS))

all: build/vkbench $(SPV)

build/vkbench: $(OBJ)
	$(CXX) -o $@ $(OBJ) $(LIBS)

build/obj/%.o: src/%.cpp src/bench.h src/vkload.h src/vkfuncs.inc
	@mkdir -p build/obj
	$(CXX) $(CXXFLAGS) -c -o $@ $<

# shader names keep their stage suffix (blur.comp -> blur.comp.spv); benchmarks load "blur.comp"
build/shaders/%.spv: shaders/% $(wildcard shaders/*.glsl)
	@mkdir -p build/shaders
	$(GLSLANG) -V --target-env vulkan1.3 -o $@ $< > build/shaders/$*.log || (cat build/shaders/$*.log; false)

clean:
	rm -rf build

.PHONY: all clean
