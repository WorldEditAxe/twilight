# The frame probes of twb: build/libtwprobe.so (OpenGL, LD_PRELOAD) and build/libVkLayer_twb_probe.so + its manifest (Vulkan layer).
# VKINC: a directory holding vulkan/vulkan_core.h and vulkan/vk_layer.h (SDL2's source tree ships both).
VKINC ?= $(firstword $(wildcard inc) $(wildcard /home/agent/vkq/sdl2-src/SDL2-2.32.10/src/video/khronos) /usr/include)
CC    ?= gcc
CFLAGS ?= -O2 -g0
CFLAGS += -std=gnu11 -Wall -Wextra -Wno-unused-function -Wno-missing-field-initializers -fPIC -fvisibility=hidden

all: build/libtwprobe.so build/libVkLayer_twb_probe.so build/VkLayer_twb_probe.json

build/libtwprobe.so: twb_gl.c twb_frames.h
	@mkdir -p build
	$(CC) $(CFLAGS) -fvisibility=default -shared -o $@ twb_gl.c -ldl -lpthread

build/libVkLayer_twb_probe.so: twb_vk.c twb_frames.h
	@mkdir -p build
	$(CC) $(CFLAGS) -I$(VKINC) -shared -o $@ twb_vk.c -ldl -lpthread

build/VkLayer_twb_probe.json:
	@mkdir -p build
	printf '%s\n' '{ "file_format_version": "1.2.0", "layer": { "name": "VK_LAYER_TWB_probe", "type": "GLOBAL",' \
	  '  "library_path": "./libVkLayer_twb_probe.so", "api_version": "1.3.0", "implementation_version": "1",' \
	  '  "description": "twb frame probe (frame times, picture, headless surfaces)",' \
	  '  "functions": { "vkNegotiateLoaderLayerInterfaceVersion": "vkNegotiateLoaderLayerInterfaceVersion" } } }' > $@

clean:
	rm -rf build
.PHONY: all clean
