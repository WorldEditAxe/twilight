# dEQP target for twilight: GL contexts come from tools/glcts/server.mjs through an RPC bridge, or, selected at run
# time with WGPU2OGL_GLCTS_ENGINE=rust, from the Rust engine's libGL.so.1 loaded in-process (platform/wgpuRust.cpp).
# Install by symlinking this directory to <VK-GL-CTS>/targets/wgpu and configure with -DDEQP_TARGET=wgpu.
message("*** Using twilight RPC bridge / Rust engine target")
set(DEQP_TARGET_NAME "twilight")

get_filename_component(WGPU2OGL_TARGET_DIR "${CMAKE_CURRENT_LIST_DIR}" REALPATH)
get_filename_component(WGPU2OGL_PLATFORM_DIR "${WGPU2OGL_TARGET_DIR}/../platform" ABSOLUTE)

set(TCUTIL_PLATFORM_SRCS
	${WGPU2OGL_PLATFORM_DIR}/tcuWgpuPlatform.cpp
	${WGPU2OGL_PLATFORM_DIR}/wgpuBridge.cpp
	${WGPU2OGL_PLATFORM_DIR}/wgpuBridge.hpp
	${WGPU2OGL_PLATFORM_DIR}/wgpuGLStubs.inl
	${WGPU2OGL_PLATFORM_DIR}/wgpuRust.cpp
	${WGPU2OGL_PLATFORM_DIR}/wgpuRust.hpp
	)

# dlopen of the Rust engine
set(DEQP_PLATFORM_LIBRARIES ${CMAKE_DL_LIBS})
