/* The depth_clamp.c tests with the device's depth-clip-control feature switched off (TWILIGHT_DISABLE_FEATURES, read when
 * the device is created), so that GL_DEPTH_CLAMP runs on the emulation of devices without the feature: the vertex stage
 * compresses the clip depth, the fragment stage restores and clamps it. */
#include <stdlib.h>

/* Before the test registrations (default priority) and main(), which creates the context. */
__attribute__((constructor(101))) static void disable_depth_clip_control(void) { setenv("TWILIGHT_DISABLE_FEATURES", "depth-clip-control", 1); }

#define DEPTH_CLAMP_EXPECT_EMULATED 1
#include "depth_clamp.c"
