#version 460 core
// The lake and the stream: the island's own vertices where the ground is below 0, flattened to the water level. The
// ground's height comes along as the water's depth.
#include "common.glsl"

layout(location = 0) in vec3 aPosition;

out vec3 vWorld;
out float vDepth;

void main() {
  vWorld = vec3(aPosition.x, 0.0, aPosition.z);
  vDepth = -aPosition.y;
  gl_Position = uViewProj * vec4(vWorld, 1.0);
}
