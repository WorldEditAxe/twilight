#version 320 es
#include "frame.glsl"

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;        // x: bare rock 0..1
layout(location = 3) in vec4 aExtra;     // distance from the water's edge, water level, meadow, canopy shade

out vec3 vWorld;
out vec3 vNormal;
out vec4 vExtra;
out float vRock;

void main() {
  vWorld = aPosition;
  vNormal = aNormal;
  vExtra = aExtra;
  vRock = aUv.x;
  gl_Position = uViewProj * vec4(aPosition, 1.0);
}
