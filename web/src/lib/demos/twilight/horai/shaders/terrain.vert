#version 460 core
// The island: its top (a polar grid on the height function) and the rock hanging below, one mesh.
#include "common.glsl"

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aKind;   // x: 0 top, 1 underside; y: the footpath

out vec3 vWorld;
out vec3 vNormal;
out vec2 vKind;

void main() {
  vWorld = aPosition;
  vNormal = aNormal;
  vKind = aKind;
  gl_Position = uViewProj * vec4(aPosition, 1.0);
}
