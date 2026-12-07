#version 460 core
// The waterfall: a ribbon from the stream's lip down into space, built on the CPU along the water's arc.
#include "common.glsl"

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec2 aUv;   // x: across -1..1, y: down 0..1

out vec3 vWorld;
out vec2 vUv;

void main() {
  vec3 p = aPosition;
  // The wind takes the falling water further the longer it has fallen.
  p.xz += windAt(p) * aUv.y * aUv.y * 9.0;
  vWorld = p;
  vUv = aUv;
  gl_Position = uViewProj * vec4(p, 1.0);
}
