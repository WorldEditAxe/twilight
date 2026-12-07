#version 320 es
// Lays the half-resolution fog over the scene: of the four fog samples around a pixel, the ones computed for a
// depth like the pixel's own count most (so the mist behind a branch does not leak onto the branch).
// Blended as: scene * a + rgb.
#include "frame.glsl"

layout(binding = 0) uniform sampler2D uFog;
layout(binding = 1) uniform sampler2D uFogDistance;
layout(binding = 2) uniform sampler2D uDistance;

in vec2 vUv;
out vec4 outColor;

void main() {
  vec2 size = vec2(textureSize(uFog, 0));
  vec2 at = vUv * size - 0.5;
  vec2 base = floor(at), f = at - base;
  float dist = textureLod(uDistance, vUv, 0.0).r;
  vec4 sum = vec4(0.0);
  float weight = 0.0;
  for (int i = 0; i < 4; i++) {
    vec2 o = vec2(float(i & 1), float(i >> 1));
    vec2 uv = (base + o + 0.5) / size;
    float d = textureLod(uFogDistance, uv, 0.0).r;
    float w = (o.x > 0.5 ? f.x : 1.0 - f.x) * (o.y > 0.5 ? f.y : 1.0 - f.y);
    w *= 1.0 / (0.02 + abs(d - dist) / max(dist, 0.1));
    sum += textureLod(uFog, uv, 0.0) * w;
    weight += w;
  }
  outColor = sum / max(weight, 1e-5);
}
