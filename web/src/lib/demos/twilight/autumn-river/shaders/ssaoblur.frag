#version 320 es
// Smooths the occlusion over 4 x 4 pixels, but not across edges in depth.
#include "frame.glsl"

layout(binding = 0) uniform sampler2D uOcclusion;
layout(binding = 1) uniform sampler2D uDepthTex;

in vec2 vUv;
out vec4 outColor;

void main() {
  vec2 texel = 1.0 / vec2(textureSize(uOcclusion, 0));
  float centre = linearDepth(textureLod(uDepthTex, vUv, 0.0).r);
  float sum = 0.0, weight = 0.0;
  for (int y = -1; y <= 2; y++) for (int x = -1; x <= 2; x++) {
    vec2 uv = vUv + (vec2(float(x), float(y)) - 0.5) * texel;
    float d = linearDepth(textureLod(uDepthTex, uv, 0.0).r);
    float w = 1.0 / (1e-3 + abs(d - centre) / centre * 40.0);
    sum += textureLod(uOcclusion, uv, 0.0).r * w;
    weight += w;
  }
  outColor = vec4(sum / weight);
}
