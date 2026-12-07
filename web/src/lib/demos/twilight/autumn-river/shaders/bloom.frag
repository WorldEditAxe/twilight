#version 320 es
// Bloom: the picture is halved again and again (each level a blur of the one before), then the levels are added back
// up, so that bright things glow widely and softly.
#include "frame.glsl"

layout(binding = 0) uniform sampler2D uSource;
uniform int uMode;        // 0: first halving (tames single hot pixels), 1: halving, 2: doubling
uniform vec2 uTexel;      // one texel of the source

in vec2 vUv;
out vec4 outColor;

vec3 tap(vec2 o) { return textureLod(uSource, vUv + o * uTexel, 0.0).rgb; }

void main() {
  if (uMode == 2) {
    // A 3 x 3 tent.
    vec3 c = tap(vec2(0.0)) * 4.0;
    c += (tap(vec2(-1.0, 0.0)) + tap(vec2(1.0, 0.0)) + tap(vec2(0.0, -1.0)) + tap(vec2(0.0, 1.0))) * 2.0;
    c += tap(vec2(-1.0, -1.0)) + tap(vec2(1.0, -1.0)) + tap(vec2(-1.0, 1.0)) + tap(vec2(1.0, 1.0));
    outColor = vec4(c / 16.0, 1.0);
    return;
  }
  // 13 taps: five overlapping boxes.
  vec3 a = tap(vec2(-2.0, -2.0)), b = tap(vec2(0.0, -2.0)), c = tap(vec2(2.0, -2.0));
  vec3 d = tap(vec2(-2.0, 0.0)), e = tap(vec2(0.0)), f = tap(vec2(2.0, 0.0));
  vec3 g = tap(vec2(-2.0, 2.0)), h = tap(vec2(0.0, 2.0)), i = tap(vec2(2.0, 2.0));
  vec3 j = tap(vec2(-1.0, -1.0)), k = tap(vec2(1.0, -1.0)), l = tap(vec2(-1.0, 1.0)), m = tap(vec2(1.0, 1.0));
  if (uMode == 0) {
    vec3 boxes[5] = vec3[5]((j + k + l + m) * 0.25, (a + b + d + e) * 0.25, (b + c + e + f) * 0.25, (d + e + g + h) * 0.25, (e + f + h + i) * 0.25);
    float weights[5] = float[5](0.5, 0.125, 0.125, 0.125, 0.125);
    vec3 sum = vec3(0.0);
    float total = 0.0;
    for (int n = 0; n < 5; n++) {
      float w = weights[n] / (1.0 + luminance(boxes[n]));
      sum += boxes[n] * w;
      total += w;
    }
    outColor = vec4(sum / total, 1.0);
  } else {
    outColor = vec4(e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125, 1.0);
  }
}
