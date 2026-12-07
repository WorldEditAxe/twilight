#version 460 core
// Bloom on a chain of ever smaller textures:
//   uMode 0  prefilter: the HDR image, downsampled, keeping what is brighter than uThreshold (a soft knee)
//   uMode 1  downsample: 13 taps, no flicker
//   uMode 2  upsample: a 3x3 tent, added (GL_ONE, GL_ONE) to the next larger level
layout(binding = 0) uniform sampler2D uSource;
uniform int uMode;
uniform float uThreshold;

in vec2 vUv;
out vec4 fragColor;

vec3 tap(vec2 uv) { return textureLod(uSource, uv, 0.0).rgb; }

void main() {
  vec2 t = 1.0 / vec2(textureSize(uSource, 0));
  if (uMode == 2) {
    vec3 c = tap(vUv) * 4.0
           + (tap(vUv + vec2(-t.x, 0.0)) + tap(vUv + vec2(t.x, 0.0)) + tap(vUv + vec2(0.0, -t.y)) + tap(vUv + vec2(0.0, t.y))) * 2.0
           + tap(vUv - t) + tap(vUv + t) + tap(vUv + vec2(-t.x, t.y)) + tap(vUv + vec2(t.x, -t.y));
    fragColor = vec4(c / 16.0, 1.0);
    return;
  }
  vec3 a = tap(vUv + t * vec2(-2, 2)), b = tap(vUv + t * vec2(0, 2)), c = tap(vUv + t * vec2(2, 2));
  vec3 d = tap(vUv + t * vec2(-2, 0)), e = tap(vUv), f = tap(vUv + t * vec2(2, 0));
  vec3 g = tap(vUv + t * vec2(-2, -2)), h = tap(vUv + t * vec2(0, -2)), i = tap(vUv + t * vec2(2, -2));
  vec3 j = tap(vUv + t * vec2(-1, 1)), k = tap(vUv + t * vec2(1, 1)), l = tap(vUv + t * vec2(-1, -1)), m = tap(vUv + t * vec2(1, -1));
  vec3 color = e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
  if (uMode == 0) {
    color = clamp(color, vec3(0.0), vec3(40.0));
    float brightness = max(color.r, max(color.g, color.b));
    float knee = uThreshold * 0.5;
    float soft = clamp(brightness - uThreshold + knee, 0.0, 2.0 * knee);
    soft = soft * soft / (4.0 * knee + 1e-4);
    color *= max(soft, brightness - uThreshold) / max(brightness, 1e-4);
  }
  fragColor = vec4(color, 1.0);
}
