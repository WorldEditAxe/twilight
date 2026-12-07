#version 320 es
// Temporal anti-aliasing: every frame is drawn shifted by a fraction of a pixel; this blends it into the picture
// accumulated so far, looked up where each point was last frame. History that no longer fits (something moved, or
// came into view) is pulled into the range of colours around the pixel now.
#include "frame.glsl"

layout(binding = 0) uniform sampler2D uScene;
layout(binding = 1) uniform sampler2D uHistory;
layout(binding = 2) uniform sampler2D uDepthTex;
uniform float uReset;

in vec2 vUv;
out vec4 outColor;

vec3 toYCoCg(vec3 c) { return vec3(dot(c, vec3(0.25, 0.5, 0.25)), dot(c, vec3(0.5, 0.0, -0.5)), dot(c, vec3(-0.25, 0.5, -0.25))); }
vec3 fromYCoCg(vec3 c) { return vec3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z); }
// Bright pixels are weighed down while blending, so a sparkle does not smear.
vec3 squash(vec3 c) { return c / (1.0 + luminance(c)); }
vec3 expand(vec3 c) { return c / max(1.0 - luminance(c), 1e-3); }

void main() {
  // Where was this point a frame ago? (Take the nearest depth around the pixel: edges then move with what is in front.)
  float depth = 1.0;
  vec2 nearest = vUv;
  const vec2 CROSS[5] = vec2[5](vec2(0.0), vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0), vec2(1.0, 1.0));
  for (int i = 0; i < 5; i++) {
    vec2 uv = vUv + CROSS[i] * uScreen.zw;
    float d = textureLod(uDepthTex, uv, 0.0).r;
    if (d < depth) { depth = d; nearest = uv; }
  }
  vec3 world = worldFromDepth(nearest, depth);
  vec4 was = uPrevViewProj * vec4(world, 1.0);
  vec2 previous = was.xy / was.w * 0.5 + 0.5 + (vUv - nearest) ;
  // The scene was drawn shifted by the jitter: undo it so that the sum converges on the true image.
  vec3 now = textureLod(uScene, vUv, 0.0).rgb;
  vec3 m1 = vec3(0.0), m2 = vec3(0.0);
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    vec3 c = toYCoCg(squash(textureLod(uScene, vUv + vec2(float(x), float(y)) * uScreen.zw, 0.0).rgb));
    m1 += c;
    m2 += c * c;
  }
  vec3 mean = m1 / 9.0, deviation = sqrt(max(m2 / 9.0 - mean * mean, 0.0));
  vec3 current = squash(now);
  bool onScreen = previous.x > 0.0 && previous.x < 1.0 && previous.y > 0.0 && previous.y < 1.0 && was.w > 0.0;
  vec3 history = onScreen ? toYCoCg(squash(textureLod(uHistory, previous, 0.0).rgb)) : toYCoCg(current);
  history = clamp(history, mean - deviation * 1.25, mean + deviation * 1.25);
  float keep = onScreen ? 0.9 : 0.0;
  keep *= 1.0 - uReset;
  vec3 blended = mix(current, fromYCoCg(history), keep);
  outColor = vec4(max(expand(blended), 0.0), 1.0);
}
