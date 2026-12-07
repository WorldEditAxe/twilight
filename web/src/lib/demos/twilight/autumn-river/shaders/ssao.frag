#version 320 es
// Ambient occlusion from the depth buffer, at half resolution: how much of the hemisphere above each pixel is
// blocked by geometry near it. Eight samples, turned differently every pixel and frame.
#include "frame.glsl"

layout(binding = 0) uniform sampler2D uDepthTex;
layout(binding = 1) uniform sampler2D uNormal;

in vec2 vUv;
out vec4 outColor;

void main() {
  float depth = textureLod(uDepthTex, vUv, 0.0).r;
  if (depth >= 1.0) { outColor = vec4(1.0); return; }
  vec3 p = worldFromDepth(vUv, depth);
  vec3 n = octDecode(textureLod(uNormal, vUv, 0.0).xy);
  float away = linearDepth(depth);
  float radius = clamp(away * 0.12, 0.12, 1.1);
  float turn = ditherNoise(gl_FragCoord.xy * 2.0) * 6.2832;
  vec3 t = normalize(cross(n, abs(n.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
  vec3 b = cross(n, t);
  p += n * (0.01 + away * 0.002);
  float occlusion = 0.0;
  const int N = 8;
  for (int i = 0; i < N; i++) {
    // A spiral of points in the hemisphere around the normal.
    float fi = (float(i) + 0.5) / float(N);
    float a = turn + fi * 15.08, r = sqrt(fi);
    vec3 dir = t * (cos(a) * r) + b * (sin(a) * r) + n * sqrt(1.0 - fi);
    vec3 s = p + dir * radius * (0.25 + 0.75 * fi);
    vec4 clip = uViewProj * vec4(s, 1.0);
    vec2 uv = clip.xy / clip.w * 0.5 + 0.5;
    float scene = linearDepth(textureLod(uDepthTex, uv, 0.0).r);
    // Blocked if the surface there is in front of the sample; things far in front do not count.
    float gap = clip.w - scene;
    occlusion += step(0.02, gap) * smoothstep(radius * 2.0, radius * 0.5, gap);
  }
  outColor = vec4(1.0 - occlusion / float(N));
}
