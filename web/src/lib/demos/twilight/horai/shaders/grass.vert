#version 460 core
// Grass: every instance is a tuft of three curved blades, 27 strip vertices made from gl_VertexID (no vertex buffer
// but the instances). The blades lean with the wind's gusts and away from the walker's feet. Reeds on the shore and
// the young rice planted in the paddies are the same tufts, taller or more upright and of another green.
#include "common.glsl"

layout(location = 0) in vec4 aPosHeight;   // xyz root, w height
layout(location = 1) in vec4 aMisc;        // x yaw, y tint, z kind (0 grass, 1 reed, 2 rice), w seed

out vec3 vWorld;
out vec3 vRoot;
out vec3 vNormal;
out vec3 vColor;   // rgb at this height of the blade

void main() {
  int blade = gl_VertexID / 9;   // five blades
  int k = clamp(gl_VertexID % 9 - 1, 0, 6);   // the first and last vertex repeat: the strips of the blades are joined
  float t = k < 2 ? 0.0 : k < 4 ? 0.42 : k < 6 ? 0.78 : 1.0;
  float side = k == 6 ? 0.0 : (k & 1) == 0 ? -1.0 : 1.0;
  float reed = aMisc.z > 0.5 && aMisc.z < 1.5 ? 1.0 : 0.0;
  float rice = step(1.5, aMisc.z);
  float seed = aMisc.w + float(blade) * 0.37;
  float yaw = aMisc.x + float(blade) * 2.4 + hash11(seed) * 1.5;
  vec2 dir = vec2(cos(yaw), sin(yaw));
  vec3 root = aPosHeight.xyz + vec3(dir.x, 0.0, dir.y) * (0.03 + 0.05 * float(blade)) * (1.0 + 2.0 * reed) * (1.0 - 0.75 * rice);
  float h = aPosHeight.w * (0.45 + 0.8 * hash11(seed * 7.1));
  // Meadow, not lawn: here and there a clump stands twice as tall, and patches differ in height.
  h *= 1.0 + 1.3 * step(0.93, hash11(aMisc.w * 17.3)) * (1.0 - reed) * (1.0 - rice);
  h *= mix(0.6 + 0.9 * textureLod(uNoise, aPosHeight.xz * 0.031, 0.0).r, 1.0, rice);   // (a crop stands even)
  // Far away the blades shrink into the ground's own colour.
  float dist = length(uEye.xyz - root);
  h *= 1.0 - smoothstep(55.0, 85.0, dist);   // (beyond, the turf's own colour carries the lawn)
  float width = mix(0.010, 0.011, reed) * (1.0 - 0.2 * rice) * (1.0 + dist * 0.09) * (1.0 - t * 0.9);

  vec2 lean = dir * (0.28 + 0.3 * hash11(seed * 3.3)) * (1.0 - 0.6 * reed) * (1.0 - 0.5 * rice);
  vec2 wind = windAt(root) * mix(0.55, 0.3, max(reed, rice * 0.6));
  wind += uWind.xy * 0.08 * sin(uEye.w * (3.0 + 4.0 * hash11(seed)) + seed * 50.0) * (0.4 + uWind.z);
  vec2 away = root.xz - uPlayer.xz;
  float near = uPlayer.w * smoothstep(1.1, 0.25, length(away)) * step(abs(root.y - uPlayer.y), 1.5);
  vec2 bend = (lean + wind) * h + normalize(away + 1e-4) * near * h * 0.9;
  vec3 p = root + vec3(bend.x, 0.0, bend.y) * t * t + vec3(0.0, h * t * (1.0 - 0.25 * dot(bend, bend) / max(h * h, 1e-4) * t), 0.0);
  p.y -= near * h * 0.5 * t;
  vec3 across = vec3(-dir.y, 0.0, dir.x);
  p += across * side * width;

  float tint = aMisc.y;
  float dry = step(0.86, hash11(seed * 13.7));
  vec3 low = mix(vec3(0.012, 0.034, 0.006), vec3(0.028, 0.052, 0.010), tint);
  vec3 high = mix(vec3(0.045, 0.105, 0.018), vec3(0.105, 0.145, 0.032), tint);
  high = mix(high, vec3(0.20, 0.17, 0.075), dry * 0.8);
  if (reed > 0.5) { low = vec3(0.025, 0.05, 0.012); high = mix(vec3(0.085, 0.12, 0.035), vec3(0.20, 0.17, 0.08), tint); }
  // Rice three weeks after planting: the brightest green on the island.
  if (rice > 0.5) { low = vec3(0.030, 0.075, 0.012); high = mix(vec3(0.085, 0.215, 0.028), vec3(0.150, 0.270, 0.040), tint); dry = 0.0; }
  // Patches of a different green, of dry straw, of bluish shade-grass.
  vec4 tract = textureLod(uNoise, aPosHeight.xz * 0.017 + 0.4, 0.0);
  high = mix(high, vec3(0.17, 0.155, 0.06), smoothstep(0.6, 0.85, tract.g) * 0.7 * (1.0 - reed) * (1.0 - rice));
  high = mix(high, vec3(0.03, 0.085, 0.035), smoothstep(0.6, 0.9, tract.r) * 0.6 * (1.0 - reed) * (1.0 - rice));
  vColor = mix(low, high, t * t) * (0.5 + 0.5 * t) * (0.75 + 0.5 * hash11(seed * 5.9));
  vWorld = p;
  vRoot = root;
  vNormal = normalize(vec3(bend.x * 0.6, h * 0.8, bend.y * 0.6) + across * side * 0.25);
  gl_Position = uViewProj * vec4(p, 1.0);
}
