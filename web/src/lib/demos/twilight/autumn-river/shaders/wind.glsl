// Wind: a slow swell with gusts that travel across the valley (the same formula as gust() in world.ts, which the
// sound follows), and how a plant gives way to it.

float gust(vec2 xz, float t) {
  float a = sin(0.11 * t + xz.x * 0.021 + xz.y * 0.013) * 0.5 + 0.5;
  float b = sin(0.37 * t - xz.x * 0.05 + xz.y * 0.031 + 1.7) * 0.5 + 0.5;
  float c = sin(0.83 * t + xz.x * 0.09 + xz.y * 0.07 + 4.1) * 0.5 + 0.5;
  return clamp(0.15 + 0.55 * a * a + 0.3 * b * c, 0.0, 1.0);
}

/** Displacement of a plant's vertex.
 *  root: where the plant stands; sway: 0 at its foot .. 1 at its outermost twigs; phase: differs per branch;
 *  flutter: 0 for wood .. 1 at a leaf's tip; size: the plant's height, roughly. */
vec3 windOffset(vec3 world, vec3 root, float sway, float phase, float flutter, float size, vec3 normal) {
  float t = uTime;
  vec2 dir = uWind.xy;
  float g = gust(root.xz, t) * uWind.z;
  float plant = hash12(root.xz);
  // The whole plant leans with the gust and rocks slowly about that lean.
  float lean = sway * sway * size * (0.012 + 0.05 * g) * (1.0 + 0.5 * sin(t * (0.9 + 0.5 * plant) + plant * 6.3));
  vec3 offset = vec3(dir.x, 0.0, dir.y) * lean;
  // Branches bob, each in its own time.
  float bob = sin(t * (1.7 + 0.9 * fract(phase * 7.3)) + phase * 6.283 + world.y * 0.4);
  offset += vec3(dir.y * 0.4, 1.0, -dir.x * 0.4) * bob * sway * size * 0.004 * (0.5 + 2.0 * g);
  // Leaves tremble.
  float quick = sin(t * (5.5 + 3.0 * g) + phase * 40.0 + dot(world, vec3(3.1, 2.3, 2.7)));
  float quick2 = sin(t * 8.3 + phase * 17.0 + dot(world, vec3(1.7, 3.3, 2.1)));
  offset += (normal * quick + vec3(dir.x, 0.3, dir.y) * quick2 * 0.6) * flutter * (0.006 + 0.03 * g);
  return offset;
}
