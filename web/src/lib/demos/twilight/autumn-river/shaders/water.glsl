// What the river's surface does, shared by the surface itself (water.frag) and by the light under it (lighting.frag).

/** Brightness of the caustics at a point under water (1 on average): the pattern slides down the sun's rays. */
float caustics(vec3 world, float depth) {
  // Where the ray through this point crossed the surface.
  vec2 p = world.xz + uSun.xz / max(uSun.y, 0.2) * depth * 0.6;
  float t = uTime;
  // Two layers of warped cells moving against each other: bright where their ridges cross.
  vec2 q = p * 2.4 + vec2(t * 0.35, t * 0.9);
  vec2 w = vec2(vnoise(q * 0.6 + 3.0), vnoise(q * 0.6 + 17.0)) - 0.5;
  float a = abs(vnoise(q + w * 1.8) - 0.5);
  float b = abs(vnoise(q * 1.7 - vec2(t * 0.5, t * 0.3) + w * 1.2 + 9.0) - 0.5);
  float lines = pow(clamp(1.0 - 2.2 * (a + b), 0.0, 1.0), 4.0);
  // Sharp in shallow water, soft in deep.
  return mix(0.35 + 3.4 * lines, 1.0, clamp(depth * 0.5, 0.0, 0.7));
}
