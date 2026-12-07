// The outlines of leaves, as functions. A leaf lives in its own space: the stalk joins the blade at the origin and the
// tip is at (0, 1). Each function returns how far inside the outline a point is (negative outside, in leaf lengths)
// and gives the veins (0..1) through `vein`. The atlas of twigs and the leaf litter on the ground are drawn from these.

float leafProfile(float y, float a, float b) {
  // y^a (1-y)^b, scaled so that its maximum is 1 (at y = a / (a + b)).
  float m = a / (a + b);
  return pow(clamp(y, 0.0, 1.0), a) * pow(clamp(1.0 - y, 0.0, 1.0), b) / (pow(m, a) * pow(1.0 - m, b));
}

float sideVeins(vec2 p, float count, float slant) {
  float v = (p.y - abs(p.x) * slant) * count;
  float d = abs(fract(v) - 0.5);
  return smoothstep(0.44, 0.5, d) * step(0.0, p.y);
}

// Birch: a pointed oval with a finely toothed edge.
float leafBirch(vec2 p, out float vein) {
  float w = 0.37 * leafProfile(p.y, 0.55, 0.95);
  float teeth = abs(fract(p.y * 17.0 - abs(p.x) * 6.0) - 0.5);
  w *= 1.0 - 0.09 * teeth;
  vein = max(smoothstep(0.016, 0.004, abs(p.x)), 0.6 * sideVeins(p, 8.0, 1.1));
  return (p.y < 0.0 || p.y > 1.0) ? -1.0 : w - abs(p.x);
}

// Oak: widest beyond the middle, with round lobes and deep bays between them.
float leafOak(vec2 p, out float vein) {
  float w = 0.33 * leafProfile(p.y, 1.0, 0.5);
  float lobes = 0.5 + 0.5 * cos(6.2832 * (p.y * 4.3 + 0.15));
  w *= 0.5 + 0.5 * pow(lobes, 0.6);
  w = max(w, 0.035 * step(0.0, p.y) * step(p.y, 0.97));
  vein = max(smoothstep(0.02, 0.005, abs(p.x)), 0.7 * sideVeins(p, 4.3, 0.9));
  return (p.y < 0.0 || p.y > 1.0) ? -1.0 : w - abs(p.x);
}

// One pointed lobe of a maple leaf, along `dir` from the leaf's centre.
float mapleLobe(vec2 q, vec2 dir, float len, float width, out float rib) {
  float u = dot(q, dir) / len, v = abs(q.x * dir.y - q.y * dir.x) / len;
  float w = width * leafProfile(u * 0.8 + 0.2, 0.9, 1.25);
  // Two side teeth near the middle of the lobe.
  w += width * 0.33 * max(0.0, 1.0 - abs(u - 0.52) / 0.11) * step(u, 0.63);
  w += width * 0.2 * max(0.0, 1.0 - abs(u - 0.3) / 0.08) * step(u, 0.38);
  rib = smoothstep(0.03, 0.008, v) * step(0.0, u) * step(u, 0.95);
  return (u < -0.25 || u > 1.0) ? -1.0 : (w - v) * len;
}

// Maple: five pointed lobes spreading like a hand.
float leafMaple(vec2 p, out float vein) {
  vec2 q = vec2(abs(p.x), p.y - 0.36);
  float r0, r1, r2;
  float d = mapleLobe(q, vec2(0.0, 1.0), 0.64, 0.42, r0);
  d = max(d, mapleLobe(q, vec2(0.76, 0.65), 0.6, 0.4, r1));
  d = max(d, mapleLobe(q, vec2(0.96, -0.28), 0.42, 0.42, r2));
  d = max(d, 0.2 - length(q + vec2(0.0, 0.04)));
  vein = max(r0, max(r1, r2));
  vein = max(vein, smoothstep(0.02, 0.006, abs(p.x)) * step(0.0, p.y) * step(p.y, 0.4));
  return d;
}

// A small plain oval leaf (shrubs, and the willow-like leaves on the water).
float leafOval(vec2 p, out float vein) {
  float w = 0.24 * leafProfile(p.y, 0.6, 0.7);
  vein = max(smoothstep(0.016, 0.004, abs(p.x)), 0.5 * sideVeins(p, 7.0, 0.8));
  return (p.y < 0.0 || p.y > 1.0) ? -1.0 : w - abs(p.x);
}

// kind: 0 maple, 1 oak, 2 birch, 3 oval
float leafShape(int kind, vec2 p, out float vein) {
  if (kind == 0) return leafMaple(p, vein);
  if (kind == 1) return leafOak(p, vein);
  if (kind == 2) return leafBirch(p, vein);
  return leafOval(p, vein);
}

// Colours of autumn, from a number: 0 still green, through yellow-green, gold, orange and red to deep crimson at 1,
// and the brown of a dead leaf beyond. (Linear RGB.)
vec3 autumnColor(float t) {
  t = clamp(t, 0.0, 1.25);
  vec3 c = vec3(0.075, 0.17, 0.022);                                              // summer green
  c = mix(c, vec3(0.30, 0.34, 0.03), smoothstep(0.08, 0.28, t));                  // yellow-green
  c = mix(c, vec3(0.74, 0.47, 0.035), smoothstep(0.24, 0.44, t));                 // gold
  c = mix(c, vec3(0.78, 0.25, 0.022), smoothstep(0.44, 0.62, t));                 // orange
  c = mix(c, vec3(0.62, 0.065, 0.02), smoothstep(0.62, 0.8, t));                  // red
  c = mix(c, vec3(0.30, 0.02, 0.022), smoothstep(0.82, 1.0, t));                  // crimson
  c = mix(c, vec3(0.2, 0.105, 0.045), smoothstep(1.02, 1.2, t));                  // dry brown
  return c;
}
