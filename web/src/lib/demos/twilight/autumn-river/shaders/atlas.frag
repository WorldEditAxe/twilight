#version 320 es
// Draws the atlas of leaves once, at start-up: 4 x 4 tiles.
//   row 0: single leaves (maple, oak, birch, oval)         for the leaves on the ground, on the water and in the air
//   row 1: twigs with a dozen leaves each (same species)   for the cards the trees' crowns are made of
//   row 2: a fern frond, a dragonfly's wing, a spray of small leaves, a feather-like grass head
// Channels: R shading (veins, the fold along the midrib), G a random number per leaf (its own hue),
//           B 1 where it is wood (twig, stalk) rather than leaf, A the outline (0.5 is the edge, so mips keep the shape).
#include "frame.glsl"
#include "leaves.glsl"

in vec2 vUv;
out vec4 outColor;

// The best leaf so far at this pixel.
vec4 best;
void put(float d, float shade, float id, float wood) {
  float a = clamp(0.5 + d * 9.0, 0.0, 1.0);
  if (a > 0.5 || a > best.a) best = vec4(shade, id, wood, max(a, best.a * step(0.5, best.a)));
}

void leaf(int kind, vec2 p, vec2 at, float angle, float size, float id) {
  float c = cos(angle), s = sin(angle);
  vec2 q = mat2(c, s, -s, c) * (p - at) / size;
  float vein;
  float d = leafShape(kind, q, vein) * size;
  float shade = 0.82 - 0.3 * vein + 0.12 * q.x * 3.0 + 0.1 * (hash12(floor(q * 40.0) + id * 91.0) - 0.5);
  put(d, clamp(shade, 0.0, 1.0), id, 0.0);
}

// Distance from p to the segment a-b.
float segment(vec2 p, vec2 a, vec2 b) {
  vec2 pa = p - a, ba = b - a;
  return length(pa - ba * clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0));
}

void twig(int kind, vec2 p, float seed) {
  float size = kind == 0 ? 0.34 : kind == 1 ? 0.33 : kind == 2 ? 0.23 : 0.19;
  int count = kind == 0 ? 11 : kind == 1 ? 12 : kind == 2 ? 17 : 21;
  float stalk = kind == 0 ? 0.09 : kind == 2 ? 0.05 : 0.03;
  // The twig: a gentle curve up from the bottom centre (where the card joins its branch).
  float top = 0.62;
  vec2 prev = vec2(0.5, 0.0);
  for (int i = 0; i < 8; i++) {
    float t = float(i + 1) / 8.0;
    vec2 next = vec2(0.5 + 0.06 * sin(t * 2.6 + seed), t * top);
    put((0.008 * (1.3 - t)) - segment(p, prev, next), 0.5, 0.5, 1.0);
    prev = next;
  }
  for (int i = 0; i < count; i++) {
    float fi = float(i), t = (fi + 0.6) / float(count);
    float side = (i & 1) == 0 ? 1.0 : -1.0;
    vec2 r = hash22(vec2(fi * 7.3 + seed * 13.0, seed * 5.1 + 2.0));
    t = 0.12 + 0.88 * t;
    vec2 node = vec2(0.5 + 0.06 * sin(t * 2.6 + seed), t * top);
    float spread = mix(1.45, 0.45, t * t) + (r.x - 0.5) * 0.6;
    float angle = i == count - 1 ? (r.x - 0.5) * 0.3 : side * spread;
    vec2 dir = vec2(sin(angle), cos(angle));
    vec2 base = node + dir * stalk * (0.7 + 0.6 * r.y);
    put(0.0035 - segment(p, node, base), 0.5, 0.5, 1.0);
    leaf(kind, p, base, angle + (r.y - 0.5) * 0.5, size * (0.75 + 0.4 * r.y) * (1.0 - 0.2 * t), fract(r.x * 7.0 + fi * 0.37));
  }
}

void fern(vec2 p) {
  // A frond: leaflets in pairs along the stem, each one a row of rounded teeth, shorter towards the tip.
  float y = p.y, x = p.x - 0.5;
  put(0.006 * (1.2 - y) - abs(x), 0.55, 0.5, 0.6);
  float n = 26.0;
  for (int k = -1; k <= 1; k++) {
    float i = floor(y * n) + float(k);
    if (i < 1.0 || i >= n) continue;
    float yc = (i + 0.5) / n;
    float len = 0.46 * leafProfile(yc, 0.5, 1.1);
    // Leaflets lean towards the tip.
    vec2 q = vec2(abs(x), y - yc - abs(x) * 0.35);
    float u = q.x / len;
    float w = (0.42 / n) * (1.0 - u * u) * (0.75 + 0.25 * abs(cos(u * len * 150.0)));
    float d = (u > 1.0) ? -1.0 : w - abs(q.y);
    float vein = smoothstep(0.004, 0.001, abs(q.y));
    put(d, 0.85 - 0.25 * vein - 0.2 * u, hash11(i * 3.7) , 0.0);
  }
}

void wing(vec2 p) {
  // A dragonfly's wing: long, glassy, with a net of veins.
  vec2 q = vec2((p.y - 0.5) , p.x);
  float w = 0.085 * leafProfile(q.y * 0.96 + 0.02, 0.35, 0.3);
  float d = w - abs(q.x + 0.02 * sin(q.y * 3.0));
  float net = max(smoothstep(0.42, 0.5, abs(fract(q.y * 30.0 + sin(q.x * 90.0) * 0.3) - 0.5)), smoothstep(0.4, 0.5, abs(fract(q.x * 46.0) - 0.5)));
  put((q.y < 0.02 || q.y > 0.98) ? -1.0 : d, 0.9 - 0.6 * net, net, 0.0);
}

void main() {
  vec2 t = vUv * 4.0;
  ivec2 tile = ivec2(floor(t));
  vec2 p = fract(t);
  best = vec4(0.8, 0.5, 0.0, 0.0);
  if (tile.y == 0) {
    // One leaf, from near the bottom of the tile to near the top.
    float vein;
    vec2 q = (p - vec2(0.5, 0.06)) / 0.88;
    float d = leafShape(tile.x, q, vein) * 0.88;
    put(d, clamp(0.85 - 0.32 * vein + 0.3 * q.x + 0.12 * (vnoise(p * 90.0) - 0.5), 0.0, 1.0), 0.5, 0.0);
    put(0.008 - segment(p, vec2(0.5, 0.0), vec2(0.5, 0.07)), 0.5, 0.5, 1.0);
  } else if (tile.y == 1) {
    twig(tile.x, p, float(tile.x) * 1.7 + 0.3);
  } else if (tile.y == 2) {
    if (tile.x == 0) fern(p);
    else if (tile.x == 1) wing(p);
    else twig(3, p, 4.4 + float(tile.x));
  } else {
    twig(tile.x & 3, p, 7.9 + float(tile.x) * 2.3);
  }
  // Nothing may reach the tile's border: neighbours would bleed in the mip maps.
  vec2 edge = min(p, 1.0 - p);
  best.a *= smoothstep(0.004, 0.02, min(edge.x, edge.y) + (p.y < 0.5 ? 0.02 * step(abs(p.x - 0.5), 0.05) : 0.0));
  outColor = best;
}
