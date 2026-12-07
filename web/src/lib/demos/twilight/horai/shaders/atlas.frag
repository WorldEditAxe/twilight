#version 460 core
// The sprite atlas, painted once by this shader into a 4x4 grid: blossom clusters (four variants), a lily pad, a
// lotus, a daisy and a wild flower on their stems, a single petal, a spray of leaves, a fern, an azalea twig.
// Grey paint takes the instance's tint when drawn (cards.frag); coloured paint keeps its colour.
in vec2 vUv;
out vec4 fragColor;

float hash11(float p) { p = fract(p * 0.1031); p *= p + 33.33; p *= p + p; return fract(p); }
vec2 hash21(float p) {
  vec3 p3 = fract(vec3(p) * vec3(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.xx + p3.yz) * p3.zy);
}
mat2 rot(float a) { float c = cos(a), s = sin(a); return mat2(c, s, -s, c); }
const float TAU = 6.2831853;

// Paint `src` over `dst` with coverage a.
void over(inout vec4 dst, vec3 rgb, float a) {
  dst.rgb = mix(dst.rgb, rgb, a);
  dst.a = max(dst.a, a);
}
float fill(float sd) { return smoothstep(0.012, -0.012, sd); }

// A five-petalled blossom of radius 1 at the origin: signed distance, and the petal coordinate.
float blossom(vec2 p, out float along) {
  float a = atan(p.y, p.x), r = length(p);
  float k = abs(fract(a / TAU * 5.0) - 0.5) * 2.0;        // 0 on a petal's axis, 1 between petals
  float edge = mix(1.0, 0.36, pow(k, 1.6));                 // the petal's outline
  edge -= 0.16 * smoothstep(0.16, 0.0, k);                  // the notch at a cherry petal's tip
  along = r / edge;
  return r - edge;
}
float leafShape(vec2 p, float len, float wid) {
  // A pointed oval along +Y from the origin.
  float t = clamp(p.y / len, 0.0, 1.0);
  float w = wid * sin(t * 3.14159) * (1.0 - 0.35 * t);
  return max(abs(p.x) - w, max(-p.y, p.y - len));
}

float segment(vec2 p, vec2 a, vec2 b) {
  vec2 ab = b - a;
  return length(p - a - ab * clamp(dot(p - a, ab) / dot(ab, ab), 0.0, 1.0));
}

float vnoise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  float a = hash11(dot(i, vec2(1.0, 57.0))), b = hash11(dot(i + vec2(1.0, 0.0), vec2(1.0, 57.0)));
  float c = hash11(dot(i + vec2(0.0, 1.0), vec2(1.0, 57.0))), d = hash11(dot(i + vec2(1.0, 1.0), vec2(1.0, 57.0)));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// A puff of cherry blossom: a full, soft-edged clump (so that cards merge into masses instead of speckling), shaded
// as a clump is (deep pink inside and below, pale on top), with small flowers and buds drawn over it for close views.
vec4 blossomCluster(vec2 p, float seed) {
  float blob = 0.0;
  for (int i = 0; i < 8; i++) {
    vec2 h = hash21(seed * 31.0 + float(i) * 7.7), h2 = hash21(seed * 11.0 + float(i) * 3.1);
    vec2 centre = (h - 0.5) * 0.95;
    blob = max(blob, 1.0 - length(p - centre) / mix(0.3, 0.5, h2.x));
  }
  float rough = vnoise(p * 5.0 + seed * 9.0) * 0.6 + vnoise(p * 13.0 + seed) * 0.4;
  float cover = smoothstep(0.02, 0.22, blob + (rough - 0.5) * 0.2);
  float mottle = vnoise(p * 21.0 + seed * 3.0);
  vec3 inner = mix(vec3(0.52, 0.34, 0.40), vec3(0.74, 0.58, 0.63), mottle);
  inner *= 0.72 + 0.28 * smoothstep(-0.7, 0.6, p.y) ;
  vec4 c = vec4(inner, cover);
  for (int i = 0; i < 70; i++) {
    vec2 h = hash21(seed * 7.0 + float(i) * 1.9);
    vec2 h2 = hash21(seed * 3.0 + float(i) * 5.3);
    vec2 centre = (h - 0.5) * 1.7;
    centre *= min(1.0, 0.85 / max(length(centre), 1e-3));
    bool bud = (i % 7) == 6;
    float rad = bud ? 0.035 : mix(0.06, 0.10, h2.x);
    vec2 q = rot(h2.y * TAU) * (p - centre) / rad;
    float along;
    float sd = (bud ? length(q) - 1.0 : blossom(q, along)) * rad;
    float a = fill(sd) * cover;
    c.rgb *= 1.0 - 0.3 * smoothstep(0.035, -0.01, sd) * (1.0 - a);
    vec3 petal = mix(vec3(0.88, 0.78, 0.81), vec3(1.0), smoothstep(0.2, 0.9, along)) * mix(0.82, 1.0, h.y);
    petal = mix(vec3(0.84, 0.56, 0.66), petal, smoothstep(0.0, 0.3, along));
    if (bud) petal = vec3(0.84, 0.46, 0.58);
    c.rgb = mix(c.rgb, petal, a * 0.8);
  }
  return c;
}

// The same spray seen from near: every flower with its five notched petals, gaps of sky between them, the twigs
// that carry them. Cards close to the camera fade from the puff to this (cards.frag).
vec4 blossomSpray(vec2 p, float seed) {
  vec4 c = vec4(0.85, 0.7, 0.75, 0.0);
  vec2 twigs[4];
  for (int i = 0; i < 4; i++) {
    vec2 h = hash21(seed * 31.0 + float(i) * 7.7);
    vec2 a = (h - 0.5) * 0.5, b = a + rot(float(i) * 1.7 + seed) * vec2(0.8, 0.0) * (0.6 + 0.4 * h.x);
    twigs[i] = b;
    over(c, vec3(0.09, 0.065, 0.055), fill(segment(p, a, b) - 0.011));
    over(c, vec3(0.09, 0.065, 0.055), fill(segment(p, mix(a, b, 0.5), mix(a, b, 0.5) + rot(h.y * 4.0) * vec2(0.3, 0.0)) - 0.007));
  }
  for (int i = 0; i < 84; i++) {
    vec2 h = hash21(seed * 7.0 + float(i) * 1.9);
    vec2 h2 = hash21(seed * 3.0 + float(i) * 5.3);
    vec2 centre = twigs[i & 3] * (0.1 + 1.0 * h.x) + (h2 - 0.5) * 0.5;
    centre *= min(1.0, 0.86 / max(length(centre), 1e-3));
    bool bud = (i % 6) == 5;
    float rad = bud ? 0.028 : mix(0.075, 0.115, h2.x);
    vec2 q = rot(h2.y * TAU) * (p - centre) / rad;
    float along;
    float sd = (bud ? length(q) - 1.0 : blossom(q, along)) * rad;
    float a = fill(sd * 1.5);
    c.rgb *= 1.0 - 0.4 * smoothstep(0.03, -0.008, sd) * (1.0 - a);
    vec3 petal = mix(vec3(0.86, 0.74, 0.78), vec3(1.0, 0.97, 0.98), smoothstep(0.2, 0.9, along)) * mix(0.75, 1.0, h.y);
    petal = mix(vec3(0.82, 0.40, 0.52), petal, smoothstep(0.0, 0.22, along));
    float ang = atan(q.y, q.x);
    petal *= 0.9 + 0.1 * cos(ang * 5.0);   // each petal cups a little
    if (bud) petal = vec3(0.82, 0.33, 0.47);
    over(c, petal, a);
  }
  return c;
}

vec4 leaves(vec2 p, float seed, float count) {
  vec4 c = vec4(0.5, 0.5, 0.5, 0.0);
  for (int i = 0; i < 3; i++) {
    vec2 h = hash21(seed * 31.0 + float(i) * 7.7);
    vec2 a = (h - 0.5) * 0.4;
    over(c, vec3(0.16, 0.13, 0.12), fill(segment(p, a, a + rot(float(i) * 2.1 + seed) * vec2(0.8, 0.0)) - 0.012));
  }
  for (float i = 0.0; i < count; i++) {
    vec2 h = hash21(seed + i * 2.3), h2 = hash21(seed * 5.0 + i * 7.1);
    vec2 centre = (h - 0.5) * 1.6;
    centre *= min(1.0, 0.8 / max(length(centre), 1e-3));
    vec2 q = rot(h2.x * TAU) * (p - centre);
    float len = mix(0.17, 0.28, h2.y);
    float sd = leafShape(q, len, 0.07);
    float a = fill(sd);
    c.rgb *= 1.0 - 0.4 * smoothstep(0.035, -0.01, sd) * (1.0 - a);
    float shadeV = mix(0.42, 1.0, h.y * h.y) * (0.8 + 0.2 * smoothstep(0.0, 0.03, abs(q.x))) * (0.8 + 0.2 * q.y / len);
    over(c, vec3(shadeV), a);
  }
  return c;
}

void main() {
  vec2 g = vUv * 4.0;
  vec2 cell = floor(g);
  vec2 p = (fract(g) - 0.5) * 2.0 / 0.97;   // -1..1 in the cell, with a transparent margin
  int sprite = int(cell.x + cell.y * 4.0);
  vec4 c = vec4(0.5, 0.5, 0.5, 0.0);

  if (sprite < 4) {
    c = blossomCluster(p, float(sprite) + 1.0);
  } else if (sprite == 4) {
    // A lily pad: a disc with a notch, veins radiating.
    float r = length(p), a = atan(p.y, p.x);
    float sd = max(r - 0.93 - 0.02 * sin(a * 9.0), -(abs(a) - 0.16 * smoothstep(0.05, 0.5, r)) * r);
    float veins = smoothstep(0.82, 1.0, cos(a * 15.0)) * smoothstep(0.1, 0.4, r);
    vec3 col = vec3(mix(0.62, 0.86, r)) * (1.0 - 0.18 * veins);
    col = mix(col, vec3(0.55, 0.42, 0.25), smoothstep(0.84, 0.93, r) * 0.6);
    c = vec4(col, fill(sd));
  } else if (sprite == 5) {
    // A lotus from the side: pointed petals fanning from the base, pale at the foot, pink at the tips.
    c = vec4(1.0, 0.8, 0.86, 0.0);
    for (int layer = 0; layer < 2; layer++)
      for (int i = -3; i <= 3; i++) {
        float ang = float(i) * (layer == 0 ? 0.36 : 0.27) + (layer == 0 ? 0.0 : 0.13);
        vec2 q = rot(ang) * (p - vec2(0.0, -0.62));
        float len = layer == 0 ? 1.25 - 0.08 * abs(float(i)) : 1.05;
        float sd = leafShape(q, len, 0.24);
        float a = fill(sd);
        c.rgb *= 1.0 - 0.25 * smoothstep(0.05, -0.02, sd) * (1.0 - a);
        vec3 col = mix(vec3(1.0, 0.97, 0.93), vec3(0.98, 0.50, 0.68), smoothstep(0.25, 1.0, q.y / len));
        col *= 0.9 + 0.1 * smoothstep(0.0, 0.08, abs(q.x));
        over(c, col, a);
      }
    over(c, vec3(0.95, 0.8, 0.25), fill(length((p - vec2(0.0, -0.5)) * vec2(1.0, 1.6)) - 0.16));
  } else if (sprite == 6 || sprite == 7) {
    // Flowers on stems. 6: one daisy; 7: three small five-petalled flowers (grey petals: tinted).
    c = vec4(0.25, 0.42, 0.12, 0.0);
    vec3 stem = vec3(0.16, 0.34, 0.07);
    if (sprite == 6) {
      float sx = 0.06 * sin(p.y * 3.0);
      over(c, stem, fill(max(abs(p.x - sx) - 0.028, max(-1.0 - p.y, p.y - 0.4))));
      over(c, stem * 1.2, fill(leafShape(rot(-1.0) * (p - vec2(0.02, -0.55)), 0.42, 0.1)));
      over(c, stem * 1.2, fill(leafShape(rot(0.9) * (p - vec2(-0.02, -0.75)), 0.36, 0.09)));
      vec2 q = p - vec2(0.0, 0.48);
      float r = length(q), a = atan(q.y, q.x);
      float petals = r - 0.47 * (0.72 + 0.28 * pow(abs(cos(a * 7.0)), 0.5));
      over(c, vec3(0.86 + 0.14 * smoothstep(0.1, 0.45, r)), fill(petals));
      over(c, vec3(0.96, 0.72, 0.1) * (0.8 + 0.2 * smoothstep(0.14, 0.0, r)), fill(r - 0.15));
    } else {
      for (int i = 0; i < 3; i++) {
        vec2 top = vec2(float(i - 1) * 0.5, 0.42 + 0.3 * float(i % 2) - 0.08 * float(i));
        // The stem: a line from the foot to the flower.
        vec2 foot = vec2(float(i - 1) * 0.08, -1.0);
        vec2 ab = top - foot;
        float tt = clamp(dot(p - foot, ab) / dot(ab, ab), 0.0, 1.0);
        over(c, stem, fill(length(p - foot - ab * tt) - 0.024));
        float along;
        float sd = blossom(rot(float(i) * 1.3) * (p - top) / 0.3, along) * 0.3;
        // Rounder petals than the cherry's.
        sd = min(sd, length(p - top) - 0.2);
        over(c, vec3(mix(0.78, 1.0, smoothstep(0.1, 0.9, along))), fill(sd));
        over(c, vec3(0.97, 0.8, 0.2), fill(length(p - top) - 0.07));
      }
      over(c, stem * 1.2, fill(leafShape(rot(0.7) * (p - vec2(0.0, -0.9)), 0.5, 0.09)));
      over(c, stem * 1.2, fill(leafShape(rot(-0.8) * (p - vec2(0.0, -0.8)), 0.45, 0.09)));
    }
  } else if (sprite == 8) {
    // One petal.
    float oval = length(p * vec2(1.3, 1.0)) - 0.9;
    float notch = 0.34 - length((p - vec2(0.0, 0.95)) * vec2(1.6, 2.0));
    c = vec4(vec3(0.9 + 0.1 * p.y), fill(max(oval, notch)));
  } else if (sprite == 9) {
    c = leaves(p, 3.0, 90.0);
  } else if (sprite == 10) {
    // A fern: fronds arching from the foot, each a rib with leaflets.
    c = vec4(0.6, 0.6, 0.6, 0.0);
    for (int i = -3; i <= 3; i++) {
      float lean = float(i) * 0.33;
      vec2 q = p - vec2(0.0, -1.0);
      // Bend the frond: the further up, the more it leans out.
      float len = 1.75 - 0.12 * abs(float(i));
      float t = clamp(length(q) / len, 0.0, 1.0);
      vec2 rq = rot(lean * (0.5 + 0.9 * t)) * q;
      float leaflets = 0.035 + 0.17 * (1.0 - t) * smoothstep(0.02, 0.2, t) * (0.35 + 0.65 * abs(sin(rq.y * 34.0)));
      float sd = max(abs(rq.x) - leaflets, max(-rq.y, rq.y - len));
      float a = fill(sd);
      over(c, vec3(mix(0.55, 1.0, t) * (0.8 + 0.2 * smoothstep(0.0, 0.05, abs(rq.x)))), a);
    }
  } else if (sprite == 11) {
    c = leaves(p, 9.0, 80.0);
    for (int i = 0; i < 22; i++) {
      vec2 h = hash21(float(i) * 4.1 + 2.0);
      vec2 q = rot(h.x * 9.0) * (p - (h - 0.5) * 1.4) / 0.1;
      float along;
      float sd = blossom(q, along) * 0.1;
      sd = min(sd, (length(q) - 0.62) * 0.1);
      vec3 col = mix(vec3(0.75, 0.08, 0.36), vec3(0.98, 0.32, 0.58), smoothstep(0.1, 0.9, along));
      over(c, col, fill(sd));
      over(c, vec3(1.0, 0.85, 0.5), fill(length(q) - 0.14));
    }
  }
  if (sprite >= 12) c = blossomSpray(p, float(sprite) - 11.0);
  if (max(abs(p.x), abs(p.y)) > 1.0) c.a = 0.0;
  fragColor = c;
}
