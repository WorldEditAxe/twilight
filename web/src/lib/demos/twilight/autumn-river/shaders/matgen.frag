#version 320 es
// Paints the ground and bark materials once, at start-up: colour in RGB and a height in A, one layer per material.
// Every pattern wraps at the edge of the tile (the noise lattice is taken modulo its period), so the tiles repeat
// without seams; material.glsl then hides the repetition itself.
//   0 river gravel   1 fallen leaves   2 moss   3 rock   4 damp soil   5 oak bark   6 birch bark   7 maple bark
#include "frame.glsl"
#include "leaves.glsl"

uniform int uLayer;
in vec2 vUv;
out vec4 outColor;

// -- tileable noise -----------------------------------------------------------------------------------------------------
float thash(vec2 i, vec2 period) { return hash12(mod(i, period) + 0.5); }
vec2 thash2(vec2 i, vec2 period) { return hash22(mod(i, period) + 0.5); }

float tnoise(vec2 p, vec2 period) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(thash(i, period), thash(i + vec2(1.0, 0.0), period), f.x),
             mix(thash(i + vec2(0.0, 1.0), period), thash(i + vec2(1.0, 1.0), period), f.x), f.y);
}

/** Fractal noise over the tile: `freq` lattice cells across it at the first octave. 0..1. */
float tfbm(vec2 uv, vec2 freq, int octaves) {
  float s = 0.0, a = 0.5, n = 0.0;
  for (int i = 0; i < octaves; i++) {
    s += a * tnoise(uv * freq + float(i) * 13.7, freq);
    n += a;
    a *= 0.5;
    freq *= 2.0;
  }
  return s / n;
}

/** Cells: x distance to the nearest point, y to the edge between the two nearest, zw the nearest cell's random pair. */
vec4 tcells(vec2 uv, vec2 freq, float jitter) {
  vec2 p = uv * freq, i = floor(p), f = fract(p);
  float d1 = 9.0, d2 = 9.0;
  vec2 id = vec2(0.0), r1 = vec2(0.0), r2 = vec2(0.0);
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    vec2 g = vec2(float(x), float(y));
    vec2 h = thash2(i + g, freq);
    vec2 r = g + 0.5 + (h - 0.5) * jitter - f;
    float d = dot(r, r);
    if (d < d1) { d2 = d1; r2 = r1; d1 = d; r1 = r; id = h; }
    else if (d < d2) { d2 = d; r2 = r; }
  }
  float edge = dot(0.5 * (r1 + r2), normalize(r2 - r1));
  return vec4(sqrt(d1), edge, id);
}

// -- the materials ------------------------------------------------------------------------------------------------------

vec3 stoneColor(vec2 id, float speck) {
  id = fract(id);
  vec3 c = mix(vec3(0.36, 0.35, 0.33), vec3(0.2, 0.21, 0.22), id.x);               // greys
  c = mix(c, vec3(0.44, 0.36, 0.26), smoothstep(0.5, 0.7, id.y));                  // tan sandstone
  c = mix(c, vec3(0.27, 0.17, 0.12), smoothstep(0.88, 0.95, id.y));                // rusty
  c = mix(c, vec3(0.46, 0.45, 0.42), smoothstep(0.93, 0.99, id.x));                // pale quartz
  return c * (0.75 + 0.5 * speck);
}

vec4 gravel(vec2 uv) {
  // Three sizes of rounded stones, the big ones lying on the small ones; dark sand in the gaps.
  float speck = tfbm(uv, vec2(64.0), 3);
  float grain = tfbm(uv, vec2(200.0), 2);
  vec3 color = vec3(0.13, 0.11, 0.085) * (0.6 + 0.8 * grain);
  float height = 0.1 * grain;
  float sizes[3] = float[3](38.0, 19.0, 8.0);
  for (int k = 0; k < 3; k++) {
    float n = sizes[k];
    vec4 c = tcells(uv + float(k) * 0.37, vec2(n), 0.75);
    float present = step(k == 2 ? 0.5 : k == 1 ? 0.25 : 0.0, c.w);                   // not every cell holds a big stone
    // A stone: a dome around the cell's point, kept clear of the neighbours.
    float radius = 0.34 + 0.16 * c.z;
    float dome = sqrt(clamp(1.0 - (c.x * c.x) / (radius * radius), 0.0, 1.0)) * smoothstep(0.0, 0.1, c.y) * present;
    float h = dome * (0.3 + 0.7 * float(k + 1) / 3.0) * (0.7 + 0.3 * c.z);
    if (h > height) {
      height = h;
      color = stoneColor(c.zw * 3.7 + float(k) * 0.21, speck) * (0.7 + 0.3 * dome);
    }
  }
  return vec4(color, height);
}

vec4 litter(vec2 uv) {
  // Fallen leaves, layer over layer; the newest lie on top and are the brightest.
  float soil = tfbm(uv, vec2(24.0), 4);
  vec3 color = vec3(0.085, 0.06, 0.04) * (0.6 + 0.8 * soil);
  float height = 0.1 * soil;
  for (int layer = 0; layer < 6; layer++) {
    float n = 12.0 + float(layer);
    vec2 p = uv * n + float(layer) * 0.31, cell = floor(p);
    for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
      vec2 c = cell + vec2(float(x), float(y));
      vec2 r = thash2(c + float(layer) * 17.0, vec2(n));
      vec2 r2 = thash2(c + float(layer) * 17.0 + 5.0, vec2(n));
      float angle = r.x * 6.2832, size = 0.75 + 0.5 * r2.x;
      vec2 at = c + 0.5 + (r - 0.5) * 0.9;
      float ca = cos(angle), sa = sin(angle);
      vec2 q = mat2(ca, sa, -sa, ca) * (p - at) / size + vec2(0.0, 0.5);
      int kind = r2.y < 0.42 ? 0 : r2.y < 0.7 ? 1 : r2.y < 0.9 ? 2 : 3;
      float vein;
      float d = leafShape(kind, q, vein);
      if (d > 0.0) {
        // Older layers have gone brown; the top ones keep their colour.
        float hue = fract(r.y * 3.0 + r2.x) ;
        float age = float(5 - layer) / 5.0;
        float t = mix(0.3 + 0.62 * hue, 1.05 + 0.2 * hue, smoothstep(0.05, 0.75, age + (r2.x - 0.5) * 0.7));
        vec3 leafColor = autumnColor(t) * (0.82 - 0.3 * vein + 0.35 * q.x + 0.25 * (tnoise(p * 9.0, vec2(n * 9.0)) - 0.5));
        float edge = smoothstep(0.0, 0.035, d);
        color = mix(color * 0.5, leafColor * mix(0.45, 0.85, float(layer) / 5.0), edge);
        height = 0.15 + 0.14 * float(layer) + 0.06 * (1.0 - abs(q.x) * 3.0) - 0.05 * vein + 0.04 * edge;
      }
    }
  }
  return vec4(color, height);
}

vec4 moss(vec2 uv) {
  // Cushions of moss: soft domes, with a fine fuzz of shoots.
  vec4 c = tcells(uv, vec2(9.0), 1.0);
  vec4 c2 = tcells(uv + 0.5, vec2(31.0), 1.0);
  float fuzz = tfbm(uv, vec2(96.0), 3);
  float big = tfbm(uv, vec2(4.0), 4);
  float height = 0.55 * (1.0 - c.x * 0.9) + 0.25 * (1.0 - c2.x) + 0.2 * fuzz;
  vec3 color = mix(vec3(0.03, 0.05, 0.016), vec3(0.1, 0.14, 0.03), smoothstep(0.25, 0.85, height + (big - 0.5) * 0.5));
  color = mix(color, vec3(0.2, 0.2, 0.06), smoothstep(0.6, 0.9, fuzz) * 0.5);
  return vec4(color * (0.75 + 0.5 * fuzz), height);
}

vec4 rock(vec2 uv) {
  // Bedrock: broad smooth forms, beds of strata lying at a slant and stepping where they break, a few long cracks,
  // fine grain; pale lichen in patches. No small round shapes: this must not read as a heap of pebbles.
  float broad = tfbm(uv, vec2(2.0), 5);
  float fine = tfbm(uv, vec2(56.0), 4);
  float grain = tfbm(uv + 0.31, vec2(160.0), 2);
  // The beds: lines along x, tilted and bent by the broad forms; each bed has its own shade and stands a little proud.
  float along = uv.y * 7.0 + (broad - 0.5) * 2.2 + 0.35 * tfbm(vec2(uv.x * 0.5, uv.y), vec2(2.0, 5.0), 3);
  float bed = floor(along), within = fract(along);
  float shade = hash11(mod(bed, 7.0) * 3.7 + 1.3);
  float step = smoothstep(0.0, 0.07, within) * (1.0 - 0.5 * smoothstep(0.75, 1.0, within));
  // Cracks across the beds, long and few.
  vec4 cells = tcells(vec2(uv.x * 1.0 + (broad - 0.5) * 0.3, uv.y * 0.45), vec2(4.0, 2.0), 1.0);
  float crack = smoothstep(0.012, 0.0, cells.y) * smoothstep(0.3, 0.55, fine);
  float height = 0.42 * broad + 0.2 * step * (0.5 + 0.5 * shade) + 0.2 * fine + 0.06 * grain - 0.3 * crack;
  vec3 color = mix(vec3(0.19, 0.185, 0.18), vec3(0.33, 0.31, 0.285), shade * 0.7 + broad * 0.3);
  color = mix(color, vec3(0.3, 0.245, 0.19), smoothstep(0.5, 0.75, tfbm(uv + 0.6, vec2(3.0), 4)) * 0.6);     // iron-stained
  color *= 0.78 + 0.3 * fine + 0.14 * grain;
  color *= 1.0 - 0.55 * crack - 0.25 * (1.0 - smoothstep(0.0, 0.07, within));
  float lichen = smoothstep(0.6, 0.67, tfbm(uv + 0.3, vec2(5.0), 4)) * smoothstep(0.35, 0.6, fine);
  color = mix(color, vec3(0.42, 0.44, 0.35), lichen * 0.55);
  return vec4(color, height);
}

vec4 soil(vec2 uv) {
  // Dark damp earth with grit, small stones and bits of twig.
  float broad = tfbm(uv, vec2(5.0), 4), fine = tfbm(uv, vec2(70.0), 3);
  vec4 grit = tcells(uv, vec2(44.0), 1.0);
  float stone = smoothstep(0.24, 0.1, grit.x) * step(0.7, grit.z);
  vec3 color = mix(vec3(0.07, 0.05, 0.035), vec3(0.15, 0.11, 0.075), broad) * (0.7 + 0.6 * fine);
  color = mix(color, stoneColor(grit.zw, fine) * 0.8, stone);
  // Twigs: short dark lines at random angles.
  vec2 p = uv * 7.0, cell = floor(p);
  float twig = 0.0;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    vec2 c = cell + vec2(float(x), float(y));
    vec2 r = thash2(c, vec2(7.0));
    float a = r.x * 6.2832;
    vec2 q = mat2(cos(a), sin(a), -sin(a), cos(a)) * (p - c - 0.5 - (r - 0.5) * 0.8);
    twig = max(twig, smoothstep(0.02, 0.008, abs(q.y + 0.03 * sin(q.x * 9.0))) * step(abs(q.x), 0.2 + 0.25 * r.y));
  }
  color = mix(color, vec3(0.1, 0.07, 0.045), twig);
  return vec4(color, 0.4 * broad + 0.2 * fine + 0.35 * stone + 0.25 * twig);
}

vec4 barkOak(vec2 uv) {
  // Deep vertical furrows between corky ridges that split and join.
  float warp = tfbm(uv, vec2(6.0, 3.0), 3);
  vec4 c = tcells(vec2(uv.x + (warp - 0.5) * 0.12, uv.y), vec2(14.0, 3.0), 1.0);
  float ridge = smoothstep(0.0, 0.32, c.y);
  float fine = tfbm(uv, vec2(60.0, 20.0), 3);
  float cross = smoothstep(0.55, 0.8, tfbm(uv, vec2(10.0, 30.0), 2));
  float height = ridge * (0.75 + 0.25 * fine) - 0.12 * cross * ridge;
  vec3 color = mix(vec3(0.045, 0.035, 0.028), vec3(0.24, 0.2, 0.16), ridge * (0.55 + 0.45 * fine));
  color = mix(color, vec3(0.3, 0.28, 0.24), smoothstep(0.75, 1.0, ridge * fine + 0.25) * 0.5);
  color = mix(color, vec3(0.16, 0.2, 0.08), smoothstep(0.6, 0.8, tfbm(uv + 0.2, vec2(5.0), 4)) * 0.45);      // a green bloom of algae
  return vec4(color, height);
}

vec4 barkBirch(vec2 uv) {
  // Paper-white bark with dark horizontal lenticels, grey scars, and a little peeling.
  float broad = tfbm(uv, vec2(3.0, 5.0), 3);
  float fine = tfbm(uv, vec2(30.0, 90.0), 3);
  vec3 color = mix(vec3(0.62, 0.59, 0.53), vec3(0.74, 0.72, 0.67), broad) * (0.9 + 0.2 * fine);
  color = mix(color, vec3(0.7, 0.6, 0.5), smoothstep(0.55, 0.8, tfbm(uv + 0.4, vec2(4.0, 9.0), 3)) * 0.5);  // pinkish patches
  // Lenticels: thin dashes across the trunk.
  vec2 p = uv * vec2(7.0, 46.0), cell = floor(p);
  float dash = 0.0;
  for (int x = -1; x <= 1; x++) {
    vec2 c = cell + vec2(float(x), 0.0);
    vec2 r = thash2(c, vec2(7.0, 46.0));
    vec2 q = p - c - vec2(0.5 + (r.x - 0.5), 0.5);
    dash = max(dash, step(0.45, r.y) * smoothstep(0.42, 0.2, abs(q.y)) * smoothstep(0.2 + 0.7 * r.x, 0.1 + 0.6 * r.x, abs(q.x)));
  }
  // Black scars where branches were: rough diamonds.
  vec4 scars = tcells(uv, vec2(3.0, 4.0), 1.0);
  vec2 sq = vec2(scars.x) ;
  float scar = smoothstep(0.22, 0.1, scars.x * (1.0 + 0.6 * fine)) * step(0.55, scars.z);
  float dark = max(dash * 0.85, scar);
  color = mix(color, vec3(0.05, 0.045, 0.04), dark);
  float peel = smoothstep(0.6, 0.66, tfbm(uv + 0.1, vec2(5.0, 16.0), 3));
  color = mix(color, color * vec3(1.05, 0.93, 0.8), peel * 0.5);
  return vec4(color, 0.55 + 0.1 * fine - 0.3 * dark + 0.12 * peel + 0.1 * broad + sq.x * 0.0);
}

vec4 barkMaple(vec2 uv) {
  // Grey-brown plates, narrower and shallower than the oak's, flecked with lichen.
  float warp = tfbm(uv, vec2(5.0, 4.0), 3);
  vec4 c = tcells(vec2(uv.x + (warp - 0.5) * 0.1, uv.y), vec2(22.0, 5.0), 1.0);
  float ridge = smoothstep(0.0, 0.25, c.y);
  float fine = tfbm(uv, vec2(50.0, 30.0), 4);
  vec3 color = mix(vec3(0.06, 0.05, 0.04), mix(vec3(0.21, 0.18, 0.15), vec3(0.3, 0.27, 0.23), c.z), ridge * (0.5 + 0.5 * fine));
  color = mix(color, vec3(0.38, 0.42, 0.3), smoothstep(0.68, 0.74, tfbm(uv + 0.6, vec2(8.0), 4)) * 0.6);
  color = mix(color, vec3(0.12, 0.19, 0.05), smoothstep(0.55, 0.85, tfbm(uv + 0.25, vec2(4.0, 3.0), 4)) * 0.55);
  return vec4(color, ridge * (0.6 + 0.4 * fine));
}

void main() {
  vec4 m;
  if (uLayer == 0) m = gravel(vUv);
  else if (uLayer == 1) m = litter(vUv);
  else if (uLayer == 2) m = moss(vUv);
  else if (uLayer == 3) m = rock(vUv);
  else if (uLayer == 4) m = soil(vUv);
  else if (uLayer == 5) m = barkOak(vUv);
  else if (uLayer == 6) m = barkBirch(vUv);
  else m = barkMaple(vUv);
  outColor = vec4(sqrt(clamp(m.rgb, 0.0, 1.0)), clamp(m.a, 0.0, 1.0));
}
