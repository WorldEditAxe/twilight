// Materials of the rooms (interiors.ts ROOM), ids 100..119: included by props.frag after materials-island2.glsl, and
// reached through island2Material() (which also gives a room its daylight and keeps the sky out of it).
//
// Every one of them comes in variants (a colour, a species of wood, a pattern): interiors.ts tags the vertices, and the
// variant arrives in the hundreds of uv.y (shapes.ts tag()). Each fills the Surface with its four maps: an albedo that
// varies, a roughness that follows it, normal detail (bumpNormal) and occlusion (the mesh's own, baked per vertex, times
// the material's crevices).
//
//   100 wood (grain along u)      101 flooring (boards laid by where they are)   102 tatami        103 walls and ceilings
//   104 tiles                     105 cloth, leather, towels, curtains           106 metals        107 ceramics and lacquer
//   108 plastics                  109 paper, card, books                         110 leaves, fruit 111 lamp shades (lit)
//   112 rugs and mats (uv 0..1)   113 pictures (uv 0..1)                         114 screens       115 a clock's face
//   116 wicker and rattan         117 soil, rice, tea                            118 a mirror      119 keys (a piano's, a laptop's)
//   120 signs, price rails, posters and labels of a shop (uv 0..1), lettered from the sheet of words (words() in common.glsl)

// Cloth colours 0..23 (interiors.ts CLOTH names them).
vec3 clothTone(float v) {
  const vec3 tones[24] = vec3[24](
    vec3(0.56, 0.54, 0.48), vec3(0.46, 0.39, 0.29), vec3(0.10, 0.17, 0.11), vec3(0.46, 0.30, 0.06),
    vec3(0.38, 0.12, 0.06), vec3(0.035, 0.055, 0.13), vec3(0.42, 0.45, 0.48), vec3(0.06, 0.06, 0.065),
    vec3(0.20, 0.20, 0.21), vec3(0.60, 0.60, 0.58), vec3(0.50, 0.30, 0.30), vec3(0.30, 0.36, 0.26),
    vec3(0.05, 0.08, 0.20), vec3(0.25, 0.04, 0.06), vec3(0.30, 0.42, 0.55), vec3(0.55, 0.50, 0.40),
    vec3(0.17, 0.085, 0.04), vec3(0.025, 0.024, 0.024), vec3(0.08, 0.13, 0.25), vec3(0.55, 0.25, 0.05),
    vec3(0.20, 0.10, 0.28), vec3(0.05, 0.25, 0.25), vec3(0.58, 0.48, 0.10), vec3(0.50, 0.05, 0.04));
  return tones[int(clamp(v, 0.0, 23.0))];
}

// Plastics 0..15.
vec3 plasticTone(float v) {
  const vec3 tones[16] = vec3[16](
    vec3(0.58, 0.58, 0.56), vec3(0.40, 0.40, 0.40), vec3(0.10, 0.10, 0.11), vec3(0.018, 0.018, 0.02),
    vec3(0.50, 0.04, 0.03), vec3(0.04, 0.14, 0.42), vec3(0.58, 0.44, 0.04), vec3(0.06, 0.30, 0.10),
    vec3(0.56, 0.22, 0.03), vec3(0.55, 0.28, 0.34), vec3(0.04, 0.30, 0.30), vec3(0.50, 0.46, 0.36),
    vec3(0.50, 0.54, 0.56), vec3(0.24, 0.10, 0.36), vec3(0.16, 0.09, 0.05), vec3(0.32, 0.46, 0.58));
  return tones[int(clamp(v, 0.0, 15.0))];
}

// A book's cloth or paper cover by its number: muted, with now and then a bright one.
vec3 bookTone(float n) {
  vec3 h = hash33(vec3(n * 1.37, n * 0.71 + 3.0, 5.0));
  vec3 c = 0.05 + vec3(0.36, 0.30, 0.26) * h * h;
  c = mix(c, vec3(dot(c, vec3(0.34))), 0.45);
  if (h.x > 0.82) c = vec3(0.52, 0.50, 0.44);          // cream paperbacks
  if (h.y > 0.9) c = vec3(0.03, 0.03, 0.035);          // black
  return c;
}

// A painting by its number, at uv 0..1 (no people in any of them): fields of colour, ink mountains, blocks, hills
// under a low sun, loose strokes, a sea, leaves, a primed canvas, an underpainting, a child's crayons, brush strokes
// of ink on a scroll, rings, a night sky.
vec3 picture(float v, vec2 a) {
  vec4 n = texture(uNoise, a * 0.9 + v * 0.17), m = texture(uNoise, a * 3.7 + v * 0.31);
  vec3 c;
  if (v < 0.5) {
    float edge = (n.r - 0.5) * 0.06;
    c = mix(vec3(0.42, 0.10, 0.05), vec3(0.50, 0.30, 0.06), smoothstep(0.38, 0.44, a.y + edge));
    c = mix(c, vec3(0.12, 0.05, 0.10), smoothstep(0.70, 0.76, a.y + edge));
    c = mix(vec3(0.20, 0.07, 0.05), c, smoothstep(0.03, 0.08, min(min(a.x, 1.0 - a.x), min(a.y, 1.0 - a.y)) + edge));
  } else if (v < 1.5) {
    c = vec3(0.56, 0.53, 0.46);
    for (int k = 0; k < 4; k++) {
      float fk = float(k);
      float ridge = 0.62 - 0.13 * fk + 0.10 * sin(a.x * (4.0 + fk * 2.3) + fk * 2.1 + v) + 0.05 * sin(a.x * (11.0 + fk * 3.0) + fk) + 0.04 * (n.g - 0.5);
      float ink = smoothstep(ridge + 0.01, ridge - 0.01, a.y) * (1.0 - 0.75 * smoothstep(ridge, ridge - 0.22, a.y));
      c = mix(c, vec3(0.05, 0.055, 0.06) * (1.0 + fk * 0.6), ink * (0.35 + 0.18 * fk));
    }
    c = mix(c, vec3(0.45, 0.10, 0.06), 1.0 - smoothstep(0.035, 0.04, length((a - vec2(0.76, 0.80)) * vec2(1.0, 1.4))));
  } else if (v < 2.5) {
    vec2 g = vec2(step(0.33, a.x) + step(0.72, a.x), step(0.28, a.y) + step(0.66, a.y));
    float id = g.x + g.y * 3.0;
    c = id == 0.0 ? vec3(0.50, 0.07, 0.04) : id == 4.0 ? vec3(0.52, 0.42, 0.06) : id == 8.0 ? vec3(0.05, 0.10, 0.34) : vec3(0.55, 0.54, 0.50);
    vec2 l = min(min(abs(a - 0.33), abs(a - 0.72)), min(abs(a - vec2(0.72, 0.28)), abs(a - vec2(0.33, 0.66))));
    c = mix(vec3(0.03), c, smoothstep(0.008, 0.012, min(l.x, l.y)));
  } else if (v < 3.5) {
    float hills = 0.35 + 0.12 * sin(a.x * 5.0 + 1.0) + 0.06 * sin(a.x * 13.0), far = 0.5 + 0.08 * sin(a.x * 3.0 + 2.5);
    c = mix(vec3(0.50, 0.36, 0.22), vec3(0.20, 0.30, 0.38), smoothstep(0.3, 0.95, a.y));
    c = mix(c, vec3(0.58, 0.28, 0.12), 1.0 - smoothstep(0.07, 0.075, length((a - vec2(0.7, 0.66)) * vec2(1.6, 1.0))));
    c = mix(c, vec3(0.16, 0.22, 0.24), step(a.y, far));
    c = mix(c, vec3(0.07, 0.10, 0.09), step(a.y, hills));
  } else if (v < 4.5) {
    c = vec3(0.54, 0.52, 0.47);
    vec4 s1 = texture(uNoise, a * vec2(0.5, 1.3) + 0.2), s2 = texture(uNoise, a * vec2(1.4, 0.45) + 0.6);
    c = mix(c, vec3(0.06, 0.20, 0.30), smoothstep(0.52, 0.58, s1.r));
    c = mix(c, vec3(0.52, 0.20, 0.05), smoothstep(0.58, 0.63, s2.g));
    c = mix(c, vec3(0.50, 0.42, 0.10), smoothstep(0.66, 0.70, s1.g) * step(0.3, a.y));
    c = mix(c, vec3(0.03), smoothstep(0.045, 0.02, m.a) * smoothstep(0.5, 0.6, s2.r));
  } else if (v < 5.5) {
    float horizon = 0.42 + 0.004 * sin(a.x * 60.0);
    c = mix(vec3(0.50, 0.42, 0.34), vec3(0.22, 0.33, 0.44), smoothstep(horizon, 1.0, a.y));
    vec3 sea = mix(vec3(0.03, 0.10, 0.14), vec3(0.10, 0.24, 0.28), smoothstep(0.0, horizon, a.y)) * (0.8 + 0.4 * step(0.6, fract(a.y * 40.0 + n.r * 3.0)));
    c = mix(c, sea, step(a.y, horizon));
  } else if (v < 6.5) {
    c = vec3(0.52, 0.50, 0.42);
    for (int k = 0; k < 5; k++) {
      float fk = float(k);
      vec2 o = (a - vec2(0.2 + 0.15 * fk, 0.25 + 0.5 * fract(fk * 0.37 + v * 0.1))) * rot(0.6 + fk * 1.1);
      float leaf = smoothstep(0.02, 0.0, abs(o.x) * 2.2 + o.y * o.y * 9.0 - 0.13);
      float rib = smoothstep(0.006, 0.002, abs(o.x)) * step(abs(o.y), 0.12);
      c = mix(c, mix(vec3(0.06, 0.17, 0.08), vec3(0.14, 0.26, 0.10), fract(fk * 0.61)) * (1.0 - 0.5 * rib), leaf);
    }
  } else if (v < 7.5) {
    c = vec3(0.56, 0.55, 0.51) * (0.96 + 0.06 * m.b);
  } else if (v < 8.5) {
    c = mix(vec3(0.34, 0.22, 0.12), vec3(0.50, 0.44, 0.34), n.r);
    c = mix(c, vec3(0.12, 0.20, 0.24), smoothstep(0.5, 0.56, n.g) * step(a.x + n.b * 0.2, 0.62));
    c = mix(c, vec3(0.56, 0.55, 0.51), smoothstep(0.6, 0.7, a.x + n.b * 0.25));
  } else if (v < 9.5) {
    c = vec3(0.58, 0.57, 0.53);
    float wob = 0.012 * sin(a.x * 90.0) + 0.01 * (m.r - 0.5);
    float sun = smoothstep(0.012, 0.004, abs(length(a - vec2(0.78, 0.76)) - 0.09 + wob));
    float house = smoothstep(0.012, 0.004, abs(max(abs(a.x - 0.36) - 0.16, abs(a.y - 0.3) - 0.14) + wob));
    float roofLine = smoothstep(0.012, 0.004, abs(a.y - 0.44 - (0.2 - abs(a.x - 0.36)) * 0.9 + wob)) * step(abs(a.x - 0.36), 0.2);
    float grass = step(a.y, 0.16 + 0.03 * sin(a.x * 70.0)) * step(0.4, fract(a.x * 37.0 + m.g));
    c = mix(c, vec3(0.55, 0.36, 0.04), sun);
    c = mix(c, vec3(0.45, 0.08, 0.06), max(house, roofLine));
    c = mix(c, vec3(0.10, 0.34, 0.10), grass * 0.8);
  } else if (v < 10.5) {
    c = vec3(0.55, 0.53, 0.46) * (0.95 + 0.08 * m.b);
    for (int k = 0; k < 5; k++) {
      float fk = float(k);
      vec2 o = a - vec2(0.5 + 0.07 * sin(fk * 2.4 + v), 0.86 - 0.17 * fk);
      float stroke = smoothstep(0.03, 0.01, abs(o.y - 0.12 * sin(o.x * (9.0 + fk * 3.0) + fk * 1.9)) + abs(o.x) * 0.16 - 0.02 * n.r);
      c = mix(c, vec3(0.025, 0.025, 0.03), stroke * step(abs(o.x), 0.2 + 0.05 * sin(fk * 5.0)) * (0.7 + 0.3 * m.g));
    }
    c = mix(c, vec3(0.45, 0.07, 0.05), step(abs(a.x - 0.76), 0.035) * step(abs(a.y - 0.1), 0.035));
  } else if (v < 11.5) {
    float land = smoothstep(0.50, 0.53, n.r * 0.7 + m.g * 0.3);
    c = mix(vec3(0.22, 0.34, 0.42), mix(vec3(0.42, 0.40, 0.26), vec3(0.24, 0.34, 0.18), n.g), land);
    vec2 gr = abs(fract(a * vec2(8.0, 5.0)) - 0.5);
    c = mix(c, vec3(0.12), 0.25 * smoothstep(0.47, 0.49, max(gr.x, gr.y)));
  } else if (v < 12.5) {
    float r = length((a - 0.5) * vec2(1.0, 1.0)) * 2.0;
    float ring = floor(r * 6.0);
    vec3 h = hash33(vec3(ring, v, 2.0));
    c = r > 0.92 ? vec3(0.07, 0.08, 0.14) : 0.08 + 0.45 * h * h + vec3(0.1, 0.02, 0.0) * step(0.5, h.x);
  } else if (v < 13.5) {
    c = mix(vec3(0.015, 0.02, 0.06), vec3(0.08, 0.06, 0.16), a.y + n.r * 0.3);
    c += vec3(0.5, 0.5, 0.42) * step(0.985, hash12(floor(a * 90.0)));
    c = mix(c, vec3(0.02, 0.03, 0.03), step(a.y, 0.2 + 0.05 * sin(a.x * 9.0)));
  } else {
    // (14: not a painting but a go board's top: nineteen lines each way on kaya wood, nine star points.)
    vec2 g = (a - 0.5) * 20.6;
    float line = 1.0 - smoothstep(0.03, 0.07, min(abs(fract(g.x + 0.5) - 0.5), abs(fract(g.y + 0.5) - 0.5)));
    line *= step(max(abs(g.x), abs(g.y)), 9.06);
    vec2 star = abs(abs(g) - vec2(6.0)) ;
    float dot9 = 1.0 - smoothstep(0.1, 0.16, min(length(abs(g) - 6.0), min(length(vec2(abs(g.x) - 6.0, g.y)), min(length(vec2(g.x, abs(g.y) - 6.0)), length(g)))));
    c = mix(vec3(0.50, 0.38, 0.17), vec3(0.56, 0.44, 0.21), texture(uNoise, a * vec2(0.3, 5.0)).r);
    c = mix(c, vec3(0.03), max(line, dot9) + star.x * 0.0);
  }
  return c;
}

// What a screen shows, at uv 0..1: 0 an editor's coloured lines of code, 1 a desktop with windows, 2 a film of a
// landscape, 3 a sequencer's tracks, 4 switched off, 5 a small green display with digits.
vec3 screenPicture(float v, vec2 a, float t) {
  if (v < 0.5) {
    // (an editor: lines of a program, read from the top, a blank line now and then; the comment green, the rest by line)
    float line = floor((1.0 - a.y) * 20.0), which = mod(line * 3.0 + floor(line / 8.0), 8.0);
    float text = words(114.0 + which, vec2((a.x - 0.07) / 0.5, 1.0 - fract((1.0 - a.y) * 20.0))) * step(0.15, hash11(line * 1.7 + 0.3)) * step(a.y, 0.96);
    vec3 ink = which > 6.5 ? vec3(0.45, 0.75, 0.45) : mix(vec3(0.6, 0.8, 0.95), vec3(0.95, 0.7, 0.4), step(0.6, hash11(line * 2.3)));
    vec3 c = vec3(0.03, 0.035, 0.05) + ink * text * 0.9;
    c = mix(c, vec3(0.06, 0.065, 0.085), step(a.x, 0.045));
    return c;
  }
  if (v < 1.5) {
    vec3 c = mix(vec3(0.10, 0.22, 0.40), vec3(0.45, 0.30, 0.42), a.y + 0.2 * sin(a.x * 3.0));
    vec2 w1 = abs(a - vec2(0.36, 0.56)) - vec2(0.26, 0.3), w2 = abs(a - vec2(0.72, 0.42)) - vec2(0.2, 0.26);
    float page = step(0.5, fract(a.y * 26.0)) * step(0.3, hash11(floor(a.y * 26.0) * 3.3)) * step(fract(a.x * 3.1), 0.8);
    if (max(w2.x, w2.y) < 0.0) c = mix(vec3(0.80, 0.82, 0.84), vec3(0.2, 0.2, 0.22), page * 0.7 * step(w2.y, -0.05)) * (w2.y > -0.04 ? 0.55 : 1.0);
    if (max(w1.x, w1.y) < 0.0) c = mix(vec3(0.86, 0.86, 0.84), vec3(0.15, 0.15, 0.17), page * 0.8 * step(w1.y, -0.05)) * (w1.y > -0.04 ? 0.5 : 1.0);
    return mix(c, vec3(0.05, 0.05, 0.07), step(a.y, 0.045));
  }
  if (v < 2.5) {
    float drift = t * 0.01;
    vec3 c = mix(vec3(0.75, 0.6, 0.4), vec3(0.2, 0.4, 0.7), smoothstep(0.35, 0.9, a.y));
    c = mix(c, vec3(0.9, 0.85, 0.8), smoothstep(0.6, 0.75, texture(uNoise, a * vec2(0.4, 0.9) + vec2(drift, 0.0)).r) * step(0.5, a.y));
    c = mix(c, vec3(0.16, 0.26, 0.3), step(a.y, 0.46 + 0.1 * sin(a.x * 4.0 + 1.0) + 0.03 * sin(a.x * 17.0)));
    c = mix(c, vec3(0.06, 0.16, 0.07), step(a.y, 0.30 + 0.06 * sin(a.x * 7.0 + 2.0)));
    return c;
  }
  if (v < 3.5) {
    float track = floor(a.y * 9.0), ft = fract(a.y * 9.0);
    float clip = step(0.35, hash11(floor(a.x * 14.0 + track * 5.0) + track * 3.0)) * step(0.12, ft) * step(ft, 0.88) * step(0.14, a.x);
    vec3 hue = 0.25 + 0.6 * hash33(vec3(track, 1.0, 4.0));
    float wave = step(abs(ft - 0.5), 0.3 * texture(uNoise, vec2(a.x * 6.0, track * 0.13)).b);
    vec3 c = mix(vec3(0.05, 0.05, 0.06), hue * (0.45 + 0.5 * wave), clip);
    c = mix(c, vec3(0.9), step(abs(a.x - 0.14 - fract(t * 0.02) * 0.8), 0.002));
    return mix(c, vec3(0.10, 0.10, 0.11), step(a.x, 0.13) * step(0.1, ft));
  }
  if (v < 4.5) return vec3(0.0);
  vec2 g = a * vec2(4.0, 1.0);
  float seg = step(0.2, fract(g.x)) * step(fract(g.x), 0.8) * step(0.2, a.y) * step(a.y, 0.8) * step(0.3, hash12(floor(vec2(g.x * 3.0, a.y * 5.0)) + floor(g.x)));
  // (a small green display: the shop's name in dark segments)
  return mix(vec3(0.10, 0.16, 0.10), vec3(0.02, 0.05, 0.02), words(58.0, inBox(a, 0.04, 0.1, 0.96, 0.9)) + 0.0 * seg) * 1.6;
}

void roomMaterial(int mat, vec3 P, vec3 q, vec3 N, vec3 V, vec2 uv, float vao, inout Surface s, inout vec3 emission) {
  float variant = max(floor(uv.y / 100.0), 0.0);
  vec2 tuv = vec2(uv.x, uv.y - variant * 100.0 - 50.0);
  int vi = int(variant + 0.5);
  // (Cloth numbered 50 and up is the cloth 50 lower, as one thin sheet: a curtain, interiors.ts THIN.)
  bool thin = mat == 105 && vi >= 50;
  if (thin) { vi -= 50; variant -= 50.0; }
  vec4 n2 = texture(uNoise, P.xz * 0.53 + P.y * 0.31);
  vec4 n3 = texture(uNoise, P.xz * 2.9 + P.y * 1.7);
  // Along a wall and up it, or the plan on a floor: for what is laid out by where it is (boards, tiles, paper).
  vec2 wp = abs(N.y) > 0.5 ? q.xz : vec2(abs(N.z) > 0.5 ? q.x : q.z, q.y);
  s.ao = vao;
  if (mat == 100) {
    // Furniture wood: the grain runs along u in long streaks, cathedral figure where the board was cut through the
    // rings, open pores; lacquered smoother on the dense late wood. Ten species and finishes.
    const vec3 dark[10] = vec3[10](vec3(0.30, 0.19, 0.10), vec3(0.10, 0.055, 0.03), vec3(0.42, 0.31, 0.17), vec3(0.52, 0.51, 0.48), vec3(0.02, 0.018, 0.016),
                                   vec3(0.22, 0.09, 0.04), vec3(0.47, 0.40, 0.28), vec3(0.24, 0.22, 0.19), vec3(0.25, 0.12, 0.045), vec3(0.010, 0.010, 0.011));
    const vec3 pale[10] = vec3[10](vec3(0.50, 0.36, 0.21), vec3(0.22, 0.13, 0.075), vec3(0.58, 0.46, 0.28), vec3(0.57, 0.56, 0.53), vec3(0.05, 0.045, 0.04),
                                   vec3(0.38, 0.19, 0.09), vec3(0.57, 0.50, 0.38), vec3(0.38, 0.36, 0.32), vec3(0.45, 0.25, 0.10), vec3(0.014, 0.014, 0.016));
    const float gloss[10] = float[10](0.42, 0.36, 0.52, 0.34, 0.28, 0.34, 0.5, 0.72, 0.28, 0.07);
    int w = min(vi, 9);
    float piece = hash12(floor(P.xz * 2.0) + floor(P.y * 2.0)) * 7.0;                // (each part its own stretch of board)
    vec4 g1 = texture(uNoise, vec2(tuv.x * 0.13 + piece * 0.0, tuv.y * 2.9 + 0.31));
    vec4 g2 = texture(uNoise, vec2(tuv.x * 1.1, tuv.y * 23.0));
    float rings = 0.5 + 0.5 * sin(tuv.y * 130.0 + g1.r * 9.0 + sin(tuv.x * 1.7) * 2.0) * smoothstep(1.2, 0.4, fwidth(tuv.y) * 130.0);
    float grain = mix(g1.r, rings, w == 3 || w == 9 ? 0.03 : 0.1) * (0.85 + 0.3 * g2.b);
    float pores = smoothstep(0.62, 0.8, g2.r) * (w == 3 || w == 9 ? 0.15 : 1.0);
    s.albedo = mix(dark[w], pale[w], saturate(grain)) * (1.0 - 0.22 * pores) * (0.93 + 0.14 * n2.r);
    s.rough = gloss[w] + 0.16 * grain + 0.2 * pores * gloss[w];
    s.f0 = w == 9 ? 0.05 : 0.04;
    s.N = bumpNormal(P, N, grain * 0.5 - pores * 0.6, w == 9 ? 0.0001 : 0.0007);
    s.ao *= 1.0 - 0.12 * pores;
  } else if (mat == 101) {
    // Flooring, by where it lies: 0 oak, 1 grey-washed ash, 2 walnut, 3 maple boards (staggered lengths, bevelled
    // joints, a satin lacquer worn matt along the ways people walk); 4 mosaic parquet; 5 cushion vinyl in a kitchen;
    // 6 a studio's painted boards, spattered; 7 a veranda's pine.
    vec2 fp = q.xz;
    float scuff = smoothstep(0.5, 0.8, n2.r);
    if (vi == 5) {
      vec2 t = fract(fp / 0.3);
      float joint = 1.0 - smoothstep(0.0, 0.012, min(min(t.x, 1.0 - t.x), min(t.y, 1.0 - t.y)));
      float chk = mod(floor(fp.x / 0.3) + floor(fp.y / 0.3), 2.0);
      s.albedo = mix(vec3(0.46, 0.43, 0.36), vec3(0.36, 0.34, 0.29), chk) * (0.94 + 0.1 * n3.b) * (1.0 - 0.25 * joint);
      s.rough = 0.34 + 0.08 * scuff;
      s.N = bumpNormal(P, N, n3.g * 0.4 - joint, 0.0008);
      s.ao *= 1.0 - 0.15 * joint;
    } else {
      float bw = vi == 4 ? 0.06 : vi == 2 ? 0.11 : 0.14, seg, fx, board, fz;
      vec2 gp = fp;
      if (vi == 4) {
        vec2 cell = floor(fp / 0.3);
        if (mod(cell.x + cell.y, 2.0) > 0.5) gp = fp.yx;
        board = floor(gp.y / bw) + cell.x * 7.0; fz = fract(gp.y / bw);
        seg = cell.x + cell.y * 13.0; fx = fract(gp.x / 0.3);
      } else {
        board = floor(gp.y / bw); fz = fract(gp.y / bw);
        float off = hash11(board * 1.37) * 1.8;
        seg = floor((gp.x + off) / 1.8); fx = fract((gp.x + off) / 1.8);
      }
      vec4 gr = texture(uNoise, vec2(gp.x * 0.35 + seg * 0.31, gp.y * 3.3 + board * 0.17));
      vec4 fine = texture(uNoise, vec2(gp.x * 1.9, gp.y * 21.0 + board * 0.5));
      // The joints between boards and at their ends. A joint narrower than a pixel is drawn a pixel wide and that
      // much fainter (as a camera would average it): drawn at its own width it lands on one pixel in three along
      // its length, a dashed line.
      float pz = fwidth(gp.y / bw), px = fwidth(vi == 4 ? gp.x / 0.3 : gp.x / 1.8);
      float seam = (1.0 - smoothstep(0.0, max(0.03, pz), min(fz, 1.0 - fz))) * min(1.0, 0.03 / pz)
                 + (1.0 - smoothstep(0.0, max(0.003, px), min(fx, 1.0 - fx))) * min(1.0, 0.003 / px);
      seam = min(seam, 1.0) * smoothstep(0.6, 0.15, pz);
      vec3 lo = vi == 1 ? vec3(0.30, 0.28, 0.25) : vi == 2 ? vec3(0.09, 0.05, 0.03) : vi == 3 ? vec3(0.44, 0.34, 0.20) : vi == 6 ? vec3(0.20, 0.20, 0.20) : vi == 7 ? vec3(0.34, 0.24, 0.13) : vec3(0.24, 0.15, 0.085);
      vec3 hi = vi == 1 ? vec3(0.47, 0.45, 0.41) : vi == 2 ? vec3(0.20, 0.12, 0.07) : vi == 3 ? vec3(0.56, 0.46, 0.30) : vi == 6 ? vec3(0.30, 0.30, 0.295) : vi == 7 ? vec3(0.50, 0.38, 0.22) : vec3(0.39, 0.27, 0.16);
      float figure = gr.r * 0.8 + 0.2 * fine.r;
      vec3 wood = mix(lo, hi, figure) * (0.88 + 0.2 * hash12(vec2(board, seg))) * (0.95 + 0.1 * fine.g);
      // (The wear dulls the lacquer by a shade, no more: a floor whose gloss comes and goes in patches looks wet.)
      float rgh = mix(0.31, 0.39, scuff) + 0.06 * fine.b;
      float raised = 0.0;
      if (vi == 6) {
        // Years of work on the floor: here and there a spill that spread and skinned over, round it the drops that
        // flew from the brush, most of the boards clean. Paint lies on the wood: a low dome with an enamel's gloss,
        // one colour to a spill (whatever was on the easel that week).
        vec4 sp = texture(uNoise, fp * 0.55), sp2 = texture(uNoise, fp * 2.9 + 0.4), sp3 = texture(uNoise, fp * 14.0);
        float where = smoothstep(0.55, 0.8, sp.g);                                   // the places where work was done
        float spill = smoothstep(0.735, 0.76, sp.r * 0.6 + sp2.g * 0.4) * where;
        float drops = smoothstep(0.80, 0.83, sp3.b) * smoothstep(0.5, 0.7, sp2.r) * where;
        float drip = max(spill, drops);
        vec3 key = vec3(floor(fp * 0.7 + 0.5), 3.0);
        vec3 paint = 0.06 + 0.42 * hash33(key);
        paint = mix(paint, vec3(0.52, 0.51, 0.47), step(0.72, hash12(key.xy)));
        paint *= 0.9 + 0.2 * sp3.r;
        wood = mix(wood, paint, drip);
        rgh = mix(rgh, 0.16 + 0.1 * sp3.g, drip);
        // (how far it stands up: a skin's rounded edge, flat on top)
        raised = max(smoothstep(0.735, 0.80, sp.r * 0.6 + sp2.g * 0.4) * where, smoothstep(0.80, 0.90, sp3.b) * smoothstep(0.5, 0.7, sp2.r) * where);
        seam *= 1.0 - drip;
      }
      s.albedo = wood * (1.0 - 0.5 * seam);
      s.rough = rgh;
      s.f0 = 0.045;
      s.N = bumpNormal(P, N, figure * 0.3 * (1.0 - raised) + fine.g * 0.2 - seam * 1.4 + raised * 1.6, 0.0012);
      s.ao *= 1.0 - 0.3 * seam;
    }
  } else if (mat == 102) {
    // Tatami: rush woven across the mat (u runs along it): a rib every few millimetres, the warp showing as rows of
    // dimples; green-gold where it is newer, straw where the sun has had it, each mat its own tone.
    float pitch = 1.0 / 0.0042;
    float visible = smoothstep(0.5, 0.15, max(fwidth(tuv.x), fwidth(tuv.y)) * pitch);
    float rib = 0.5 + 0.5 * sin(tuv.x * pitch * TAU) * visible;
    float warp = (0.5 + 0.5 * sin(tuv.y * TAU / 0.031)) * visible;
    vec4 t1 = texture(uNoise, tuv * vec2(0.6, 7.0) + variant * 0.37), t2 = texture(uNoise, tuv * vec2(0.9, 0.4) + variant * 0.61);
    vec3 rush = mix(vec3(0.40, 0.36, 0.21), vec3(0.50, 0.44, 0.27), t2.r * 0.7 + 0.3 * hash11(variant * 3.7));
    rush = mix(rush, vec3(0.36, 0.38, 0.22), smoothstep(0.55, 0.8, t2.g) * 0.4);
    s.albedo = rush * (0.82 + 0.22 * rib) * (0.92 + 0.12 * t1.b) * (1.0 - 0.12 * warp * (1.0 - rib));
    s.rough = 0.62 + 0.2 * rib + 0.08 * t1.g;
    s.N = bumpNormal(P, N, rib * 0.7 + warp * 0.3 + t1.b * 0.2, 0.0007);
    s.ao *= 0.9 + 0.1 * rib;
  } else if (mat == 103) {
    // Walls and ceilings: 0 cream and 1 white vinyl paper with its fine emboss, 2 green and 3 ochre sand plaster
    // (juraku: a Japanese room's walls, matt, with flecks of straw and mica), 4 pale blue, 5 fair-faced concrete,
    // 6 a ceiling's board, 7 sage, 8 old rose, 9 deep teal. Grime gathers towards the floor and in the corners.
    const vec3 tone[12] = vec3[12](vec3(0.56, 0.52, 0.45), vec3(0.58, 0.585, 0.59), vec3(0.36, 0.39, 0.27), vec3(0.48, 0.41, 0.28), vec3(0.43, 0.50, 0.56),
                                   vec3(0.34, 0.34, 0.33), vec3(0.57, 0.56, 0.53), vec3(0.40, 0.45, 0.36), vec3(0.52, 0.38, 0.36), vec3(0.07, 0.20, 0.22),
                                   vec3(0.55, 0.54, 0.50), vec3(0.54, 0.52, 0.47));
    int w = min(vi, 11);
    vec4 e1 = texture(uNoise, wp * 3.1 + 0.2), e2 = texture(uNoise, wp * 9.7 + 0.5);
    bool sand = w == 2 || w == 3;
    float emboss = sand ? e2.b * 0.7 + e1.a * 0.3 : w == 5 ? e1.r * 0.6 + e2.g * 0.4 : e1.b * 0.5 + e2.r * 0.5;
    vec3 c = tone[w] * (0.94 + 0.1 * emboss) * (0.96 + 0.08 * n2.g);
    if (sand) c = mix(c, vec3(0.50, 0.44, 0.30), smoothstep(0.82, 0.9, e2.r) * 0.6);                  // straw
    if (w == 5) c *= 1.0 - 0.3 * smoothstep(0.03, 0.02, length((fract(wp / vec2(0.9, 0.45) + 0.5) - 0.5) * vec2(0.9, 0.45)));
    if (w == 6) c *= 1.0 - 0.2 * (1.0 - smoothstep(0.0, 0.006, abs(fract(wp.y / 0.45) - 0.5) * 0.45 - 0.0));
    float relief = 0.0;
    if (w == 10) {
      // A suspended ceiling: mineral-fibre tiles 60 cm square in a grid of white T-bars, each pitted with fine fissures.
      vec2 g = fract(wp / 0.6), cellId = floor(wp / 0.6);
      float bar = 1.0 - smoothstep(0.012, 0.016, min(min(g.x, 1.0 - g.x), min(g.y, 1.0 - g.y)) * 0.6);
      float lip = 1.0 - smoothstep(0.016, 0.024, min(min(g.x, 1.0 - g.x), min(g.y, 1.0 - g.y)) * 0.6);
      vec4 pit = texture(uNoise, wp * 7.0 + cellId * 0.37);
      float fissure = smoothstep(0.62, 0.8, pit.b) * 0.5 + smoothstep(0.05, 0.02, pit.a) * 0.6;
      c = mix(tone[10] * (0.93 + 0.1 * hash12(cellId)) * (1.0 - 0.3 * fissure * (1.0 - bar)), vec3(0.58), bar) * (1.0 - 0.3 * (lip - bar));
      relief = bar * 1.5 - fissure - (lip - bar);
      // (a tile gone a little yellow where the roof once leaked)
      c *= mix(vec3(1.0), vec3(0.96, 0.93, 0.85), smoothstep(0.8, 0.95, n2.g) * (1.0 - bar));
    } else if (w == 11) {
      // A shop's wall: laminated panels 90 cm wide with a hairline joint, scuffed at trolley height, dusty towards the top.
      float joint = 1.0 - smoothstep(0.0, 0.004, abs(fract(wp.x / 0.9) - 0.5) * 0.9);
      float scuff = smoothstep(0.35, 0.75, n2.r) * smoothstep(0.9, 0.15, wp.y) * 0.12;
      c *= (1.0 - 0.35 * joint) * (1.0 - scuff);
      relief = -joint;
    }
    s.albedo = c;
    s.rough = sand ? 0.94 : w == 5 ? 0.7 + 0.2 * e1.g : w == 11 ? 0.45 + 0.2 * e2.g : 0.8 + 0.12 * e2.g;
    s.N = bumpNormal(P, N, emboss + relief * 3.0, sand ? 0.0012 : 0.0007);
    s.ao *= 0.94 + 0.06 * emboss;
  } else if (mat == 104) {
    // Tiles, each with its joint, its own tone, and a glaze that the grout does not have: 0 terracotta, 1 slate and
    // 2 speckled grey floor tiles (30 cm), 3 small white glazed wall tiles, 4 a bathroom's blue mosaic, 5 large
    // charcoal porcelain, 6 cream wall tiles, 7 an entrance's granite setts.
    float size = vi == 3 ? 0.1 : vi == 4 ? 0.048 : vi == 5 ? 0.45 : vi == 6 ? 0.15 : vi == 7 ? 0.2 : 0.3;
    vec2 tc = wp / size;
    if (vi == 7 || vi == 6) tc.x += 0.5 * mod(floor(tc.y), 2.0);                                     // a running bond
    vec2 f = fract(tc), cell = floor(tc);
    float edge = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)) * size;
    // The joint is a crisp line however near the eye comes: its edge is as wide as a pixel, not a fixed ramp (which
    // from a hand away was a blur wider than the joint). The glaze rolls over into it within 3 mm.
    float px = max(fwidth(edge), 5e-5);
    float grout = 1.0 - smoothstep(0.0013 - px, 0.0013 + px, edge);
    float lip = 1.0 - smoothstep(0.0013, 0.0045, edge);                                               // the cushioned edge
    float tone = hash12(cell);
    vec3 tile = vi == 0 ? mix(vec3(0.30, 0.15, 0.085), vec3(0.38, 0.21, 0.12), tone)
              : vi == 1 ? mix(vec3(0.075, 0.08, 0.085), vec3(0.13, 0.135, 0.14), tone)
              : vi == 2 ? vec3(0.30, 0.30, 0.29) * (0.85 + 0.2 * tone) * (0.8 + 0.4 * step(0.7, n3.b))
              : vi == 3 ? vec3(0.58, 0.58, 0.56) * (0.96 + 0.04 * tone)
              : vi == 4 ? mix(vec3(0.10, 0.24, 0.34), vec3(0.30, 0.44, 0.50), tone * tone)
              : vi == 5 ? vec3(0.07, 0.07, 0.075) * (0.9 + 0.3 * tone)
              : vi == 6 ? vec3(0.52, 0.48, 0.40) * (0.95 + 0.06 * tone)
              : mix(vec3(0.27, 0.26, 0.24), vec3(0.40, 0.385, 0.36), tone) * (0.8 + 0.4 * n3.r);
    tile *= 0.93 + 0.14 * texture(uNoise, wp * 1.3 + cell * 0.13).r;
    bool matt = vi == 0 || vi == 1 || vi == 7;
    // Close to: the grout is sanded cement (grains, darker where it stays damp), the glaze is never flat (it pools as
    // it is fired: a slow waviness, pinholes) and no two tiles sit quite in one plane.
    vec4 sand = texture(uNoise, wp * 61.0), glaze = n3.gbar;
    vec3 joint = (vi == 3 || vi == 6 ? vec3(0.34, 0.33, 0.31) : vec3(0.12, 0.115, 0.11)) * (0.72 + 0.5 * sand.b) * (0.85 + 0.3 * n3.r);
    float pin = matt ? 0.0 : smoothstep(0.80, 0.84, sand.a) * step(0.55, glaze.r);
    s.albedo = mix(tile * (1.0 - 0.25 * pin), joint, grout);
    s.rough = mix(matt ? 0.5 + 0.2 * n3.g : 0.09 + 0.07 * n3.g + 0.05 * glaze.g + 0.3 * pin, 0.92, grout);
    s.f0 = 0.05;
    float tilt = dot(f - 0.5, hash22(cell) - 0.5) * size * 0.012;
    s.N = bumpNormal(P, N, -grout * (0.9 + 0.5 * sand.b) - lip * 0.55 + (matt ? n3.g * 0.4 : glaze.g * 0.22 - pin * 0.15) + tilt / 0.0016, 0.0016);
    s.ao *= 1.0 - 0.4 * grout;
  } else if (mat == 105) {
    // Cloth. 0..23 plain colours (16, 17: leather); 24.. patterns: stripes, gingham, plaid, an indigo futon print,
    // dots, a tatami's brocade border (31 black, 32 green), terry towels (33, 34), a knit (35), a sheer (36), a
    // patchwork quilt (37), a noren's indigo (38), canvas (39).
    vec3 c = clothTone(variant);
    float thread = 1.0 / 0.0016;
    // (the threads fade out well before a pixel holds a whole one: seen along the cloth they would beat with the pixels)
    float visible = smoothstep(0.28, 0.07, length(fwidth(tuv)) * thread);
    // A plain weave: warp over weft, weft over warp, turn about. Each crossing shows the thread that lies on top,
    // a round ridge along its own direction, and dips where it goes under its neighbours.
    vec2 th = tuv * thread, cell = floor(th), in_ = fract(th) - 0.5;
    bool warp = mod(cell.x + cell.y, 2.0) < 0.5;
    float weave = 0.5 + (cos((warp ? in_.x : in_.y) * PI) * (0.6 + 0.4 * cos((warp ? in_.y : in_.x) * TAU)) - 0.5) * visible;
    // What makes cloth look like cloth and not like painted board: the fibres that stand off the threads catch the
    // light at a glancing angle, a soft bright rim round every fold (gSheen: the pale colour of that fuzz).
    float fuzz = 0.36;
    float nap = 0.0012, rgh = 0.9;
    bool leather = vi == 16 || vi == 17;
    if (leather) {
      vec4 l = texture(uNoise, tuv * 6.0);
      weave = smoothstep(0.02, 0.07, l.a);                                                            // the hide's grain: creases between cells
      c *= 0.85 + 0.3 * texture(uNoise, tuv * 0.8).r;
      rgh = 0.42 + 0.2 * l.r; nap = 0.0006; fuzz = 0.0;
    } else if (vi >= 24) {
      vec2 g = tuv;
      if (vi == 24) c = mix(vec3(0.05, 0.075, 0.17), vec3(0.56, 0.56, 0.54), step(0.5, fract(g.y / 0.05)));
      else if (vi == 25) c = mix(vec3(0.46, 0.30, 0.06), vec3(0.55, 0.50, 0.40), step(0.35, fract(g.y / 0.08)));
      else if (vi == 26) c = mix(vec3(0.56, 0.55, 0.52), vec3(0.45, 0.06, 0.05), 0.5 * (step(0.5, fract(g.x / 0.03)) + step(0.5, fract(g.y / 0.03))));
      else if (vi == 27) {
        vec2 k = fract(g / 0.12);
        c = mix(vec3(0.07, 0.17, 0.11), vec3(0.04, 0.06, 0.14), 0.5 * (step(0.5, k.x) + step(0.5, k.y)));
        c = mix(c, vec3(0.50, 0.42, 0.10), max(step(abs(k.x - 0.25), 0.03), step(abs(k.y - 0.25), 0.03)) * 0.7);
      } else if (vi == 28) {
        vec2 k = fract(g / 0.07) - 0.5;
        float star = smoothstep(0.012, 0.004, min(min(abs(k.x), abs(k.y)), abs(abs(k.x) - abs(k.y)) * 0.7)) * step(length(k), 0.42);
        c = mix(vec3(0.04, 0.06, 0.16), vec3(0.48, 0.50, 0.52), star);
      } else if (vi == 29) c = mix(vec3(0.55, 0.50, 0.42), vec3(0.50, 0.24, 0.26), smoothstep(0.3, 0.25, length(fract(g / 0.06 + vec2(0.5 * mod(floor(g.y / 0.06), 2.0), 0.0)) - 0.5)));
      else if (vi == 30) {
        vec2 cell = floor(g / 0.09);
        c = mix(vec3(0.57, 0.57, 0.55), 0.12 + 0.45 * hash33(vec3(cell, 2.0)), smoothstep(0.3, 0.26, length(fract(g / 0.09) - 0.5)));
      } else if (vi == 31 || vi == 32) {
        vec2 k = abs(fract(g / 0.022) - 0.5);
        c = mix(vi == 31 ? vec3(0.018, 0.018, 0.022) : vec3(0.04, 0.10, 0.06), vi == 31 ? vec3(0.30, 0.24, 0.10) : vec3(0.36, 0.33, 0.16), smoothstep(0.1, 0.06, k.x + k.y) * 0.7);
      } else if (vi == 33 || vi == 34) {
        c = vi == 33 ? vec3(0.58, 0.58, 0.56) : vec3(0.20, 0.34, 0.48);
        weave = texture(uNoise, tuv * 38.0).b; nap = 0.003; rgh = 0.97; fuzz = 1.0;   // (terry: all loops)
      } else if (vi == 35) {
        vec2 k = vec2(g.x / 0.007, g.y / 0.009);
        weave = 0.5 + 0.5 * sin((k.x + 0.5 * abs(fract(k.y) - 0.5)) * TAU) * smoothstep(1.2, 0.4, fwidth(k.x));
        c = vec3(0.30, 0.30, 0.31); nap = 0.0025; rgh = 0.95; fuzz = 0.9;
      } else if (vi == 36) {
        // A sheer voile, as cloth: pale and thin. (It was once a screen-door pattern, one pixel in two discarded, which
        // swam and streaked as the camera moved; what must be seen through is glass, in the blended pass.)
        c = vec3(0.58, 0.58, 0.56);
        s.translucency = 0.7;
      } else if (vi == 37) {
        vec2 cell = floor(g / 0.16);
        vec3 h = hash33(vec3(cell, 7.0));
        c = h.x < 0.3 ? vec3(0.30, 0.11, 0.09) : h.x < 0.55 ? vec3(0.38, 0.30, 0.15) : h.x < 0.8 ? vec3(0.10, 0.13, 0.22) : vec3(0.44, 0.41, 0.35);
        c *= 0.8 + 0.3 * step(0.5, fract((g.x + g.y * (h.y > 0.5 ? 1.0 : -1.0)) / 0.02)) * step(0.5, h.z);
        vec2 st = abs(fract(g / 0.16) - 0.5);
        c *= 1.0 - 0.3 * smoothstep(0.47, 0.5, max(st.x, st.y));
      } else if (vi == 38) {
        c = vec3(0.04, 0.065, 0.17) * (0.8 + 0.4 * texture(uNoise, tuv * vec2(3.0, 40.0)).r);
      } else {
        c = vec3(0.46, 0.42, 0.34);
        thread = 1.0 / 0.003;
      }
    }
    // (worn and washed cloth is not one tone: paler along the folds' crowns, a slow unevenness of the dye)
    s.albedo = c * (0.80 + 0.3 * weave) * (0.86 + 0.28 * n2.r) * (0.94 + 0.12 * n3.g);
    s.rough = rgh;
    // A curtain is one sheet with the window behind it: the day shows through, in the cloth's own colour.
    s.translucency = max(s.translucency, leather ? 0.0 : thin ? 0.55 : 0.15);
    s.N = bumpNormal(P, N, weave * 0.7 + n3.r * 0.3, nap);
    s.ao *= 0.86 + 0.14 * n2.g;
    gSheen = fuzz * mix(vec3(0.5), min(c * 1.6 + 0.08, vec3(0.6)), 0.6) * (0.7 + 0.6 * n3.b);
    gSheenRough = 0.45 + 0.3 * fuzz;
    if (!leather) s.f0 = 0.025;   // (a thread is no smooth surface: next to no mirror-like reflection)
  } else if (mat == 106) {
    // Metals: 0 brushed stainless steel, 1 brass, 2 black powder coat, 3 chrome, 4 copper, 5 white enamel (a fridge,
    // a cooker), 6 cast iron, 7 gilt, 8 anodised aluminium, 9 red enamel. (A room has little for a mirror to show:
    // the polished ones keep part of their matte colour, or they would read as black.)
    const vec3 tone[10] = vec3[10](vec3(0.56, 0.56, 0.55), vec3(0.58, 0.44, 0.19), vec3(0.022, 0.022, 0.025), vec3(0.60, 0.60, 0.61), vec3(0.56, 0.30, 0.18),
                                   vec3(0.57, 0.57, 0.55), vec3(0.035, 0.035, 0.04), vec3(0.60, 0.46, 0.16), vec3(0.42, 0.43, 0.45), vec3(0.42, 0.035, 0.03));
    const float metal[10] = float[10](0.7, 0.8, 0.0, 0.85, 0.8, 0.0, 0.5, 0.85, 0.7, 0.0);
    const float gloss[10] = float[10](0.30, 0.26, 0.42, 0.10, 0.24, 0.16, 0.6, 0.2, 0.36, 0.18);
    int w = min(vi, 9);
    float brush = texture(uNoise, vec2(tuv.x * 0.5, tuv.y * 60.0)).b;
    float wear = smoothstep(0.55, 0.85, n2.g);
    s.albedo = tone[w] * (0.9 + 0.14 * brush) * (w == 1 || w == 4 ? 1.0 - 0.35 * wear : 1.0);
    gMetal = metal[w];
    s.rough = gloss[w] + 0.12 * brush + (w == 1 || w == 4 || w == 6 ? 0.2 * wear : 0.04 * wear);
    s.f0 = 0.05;
    s.N = bumpNormal(P, N, w == 0 || w == 8 ? brush : n3.g, w == 6 ? 0.0012 : 0.0003);
    s.ao *= 1.0 - 0.1 * wear;
    // (Chrome is a mirror too: a tap or a rail shows the room beside it where the room is in the picture.)
    if (w == 3) {
      vec4 seen = screenReflection(P, reflect(-V, s.N));
      emission += seen.rgb * tone[w] * seen.a * 0.7;
    }
  } else if (mat == 107) {
    // Ceramics and lacquer: 0 white porcelain, 1 celadon, 2 blue-and-white (cobalt bands and dots under the glaze),
    // 3 tenmoku (black-brown, rust where the glaze runs thin), 4 unglazed terracotta, 5 speckled stoneware, 6 a mustard
    // glaze, 7 matt black, 8 a bath's or a basin's white acrylic, 9 red and 10 black lacquer, 11 clear glass (dark,
    // mirror-smooth, a rim of light).
    const vec3 tone[12] = vec3[12](vec3(0.58, 0.58, 0.56), vec3(0.36, 0.45, 0.38), vec3(0.56, 0.57, 0.57), vec3(0.03, 0.022, 0.018), vec3(0.36, 0.19, 0.11), vec3(0.47, 0.43, 0.35),
                                   vec3(0.47, 0.34, 0.07), vec3(0.03, 0.03, 0.032), vec3(0.58, 0.58, 0.57), vec3(0.34, 0.03, 0.025), vec3(0.012, 0.011, 0.012), vec3(0.03, 0.045, 0.045));
    int w = min(vi, 11);
    vec3 c = tone[w];
    float rgh = 0.12, bump = n3.g * 0.3;
    if (w == 2) {
      float band = step(abs(fract(tuv.y / 0.045) - 0.5), 0.08) + smoothstep(0.2, 0.15, length(fract(tuv / 0.03) - 0.5)) * step(0.5, fract(tuv.y / 0.09));
      c = mix(c, vec3(0.05, 0.10, 0.34), saturate(band) * 0.9);
    } else if (w == 3) {
      c = mix(c, vec3(0.28, 0.11, 0.04), smoothstep(0.55, 0.8, n3.r) * 0.7);
    } else if (w == 4) {
      c *= 0.85 + 0.3 * n3.r; rgh = 0.85; bump = n3.b;
      c = mix(c, vec3(0.48, 0.44, 0.40), smoothstep(0.6, 0.9, n2.g) * 0.35);                           // lime bloom
    } else if (w == 5) {
      c *= 1.0 - 0.5 * step(0.86, n3.b); rgh = 0.3;
    } else if (w == 7) rgh = 0.6;
    else if (w == 8) rgh = 0.2;
    else if (w == 9 || w == 10) rgh = 0.1;
    else if (w == 11) { rgh = 0.05; s.f0 = 0.08; emission += vec3(0.05, 0.06, 0.06) * uAmbient.rgb * pow(1.0 - saturate(dot(N, V)), 2.0) * 6.0; }
    s.albedo = c * (0.95 + 0.08 * n2.r);
    s.rough = rgh + 0.06 * n3.g;
    if (w != 11) s.f0 = 0.05;
    s.N = bumpNormal(P, N, bump, w == 4 ? 0.0015 : 0.0002);
  } else if (mat == 108) {
    // Moulded plastic in sixteen colours: a fine orange peel, scuffs.
    float scuff = smoothstep(0.7, 0.95, n3.r * 0.6 + n2.b * 0.5);
    s.albedo = plasticTone(variant) * (0.95 + 0.07 * n2.r) * (1.0 - 0.06 * scuff);
    s.rough = 0.32 + 0.1 * n3.g + 0.08 * scuff;
    s.f0 = 0.045;
    s.N = bumpNormal(P, N, n3.b * 0.6 + scuff * 0.4, 0.0003);
  } else if (mat == 109) {
    // Paper and card: 0 a shoji's paper with the day behind it, 1 a fusuma's (a faint pattern of clouds in mica),
    // 2 a printed page, 3 corrugated card with its tape, 4 a newspaper, 5 a calendar's month, 6 sheet music,
    // 7 a poster of flat shapes, 8 a paper lampshade unlit, 9 a note (yellow), 10 a magazine's cover; from 20 on
    // book covers, each number its own cloth and gilt.
    vec4 fibre = texture(uNoise, tuv * vec2(9.0, 14.0));
    vec3 c = vec3(0.57, 0.55, 0.50);
    float rgh = 0.85, bump = fibre.b;
    if (vi == 0) {
      c = vec3(0.56, 0.54, 0.48) * (0.9 + 0.15 * fibre.r) * (1.0 - 0.25 * smoothstep(0.75, 0.9, fibre.g));
      // The day comes through the paper: brightest where the sky is behind it.
      emission += c * (uSunColor.rgb * 0.05 + uAmbient.rgb * 0.9) * (0.8 + 0.3 * fibre.r);
      s.translucency = 0.6;
    } else if (vi == 1) {
      vec4 cl = texture(uNoise, tuv * vec2(0.5, 1.1) + 0.3);
      float cloud = smoothstep(0.52, 0.56, cl.r) * (1.0 - smoothstep(0.62, 0.66, cl.r));
      c = vec3(0.55, 0.52, 0.45) * (0.95 + 0.07 * fibre.r);
      c = mix(c, vec3(0.50, 0.45, 0.30), cloud * 0.5);
      rgh = mix(0.8, 0.45, cloud);
    } else if (vi == 2 || vi == 4) {
      // Print: lines of words, in one column on a page and in narrow ones in a newspaper (each column its own text),
      // with a blank line now and then where a paragraph ends; a newspaper's headlines are the sheet's larger words.
      float cols = vi == 4 ? 5.0 : 1.0, pitch = vi == 4 ? 0.0042 : 0.0058, wide = 0.18 / cols;
      float col = floor(tuv.x / wide), fx = fract(tuv.x / wide), row = floor(tuv.y / pitch);
      float gutter = step(0.07, fx) * step(fx, 0.95);
      float print = smallPrint(vec2(tuv.x + col * 0.731, tuv.y), pitch, col * 13.0 + floor(tuv.y / 0.3) * 3.0) * gutter * step(0.1, hash11(row * 0.37 + col * 2.1));
      float head = 0.0;
      if (vi == 4) {
        vec2 block = vec2(floor(tuv.x / (wide * 2.0)), floor(tuv.y / 0.05));
        float on = step(0.8, hash11(block.y + block.x * 7.0));
        head = on * words(100.0 + floor(hash11(block.y * 3.0 + block.x) * 5.999), inBox(vec2(fract(tuv.x / (wide * 2.0)), fract(tuv.y / 0.05)), 0.04, 0.12, 0.96, 0.88));
        print *= 1.0 - on;
      }
      c = (vi == 4 ? vec3(0.50, 0.49, 0.44) : vec3(0.58, 0.57, 0.54)) * (1.0 - 0.8 * max(print, head));
    } else if (vi == 3) {
      float tape = step(abs(fract(tuv.x * 0.5 + 0.25) - 0.5), 0.05);
      float flute = 0.5 + 0.5 * sin(tuv.y * 900.0) * smoothstep(1.2, 0.4, fwidth(tuv.y) * 900.0 / TAU);
      c = mix(vec3(0.40, 0.28, 0.15), vec3(0.52, 0.45, 0.30), tape) * (0.85 + 0.2 * n3.g) * (0.96 + 0.06 * flute);
      rgh = mix(0.85, 0.3, tape); bump = flute * 0.6 + fibre.b * 0.4;
    } else if (vi == 5) {
      vec2 a = vec2(tuv.x, tuv.y);
      vec2 g = fract(a * vec2(7.0, 6.5));
      float top = step(0.80, a.y);
      float digit = step(0.25, g.x) * step(g.x, 0.6) * step(0.45, g.y) * step(g.y, 0.8) * step(a.y, 0.74);
      float lines = max(step(g.x, 0.04), step(g.y, 0.04)) * step(a.y, 0.78);
      float sunday = step(a.x, 1.0 / 7.0);
      c = mix(vec3(0.58, 0.58, 0.56), mix(vec3(0.10), vec3(0.50, 0.06, 0.05), sunday), digit * 0.85);
      c = mix(c, vec3(0.3), lines * 0.5);
      c = mix(c, picture(3.0, vec2(a.x, (a.y - 0.8) * 5.0)), top);
    } else if (vi == 6) {
      float sys = fract(tuv.y / 0.03);
      float stave = step(0.2, sys) * step(sys, 0.62) * step(abs(fract(sys * 9.5) - 0.5), 0.12);
      float notes = smoothstep(0.3, 0.2, length((fract(vec2(tuv.x / 0.007, sys * 9.5 + hash11(floor(tuv.x / 0.007) + floor(tuv.y / 0.03) * 9.0) * 4.0)) - 0.5) * vec2(1.0, 1.0))) * step(0.2, sys) * step(sys, 0.66) * step(0.4, hash11(floor(tuv.x / 0.007) * 1.3 + floor(tuv.y / 0.03)));
      c = vec3(0.58, 0.57, 0.53) * (1.0 - 0.75 * max(stave * 0.6, notes) * smoothstep(2.0, 0.6, fwidth(tuv.y) / 0.002));
    } else if (vi == 7) {
      vec2 a = tuv;
      vec3 h = hash33(vec3(floor(P.xz * 1.3), 1.0));
      c = mix(vec3(0.52, 0.50, 0.44), vec3(0.06, 0.10, 0.22), step(0.5, h.x));
      c = mix(c, 0.1 + 0.45 * h.zxy, 1.0 - smoothstep(0.27, 0.275, length(a - vec2(0.5, 0.6))));
      c = mix(c, 0.08 + 0.5 * h.yzx, step(abs(a.x - 0.5), 0.36) * step(abs(a.y - 0.22), 0.045));
      c = mix(c, vec3(0.03), step(abs(a.x - 0.5), 0.3) * step(abs(a.y - 0.1), 0.012));
    } else if (vi == 8) {
      c = vec3(0.56, 0.52, 0.42) * (0.9 + 0.15 * fibre.r);
    } else if (vi == 9) {
      c = vec3(0.58, 0.52, 0.16);
      c *= 1.0 - 0.7 * smallPrint(tuv, 0.011, floor(P.x * 9.0) + floor(P.z * 7.0)) * step(0.3, hash11(floor(tuv.y / 0.011) * 1.3 + floor(P.x * 9.0)));   // (a few words in pen)
    } else if (vi == 10) {
      vec3 h = hash33(vec3(floor(P.xz * 7.0), floor(P.y * 9.0)));
      c = 0.1 + 0.45 * h;
      c = mix(c, vec3(0.57), step(0.62, fract(tuv.y / 0.07 + h.x)) * 0.8);
      c = mix(c, 0.05 + 0.5 * h.yzx, step(fract(tuv.x / 0.09 + h.y), 0.3) * 0.7);
      rgh = 0.35;
    } else {
      // A book: its cover's cloth, a label or bands of gilt across the spine (u runs up the spine).
      // (From 120 on the same books' spines, uv 0..1 down the spine and across it: the title, between two rules.)
      float n = variant - 20.0;
      bool spine = n >= 99.5;
      if (spine) n -= 100.0;
      c = bookTone(n) * (0.88 + 0.2 * n3.r);
      float k = hash11(n * 5.3 + 1.0);
      vec3 ink = k < 0.4 ? vec3(0.50, 0.42, 0.20) : dot(c, vec3(0.33)) < 0.2 ? vec3(0.55, 0.54, 0.50) : vec3(0.03);
      float title = spine ? max(words(titleWords(floor(n * 1.0 + hash11(n * 3.7) * 47.0)), inBox(tuv, 0.1, 0.12, 0.8, 0.88)), step(abs(abs(tuv.x - 0.47) - 0.42), 0.006) * step(k, 0.75)) : 0.0;
      c = mix(c, ink, title * 0.85);
      rgh = hash11(n * 2.9) < 0.4 ? 0.4 : 0.75;
      bump = fibre.b * 0.5 + title;
    }
    s.albedo = c;
    s.rough = rgh;
    s.N = bumpNormal(P, N, bump, 0.0005);
  } else if (mat == 110) {
    // Leaves, flowers and fruit (uv: 0..1 across a leaf, along it): 0 deep glossy green, 1 a lighter green splashed
    // with cream, 2 a snake plant's banded blades, 3 a pine's needles in the mass, 4 moss, 5 dry and brown; 6 white
    // and 7 pink petals; 8 a mandarin, 9 an apple, 10 a banana, 11 a loaf's crust.
    vec4 l = texture(uNoise, tuv * vec2(2.3, 1.1) + variant * 0.3);
    float mid = 1.0 - smoothstep(0.0, 0.035, abs(tuv.x - 0.5));
    float vein = (1.0 - smoothstep(0.0, 0.05, abs(fract((tuv.y + abs(tuv.x - 0.5) * 0.9) * 9.0) - 0.5))) * 0.5;
    vec3 c;
    float rgh = 0.38, tr = 0.5;
    if (vi == 0) c = mix(vec3(0.02, 0.07, 0.022), vec3(0.06, 0.15, 0.04), l.r);
    else if (vi == 1) c = mix(mix(vec3(0.05, 0.14, 0.03), vec3(0.12, 0.24, 0.06), l.r), vec3(0.45, 0.46, 0.22), smoothstep(0.58, 0.66, l.g));
    else if (vi == 2) { c = mix(vec3(0.04, 0.10, 0.05), vec3(0.20, 0.27, 0.16), step(0.5, fract(tuv.y * 13.0 + l.r * 1.5))); c = mix(c, vec3(0.46, 0.42, 0.14), smoothstep(0.38, 0.44, abs(tuv.x - 0.5))); mid = 0.0; vein = 0.0; tr = 0.2; }
    else if (vi == 3) { vec4 nd = texture(uNoise, P.xz * 9.0 + P.y * 7.0); c = mix(vec3(0.012, 0.04, 0.016), vec3(0.06, 0.13, 0.04), nd.r) * (1.0 - 0.6 * smoothstep(0.45, 0.25, nd.g)); mid = 0.0; vein = nd.b; rgh = 0.6; }
    else if (vi == 4) { c = mix(vec3(0.03, 0.08, 0.015), vec3(0.10, 0.17, 0.04), n3.r); mid = 0.0; vein = n3.b; rgh = 0.9; tr = 0.2; }
    else if (vi == 5) { c = mix(vec3(0.20, 0.12, 0.05), vec3(0.34, 0.24, 0.10), l.r); rgh = 0.7; }
    else if (vi == 6) { c = vec3(0.58, 0.57, 0.52) * (0.9 + 0.1 * l.r); vein *= 0.2; mid *= 0.3; rgh = 0.6; tr = 0.7; }
    else if (vi == 7) { c = mix(vec3(0.52, 0.16, 0.22), vec3(0.58, 0.36, 0.38), tuv.y); vein *= 0.3; mid *= 0.3; rgh = 0.6; tr = 0.7; }
    else {
      mid = 0.0; vein = 0.0; tr = 0.0;
      vec4 peel = texture(uNoise, P.xz * 31.0 + P.y * 23.0);
      if (vi == 8) { c = vec3(0.60, 0.27, 0.02) * (0.9 + 0.15 * n3.r); vein = smoothstep(0.1, 0.03, peel.a) * 0.6; rgh = 0.42; }
      else if (vi == 9) { c = mix(vec3(0.45, 0.04, 0.03), vec3(0.52, 0.40, 0.08), smoothstep(0.5, 0.8, n3.r)); rgh = 0.3; }
      else if (vi == 10) { c = mix(vec3(0.58, 0.46, 0.08), vec3(0.20, 0.13, 0.04), smoothstep(0.75, 0.9, peel.r)); rgh = 0.5; }
      else { c = mix(vec3(0.34, 0.17, 0.06), vec3(0.52, 0.36, 0.17), n3.r); vein = peel.b; rgh = 0.8; }
    }
    s.albedo = c * (1.0 - 0.35 * mid - 0.2 * vein * (1.0 - mid));
    s.rough = rgh + 0.15 * l.b;
    s.translucency = tr;
    s.N = bumpNormal(P, N, -mid * 0.8 - vein * 0.4 + l.r * 0.3, 0.0012);
    s.ao *= 0.85 + 0.15 * l.g;
  } else if (mat == 111) {
    // What a lamp is seen by: 0 a warm and 1 a cool opal dish on the ceiling, 2 a paper shade (its fibres and the
    // bamboo ribs under the paper show against the light), 3 a linen drum, 4 a bare bulb, 5 a strip of cool light,
    // 6 a night light, 7 a studio's daylight panel. Brighter towards where the bulb is behind the shade.
    const vec3 glow[9] = vec3[9](vec3(1.0, 0.80, 0.56) * 0.95, vec3(0.86, 0.93, 1.0) * 0.9, vec3(1.0, 0.70, 0.38) * 0.7, vec3(1.0, 0.68, 0.36) * 0.62,
                                 vec3(1.0, 0.82, 0.58) * 2.6, vec3(0.88, 0.95, 1.0) * 1.2, vec3(1.0, 0.6, 0.3) * 0.35, vec3(0.92, 0.96, 1.0) * 1.2,
                                 vec3(1.0, 0.93, 0.82) * 1.05);
    int w = min(vi, 8);
    float through = 1.0;
    if (w == 2) {
      vec4 fibre = texture(uNoise, tuv * vec2(7.0, 11.0));
      float ribs = 1.0 - 0.35 * (1.0 - smoothstep(0.0, 0.1, abs(fract(tuv.y / 0.035) - 0.5)));
      through = (0.75 + 0.35 * fibre.r) * ribs * (1.0 - 0.3 * smoothstep(0.7, 0.9, fibre.g));
    } else if (w == 3) {
      through = 0.75 + 0.25 * sin(tuv.x * 3000.0) * sin(tuv.y * 3000.0) * smoothstep(0.5, 0.15, max(fwidth(tuv.x), fwidth(tuv.y)) * 480.0) + 0.1 * n3.r;
    }
    else if (w == 8) {
      // A troffer's prismatic diffuser: a fine grid of lenses, the two tubes behind it as brighter bands.
      vec2 g = abs(fract(wp / 0.012) - 0.5);
      float lens = 0.88 + 0.12 * smoothstep(0.5, 0.2, max(g.x, g.y)) * smoothstep(0.5, 0.15, fwidth(wp.x) / 0.012);
      float tubes = 0.72 + 0.28 * (0.5 + 0.5 * cos((tuv.x - 0.5) * TAU * 2.0));
      through = lens * tubes;
    } else if (w == 0 || w == 1) {
      through = 0.85 + 0.15 * n3.g;
    }
    // (The middle of a shade, seen square on, has the bulb behind it: a hot spot that falls off towards the rim, where
    // the light has more of the shade to cross.)
    float facing = saturate(dot(N, V));
    through *= w == 8 ? 0.8 + 0.2 * facing : 0.38 + 0.62 * facing * facing * facing;
    s.albedo = vec3(0.14, 0.13, 0.115);
    s.rough = w == 2 || w == 3 ? 0.9 : 0.3;
    // (by day a home's lamps are off: the shade only passes on what daylight it catches)
    emission += glow[w] * through * (homeZone(aptZone(P)) ? max(homeLamps(), 0.1 * uSunColor.w) : 1.0);
    markEmissive();
    return;
  } else if (mat == 112) {
    // Rugs and mats, uv 0..1 over the whole piece: 0 a Persian-style rug (a field with a medallion inside borders),
    // 1 a kilim's stripes, 2 a cream shag, 3 blocks of grey and mustard, 4 a rush mat, 5 a child's foam play tiles,
    // 6 a braided round one, 7 a painter's drop cloth, 8 a kitchen mat's check, 9 a coir door mat.
    vec2 a = tuv;
    vec4 pile = texture(uNoise, P.xz * 23.0);
    vec3 c;
    float depth = 0.0025, rgh = 0.95;
    if (vi == 0) {
      vec2 e = min(a, 1.0 - a);
      float border = min(e.x * 1.6, e.y);
      vec2 m = abs(a - 0.5) * vec2(1.5, 1.0);
      float medal = smoothstep(0.24, 0.23, m.x + m.y);
      float motif = step(0.5, fract((a.x * 1.6 + a.y) * 14.0)) * step(0.5, fract((a.x * 1.6 - a.y) * 14.0));
      c = mix(vec3(0.30, 0.045, 0.04), vec3(0.36, 0.08, 0.05), motif);
      c = mix(c, mix(vec3(0.05, 0.07, 0.17), vec3(0.42, 0.36, 0.24), step(0.5, fract((m.x + m.y) * 22.0))), medal);
      c = mix(c, vec3(0.05, 0.07, 0.17), step(border, 0.12));
      c = mix(c, vec3(0.44, 0.38, 0.26), step(border, 0.095) * step(0.5, fract((a.x * 1.6 + a.y) * 30.0)));
      c = mix(c, vec3(0.30, 0.045, 0.04), step(border, 0.035));
    } else if (vi == 1) {
      float band = floor(a.y * 17.0);
      vec3 h = hash33(vec3(band, 3.0, 1.0));
      c = h.x < 0.3 ? vec3(0.42, 0.12, 0.06) : h.x < 0.5 ? vec3(0.07, 0.10, 0.22) : h.x < 0.7 ? vec3(0.48, 0.36, 0.12) : vec3(0.50, 0.46, 0.38);
      c = mix(c, vec3(0.05, 0.05, 0.06), step(0.5, h.y) * step(abs(fract(a.x * 16.0) - 0.5), 0.25 * (1.0 - 2.0 * abs(fract(a.y * 17.0) - 0.5))));
      depth = 0.0012;
    } else if (vi == 2) {
      vec4 sh = texture(uNoise, P.xz * 7.0);
      c = vec3(0.52, 0.49, 0.42) * (0.75 + 0.4 * sh.r);
      pile = sh; depth = 0.012;
    } else if (vi == 3) {
      vec2 g = floor(a * vec2(3.0, 2.0));
      float id = g.x + g.y * 3.0;
      vec2 e = min(a, 1.0 - a);
      c = id == 4.0 ? vec3(0.46, 0.34, 0.12) : id == 0.0 ? vec3(0.12, 0.15, 0.18) : mix(vec3(0.30, 0.30, 0.29), vec3(0.46, 0.45, 0.42), mod(id, 2.0));
      c = mix(vec3(0.46, 0.45, 0.42), c, step(0.05, min(e.x * 1.5, e.y)));
    } else if (vi == 4) {
      float rib = 0.5 + 0.5 * sin(a.y * 700.0) * smoothstep(0.5, 0.15, fwidth(a.y) * 110.0);
      c = vec3(0.46, 0.40, 0.22) * (0.8 + 0.25 * rib);
      pile.b = rib; depth = 0.0012; rgh = 0.7;
    } else if (vi == 5) {
      vec2 g = floor(a * vec2(4.0, 3.0)), f = fract(a * vec2(4.0, 3.0));
      vec3 h = hash33(vec3(g, 6.0));
      c = h.x < 0.25 ? vec3(0.50, 0.08, 0.06) : h.x < 0.5 ? vec3(0.07, 0.20, 0.44) : h.x < 0.75 ? vec3(0.54, 0.42, 0.06) : vec3(0.10, 0.36, 0.14);
      float joint = 1.0 - smoothstep(0.0, 0.03, min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)));
      c *= 1.0 - 0.5 * joint;
      pile.b = pile.b * 0.3 - joint; depth = 0.003; rgh = 0.75;
    } else if (vi == 6) {
      float r = length(a - 0.5) * 2.0;
      float ring = floor(r * 14.0);
      c = mix(vec3(0.44, 0.38, 0.28), mix(vec3(0.10, 0.16, 0.26), vec3(0.42, 0.14, 0.08), step(0.5, hash11(ring * 3.1))), step(0.45, hash11(ring * 1.7)));
      pile.b = 0.5 + 0.5 * sin(r * 14.0 * TAU); depth = 0.004;
    } else if (vi == 7) {
      // A painter's drop cloth: unbleached cotton duck, creased where it was folded away, and on it what fell off
      // the brush: round drops of the few colours on the easel, most of them small, each dried with a darker rim.
      // (Two sizes of cells, a drop in some of them; the cloth is 2 m across, so a cell is 9 or 4 cm.)
      vec4 sp = texture(uNoise, a * 1.1);
      c = vec3(0.56, 0.53, 0.45) * (0.86 + 0.18 * sp.r);
      vec2 fold = abs(fract(a * vec2(3.0, 2.0)) - 0.5);
      float crease = 1.0 - smoothstep(0.0, 0.012, 0.5 - max(fold.x, fold.y));
      c *= 1.0 - 0.10 * crease;
      float relief = -0.6 * crease;
      const vec3 paints[5] = vec3[5](vec3(0.56, 0.55, 0.52), vec3(0.52, 0.30, 0.06), vec3(0.10, 0.30, 0.44), vec3(0.50, 0.40, 0.12), vec3(0.09, 0.10, 0.13));
      float fine = max(fwidth(a.x), fwidth(a.y));
      for (int k = 0; k < 3; k++) {
        // (three sizes of cells, turned against one another so that no grid shows; a drop in one cell in five or so)
        float cells = k == 0 ? 7.0 : k == 1 ? 17.0 : 41.0;
        vec2 q = rot(0.5 + 1.1 * float(k)) * a * cells + sp.rg * (k == 0 ? 0.6 : 0.25), id = floor(q);
        vec3 h = hash33(vec3(id, 4.0 + float(k) * 9.0));
        if (h.z > (k == 0 ? 0.22 : k == 1 ? 0.2 : 0.14)) continue;
        vec2 d = fract(q) - (0.32 + 0.36 * h.xy);
        float r = (0.05 + 0.22 * h.z / 0.22) * (0.8 + 0.4 * texture(uNoise, a * 9.0 + h.xy).g);
        float l = length(d), w = max(fine * cells, 1e-4);
        float drop = 1.0 - smoothstep(r - w, r + w, l);
        vec3 paint = paints[int(fract(h.x * 17.0 + h.y * 5.0) * 4.999)];
        c = mix(c, paint * (1.0 - 0.25 * smoothstep(0.6 * r, r, l)), drop);
        relief += 0.5 * drop * (1.0 - smoothstep(0.5 * r, r, l) * 0.6);
      }
      pile.g = relief; pile.b = texture(uNoise, a * 60.0).b * 0.5 + 0.25;
      depth = 0.0012; rgh = 0.88;
      // (canvas is not wool: it keeps the colour the paint has, see below)
      c /= 0.78;
    } else if (vi == 8) {
      vec2 g = floor(a * vec2(12.0, 5.0));
      c = mix(vec3(0.52, 0.52, 0.50), vec3(0.10, 0.18, 0.34), mod(g.x + g.y, 2.0));
    } else {
      c = vec3(0.26, 0.17, 0.08) * (0.7 + 0.6 * pile.r);
      depth = 0.008;
    }
    // (Wool takes dye softly: the colours are a step duller than paint, and worn paler along the ways across it.)
    c = mix(vec3(dot(c, vec3(0.3, 0.5, 0.2))), c, 0.72) * 0.78;
    s.albedo = c * (0.82 + 0.3 * pile.b) * (0.9 + 0.2 * n2.r);
    s.rough = rgh;
    s.N = bumpNormal(P, N, pile.b * 0.7 + pile.g * 0.3, depth);
    s.ao *= 0.8 + 0.2 * pile.b;
  } else if (mat == 113) {
    // A painting (uv 0..1): canvas weave under the paint, impasto where the colour changes.
    vec3 c = picture(variant, tuv);
    float lum = dot(c, vec3(0.3, 0.5, 0.2));
    float weave = sin(tuv.x * 900.0) * sin(tuv.y * 900.0) * smoothstep(0.5, 0.15, max(fwidth(tuv.x), fwidth(tuv.y)) * 140.0);
    s.albedo = c * (0.95 + 0.06 * weave);
    s.rough = 0.55 + 0.25 * n3.g - 0.15 * lum;
    s.N = bumpNormal(P, N, lum * 1.5 + weave * 0.15 + n3.b * 0.2, 0.0012);
  } else if (mat == 114) {
    // A screen, lit from within (uv 0..1); glossy black glass around the picture and when it is off.
    vec3 pic = screenPicture(variant, tuv, uEye.w);
    float lines = 0.94 + 0.06 * sin(gl_FragCoord.y * 1.5);
    s.albedo = vec3(0.008);
    s.rough = 0.1;
    s.f0 = 0.05;
    emission += pic * lines * (vi == 2 ? 0.9 + 0.15 * sin(uEye.w * 0.9) : 1.0);
    markEmissive();
    if (vi == 4) markTextured();
    return;
  } else if (mat == 115) {
    // A wall clock's face (uv 0..1): ticks for the minutes, bolder at the hours, three hands that keep time.
    vec2 a = tuv - 0.5;
    float r = length(a) * 2.0, ang = atan(a.x, a.y);
    float t = uEye.w + 37000.0;
    float minuteTick = smoothstep(0.035, 0.02, abs(fract(ang / TAU * 60.0) - 0.5) * 2.0 - 0.9 + 1.0) * step(0.86, r) * step(r, 0.93);
    float hourTick = (1.0 - smoothstep(0.06, 0.09, abs(fract(ang / TAU * 12.0 + 0.5) - 0.5) * 2.0)) * step(0.76, r) * step(r, 0.93);
    float tick = max(hourTick, step(abs(fract(ang / TAU * 60.0 + 0.5) - 0.5), 0.07) * step(0.88, r) * step(r, 0.93));
    tick = max(tick, minuteTick * 0.0);
    vec3 c = vec3(0.58, 0.57, 0.53) * (0.97 + 0.04 * n3.b);
    c = mix(c, vec3(0.03), tick);
    for (int k = 0; k < 4; k++) {
      vec2 at = 0.3 * vec2(sin(float(k) * PI * 0.5), cos(float(k) * PI * 0.5));
      c = mix(c, vec3(0.03), words(122.0 + float(k), (a - at) / vec2(0.15, 0.14) + 0.5));
    }
    // The hands: a point's distance to a segment from the centre.
    float hands = 0.0;
    for (int k = 0; k < 3; k++) {
      float turn = k == 0 ? t / 43200.0 : k == 1 ? t / 3600.0 : floor(t) / 60.0;
      float len = k == 0 ? 0.24 : k == 1 ? 0.36 : 0.4, wid = k == 0 ? 0.022 : k == 1 ? 0.014 : 0.005;
      vec2 d = vec2(sin(turn * TAU), cos(turn * TAU));
      float along = clamp(dot(a, d), -0.04, len);
      float hand = 1.0 - smoothstep(wid * 0.6, wid, length(a - d * along));
      if (k == 2) c = mix(c, vec3(0.50, 0.05, 0.04), hand); else hands = max(hands, hand);
    }
    c = mix(c, vec3(0.03), hands);
    c = mix(c, vec3(0.03), 1.0 - smoothstep(0.03, 0.04, r));
    s.albedo = r > 0.985 ? vec3(0.05) : c;
    s.rough = 0.25;
    s.N = N;
  } else if (mat == 116) {
    // Wicker and rattan (0 natural, 1 dark, 2 pale bamboo splits): strands over and under, a tighter weave in u.
    vec2 g = vec2(tuv.x / 0.012, tuv.y / 0.007);
    float over = step(0.5, fract(g.x * 0.5 + floor(g.y) * 0.5));
    float strand = 0.5 + 0.5 * sin(fract(g.y) * PI) * mix(0.6, 1.0, over);
    float vis = smoothstep(1.2, 0.4, fwidth(g.y));
    vec3 base = vi == 1 ? vec3(0.10, 0.055, 0.03) : vi == 2 ? vec3(0.50, 0.44, 0.26) : vec3(0.40, 0.29, 0.15);
    s.albedo = base * (0.6 + 0.5 * mix(0.6, strand, vis)) * (0.85 + 0.3 * n3.r);
    s.rough = 0.55 + 0.2 * n3.g;
    s.N = bumpNormal(P, N, strand * vis + n3.b * 0.2, 0.0015);
    s.ao *= 0.7 + 0.3 * mix(0.7, strand, vis);
  } else if (mat == 117) {
    // What fills a pot, a bowl, a cup: 0 soil, 1 cooked rice, 2 green tea, 3 coffee, 4 miso soup, 5 water.
    vec4 g = texture(uNoise, P.xz * 37.0);
    if (vi == 0) { s.albedo = mix(vec3(0.035, 0.026, 0.018), vec3(0.11, 0.08, 0.05), g.r); s.rough = 0.95; s.N = bumpNormal(P, N, g.r + g.b, 0.004); s.ao *= 0.6 + 0.4 * g.r; }
    else if (vi == 1) { s.albedo = vec3(0.58, 0.57, 0.53) * (0.8 + 0.25 * g.a); s.rough = 0.5; s.N = bumpNormal(P, N, g.a, 0.003); s.ao *= 0.75 + 0.25 * g.a; }
    else {
      s.albedo = vi == 2 ? vec3(0.22, 0.26, 0.05) : vi == 3 ? vec3(0.03, 0.015, 0.008) : vi == 4 ? vec3(0.34, 0.22, 0.09) * (0.9 + 0.2 * n3.r) : vec3(0.30, 0.38, 0.38);
      s.rough = 0.06; s.f0 = 0.02; s.N = N;
    }
  } else if (mat == 118) {
    // A mirror: the room it would show is not drawn twice; it shows a soft room instead (the wall's tone above, the
    // floor's below, the window's light from its side), behind glass.
    vec3 R = reflect(-V, N);
    vec3 wall = vec3(0.34, 0.32, 0.28), floorTone = vec3(0.16, 0.12, 0.08);
    vec3 view = mix(floorTone, wall, smoothstep(-0.35, 0.1, R.y)) * (0.8 + 0.3 * texture(uNoise, R.xz * 0.7 + R.y * 0.4).r);
    view = mix(view, vec3(0.45, 0.43, 0.38), smoothstep(0.55, 0.9, R.y));
    s.albedo = vec3(0.02);
    s.rough = 0.05;
    s.f0 = 0.06;
    s.N = N;
    view *= uSunColor.rgb * 0.03 + uAmbient.rgb * 0.5 + vec3(0.30, 0.22, 0.14);
    // Whatever of the room is on screen the mirror shows as it is (common.glsl screenReflection); the soft room
    // stands in only for what lies behind the eye, which no picture of this frame holds.
    // The mirror nearest the eye is a real one: the renderer has drawn the room as the eye's mirror image sees it,
    // and a point of the glass shows what that picture holds at its own place on the screen (renderer.ts, the room
    // mirror pass). Silvered glass gives back nine tenths, a touch green. Any other mirror in view shows whatever
    // of the room is on screen (common.glsl screenReflection) and the soft room for the rest.
    if (uPass.x == 0.0 && uLights[2].x > 0.5 && abs(dot(P, uLights[1].xyz) + uLights[1].w) < 0.01 && dot(N, uLights[1].xyz) > 0.9) {
      emission += texture(uRoomMirror, gl_FragCoord.xy * uRes.zw).rgb * vec3(0.89, 0.92, 0.90);
    } else if (uPass.x == 0.0) {
      vec4 seen = screenReflection(P, R);
      emission += mix(view, seen.rgb * 0.92, seen.a);
    } else emission += view;
  } else if (mat == 120) {
    // A shop's printed things (uv 0..1): 0 a sign hung over an aisle, 1 a shelf's price rail, 2 a poster of an offer,
    // 3 a bin's label, 4 the header of a chiller, 5 a small notice, 6 a menu board of hot food, 7 a magazine's cover.
    vec2 a = tuv;
    // (One number for the whole card, so that every sign and poster is its own: from where the card's corner is in
    // the world, found by walking back along the uv.)
    vec2 ax = dFdx(a), ay = dFdy(a);
    float det = ax.x * ay.y - ax.y * ay.x;
    det = abs(det) < 1e-12 ? 1e-12 : det;
    vec3 corner = P - (dFdx(P) * ay.y - dFdy(P) * ax.y) / det * a.x - (dFdy(P) * ax.x - dFdx(P) * ay.x) / det * a.y;
    float id = hash13(floor(corner * 8.0 + 0.5));
    // (the card's own width and height in metres, the same way: what fits on it depends on them)
    float W = length((dFdx(P) * ay.y - dFdy(P) * ax.y) / det), H = length((dFdy(P) * ax.x - dFdx(P) * ay.x) / det);
    float k4 = floor(fract(id * 5.7) * 3.999);
    float scheme = fract(id * 7.3);
    vec3 hue = scheme < 0.25 ? vec3(0.50, 0.07, 0.05) : scheme < 0.5 ? vec3(0.06, 0.10, 0.26) : scheme < 0.75 ? vec3(0.07, 0.26, 0.12) : vec3(0.52, 0.36, 0.06);
    vec3 c = vec3(0.57, 0.56, 0.53);
    float rgh = 0.5;
    if (vi == 0) {
      // An aisle's sign: what the aisle holds, in Japanese and smaller in English, on the department's colour.
      c = k4 < 1.0 ? vec3(0.06, 0.30, 0.16) : k4 < 2.0 ? vec3(0.45, 0.20, 0.04) : k4 < 3.0 ? vec3(0.40, 0.06, 0.08) : vec3(0.06, 0.14, 0.36);
      float text = max(words(8.0 + k4, inBox(a, 0.14, 0.40, 0.86, 0.90)), words(12.0 + k4, inBox(a, 0.28, 0.16, 0.72, 0.38)));
      c = mix(c, vec3(0.57), text);
      c = mix(c, vec3(0.55, 0.45, 0.08), step(a.y, 0.1));
    } else if (vi == 4) {
      // A chiller's header: its departments' names one after another along it (as many as its length holds).
      c = vec3(0.06, 0.20, 0.40);
      float slots = max(1.0, floor(W / (H * 7.5) + 0.5)), sl = floor(a.x * slots), fill = 3.75 * H * slots / W;
      float text = words(step(H, 0.15) * 4.0 + mod(sl + floor(id * 4.0), 4.0), vec2((fract(a.x * slots) - 0.5) / fill + 0.5, (a.y - 0.2) / 0.62));
      c = mix(c, vec3(0.57), text);
      c = mix(c, vec3(0.55, 0.45, 0.08), step(a.y, 0.1));
    } else if (vi == 1) {
      // Price tags along the rail: a white card each, the price large, a line of small print, now and then a red offer.
      float tag = a.x * max(1.0, floor(W / 0.3 + 0.5)), ft = fract(tag), n = floor(tag);
      float pick = floor(hash11(n * 5.1 + id * 77.0) * 15.999);
      vec2 at = vec2(ft, a.y);
      float card1 = step(0.08, ft) * step(ft, 0.92) * step(0.12, a.y) * step(a.y, 0.9);
      float offer = step(0.82, hash11(n * 3.7 + id * 50.0));
      vec3 paper = mix(vec3(0.57, 0.57, 0.54), vec3(0.56, 0.47, 0.10), offer);
      float price = words(priceWords(pick), inBox(at, 0.50, 0.28, 0.66, 0.92));
      float small = max(words(taxWords(pick), inBox(at, 0.68, 0.16, 0.90, 0.50)), words(goodsWords(floor(hash11(n * 3.3 + id * 9.0) * 23.999)), inBox(at, 0.10, 0.50, 0.40, 0.90))) / 0.6
                  + step(0.5, fract(ft * 40.0)) * step(0.14, ft) * step(ft, 0.44) * step(0.2, a.y) * step(a.y, 0.42);
      c = mix(vec3(0.42, 0.43, 0.44), mix(paper, mix(vec3(0.04), vec3(0.45, 0.04, 0.03), offer), max(price, small * 0.6)), card1);
      rgh = 0.4;
    } else if (vi == 2 || vi == 7) {
      // A picture of something to eat (a bowl seen from above, or fruit, or a cup) on a field of colour; a headline
      // in big strokes; a price in a starburst. A magazine's cover has its masthead across the top instead.
      c = mix(mix(hue, vec3(0.55, 0.53, 0.46), 0.82), mix(hue, vec3(0.55, 0.53, 0.46), 0.6), step(0.5, fract(id * 3.0)) * step(a.y, 0.22));
      vec2 o = (a - vec2(0.5, 0.45)) * vec2(1.0, 1.25);
      float r = length(o), ang = atan(o.y, o.x);
      if (vi == 2 ? k4 > 0.5 && k4 < 2.5 : id < 0.5) {
        c = mix(c, vec3(0.55, 0.54, 0.50), 1.0 - smoothstep(0.30, 0.31, r));
        c = mix(c, vec3(0.42, 0.26, 0.08), 1.0 - smoothstep(0.26, 0.27, r));
        c = mix(c, vec3(0.56, 0.48, 0.26), (1.0 - smoothstep(0.23, 0.24, r)) * step(0.5, fract(r * 30.0 + sin(ang * 5.0) * 1.5)));
        c = mix(c, vec3(0.50, 0.12, 0.08), 1.0 - smoothstep(0.06, 0.065, length(o - vec2(0.08, 0.06))));
        c = mix(c, vec3(0.12, 0.34, 0.10), 1.0 - smoothstep(0.045, 0.05, length(o + vec2(0.1, 0.02))));
      } else {
        for (int k = 0; k < 3; k++) {
          vec2 fo = o - vec2(-0.14 + 0.14 * float(k), 0.03 * sin(float(k) * 2.0));
          float fr = length(fo);
          c = mix(c, mix(vec3(0.55, 0.26, 0.03), vec3(0.50, 0.08, 0.05), step(0.5, fract(id * 7.0 + float(k) * 0.4))) * (1.0 - 0.5 * fr / 0.12) + 0.25 * smoothstep(0.035, 0.0, length(fo - vec2(-0.03, 0.04))), 1.0 - smoothstep(0.115, 0.12, fr));
        }
      }
      c = mix(c, hue, step(0.78, a.y));
      float head = vi == 7 ? words(44.0 + k4, inBox(a, 0.05, 0.81, 0.95, 0.96)) : words(32.0 + k4, inBox(a, 0.2, 0.80, 0.8, 0.97));
      c = mix(c, vec3(0.56, 0.55, 0.5), head);
      c = mix(c, vec3(0.04), vi == 7 ? words(titleWords(floor(id * 47.99)), inBox(a, 0.1, 0.69, 0.9, 0.76)) : words(36.0 + k4, inBox(a, 0.16, 0.68, 0.84, 0.77)));
      if (vi == 2) {
        vec2 so = a - vec2(0.78, 0.2);
        float burst = 1.0 - smoothstep(0.0, 0.01, length(so) - 0.11 - 0.015 * cos(atan(so.y, so.x) * 12.0));
        c = mix(c, vec3(0.50, 0.05, 0.04), burst);
        c = mix(c, vec3(0.57, 0.52, 0.2), burst * words(40.0 + k4, inBox(so, -0.09, -0.035, 0.09, 0.035)));
      } else {
        // (what is in this number: three lines of contents at the foot)
        float lines = smallPrint(vec2((a.x - 0.06) * W, a.y * H), 0.045 * H, id * 31.0) * step(a.y, 0.16) * step(0.025, a.y) * step(0.06, a.x) * step(a.x, 0.94);
        c = mix(c, vec3(0.56), lines * 0.9);
      }
      rgh = vi == 7 ? 0.25 : 0.45;
    } else if (vi == 3) {
      // Three bins: bottles (blue), cans (yellow), what burns (red): a pictogram and a line of letters each.
      float k = floor(a.x * 3.0), fx = fract(a.x * 3.0);
      vec3 band = k < 0.5 ? vec3(0.05, 0.18, 0.42) : k < 1.5 ? vec3(0.52, 0.40, 0.04) : vec3(0.42, 0.06, 0.05);
      c = mix(vec3(0.56), band, step(0.08, fx) * step(fx, 0.92));
      vec2 o = vec2(fx - 0.5, a.y - 0.6);
      float icon = k < 0.5 ? step(abs(o.x), 0.07 + 0.05 * step(o.y, 0.05)) * step(abs(o.y), 0.22) : k < 1.5 ? step(abs(o.x), 0.11) * step(abs(o.y), 0.17) : step(abs(o.x) + abs(o.y) * 0.6, 0.16);
      c = mix(c, vec3(0.57), icon);
      c = mix(c, vec3(0.57), words(48.0 + k, inBox(vec2(fx, a.y), 0.12, 0.05, 0.88, 0.29)));
    } else if (vi == 6) {
      float row = floor(a.y * 5.0), fy = fract(a.y * 5.0);
      c = vec3(0.05, 0.045, 0.04);
      vec2 o = vec2((a.x - 0.12) * 5.0, fy - 0.5);
      c = mix(c, mix(vec3(0.50, 0.30, 0.10), vec3(0.56, 0.50, 0.40), step(0.5, hash11(row * 3.0))), 1.0 - smoothstep(0.32, 0.36, length(o)));
      c = mix(c, vec3(0.56, 0.54, 0.46), words(52.0 + row, inBox(vec2(a.x, fy), 0.24, 0.2, 0.6, 0.8)));
      c = mix(c, vec3(0.56, 0.44, 0.08), words(16.0 + row, inBox(vec2(a.x, fy), 0.76, 0.2, 0.9, 0.8)));
    } else if (vi == 8) {
      // A name card (a mailbox's): the flat's number and a family name.
      // (which name: the whole part of the card's u, set by whoever hung it)
      float who = floor(tuv.x + 0.0005);
      vec2 an = vec2((tuv.x - who) / 0.998, a.y);
      c = mix(vec3(0.56, 0.55, 0.50), vec3(0.04), words(106.0 + mod(who, 8.0), inBox(an, 0.06, 0.14, 0.94, 0.86)));
      rgh = 0.6;
    } else if (vi == 9) {
      // A notice pinned to a board: a headline, a rule under it, lines of small print, sometimes a red seal.
      c = vec3(0.57, 0.56, 0.52);
      c = mix(c, vec3(0.04), words(100.0 + floor(id * 5.999), inBox(a, 0.06, 0.80, 0.94, 0.94)));
      c = mix(c, vec3(0.04), step(abs(a.y - 0.76), 0.004) * step(abs(a.x - 0.5), 0.42));
      // (the body: the notice itself, set in lines; a short last line to each paragraph)
      float pitch = H / 24.0, row = floor(a.y * 24.0);
      float body = step(a.y, 0.71) * step(0.13, a.y) * step(0.09, a.x) * step(a.x, 0.91 - 0.45 * step(0.8, hash11(row * 3.1 + id * 9.0))) * step(0.12, hash11(row * 1.7 + id * 5.0));
      c = mix(c, vec3(0.05), body * smallPrint(vec2((a.x - 0.09) * W, a.y * H), pitch, id * 17.0) * 0.92);
      c = mix(c, vec3(0.50, 0.08, 0.06), step(0.5, id) * (1.0 - smoothstep(0.05, 0.055, length((a - vec2(0.8, 0.16)) * vec2(W / H, 1.0)))) * 0.8);
      rgh = 0.8;
    } else if (vi == 10) {
      // A cash machine's header: its three letters, white on blue, and when it is open.
      c = vec3(0.05, 0.16, 0.40);
      c = mix(c, vec3(0.57), max(words(51.0, inBox(a, 0.06, 0.12, 0.42, 0.9)), words(59.0, inBox(a, 0.5, 0.3, 0.95, 0.72))));
      c = mix(c, vec3(0.55, 0.45, 0.08), step(a.y, 0.08));
    } else if (vi == 11) {
      // What a machine costs to use: its name in a band, then the list, a price to each line.
      c = vec3(0.57, 0.56, 0.53);
      c = mix(c, vec3(0.06, 0.14, 0.36), step(0.8, a.y));
      c = mix(c, vec3(0.57), words(127.0, inBox(a, 0.08, 0.82, 0.92, 0.98)));
      float row = floor(a.y * 5.0), fy = fract(a.y * 5.0);
      if (a.y < 0.78 && a.y > 0.2) {
        c = mix(c, vec3(0.05), smallPrint(vec2((a.x - 0.08) * W, a.y * H), H / 14.0, id * 9.0) * step(0.08, a.x) * step(a.x, 0.62));
        c = mix(c, vec3(0.45, 0.05, 0.04), words(priceWords(row + floor(id * 8.0)), inBox(vec2(a.x, fy), 0.66, 0.15, 0.94, 0.85)));
      }
      c = mix(c, vec3(0.05), smallPrint(vec2((a.x - 0.08) * W, a.y * H), H / 22.0, id * 5.0) * step(a.y, 0.17) * step(0.03, a.y) * step(0.08, a.x) * step(a.x, 0.92));
    } else if (vi == 12) {
      // A sticker of instructions: a coloured edge, three or four lines of small print.
      c = mix(vec3(0.57, 0.55, 0.36), vec3(0.57, 0.56, 0.53), step(0.5, fract(id * 3.0)));
      c = mix(c, hue, step(a.x, 0.06));
      c = mix(c, vec3(0.05), smallPrint(vec2((a.x - 0.1) * W, a.y * H), H / 4.3, id * 23.0) * step(0.1, a.x) * step(a.x, 0.95) * step(0.06, a.y) * step(a.y, 0.94));
    } else {
      // A small notice or a machine's header: the shop's name on its colour, and its hours.
      c = vec3(0.56, 0.55, 0.50);
      c = mix(c, hue, step(0.74, a.y));
      c = mix(c, vec3(0.57), words(58.0, inBox(a, 0.1, 0.77, 0.9, 0.97)));
      c = mix(c, vec3(0.05), max(words(57.0, inBox(a, 0.06, 0.40, 0.94, 0.70)), words(59.0, inBox(a, 0.2, 0.12, 0.8, 0.34))));
    }
    s.albedo = c * (0.96 + 0.06 * n3.b);
    s.rough = rgh + 0.08 * n3.g;
    s.N = bumpNormal(P, N, n3.b, 0.0002);
  } else {
    // Keys (u along the row): 0 a piano's (seven whites to the octave, the blacks in twos and threes), 1 a laptop's
    // or a keyboard's caps, 2 a remote's rubber buttons.
    if (vi == 0) {
      float k = tuv.x / 0.0235, key = floor(k), fk = fract(k);
      float gap = 1.0 - smoothstep(0.0, 0.05, min(fk, 1.0 - fk));
      float note = mod(key, 7.0);
      // A black key sits over the joint after every white one but the third and the seventh; it covers the back two thirds.
      float j = floor(k + 0.5), jn = mod(j - 1.0, 7.0);
      float black = step(abs(k - j), 0.3) * step(0.38, tuv.y / 0.145) * (abs(jn - 2.0) < 0.5 || abs(jn - 6.0) < 0.5 ? 0.0 : 1.0);
      s.albedo = mix(vec3(0.58, 0.57, 0.52) * (1.0 - 0.7 * gap), vec3(0.012), black);
      s.rough = mix(0.22, 0.3, black) + 0.1 * n3.g;
      s.N = bumpNormal(P, N, black * 2.0 - gap, 0.004);
      s.ao *= 1.0 - 0.4 * gap * (1.0 - black) + note * 0.0;
    } else {
      vec2 g = tuv / (vi == 1 ? vec2(0.019, 0.019) : vec2(0.011, 0.014));
      vec2 f = fract(g);
      float cap = smoothstep(0.06, 0.16, min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)));
      float legend = step(length(f - 0.5), 0.14) * step(0.3, hash12(floor(g)));
      vec3 base = vi == 1 ? vec3(0.03, 0.03, 0.035) : mix(vec3(0.10, 0.10, 0.11), vec3(0.40, 0.06, 0.05), step(0.9, hash12(floor(g) + 3.0)));
      s.albedo = mix(vec3(0.012), mix(base, vec3(0.45), legend * 0.6), cap);
      s.rough = 0.45 + 0.2 * cap;
      s.N = bumpNormal(P, N, cap, 0.0012);
      s.ao *= 0.6 + 0.4 * cap;
    }
  }
  markTextured();
}
