#version 460 core
// What is printed on the konbini's goods, and what they are made of. Eight kinds: a PET bottle (the drink through
// clear plastic, a shrink label, a cap), a can, a carton, a cup of noodles, a bag of snacks, an onigiri in its film, a
// bento under a clear lid, a sandwich in its wedge of a pack. Every product has a brand (two colours and a mark) and
// a label laid out like one: a band with the name, the mark, a picture of what is inside, small print, a bar code.
// The names are words (lettering.ts); the marks are plain shapes; the pictures are drawn here.
#include "common.glsl"

in vec3 vWorld;
in vec3 vNormal;
in vec3 vLocal;
in vec3 vLocalNormal;
in vec2 vUv;
in vec3 vLook;
out vec4 fragColor;

// The names are words from the lettering sheet (words() in common.glsl): a brand's name, and what is in the pack.
float brandName(float brand) { return brandWords(floor(fract(brand * 7.31 + 0.13) * 31.999)); }
float packName(float brand, float seed) { return goodsWords(floor(fract(brand * 3.7 + seed * 1.9) * 23.999)); }
vec3 brandColour(float t) {
  // A shelf's worth of hues: most of them printed strong, some pastel, a few black or white.
  vec3 c = 0.5 + 0.5 * cos(TAU * (t * 7.0 + vec3(0.0, 0.33, 0.67)));
  float kind = fract(t * 13.7);
  return kind < 0.12 ? vec3(0.03) : kind < 0.3 ? vec3(0.54, 0.53, 0.50) : mix(vec3(0.3), c * c * 0.5 + 0.03, kind < 0.65 ? 1.0 : 0.55);
}

// A picture of food at o (centred, about -0.5..0.5): 0 a bowl of noodles from above, 1 fruit, 2 crisps, 3 a rice ball,
// 4 a cup of something with steam, 5 leaves of tea.
vec3 foodPicture(vec2 o, float which, vec3 ground) {
  vec3 c = ground;
  float r = length(o), ang = atan(o.y, o.x);
  if (which < 1.0) {
    c = mix(c, vec3(0.55, 0.54, 0.50), 1.0 - smoothstep(0.40, 0.42, r));
    c = mix(c, vec3(0.40, 0.22, 0.07), 1.0 - smoothstep(0.34, 0.36, r));
    c = mix(c, vec3(0.56, 0.47, 0.22), (1.0 - smoothstep(0.30, 0.32, r)) * step(0.5, fract(r * 22.0 + sin(ang * 5.0) * 1.5)));
    c = mix(c, vec3(0.50, 0.14, 0.08), 1.0 - smoothstep(0.08, 0.09, length(o - vec2(0.1, 0.08))));
    c = mix(c, vec3(0.14, 0.34, 0.10), 1.0 - smoothstep(0.06, 0.07, length(o + vec2(0.13, 0.03))));
    c = mix(c, vec3(0.56, 0.52, 0.34), 1.0 - smoothstep(0.07, 0.075, length((o - vec2(-0.02, -0.14)) * vec2(1.0, 1.5))));
  } else if (which < 2.0) {
    for (int k = 0; k < 3; k++) {
      vec2 f = o - vec2(-0.2 + 0.2 * float(k), 0.05 * sin(float(k) * 2.3));
      vec3 fruit = k == 1 ? vec3(0.56, 0.28, 0.03) : k == 0 ? vec3(0.50, 0.07, 0.06) : vec3(0.42, 0.46, 0.08);
      c = mix(c, fruit * (1.0 - 0.6 * length(f) / 0.17) + 0.3 * smoothstep(0.05, 0.0, length(f - vec2(-0.05, 0.06))), 1.0 - smoothstep(0.16, 0.17, length(f)));
      c = mix(c, vec3(0.10, 0.28, 0.08), 1.0 - smoothstep(0.03, 0.035, length((f - vec2(0.02, 0.17)) * vec2(0.6, 1.4))));
    }
  } else if (which < 3.0) {
    for (int k = 0; k < 5; k++) {
      vec2 f = (o - 0.22 * vec2(cos(float(k) * 1.9), 0.7 * sin(float(k) * 1.9))) * rot(float(k) * 1.3);
      float chip = 1.0 - smoothstep(0.0, 0.01, length(f * vec2(1.0, 1.5)) - 0.16);
      c = mix(c, vec3(0.56, 0.44, 0.16) * (0.8 + 0.25 * sin(f.x * 60.0)), chip);
    }
  } else if (which < 4.0) {
    float tri = max(abs(o.x) * 1.1 + o.y * 0.65, -o.y) - 0.26;
    c = mix(c, vec3(0.57, 0.57, 0.54), 1.0 - smoothstep(0.0, 0.03, tri));
    c = mix(c, vec3(0.03, 0.04, 0.03), (1.0 - smoothstep(0.0, 0.03, tri)) * step(o.y, -0.02) * step(abs(o.x), 0.2));
  } else if (which < 5.0) {
    c = mix(c, vec3(0.56, 0.55, 0.52), step(abs(o.x), 0.2 - o.y * 0.12) * step(abs(o.y + 0.08), 0.24));
    c = mix(c, vec3(0.30, 0.16, 0.06), step(abs(o.x), 0.17) * step(abs(o.y - 0.12), 0.03));
    c = mix(c, vec3(0.56), 0.6 * step(abs(o.x - 0.08 * sin(o.y * 18.0)), 0.02) * step(0.2, o.y) * step(o.y, 0.42));
  } else {
    for (int k = 0; k < 3; k++) {
      vec2 f = (o - vec2(-0.12 + 0.13 * float(k), 0.0)) * rot(0.7 - float(k) * 0.7);
      c = mix(c, vec3(0.10, 0.30, 0.08) * (1.0 - 0.5 * smoothstep(0.01, 0.0, abs(f.x))), 1.0 - smoothstep(0.0, 0.02, abs(f.x) * 2.4 + f.y * f.y * 5.0 - 0.14));
    }
  }
  return c;
}

// A label, a 0..1 over it (x across, y up): the brand's field, a band with its name, its mark, a picture, small print
// and a bar code. `seed` picks the layout and the picture.
vec3 labelArt(vec2 a, float brand, float seed, vec3 c1, vec3 c2, float rounds, out float gloss) {
  // (`rounds`: a label that goes right round a bottle or a can has its face on the half that looks at the aisle and,
  // on the half behind, what the law wants printed: a panel of contents and figures, and the bar code)
  if (rounds > 1.5) {
    if (abs(a.x - 0.5) > 0.25) {
      vec2 back = vec2(fract(a.x + 0.5) * 2.0 - 0.5, a.y);        // 0..1 across the back half
      vec3 c = c1;
      float panel = step(abs(back.x - 0.5), 0.4) * step(abs(back.y - 0.56), 0.36);
      c = mix(c, vec3(0.56, 0.55, 0.51), panel);
      // (eight lines: what is in it, how much, until when, the table of what it gives)
      float row = floor((back.y - 0.2) / 0.09), fy = fract((back.y - 0.2) / 0.09);
      float text = row >= 0.0 && row < 8.0 ? words(159.0 - mod(row + floor(seed * 8.0), 8.0), vec2((back.x - 0.13) / 0.74, (fy - 0.1) / 0.8)) : 0.0;
      c = mix(c, vec3(0.04), panel * text);
      c = mix(c, vec3(0.04), panel * step(abs(abs(back.y - 0.56) - 0.345), 0.006));
      vec2 bars = (back - vec2(0.3, 0.03)) / vec2(0.4, 0.14);
      if (bars.x > 0.0 && bars.x < 1.0 && bars.y > 0.0 && bars.y < 1.0) c = mix(vec3(0.56), vec3(0.03), step(0.5, hash11(floor(bars.x * 26.0) + seed * 50.0)) * step(0.08, bars.x) * step(bars.x, 0.92) * step(0.12, bars.y) * smoothstep(1.0, 0.4, fwidth(bars.x) * 26.0));
      gloss = 0.0;
      return c;
    }
    a.x = (a.x - 0.25) * 2.0;
  }
  vec2 an = vec2(rounds > 1.5 ? (a.x - 0.5) / 0.78 + 0.5 : a.x, a.y);
  float name = brandName(brand);
  float design = fract(seed * 5.0), pic = floor(fract(seed * 11.0 + brand * 3.0) * 6.0);
  vec3 ink = dot(c1, vec3(0.33)) > 0.3 ? vec3(0.04) : vec3(0.56, 0.55, 0.50);
  vec3 c = c1;
  gloss = 0.0;
  if (design < 0.36) {
    // A band across the top with the name; the picture in a roundel below; the mark at the foot.
    c = mix(c, c2, step(0.72, a.y));
    c = mix(c, dot(c2, vec3(0.33)) > 0.3 ? vec3(0.04) : vec3(0.56), words(name, inBox(an, 0.06, 0.75, 0.94, 0.97)));
    vec2 o = (a - vec2(0.5, 0.42)) * vec2(1.0, 1.15);
    c = mix(c, foodPicture(o * 1.9, pic, mix(c1, vec3(0.55), 0.7)), 1.0 - smoothstep(0.25, 0.26, length(o)));
  } else if (design < 0.7) {
    // A slanting field of the second colour, the name large down the left, the picture to the right.
    c = mix(c, c2, step(0.0, a.y - 0.25 - (a.x - 0.5) * 0.7));
    c = mix(c, ink, max(words(name, inBox(an, 0.05, 0.50, 0.95, 0.74)), words(packName(brand, seed), inBox(an, 0.05, 0.34, 0.6, 0.47))));
    c = foodPicture((a - vec2(0.68, 0.2)) * 3.4, pic, c);
  } else {
    // A white panel on the brand's colour: the mark, the name under it, a stripe.
    float panel = step(abs(a.x - 0.5), 0.36) * step(abs(a.y - 0.52), 0.3);
    c = mix(c, vec3(0.56, 0.55, 0.51), panel);
    vec2 o = a - vec2(0.5, 0.62);
    float mark = fract(brand * 7.0) < 0.33 ? 1.0 - smoothstep(0.0, 0.01, length(o) - 0.12) : fract(brand * 7.0) < 0.66 ? 1.0 - smoothstep(0.0, 0.01, abs(o.x) + abs(o.y) - 0.14) : 1.0 - smoothstep(0.0, 0.01, max(abs(o.x) * 0.9 + o.y * 0.5, -o.y) - 0.1);
    c = mix(c, c2 * 0.9 + 0.02, mark * panel);
    c = mix(c, vec3(0.56), mark * (1.0 - smoothstep(0.0, 0.01, abs(o.y + o.x * 0.4) - 0.018)));
    c = mix(c, vec3(0.04), panel * words(name, inBox(an, 0.16, 0.25, 0.84, 0.45)));
    c = mix(c, c2, step(abs(a.y - 0.1), 0.035));
  }
  // Small print along the foot, and a bar code in the corner (they are on every label).
  float lines = smallPrint(vec2(a.x * 2.2, a.y), 0.043, brand * 40.0 + seed * 7.0) * step(a.y, 0.172) * step(0.043, a.y) * step(0.06, a.x) * step(a.x, 0.62);
  c = mix(c, ink, lines * 0.85);
  vec2 bc = (a - vec2(0.7, 0.03)) / vec2(0.24, 0.14);
  if (bc.x > 0.0 && bc.x < 1.0 && bc.y > 0.0 && bc.y < 1.0) c = mix(vec3(0.56), vec3(0.03), step(0.5, hash11(floor(bc.x * 26.0) + seed * 50.0)) * step(0.08, bc.x) * step(bc.x, 0.92) * step(0.12, bc.y) * smoothstep(1.0, 0.4, fwidth(bc.x) * 26.0));
  gloss = 0.15 * step(0.5, fract(seed * 3.0));
  return c;
}

void main() {
  int kind = int(vLook.x + 0.5);
  float brand = vLook.y, seed = vLook.z;
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uEye.xyz - vWorld);
  vec3 main1 = brandColour(brand), second = brandColour(fract(brand * 3.1 + 0.37));
  if (distance(main1, second) < 0.15) second = vec3(0.55, 0.54, 0.50) - step(0.3, main1.g) * 0.5;
  float y = vLocal.y, around = atan(vLocal.z, vLocal.x);
  vec4 n = texture(uNoise, vec2(around * 0.4 + seed * 9.0, y * 6.0 + seed * 5.0));
  Surface s;
  s.N = N;
  s.ao = 0.55 + 0.45 * smoothstep(0.0, 0.05, y);        // dark where it stands among its neighbours
  s.translucency = 0.0;
  s.f0 = 0.04;
  float h = 0.0, bump = 0.0, gloss = 0.0;
  // (A wrap-round label shows its face to the aisle: the label's x runs round the front half.)
  vec2 wrap = vec2(fract(0.5 - around / TAU), 0.0);
  if (kind == 0) {
    // A bottle: tea, water, cola, juice or milk tea through clear plastic; a shrink label round its middle; a cap.
    float label = step(0.045, y) * step(y, 0.125), cap = step(0.205, y);
    float d = fract(brand * 5.0);
    vec3 drink = d < 0.25 ? vec3(0.30, 0.22, 0.05) : d < 0.45 ? vec3(0.42, 0.50, 0.52) : d < 0.6 ? vec3(0.05, 0.025, 0.015) : d < 0.8 ? vec3(0.55, 0.30, 0.04) : vec3(0.46, 0.36, 0.24);
    vec3 art = labelArt(vec2(wrap.x, (y - 0.045) / 0.08), brand, seed, main1, second, 2.0, gloss);
    s.albedo = mix(mix(drink, art, label), mix(vec3(0.5), main1, step(0.5, fract(brand * 9.0))), cap);
    s.rough = mix(0.08, mix(0.5 - gloss, 0.3, cap), max(label, cap)) + 0.05 * n.r;
    s.translucency = 0.35 * (1.0 - label) * (1.0 - cap);
    // (the bottle's ribs below the label, the cap's knurling)
    h = label * 0.3 + cap * (0.5 + 0.5 * sin(around * 40.0)) + (1.0 - label) * step(y, 0.045) * 0.5 * sin(y * 700.0) + n.g * 0.05;
    bump = 0.0006;
  } else if (kind == 1) {
    // A can: print on aluminium, bare metal at the rims.
    float rim = step(y, 0.01) + step(0.108, y);
    vec3 art = labelArt(vec2(wrap.x, (y - 0.01) / 0.098), brand, seed, main1, second, 2.0, gloss);
    s.albedo = mix(art, vec3(0.6, 0.61, 0.62), rim);
    gMetal = mix(0.45, 1.0, rim);
    s.rough = mix(0.32, 0.2, rim) + 0.08 * n.g;
    h = n.b * 0.2 + rim;
    bump = 0.0004;
  } else if (kind == 2) {
    // A carton: the label on its two broad faces, a panel of small print on its sides.
    float face = step(0.5, abs(N.x));
    vec3 art = labelArt(vec2(0.5 - vLocal.z / 0.12 * sign(vLocalNormal.x), y / 0.2), brand, seed, main1, second, 1.0, gloss);
    float print = smallPrint(vec2(vLocal.x * sign(vLocalNormal.z + 0.001) + 0.04, y), 0.0052, brand * 60.0) * step(0.03, y) * step(y, 0.15) * step(abs(vLocal.x), 0.028);
    s.albedo = mix(mix(main1, vec3(0.04), print * 0.6), art, face) * (0.94 + 0.1 * n.r);
    s.rough = 0.5 - gloss + 0.2 * n.g;
    h = n.b * 0.3;
    bump = 0.0006;
  } else if (kind == 3) {
    // A cup of noodles: foam, a printed sleeve with a bowl on it, a paper lid with its tab.
    float band = step(0.012, y) * step(y, 0.092), lid = step(0.5, N.y) * step(0.09, y);
    vec3 art = labelArt(vec2(wrap.x, (y - 0.012) / 0.08), brand, floor(seed * 7.0) / 7.0 * 0.36, main1, second, 2.0, gloss);
    vec2 top = vLocal.xz / 0.052;
    vec3 lidArt = mix(mix(main1, second, step(0.0, top.y)), vec3(0.56), words(brandName(brand), vec2(top.x * 0.6 + 0.5, top.y * 1.9 + 0.5)));
    s.albedo = mix(mix(vec3(0.5, 0.49, 0.46), art, band), lidArt, lid) * (0.92 + 0.16 * n.b);
    s.rough = mix(0.75, 0.45, band) + 0.1 * n.r;
    h = n.b * 0.5 + band * 0.2;
    bump = 0.0008;
  } else if (kind == 4) {
    // A bag of snacks: printed foil, crinkled, sealed with a ribbed seam top and bottom.
    float seam = step(0.145, y) + step(y, 0.015);
    vec4 crinkle = texture(uNoise, vLocal.zy * 9.0 + seed * 3.0);
    vec3 art = labelArt(vec2(0.5 + vLocal.z / 0.11 * sign(vLocalNormal.x + 0.001), (y - 0.015) / 0.13), brand, seed, main1, second, 1.0, gloss);
    s.albedo = mix(art, main1 * 0.7 + 0.1, seam * 0.6) * (0.85 + 0.3 * crinkle.r);
    gMetal = 0.3;
    s.rough = 0.22 + 0.25 * crinkle.g;
    h = crinkle.r * 0.8 + crinkle.a * 0.4 + seam * (0.5 + 0.5 * sin(vLocal.z * 900.0));
    bump = 0.003;
  } else if (kind == 5) {
    // An onigiri: rice in a sheet of nori, in clear film with a printed strip down its middle and a tag for its filling.
    float nori = step(y, 0.058);
    vec4 grain = texture(uNoise, vLocal.zy * 40.0 + seed);
    vec3 rice = vec3(0.57, 0.56, 0.52) * (0.85 + 0.2 * grain.a);
    float strip = step(abs(vLocal.z), 0.012);
    float tag = step(abs(vLocal.z - 0.0), 0.03) * step(abs(y - 0.03), 0.014);
    vec3 flavour = brandColour(fract(brand * 5.3));
    s.albedo = mix(rice, vec3(0.012, 0.02, 0.014) * (0.8 + 0.5 * grain.r), nori);
    s.albedo = mix(s.albedo, vec3(0.56), strip * step(0.5, abs(N.x)));
    s.albedo = mix(s.albedo, mix(flavour, vec3(0.56), words(76.0 + 3.0 + floor(fract(brand * 5.3) * 1.999), vec2(0.5 - vLocal.z * sign(vLocalNormal.x) / 0.058, (y - 0.017) / 0.026))), tag * step(0.5, abs(N.x)));
    s.rough = 0.16 + 0.1 * grain.g;                     // the film
    s.f0 = 0.05;
    h = grain.a * (1.0 - nori) * 0.6 + grain.r * 0.2;
    bump = 0.0012;
  } else if (kind == 6) {
    // A bento: a black tray, and under its clear lid rice with a pickled plum, something fried, greens, a slice of
    // omelette; a label across one corner of the lid.
    float top = step(0.5, N.y);
    vec2 t = vLocal.xz / vec2(0.105, 0.075);                 // -1..1 over the lid
    vec4 g1 = texture(uNoise, vLocal.xz * 30.0 + seed * 7.0);
    vec3 food = vec3(0.57, 0.56, 0.52) * (0.85 + 0.2 * g1.a);                                         // rice
    food = mix(food, vec3(0.45, 0.06, 0.07), 1.0 - smoothstep(0.1, 0.12, length((t - vec2(-0.48, 0.0)) * vec2(1.0, 0.72))));
    if (t.x > 0.04) {
      food = t.y > 0.0 ? mix(vec3(0.34, 0.17, 0.05), vec3(0.50, 0.32, 0.10), smoothstep(0.3, 0.7, g1.r)) * (0.7 + 0.5 * g1.b)   // fried
           : t.x > 0.5 ? mix(vec3(0.56, 0.44, 0.10), vec3(0.50, 0.36, 0.08), step(0.5, fract(t.x * 9.0)))                        // omelette
           : mix(vec3(0.06, 0.20, 0.05), vec3(0.16, 0.32, 0.08), g1.g);                                                           // greens
    }
    float wall = step(abs(t.x - 0.04), 0.03) + step(0.04, t.x) * step(abs(t.y), 0.04) + step(0.04, t.x) * step(t.y, 0.0) * step(abs(t.x - 0.5), 0.03);
    food = mix(food, vec3(0.02), min(wall, 1.0));
    float rimEdge = step(0.9, max(abs(t.x), abs(t.y)));
    vec2 lab = (t - vec2(-0.5, -0.55)) / vec2(0.42, 0.34);
    float sticker = step(abs(lab.x), 1.0) * step(abs(lab.y), 1.0);
    vec3 stick = mix(vec3(0.56, 0.55, 0.5), vec3(0.04), words(81.0, vec2((lab.x + 0.95) / 1.45, (lab.y + 0.55) / 1.1)));
    stick = mix(stick, vec3(0.5, 0.06, 0.05), step(0.55, lab.x) * step(abs(lab.y), 0.6));
    s.albedo = mix(vec3(0.02, 0.02, 0.022), mix(mix(food, vec3(0.02), rimEdge), stick, sticker), top);
    s.rough = mix(0.4, 0.1, top);                         // the lid's sheen
    s.f0 = 0.05;
    h = top * (1.0 - sticker) * g1.a * 0.3;
    bump = 0.001;
  } else {
    // A sandwich: two triangles of white bread, the filling in stripes at the cut, in a film wedge with a label.
    float cut = step(0.5, abs(N.x));
    float across = (vLocal.z + 0.06 + y * 0.45) / 0.12;       // through the stack of slices, as the cut face shows it
    float band = fract(across * 2.0);
    vec3 bread = vec3(0.56, 0.52, 0.42) * (0.9 + 0.15 * texture(uNoise, vLocal.zy * 60.0).b);
    float f = fract(brand * 4.0);
    vec3 fill = band < 0.22 ? bread : band < 0.4 ? vec3(0.12, 0.34, 0.08) : band < 0.6 ? (f < 0.5 ? vec3(0.52, 0.28, 0.26) : vec3(0.56, 0.48, 0.16)) : band < 0.78 ? (f < 0.5 ? vec3(0.56, 0.5, 0.3) : vec3(0.5, 0.12, 0.08)) : bread;
    vec3 crust = vec3(0.34, 0.2, 0.08);
    s.albedo = mix(mix(bread, crust, step(y, 0.006)), fill, cut);
    float label = step(y, 0.04) * cut;
    s.albedo = mix(s.albedo, mix(main1, vec3(0.56), words(82.0, vec2(0.5 - vLocal.z * sign(vLocalNormal.x) / 0.11, (y - 0.006) / 0.03))), label);
    s.rough = 0.18;
    s.f0 = 0.05;
    h = texture(uNoise, vLocal.zy * 50.0).a * 0.4 * (1.0 - label);
    bump = 0.001;
  }
  s.N = bumpNormal(vWorld, N, h, bump);
  markTextured();
  // (Indoors the sky is not what things reflect, nor what lights them: the shop's own lamps do.)
  gSpecOcc = 0.3;
  gSky = 0.12;
  vec3 fill = s.albedo * s.ao * (uSunColor.rgb * 0.02 + uAmbient.rgb * 0.3) * 0.5;
  fragColor = vec4(shade(s, vWorld, V, sunShadowHard(vWorld)) + fill, 1.0);
}
