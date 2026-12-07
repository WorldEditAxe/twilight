// Materials of the second island (island2.ts), ids 60..99: included by props.frag after common.glsl.
// Each fills in `s` (albedo, N, rough, ao, translucency, f0), sets gMetal for metals, adds what the thing gives off to
// `emission`, and calls markTextured() once the surface has its four procedural maps (the coverage debug view).

const vec3 ISLAND2_AT = vec3(126.0, 2.0, -34.0);   // world.ts ISLAND2: centre and street level

// A pane left in the opaque mesh (none is: every pane is blended, island2.ts pane() and island2-glass.frag).
void island2Glass(vec3 N, inout Surface s) {
  // (No screen-door pattern: every pane is in the blended pass now (island2.ts pane(), island2-glass.frag). This is
  // only what a pane would look like if one were ever left in the opaque mesh: dark, mirror-smooth.)
  s.albedo = vec3(0.02, 0.03, 0.035);
  s.rough = 0.06;
  s.f0 = 0.08;
  s.N = N;
  markTextured();
}

// Inside the konbini or the house (their boxes in the island's frame): 1 deep indoors, falling to 0 at the glass front.
float island2Indoors(vec3 q) {
  float shop = step(6.1, q.x) * step(q.x, 17.9) * step(-11.9, q.z) * step(q.y, 3.4) * smoothstep(-3.9, -5.5, q.z);
  // The rooms (common.glsl aptZone): the block's flats and lobby, lit by day through the balcony doors on the north
  // side; the house's two storeys, through the glass on the street side.
  int zone = aptZone(q + ISLAND2_AT);
  float rooms = zone == 0 ? 0.0 : zone >= 9 ? mix(0.6, 1.0, smoothstep(zone == 9 ? -5.6 : -4.2, zone == 9 ? -7.6 : -6.2, q.z)) : mix(0.6, 1.0, smoothstep(16.3, 18.5, q.z));
  return max(shop, rooms);
}

// A room behind a window, by interior mapping (van Dongen, 2008): the view ray goes on through the pane into a box
// the size of a room (floor, ceiling, side walls, back wall), and the surface it meets is drawn there, with a layer
// of furniture part way in and the curtains at the glass. Every unit its own: wallpaper, floor (boards or tatami),
// furniture, curtains or blinds, whether its lamp is on (more of them at night), warm, cool or a television's flicker.
vec3 interiorRoom(vec3 q, vec3 N, vec3 V, vec2 uv, out float glassAlbedo) {
  bool zAxis = abs(N.z) > 0.5;
  vec3 T = zAxis ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0);
  vec3 D = -N;                                            // into the room
  float along = zAxis ? q.x : q.z;
  float a0, w, f0, h, depth, storey;
  bool block = q.x > 2.5 && q.x < 15.5 && q.z > 15.5 && q.z < 21.5;
  if (block) {
    // The block of flats: a bay of 2.48 m, storeys of 3 m, rooms 4.3 m deep (the kitchens behind the gallery windows).
    w = 2.48; a0 = 2.8 + floor((along - 2.8) / w) * w; storey = floor(q.y / 3.0);
    f0 = storey * 3.0 + 0.45; h = 2.4; depth = N.z < 0.0 ? 4.3 : 2.2;
  } else {
    w = 3.0; a0 = floor(along / w) * w; storey = floor(q.y / 3.28);
    f0 = storey * 3.28 + 0.16; h = 2.5; depth = 3.2;
  }
  float side = N.z + N.x * 3.0;
  vec2 unit = vec2(a0 * 1.7 + side * 13.0, storey * 5.3);
  vec4 r1 = vec4(hash12(unit + 1.0), hash12(unit + 2.0), hash12(unit + 3.0), hash12(unit + 4.0));
  vec4 r2 = vec4(hash12(unit + 5.0), hash12(unit + 6.0), hash12(unit + 7.0), hash12(unit + 8.0));
  // The ray, in the room's frame: x along the wall from a0, y up, z in from the pane.
  vec3 o = vec3(along - a0, q.y - f0, 0.0);
  vec3 d = vec3(dot(-V, T), -V.y, dot(-V, D));
  d.z = max(d.z, 1e-3);
  float tx = d.x > 0.0 ? (w - 0.1 - o.x) / d.x : (0.1 - o.x) / min(d.x, -1e-4);
  float ty = d.y > 0.0 ? (h - o.y) / d.y : (0.0 - o.y) / min(d.y, -1e-4);
  float tz = depth / d.z;
  float t = min(tx, min(ty, tz));
  vec3 p = o + d * t;
  // The lamp: on or off, warm, cool or a television; more lit at night.
  float night = uGrid.w;
  float lit = step(r1.x, mix(0.12, 0.62, night));
  vec3 lamp = r1.y < 0.55 ? vec3(1.0, 0.66, 0.36) : r1.y < 0.85 ? vec3(0.82, 0.9, 1.0) : vec3(0.95, 0.8, 0.6);
  float tv = step(0.86, r2.w) * night;
  vec3 lampPos = vec3(w * (0.35 + 0.3 * r1.z), h - 0.15, depth * (0.45 + 0.2 * r2.x));
  // The surfaces: wallpaper of the unit's colour, boards or tatami, a white ceiling, a door or a picture at the back.
  vec3 paper = mix(vec3(0.60, 0.56, 0.48), mix(vec3(0.62, 0.63, 0.62), vec3(0.50, 0.55, 0.48), step(0.7, r1.w)), step(0.45, r1.w));
  vec3 albedo, n;
  vec4 nz = texture(uNoise, (p.xz + p.y) * 0.9 + unit * 0.13);
  if (t == ty && d.y < 0.0) {
    n = vec3(0.0, 1.0, 0.0);
    if (r2.y < 0.35) {
      // Tatami: woven rush, greenish gold, mats with dark cloth borders.
      vec2 m = vec2(p.x / 0.9, p.z / 1.8);
      vec2 fm = fract(m);
      float border = step(min(fm.x, 1.0 - fm.x), 0.04);
      float weave = 0.85 + 0.15 * sin(p.z * 220.0);
      albedo = mix(vec3(0.38, 0.34, 0.18) * weave, vec3(0.06, 0.06, 0.05), border);
    } else {
      float board = floor(p.z / 0.15);
      float seam = step(fract(p.z / 0.15), 0.05) + step(fract((p.x + hash11(board) * 1.8) / 1.8), 0.01);
      albedo = mix(vec3(0.30, 0.18, 0.10), vec3(0.42, 0.38, 0.33), step(0.65, r2.y)) * (0.8 + 0.4 * nz.r) * (1.0 - 0.5 * min(seam, 1.0));
    }
  } else if (t == ty) {
    n = vec3(0.0, -1.0, 0.0);
    albedo = vec3(0.6);
  } else if (t == tz) {
    n = vec3(0.0, 0.0, -1.0);
    albedo = paper * (0.92 + 0.1 * nz.g);
    // At the back a door (to the hall), or a picture over a chest.
    float door = step(abs(p.x - w * (0.2 + 0.6 * r2.z)), 0.4) * step(p.y, 2.0);
    albedo = mix(albedo, mix(vec3(0.5, 0.48, 0.44), vec3(0.25, 0.16, 0.1), step(0.5, r1.z)), door);
    float pic = step(abs(p.x - w * 0.5), 0.3) * step(abs(p.y - 1.5), 0.2) * (1.0 - door);
    albedo = mix(albedo, vec3(0.2, 0.3, 0.35) * (0.6 + 0.6 * nz.b), pic);
  } else {
    n = vec3(d.x > 0.0 ? -1.0 : 1.0, 0.0, 0.0);
    albedo = paper * (0.92 + 0.1 * nz.g);
    // A shelf or a wardrobe along one wall.
    float unitH = mix(0.9, 1.9, r2.x);
    float shelf = step(p.y, unitH) * step(0.4, p.z) * step(p.z, 0.4 + 1.2 * r2.y + 0.4) * step(0.5, r2.z) * step(d.x, 0.0);
    albedo = mix(albedo, mix(vec3(0.32, 0.2, 0.12), vec3(0.55, 0.55, 0.53), step(0.5, r1.w)) * (0.85 + 0.2 * step(0.5, fract(p.y * 3.0))), shelf);
  }
  // A layer of furniture part way in: a sofa or a bed, a table, a chair; its silhouette lit like the rest.
  float tf = depth * 0.55 / d.z;
  if (tf < t) {
    vec3 pf = o + d * tf;
    float cx = w * (0.3 + 0.4 * r2.z);
    float sofa = step(abs(pf.x - cx), 0.75) * step(pf.y, 0.45);
    float back = step(abs(pf.x - cx), 0.75) * step(pf.y, 0.8) * step(0.5, r1.z);
    float table = step(abs(pf.x - (w - cx)), 0.35) * step(abs(pf.y - 0.38), 0.03);
    float leg = step(abs(abs(pf.x - (w - cx)) - 0.3), 0.025) * step(pf.y, 0.38);
    float shape = max(max(sofa, back), max(table, leg));
    if (shape > 0.5) {
      p = pf; t = tf; n = vec3(0.0, 0.3, -1.0);
      albedo = (table + leg > 0.5) ? vec3(0.28, 0.17, 0.09) : mix(vec3(0.16, 0.2, 0.14), vec3(0.3, 0.27, 0.24), r2.y) * (0.85 + 0.2 * nz.r);
    }
  }
  // Light: the lamp (inverse square, cosine), the day through the window (strong near it), a television's flicker.
  vec3 L = lampPos - p;
  float r2l = dot(L, L);
  float cosL = saturate(dot(normalize(n), L * inversesqrt(r2l)) * 0.7 + 0.3);
  vec3 light = lamp * lit * 2.2 * cosL / (1.0 + r2l * 0.5);
  float flick = 0.6 + 0.4 * sin(uEye.w * 7.0 + r2.x * 30.0) * sin(uEye.w * 2.3 + r2.y * 9.0);
  light += vec3(0.35, 0.5, 0.9) * tv * flick * 0.8 / (1.0 + dot(p - vec3(w * 0.5, 0.6, 0.4), p - vec3(w * 0.5, 0.6, 0.4)));
  vec3 day = (uAmbient.rgb * 0.9 + uSunColor.rgb * 0.035 * uSunColor.w) * mix(1.0, 0.35, saturate(p.z / depth)) * (0.6 + 0.4 * saturate(n.y + 0.6));
  vec3 room = albedo * (light + day) * (0.75 + 0.25 * nz.a);
  // The curtains at the glass: drawn in from both sides by the unit's own amount (or venetian blinds, or a lace one).
  float cx2 = (along - a0) / w;
  float drawn = 0.08 + 0.5 * r2.x * r2.x;
  float curtain = step(min(cx2, 1.0 - cx2), drawn);
  float folds = 0.72 + 0.28 * sin(along * 48.0 + sin(q.y * 2.0));
  vec3 cloth = mix(vec3(0.42, 0.36, 0.27), mix(vec3(0.2, 0.25, 0.32), vec3(0.45, 0.42, 0.4), step(0.6, r1.w)), step(0.45, r2.z)) * folds;
  vec3 lightIn = lamp * lit * 0.55 + day * 0.5;
  if (r2.z > 0.82) {
    // Blinds: slats, half down.
    float slat = step(0.4, fract(q.y * 12.0)) * step(f0 + h * mix(0.35, 0.9, r1.z), q.y);
    room = mix(room, vec3(0.55, 0.55, 0.52) * (lightIn * 0.8 + uAmbient.rgb * 0.4), slat);
  } else {
    room = mix(room, cloth * lightIn * 1.4 + cloth * uAmbient.rgb * 0.2, curtain);
    room = mix(room, vec3(0.7, 0.68, 0.64) * (lightIn * 0.9 + day * 0.4), step(0.6, r1.z) * (1.0 - curtain) * 0.35);   // lace
  }
  glassAlbedo = 0.02;
  return room;
}

void interiorMaterial(int mat, vec3 P, vec3 q, vec3 N, vec2 uv, vec4 n1, vec4 n2, vec4 n3, inout Surface s, inout vec3 emission);
void roomMaterial(int mat, vec3 P, vec3 q, vec3 N, vec3 V, vec2 uv, float vao, inout Surface s, inout vec3 emission);

void island2MaterialBody(int mat, vec3 P, vec3 N, vec3 V, vec2 uv, inout Surface s, inout vec3 emission) {
  vec3 q = P - ISLAND2_AT;
  // Indoors little of the sky arrives; and where furniture meets the floor or a wall meets the ceiling it is darker still.
  float indoors = island2Indoors(q);
  gSky = mix(1.0, 0.12, indoors);
  gSpecOcc *= mix(1.0, 0.3, indoors);                    // x east, z south, y above the street
  vec4 n1 = texture(uNoise, P.xz * 0.07 + P.y * 0.05);
  vec4 n2 = texture(uNoise, P.xz * 0.53 + P.y * 0.31);
  vec4 n3 = texture(uNoise, P.xz * 2.9 + P.y * 1.7);
  float vao = s.ao;   // (the occlusion baked into the mesh: the rooms' materials keep it)
  s.N = N;
  s.ao = 1.0;
  s.f0 = 0.04;
  s.translucency = 0.0;
  if (mat == 60) {
    // The ground, from where it is: the street with its markings, pavements of concrete flags, the shop's lot with
    // painted bays, lawn in the park and around the house.
    float street = step(abs(q.z - 6.0), 3.2) * step(-27.5, q.x) * step(q.x, 24.0);
    float pavement = step(abs(q.z - 6.0), 5.0) * (1.0 - street) * step(-27.5, q.x) * step(q.x, 24.0);
    float lot = step(4.0, q.x) * step(q.x, 20.0) * step(-4.2, q.z) * step(q.z, 1.0);
    float asphalt = max(street, lot);
    // Asphalt: dark binder, pale aggregate showing where tyres have worn it, patches, a film of dust at the kerb.
    float agg = smoothstep(0.55, 0.8, n3.b) * 0.5 + smoothstep(0.6, 0.9, n3.r) * 0.3;
    float wear = smoothstep(0.35, 0.7, n1.g);
    vec3 road = mix(vec3(0.028, 0.029, 0.031), vec3(0.075, 0.073, 0.07), agg * (0.4 + 0.6 * wear));
    road = mix(road, vec3(0.045, 0.044, 0.043), smoothstep(0.62, 0.66, n1.r) * 0.6);   // a newer patch
    float hRoad = agg * 0.5 + n3.g * 0.3;
    // Paint: the centre line's dashes, a stop line, the crossing's bars, the lot's bays.
    float paint = 0.0;
    paint = max(paint, street * step(abs(q.z - 6.0), 0.07) * step(fract(q.x / 4.0), 0.5) * step(3.0, abs(q.x + 0.5)));
    paint = max(paint, street * step(abs(q.x + 0.5), 1.6) * step(fract((q.z - 6.0) / 0.9 + 0.25), 0.5));
    paint = max(paint, street * step(abs(q.x - 2.4), 0.15) * step(q.z, 6.0));
    paint = max(paint, lot * step(abs(fract(q.x / 2.6) - 0.5), 0.02) * step(q.z, 0.2) * step(-3.6, q.z));
    paint *= 0.55 + 0.45 * smoothstep(0.3, 0.6, n2.r);                                   // worn away in places
    vec3 albedoA = mix(road, vec3(0.52, 0.52, 0.5), paint * 0.9);
    // Pavement: flags 0.6 m square with dark joints, a kerb line.
    vec2 flag = fract(q.xz / 0.6);
    float joint = 1.0 - smoothstep(0.0, 0.03, min(min(flag.x, 1.0 - flag.x), min(flag.y, 1.0 - flag.y)));
    float tone = hash12(floor(q.xz / 0.6));
    vec3 paving = mix(vec3(0.22, 0.215, 0.205), vec3(0.31, 0.30, 0.285), tone) * (0.85 + 0.3 * n3.r) * (1.0 - 0.6 * joint);
    // Lawn and beds.
    vec4 turf = texture(uNoise, P.xz * 9.7 + 0.3);   // blades too fine to see singly: a soft mottling
    vec3 lawn = mix(vec3(0.022, 0.05, 0.012), vec3(0.05, 0.085, 0.022), n1.r) * (0.85 + 0.3 * turf.g) * (0.85 + 0.3 * n2.r);
    lawn = mix(lawn, vec3(0.10, 0.08, 0.05), smoothstep(0.7, 0.85, n2.b) * 0.5);
    s.albedo = mix(lawn, paving, pavement);
    s.albedo = mix(s.albedo, albedoA, asphalt);
    float h = mix(n3.g * 0.6 + n3.r * 0.4, hRoad, asphalt);
    h = mix(h, (1.0 - joint) * 0.8 + n3.r * 0.2, pavement);
    s.rough = mix(mix(0.9, 0.78, pavement), mix(0.82, 0.55, paint), asphalt);
    s.N = bumpNormal(P, N, h, mix(mix(0.004, 0.0015, pavement), 0.003, asphalt));
    s.ao = 0.75 + 0.25 * h;
    markTextured();
  } else if (mat == 61) {
    // The rock under the town: bedded stone, soil at the top with the roots of the lawn, rust stains under pipes.
    float beds = texture(uNoise, vec2(0.3 + n1.b * 0.2, (P.y + (n1.r - 0.5) * 9.0) * 0.04)).g;
    vec3 rock = mix(vec3(0.07, 0.066, 0.062), vec3(0.22, 0.195, 0.17), smoothstep(0.25, 0.8, beds)) * (0.6 + 0.8 * n2.r);
    rock = mix(rock, vec3(0.20, 0.12, 0.07), smoothstep(0.6, 0.85, n1.g) * 0.4);
    float soil = smoothstep(-5.0, -0.6, q.y - n2.b * 2.0);
    s.albedo = mix(rock, mix(vec3(0.06, 0.042, 0.028), vec3(0.11, 0.08, 0.05), n3.g), soil * 0.8);
    float h = n2.r * 0.55 + n3.r * 0.3 + beds * 0.4;
    s.rough = mix(0.92, 0.8, smoothstep(0.5, 0.9, n2.g));
    s.N = bumpNormal(P, N, h, 0.09);
    s.ao = 0.55 + 0.45 * smoothstep(0.25, 0.7, h);
    markTextured();
  } else if (mat == 62) {
    // Board-marked concrete: panel joints, tie-rod holes in a grid, water streaks down from the top, blotchy curing.
    vec2 panel = fract(uv / vec2(1.8, 0.9));
    float seam = 1.0 - smoothstep(0.0, 0.012, min(min(panel.x, 1.0 - panel.x), min(panel.y, 1.0 - panel.y)));
    float hole = 1.0 - smoothstep(0.02, 0.03, length((fract(uv / vec2(0.9, 0.45) + 0.5) - 0.5) * vec2(0.9, 0.45)));
    float streak = smoothstep(0.55, 0.85, texture(uNoise, vec2(uv.x * 0.9, uv.y * 0.04)).r);
    s.albedo = mix(vec3(0.21, 0.21, 0.205), vec3(0.33, 0.325, 0.31), n1.r) * (0.88 + 0.24 * n3.g);
    s.albedo *= 1.0 - 0.25 * streak - 0.45 * seam - 0.6 * hole;
    // Splashed dirt and a green tinge of algae along the foot of a wall.
    float foot = smoothstep(0.7, 0.05, q.y) * (0.5 + 0.5 * n2.g);
    s.albedo = mix(s.albedo, vec3(0.07, 0.065, 0.045), foot * 0.6);
    float h = n3.g * 0.3 + n2.r * 0.3 - seam * 0.8 - hole;
    s.rough = 0.62 + 0.25 * n2.g;
    s.N = bumpNormal(P, N, h, 0.004);
    s.ao = 1.0 - 0.5 * max(seam, hole);
    markTextured();
  } else if (mat == 63) {
    island2Glass(N, s);
  } else if (mat == 64) {
    // The shop's floor: pale vinyl tiles, polished, scuffed along the aisles.
    // (Vinyl composition tiles: a pale ground full of darker and lighter chips, waxed, the wax worn dull and grey along
    // the aisles and at the door, black heel marks, a dark line of dirt in every joint.)
    vec2 t = fract(q.xz / 0.45);
    float joint = 1.0 - smoothstep(0.0, 0.006, min(min(t.x, 1.0 - t.x), min(t.y, 1.0 - t.y)) * 0.45);
    vec4 chips = texture(uNoise, q.xz * 11.0), chips2 = texture(uNoise, q.xz * 31.0 + 0.3);
    float walked = smoothstep(0.35, 0.7, n1.g * 0.5 + n2.r * 0.5) * 0.7 + 0.3 * smoothstep(1.6, 0.2, abs(q.x - 12.0)) * smoothstep(-6.5, -4.3, q.z);
    float heel = smoothstep(0.045, 0.02, texture(uNoise, q.xz * vec2(0.9, 2.7) + 0.2).a) * step(0.55, n2.g);
    vec3 tile = mix(vec3(0.40, 0.39, 0.36), vec3(0.47, 0.46, 0.42), hash12(floor(q.xz / 0.45)));
    tile = mix(tile, vec3(0.27, 0.27, 0.26), smoothstep(0.62, 0.7, chips.b) * 0.6);
    tile = mix(tile, vec3(0.54, 0.53, 0.50), smoothstep(0.7, 0.78, chips2.r) * 0.6);
    s.albedo = tile * (1.0 - 0.12 * walked) * (1.0 - 0.55 * joint);
    s.albedo = mix(s.albedo, vec3(0.05), heel * 0.6);
    s.rough = mix(0.16, 0.5, walked) + 0.2 * heel + 0.05 * chips.g;
    s.f0 = 0.05;
    gSpecOcc = 0.6;
    s.N = bumpNormal(P, N, -joint * 2.0 + chips.b * 0.15 + walked * n3.g * 0.3, 0.0012);
    s.ao = 1.0 - 0.4 * joint;
    markTextured();
  } else if (mat == 65) {
    // Fluorescent panels: tubes behind a ribbed diffuser.
    float ribs = 0.85 + 0.15 * sin(uv.x * 180.0);
    s.albedo = vec3(0.5);
    emission = vec3(0.90, 0.96, 1.0) * 2.0 * ribs;
    markEmissive();
  } else if (mat == 66) {
    // Shelves of goods: packets, boxes and bottles in rows, each its own colour, shelf boards between the rows.
    vec2 g = vec2(dot(q.xz, abs(N.z) > 0.5 ? vec2(1.0, 0.0) : vec2(0.0, 1.0)), q.y);
    float row = floor(g.y / 0.3);
    float width = mix(0.07, 0.19, hash11(row * 7.7 + 1.0));
    vec2 cell = vec2(floor(g.x / width), row);
    vec2 f = vec2(fract(g.x / width), fract(g.y / 0.3));
    vec3 pick = hash33(vec3(cell, 3.0));
    vec3 pack = mix(vec3(0.05), 0.08 + 0.5 * pick * pick, 0.9);
    pack = mix(pack, vec3(0.55), step(0.82, hash12(cell + 9.0)));                          // some are white
    float label = step(0.3, f.y) * step(f.y, 0.62) * step(0.15, f.x) * step(f.x, 0.85);
    pack = mix(pack, mix(vec3(0.5), pick.zxy * 0.5, 0.6), label * step(0.4, pick.x));
    float gap = 1.0 - smoothstep(0.0, 0.06, min(f.x, 1.0 - f.x));
    float board = step(f.y, 0.07);
    s.albedo = mix(pack * (1.0 - 0.7 * gap), vec3(0.3, 0.3, 0.31), board);
    s.albedo *= abs(N.y) > 0.5 ? 0.6 : 1.0;
    s.rough = mix(mix(0.25, 0.6, pick.y), 0.5, board);
    s.N = bumpNormal(P, N, (1.0 - gap) * 0.7 + label * 0.1 - board * 0.3, 0.012);
    s.ao = 1.0 - 0.6 * gap - 0.3 * smoothstep(0.75, 1.0, f.y);
    markTextured();
  } else if (mat == 67) {
    // The sign band: three plain stripes on a lit box, no name on it.
    float y = fract(uv.y / 0.68);
    vec3 stripe = y < 0.3 ? vec3(0.05, 0.45, 0.2) : y < 0.55 ? vec3(0.9, 0.9, 0.86) : y < 0.8 ? vec3(0.95, 0.42, 0.06) : vec3(0.9, 0.9, 0.86);
    s.albedo = stripe * 0.5;
    emission = stripe * 3.2 * (0.9 + 0.1 * sin(uv.x * 40.0));
    markEmissive();
  } else if (mat == 68) {
    // A vending machine's front: rows of sample bottles and cans behind lit plastic, price tags, the coin panel.
    vec2 g = uv / vec2(0.11, 0.3);
    vec2 cell = floor(g), f = fract(g);
    vec3 pick = hash33(vec3(cell, 5.0));
    float can = smoothstep(0.42, 0.36, abs(f.x - 0.5)) * step(0.18, f.y) * step(f.y, 0.92);
    vec3 drink = mix(vec3(0.9), 0.15 + 0.85 * pick, 0.75) * (0.7 + 0.3 * smoothstep(0.5, 0.2, abs(f.x - 0.5)));
    float lower = step(uv.y, 0.55);
    s.albedo = mix(vec3(0.12), drink * 0.5, can * (1.0 - lower));
    emission = mix(vec3(0.75, 0.85, 1.0) * 0.5, drink * 2.2, can) * (1.0 - lower) + vec3(0.2, 0.9, 0.3) * 1.5 * lower * step(0.92, hash12(floor(uv * 30.0)));
    s.rough = 0.25;
    markEmissive();
  } else if (mat == 69) {
    // Galvanized steel, some years out of doors: the zinc has dulled to an even grey (its crystal spangle only just
    // shows, as slightly lighter and darker flakes), rain has drawn fine streaks down it, dirt sits in a soft band
    // at its foot; and rust only where the zinc is gone: a freckle of it low down and along a few edges.
    vec3 w3 = abs(N) * abs(N);
    vec2 pu = w3.x > max(w3.y, w3.z) ? P.zy : w3.y > w3.z ? P.xz : P.xy;      // the face one looks at, in metres
    vec4 flake = texture(uNoise, pu * 5.3), fineM = texture(uNoise, pu * 23.0 + 0.4);
    float spangle = smoothstep(0.1, 0.5, flake.a) * (flake.r - 0.5);          // crystals: cells of the noise, each its own tone
    float streak = texture(uNoise, vec2(pu.x * 9.0, pu.y * 0.35) + 0.7).g * (1.0 - smoothstep(0.3, 0.8, abs(N.y)));
    float low = smoothstep(0.5, 0.0, q.y);
    float rust = smoothstep(0.80, 0.93, n3.g * 0.6 + fineM.b * 0.25 + low * 0.3) * smoothstep(0.55, 0.75, n2.r);
    vec3 zinc = vec3(0.33, 0.34, 0.35) * (1.0 + 0.16 * spangle) * (1.0 - 0.14 * smoothstep(0.5, 0.85, streak));
    zinc = mix(zinc, vec3(0.20, 0.19, 0.17), low * 0.35 * (0.5 + fineM.r));       // road dirt splashed up
    s.albedo = mix(zinc, vec3(0.17, 0.075, 0.035) * (0.7 + 0.6 * fineM.g), rust);
    gMetal = (1.0 - rust) * 0.85;
    // (Weathered zinc is matt: it shows the sky as a soft sheen, never as a mirror.)
    s.rough = mix(0.56 + 0.1 * spangle + 0.1 * fineM.r + 0.08 * streak, 0.9, rust);
    s.N = bumpNormal(P, N, fineM.r * 0.15 + rust * fineM.g * 0.6, 0.0012);
    s.ao = 1.0 - 0.3 * rust;
    markTextured();
  } else if (mat == 70) {
    // Timber: cedar boards and decking, grain along u, weathering to silver where the rain reaches.
    float board = floor(uv.y / 0.12), fy = fract(uv.y / 0.12);
    vec4 grain = texture(uNoise, vec2(uv.x * 0.12 + board * 0.37, uv.y * 2.4 + board * 0.11));
    // (Board seams and their grain offsets fade out where a board is thinner than a pixel or two, or they would shimmer.)
    float near = smoothstep(0.7, 0.2, fwidth(uv.y / 0.12));
    float seam = (1.0 - smoothstep(0.0, 0.06, min(fy, 1.0 - fy))) * near;
    grain = mix(texture(uNoise, vec2(uv.x * 0.12, uv.y * 0.3)), grain, near);
    vec3 wood = mix(vec3(0.16, 0.085, 0.045), vec3(0.34, 0.21, 0.12), grain.r) * (0.85 + 0.3 * n3.g);
    wood = mix(wood, vec3(0.26, 0.25, 0.24), smoothstep(0.55, 0.9, n1.g) * 0.45);
    s.albedo = wood * (1.0 - 0.55 * seam);
    s.rough = 0.55 + 0.25 * grain.g;
    s.N = bumpNormal(P, N, grain.r * 0.4 - seam, 0.004);
    s.ao = 1.0 - 0.4 * seam;
    markTextured();
  } else if (mat == 71) {
    // Car paint: a pale metallic green under clear coat, dust along the sills.
    float flake = hash12(floor(P.xz * 900.0 + P.y * 700.0));
    float dust = smoothstep(0.75, 0.2, q.y) * (0.4 + 0.6 * n2.r);
    s.albedo = mix(vec3(0.22, 0.34, 0.30) * (0.9 + 0.2 * flake), vec3(0.2, 0.18, 0.15), dust * 0.6);
    gMetal = 0.45 * (1.0 - dust);
    s.rough = mix(0.14, 0.6, dust);
    s.f0 = 0.05;
    s.N = bumpNormal(P, N, flake * 0.05 + dust * n3.r, 0.0015);
    markTextured();
  } else if (mat == 72) {
    // Rubber and dark plastic: tyres, seats, cables, tinted glazing.
    float tread = step(0.5, fract(uv.x * 9.0 + uv.y * 3.0));
    s.albedo = vec3(0.018, 0.018, 0.02) * (0.8 + 0.5 * n3.r) * (0.85 + 0.15 * tread);
    s.rough = 0.7 - 0.25 * n2.r;
    s.N = bumpNormal(P, N, tread * 0.4 + n3.g * 0.2, 0.003);
    markTextured();
  } else if (mat == 73) {
    // A block of flats: rendered concrete, a window to every bay (some lit, curtains drawn at different widths),
    // a darker band at every floor.
    vec2 g = uv / vec2(2.6, 3.0);
    vec2 cell = floor(g), f = fract(g);
    float window = step(0.18, f.x) * step(f.x, 0.82) * step(0.3, f.y) * step(f.y, 0.78);
    float frame = window * (1.0 - step(0.21, f.x) * step(f.x, 0.79) * step(0.33, f.y) * step(f.y, 0.75));
    float mullion = window * step(abs(f.x - 0.5), 0.012);
    float lit = step(0.45, hash12(cell + 3.0));
    float curtain = step(f.x, 0.18 + 0.64 * hash12(cell + 7.0)) ;
    vec3 wall = mix(vec3(0.26, 0.255, 0.245), vec3(0.36, 0.35, 0.33), n1.r) * (0.85 + 0.3 * n3.g) * (1.0 - 0.25 * smoothstep(0.6, 0.9, texture(uNoise, vec2(uv.x * 0.6, uv.y * 0.05)).r));
    wall *= 1.0 - 0.3 * step(f.y, 0.06);
    vec3 glass = mix(vec3(0.02, 0.025, 0.03), vec3(0.3, 0.27, 0.22), curtain * 0.6);
    s.albedo = mix(wall, mix(glass, vec3(0.12, 0.12, 0.125), max(frame, mullion)), window);
    s.rough = mix(0.8, mix(0.08, 0.5, max(max(frame, mullion), curtain)), window);
    vec3 room = mix(vec3(1.0, 0.72, 0.42), vec3(0.85, 0.9, 1.0), step(0.8, hash12(cell + 11.0)));
    emission = room * (1.3 + 1.2 * hash12(cell + 5.0)) * lit * window * (1.0 - max(frame, mullion)) * mix(1.0, 0.45, curtain);
    s.N = bumpNormal(P, N, n3.g * 0.3 * (1.0 - window) - window * 0.6 + max(frame, mullion) * 0.5, 0.01);
    s.ao = 1.0 - 0.35 * window * (1.0 - lit);
    markTextured();
  } else if (mat == 74) {
    // Leaves in the mass: a clipped crown's surface, lighter tips, dark gaps, light coming through.
    vec4 l1 = texture(uNoise, P.xz * 1.9 + P.y * 1.3), l2 = texture(uNoise, P.zy * 5.3 + P.x * 3.1);
    float gaps = smoothstep(0.42, 0.25, l1.r * 0.6 + l2.g * 0.4);
    s.albedo = mix(vec3(0.018, 0.045, 0.012), vec3(0.07, 0.125, 0.03), l2.r) * (1.0 - 0.75 * gaps) * (0.8 + 0.4 * n1.g);
    s.rough = 0.5 + 0.2 * l2.b;
    s.translucency = 0.45;
    s.N = bumpNormal(P, N, l1.r * 0.6 + l2.g * 0.5, 0.06);
    s.ao = 1.0 - 0.6 * gaps;
    markTextured();
  } else if (mat == 75) {
    // Sand: ripples left by play, darker where it is damp.
    float damp = smoothstep(0.45, 0.7, n2.r);
    s.albedo = mix(vec3(0.36, 0.30, 0.20), vec3(0.19, 0.15, 0.10), damp) * (0.85 + 0.3 * n3.b);
    s.rough = mix(0.95, 0.7, damp);
    s.N = bumpNormal(P, N, n3.r * 0.5 + n2.g * 0.5, 0.02);
    s.ao = 0.8 + 0.2 * n2.g;
    markTextured();
  } else if (mat == 76) {
    // Upholstery: a warm grey weave.
    vec2 w = fract(uv * 160.0);
    float weave = 0.5 + 0.25 * sin(uv.x * 1000.0) * sin(uv.y * 1000.0) * smoothstep(1.2, 0.3, fwidth(uv.x) * 1000.0);
    s.albedo = mix(vec3(0.20, 0.18, 0.16), vec3(0.30, 0.27, 0.24), n2.r) * (0.8 + 0.4 * weave);
    s.rough = 0.92;
    s.N = bumpNormal(P, N, weave + n3.r * 0.2 + w.x * 0.0, 0.002);
    s.ao = 0.85 + 0.15 * n2.g;
    markTextured();
  } else if (mat == 77) {
    // The footbridge's deck: anti-slip steel plate with a raised lozenge pattern, worn bright down the middle.
    vec2 d = fract(vec2(uv.x + uv.y, uv.x - uv.y) * 9.0) - 0.5;
    float stud = smoothstep(0.32, 0.2, abs(d.x) * 2.4 + abs(d.y) * 0.8);
    float worn = smoothstep(0.6, 0.1, abs(uv.y - 0.85)) * (0.5 + 0.5 * n2.r);
    s.albedo = mix(vec3(0.16, 0.17, 0.18), vec3(0.4, 0.41, 0.42), worn * stud + 0.2 * worn);
    gMetal = 0.9;
    s.rough = mix(0.6, 0.28, worn * stud);
    s.N = bumpNormal(P, N, stud + n3.r * 0.1, 0.004);
    s.ao = 0.8 + 0.2 * stud;
    markTextured();
  } else if (mat >= 78 && mat <= 80 || mat == 82) {
    // Enamel paint on steel and moulded plastic: play equipment, bins, the mailbox, signs. Chipped at the edges.
    vec3 hue = mat == 78 ? vec3(0.42, 0.035, 0.025) : mat == 79 ? vec3(0.03, 0.11, 0.36) : mat == 80 ? vec3(0.50, 0.36, 0.03) : vec3(0.52, 0.52, 0.5);
    float chip = smoothstep(0.72, 0.8, n3.r * 0.6 + n2.b * 0.5) * (1.0 - indoors);   // (what is kept indoors does not chip)
    if (mat == 82) {
      // Shop fittings: clean powder-coated white steel. Only its sheen varies a little; scuffs low down, at the kick plates.
      float scuff = smoothstep(0.3, 0.05, q.y) * smoothstep(0.55, 0.8, n3.r);
      s.albedo = vec3(0.56, 0.56, 0.55) * (0.98 + 0.04 * n2.r) * (1.0 - 0.3 * scuff);
      s.rough = 0.34 + 0.1 * n2.g + 0.2 * scuff;
      s.N = bumpNormal(P, N, n3.g, 0.0004);
      s.ao = 1.0;
      markTextured();
      return;
    }
    float sun = smoothstep(0.3, 0.8, n1.r);
    s.albedo = mix(mix(hue, hue * 1.25 + 0.04, sun * 0.4), vec3(0.2, 0.16, 0.13), chip) * (0.9 + 0.2 * n3.g);
    gMetal = chip * 0.8;
    s.rough = mix(0.28 + 0.2 * n2.g, 0.7, chip);
    s.N = bumpNormal(P, N, -chip * 0.6 + n3.g * 0.1, 0.002);
    s.ao = 1.0 - 0.2 * chip;
    markTextured();
  } else if (mat == 81) {
    // A lamp's lens or shade.
    s.albedo = vec3(0.5, 0.45, 0.38);
    emission = vec3(1.0, 0.86, 0.66) * 7.0 * (0.9 + 0.1 * n3.r);
    markEmissive();
  } else if (mat == 84) {
    // The canopy's fascia: opal acrylic over tubes, bright but not blinding.
    s.albedo = vec3(0.45);
    s.rough = 0.3;
    emission = vec3(0.92, 0.97, 1.0) * 1.5 * (0.92 + 0.08 * sin(uv.x * 60.0));
    markEmissive();
  } else if (mat == 85) {
    // Painted render on a block of flats: a faint floor grid of movement joints, a darker spandrel band at each slab,
    // rain streaks under the copings and sills, hairline cracks, dirt at the foot.
    float storey = fract(q.y / 3.0);
    float band = smoothstep(0.93, 0.95, storey) + smoothstep(0.05, 0.03, storey);
    float joint = 1.0 - smoothstep(0.0, 0.015, abs(fract((abs(N.z) > 0.5 ? q.x : q.z) / 2.48 + 0.5) - 0.5) * 2.48);
    float streak = smoothstep(0.5, 0.85, texture(uNoise, vec2((abs(N.z) > 0.5 ? q.x : q.z) * 0.9, q.y * 0.045)).r);
    float crack = smoothstep(0.035, 0.012, texture(uNoise, P.xy * 0.21 + P.z * 0.17).a) * 0.22;
    s.albedo = mix(vec3(0.30, 0.285, 0.26), vec3(0.37, 0.355, 0.33), n1.r) * (0.9 + 0.2 * n3.g);
    s.albedo = mix(s.albedo, vec3(0.20, 0.195, 0.19), band * 0.7);
    s.albedo *= 1.0 - 0.22 * streak - 0.35 * joint - 0.4 * crack;
    s.albedo = mix(s.albedo, vec3(0.07, 0.065, 0.045), smoothstep(0.8, 0.05, q.y) * (0.4 + 0.5 * n2.g));
    float h = n3.g * 0.35 + n2.r * 0.2 - joint - crack + band * 0.3;
    s.rough = 0.78 + 0.15 * n2.g - 0.1 * streak;
    s.N = bumpNormal(P, N, h, 0.004);
    s.ao = 1.0 - 0.4 * max(joint, crack);
    markTextured();
  } else if (mat == 86) {
    // The room behind a window: interior mapping (interiorRoom above), seen through the pane drawn afterwards.
    float ga;
    emission = interiorRoom(q, N, V, uv, ga);
    s.albedo = vec3(ga);
    s.rough = 0.9;
    s.N = N;
    s.ao = 1.0;
    gSky = 0.0;
    gSpecOcc = 0.0;
    markTextured();
  } else if (mat == 87) {
    // A small plate on a wall (a name, a number): brushed metal with a row of dark marks where the letters are.
    float brush = texture(uNoise, vec2(uv.x * 0.6, uv.y * 30.0)).b;
    float marks = step(abs(uv.y - floor(uv.y / 0.5) * 0.5 - 0.16), 0.04) * step(0.35, texture(uNoise, vec2(uv.x * 9.0, 0.3)).r);
    s.albedo = mix(vec3(0.55, 0.54, 0.5) * (0.85 + 0.3 * brush), vec3(0.03), marks * 0.9);
    gMetal = 1.0 - marks;
    s.rough = 0.35 + 0.2 * brush;
    s.N = bumpNormal(P, N, brush * 0.3 - marks, 0.001);
    markTextured();
  } else if (mat == 88) {
    // An interior wall or ceiling: cream emulsion on plaster, a roller's faint stipple, a grey skirting board at the floor.
    float skirting = step(q.y, 0.24) * step(0.5, abs(N.y) < 0.5 ? 1.0 : 0.0);
    s.albedo = mix(vec3(0.52, 0.50, 0.45) * (0.98 + 0.04 * n2.r), vec3(0.2, 0.2, 0.21), skirting);
    s.rough = mix(0.82 + 0.08 * n3.g, 0.4, skirting);
    s.N = bumpNormal(P, N, n3.b + skirting * 2.0, 0.0006);
    s.ao = 1.0 - 0.25 * smoothstep(0.3, 0.24, q.y) * (1.0 - skirting);
    markTextured();
  } else if (mat == 89) {
    // A framed picture: an abstract landscape in a few flat washes (hills, a low sun), on textured paper.
    vec2 a = uv / vec2(1.24, 0.68);
    float hills = 0.35 + 0.12 * sin(a.x * 5.0 + 1.0) + 0.06 * sin(a.x * 13.0);
    float far = 0.5 + 0.08 * sin(a.x * 3.0 + 2.5);
    vec3 art = mix(vec3(0.50, 0.36, 0.22), vec3(0.20, 0.30, 0.38), smoothstep(0.3, 0.95, a.y));
    art = mix(art, vec3(0.62, 0.30, 0.14), 1.0 - smoothstep(0.07, 0.075, length((a - vec2(0.7, 0.66)) * vec2(1.8, 1.0))));
    art = mix(art, vec3(0.16, 0.22, 0.24), step(a.y, far));
    art = mix(art, vec3(0.07, 0.10, 0.09), step(a.y, hills));
    s.albedo = art * (0.9 + 0.2 * n3.b);
    s.rough = 0.6 + 0.2 * n3.g;
    s.N = bumpNormal(P, N, n3.b, 0.0006);
    s.ao = 1.0;
    markTextured();
  } else if (mat == 90) {
    // A manhole cover: grey cast iron, nearly black. A frame ring round the lid, then the lid's own rim, then the
    // pattern cast in relief: concentric rings crossed by spokes, the fields between them filled with a grid of
    // anti-slip studs. Traffic has polished the high points to a dull steel sheen; the hollows hold road dirt and a
    // bloom of rust. (The lids' centres in the street: island2.ts.)
    vec2 c1 = q.xz - vec2(-12.0, 6.8), c2 = q.xz - vec2(7.0, 5.2);
    vec2 c = dot(c1, c1) < dot(c2, c2) ? c1 : c2;
    float r = length(c);
    r = min(r, 0.4);   // (the lid is a disc in the mesh: island2.ts)
    float ang = atan(c.y, c.x);
    float frame = smoothstep(0.372, 0.378, r);                                   // the frame, set in the road
    float gap = smoothstep(0.004, 0.0, abs(r - 0.372));                          // the joint between frame and lid
    float rim = smoothstep(0.012, 0.004, abs(r - 0.35));
    float rings = smoothstep(0.009, 0.003, abs(fract(r / 0.085) - 0.5) * 0.085) * step(r, 0.33);
    float spokes = smoothstep(0.012, 0.004, abs(fract(ang / TAU * 12.0) - 0.5) / 12.0 * TAU * r) * step(0.09, r) * step(r, 0.33);
    vec2 g = fract(c * 26.0) - 0.5;
    float stud = smoothstep(0.32, 0.18, length(g)) * step(r, 0.33) * (1.0 - max(rings, spokes));
    float boss = smoothstep(0.06, 0.05, r);                                      // the centre boss
    float h = max(max(rim, max(rings, spokes)), max(stud * 0.7, boss)) * (1.0 - frame) + frame * 0.8;
    h *= 1.0 - gap;
    float wear = smoothstep(0.5, 0.9, h) * (0.6 + 0.4 * n2.r);
    float rust = smoothstep(0.55, 0.8, n2.g + n3.r * 0.3) * (1.0 - h);
    vec3 iron = vec3(0.028, 0.028, 0.03) * (0.8 + 0.4 * n3.r);
    s.albedo = mix(iron, vec3(0.085, 0.085, 0.09), wear * 0.8);
    s.albedo = mix(s.albedo, vec3(0.05, 0.026, 0.014), rust * 0.35);
    s.albedo = mix(s.albedo, vec3(0.012), gap);
    gMetal = wear * 0.85;
    s.rough = mix(mix(0.85, 0.5, h), 0.32, wear);
    s.N = bumpNormal(P, N, h, 0.006);
    s.ao = (0.55 + 0.45 * h) * (1.0 - 0.7 * gap);
    markTextured();
  } else if (mat == 91) {
    // A playground's safety surface: rubber crumb, a muted green with paler worn patches under the swings.
    float crumb = n3.b * 0.6 + n3.r * 0.4;
    float worn = smoothstep(0.55, 0.8, n1.g);
    // Poured in two colours: green, with a rust-red field round each piece of equipment; seams between the pours.
    float field = step(length(q.xz - vec2(-10.0, 15.2)), 2.6) + step(length(q.xz - vec2(-2.5, 17.0)), 2.4) + step(length(q.xz - vec2(-6.2, 18.8)), 2.0);
    vec3 base = mix(vec3(0.05, 0.085, 0.055), vec3(0.16, 0.06, 0.04), min(field, 1.0));
    vec2 pour = abs(fract(q.xz / 2.4) - 0.5);
    float seam = smoothstep(0.012, 0.0, min(pour.x, pour.y));
    // A pale border band poured round the edge, inside the timber edging (island2.ts PARK).
    vec2 e = abs(q.xz - vec2(-6.6, 16.7)) - vec2(7.2, 4.1);   // (island2.ts PARK)
    float border = smoothstep(-0.42, -0.4, max(e.x, e.y)) * (1.0 - smoothstep(-0.12, -0.1, max(e.x, e.y)));
    base = mix(base, vec3(0.30, 0.27, 0.18), border);
    vec4 fineCrumb = texture(uNoise, q.xz * 13.0);
    crumb = crumb * 0.6 + fineCrumb.b * 0.4;
    s.albedo = mix(base, base * 1.5 + 0.02, worn * 0.5) * (0.7 + 0.6 * crumb) * (1.0 - 0.5 * seam);
    s.rough = 0.9;
    s.N = bumpNormal(P, N, crumb, 0.004);
    s.ao = 0.8 + 0.2 * crumb;
    markTextured();
  } else if (mat >= 92 && mat <= 99) {
    interiorMaterial(mat, P, q, N, uv, n1, n2, n3, s, emission);
  } else if (mat >= 100) {
    roomMaterial(mat, P, q, N, V, uv, vao, s, emission);
  } else {
    // A convex mirror: polished steel.
    s.albedo = vec3(0.6, 0.61, 0.62);
    gMetal = 1.0;
    s.rough = 0.05 + 0.04 * n3.r;
    s.N = bumpNormal(P, N, n2.r, 0.0005);
    markTextured();
  }
}

// A cloth's colour by its variant (apartments.ts tags them): the warm flat's linen, sofa, cushions, rug, duvet; the
// cool flat's navy, greys, blue-grey curtains, black mesh.
vec3 clothColour(float v) {
  if (v < 0.5) return vec3(0.6, 0.6, 0.58);
  if (v < 1.5) return vec3(0.46, 0.39, 0.29);    // linen curtains
  if (v < 2.5) return vec3(0.10, 0.17, 0.11);    // the sofa, bottle green
  if (v < 3.5) return vec3(0.46, 0.30, 0.06);    // mustard
  if (v < 4.5) return vec3(0.38, 0.12, 0.06);    // terracotta
  if (v < 5.5) return vec3(0.42, 0.36, 0.28);    // a rug (striped below)
  if (v < 6.5) return vec3(0.42, 0.45, 0.48);    // a duvet cover, pale grey-blue
  if (v < 7.5) return vec3(0.25, 0.25, 0.26);    // slippers
  if (v < 8.5) return vec3(0.035, 0.055, 0.13);  // navy
  if (v < 9.5) return vec3(0.68, 0.68, 0.66);    // white
  if (v < 10.5) return vec3(0.2, 0.2, 0.21);     // grey
  if (v < 11.5) return vec3(0.06, 0.06, 0.065);  // charcoal
  if (v < 12.5) return vec3(0.17, 0.23, 0.29);   // blue-grey
  return vec3(0.03, 0.03, 0.035);                // black mesh
}

// The interiors' materials (ids 92..99, apartments.ts M): floorboards, wallpaper, tiles, stainless steel, cloth (two
// ids: the second has the lace and the frosted panel), screens, card and paper. The two flats differ by `cool` (flat
// 203 is on the first floor): oak and cream paper, or grey-washed ash and white.
void interiorMaterial(int mat, vec3 P, vec3 q, vec3 N, vec2 uv, vec4 n1, vec4 n2, vec4 n3, inout Surface s, inout vec3 emission) {
  float cool = step(3.0, q.y);
  float variant = uv.y > 20.0 ? floor(uv.y / 100.0) : -1.0;
  vec2 tuv = variant >= 0.0 ? vec2(uv.x, uv.y - variant * 100.0 - 50.0) : uv;
  if (mat == 92) {
    // Flooring: boards 15 cm wide in staggered lengths, the grain along them, a satin lacquer, scuffed paths.
    float board = floor(q.z / 0.15), fz = fract(q.z / 0.15);
    float off = hash11(board * 1.37) * 1.8, seg = floor((q.x + off) / 1.8), fx = fract((q.x + off) / 1.8);
    vec4 gr = texture(uNoise, vec2(q.x * 0.35 + seg * 0.31, q.z * 3.3 + board * 0.17));
    vec4 fine = texture(uNoise, vec2(q.x * 1.9, q.z * 17.0 + board * 0.5));
    float seam = (1.0 - smoothstep(0.0, 0.035, min(fz, 1.0 - fz))) + (1.0 - smoothstep(0.0, 0.004, min(fx, 1.0 - fx)));
    vec3 wood = mix(mix(vec3(0.24, 0.13, 0.065), vec3(0.42, 0.27, 0.15), gr.r), mix(vec3(0.30, 0.28, 0.25), vec3(0.47, 0.45, 0.41), gr.r), cool);
    wood *= 0.85 + 0.25 * hash12(vec2(board, seg)) + 0.12 * (fine.g - 0.5);
    float scuff = smoothstep(0.55, 0.8, n2.r) * 0.5;
    s.albedo = wood * (1.0 - 0.45 * min(seam, 1.0));
    s.rough = mix(0.28, 0.5, scuff) + 0.1 * fine.b;
    s.f0 = 0.045;
    s.N = bumpNormal(P, N, gr.r * 0.3 + fine.g * 0.2 - seam, 0.0012);
    s.ao = 1.0 - 0.3 * min(seam, 1.0);
  } else if (mat == 93) {
    // Vinyl wallpaper with a fine embossed texture (what Japanese flats are papered with), on walls and ceilings.
    vec4 e1 = texture(uNoise, P.xy * 3.1 + P.z * 2.3), e2 = texture(uNoise, P.zy * 6.7 + P.x * 4.9);
    float emboss = e1.b * 0.6 + e2.r * 0.4;
    s.albedo = mix(vec3(0.62, 0.575, 0.50), vec3(0.66, 0.67, 0.68), cool) * (0.95 + 0.08 * emboss);
    s.rough = 0.82 + 0.1 * e2.g;
    s.N = bumpNormal(P, N, emboss, 0.0009);
    s.ao = 1.0;
  } else if (mat == 94) {
    // Tiles: porcelain squares on the genkan's and the lobby's floor (terracotta, slate, a speckled grey), small white
    // glazed ones up the kitchen's splashback.
    bool floorTile = N.y > 0.5;
    float size = floorTile ? 0.3 : 0.1;
    vec2 tc = floorTile ? q.xz : vec2(abs(N.z) > 0.5 ? q.x : q.z, q.y);
    vec2 f = fract(tc / size);
    float grout = 1.0 - smoothstep(0.0, floorTile ? 0.02 : 0.05, min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)));
    float lobby = step(12.7, q.x);
    vec3 tile = floorTile ? mix(mix(vec3(0.24, 0.13, 0.08), vec3(0.10, 0.10, 0.11), cool), vec3(0.28, 0.28, 0.27) * (0.8 + 0.4 * step(0.7, n3.b)), lobby) : vec3(0.7, 0.7, 0.68);
    tile *= 0.9 + 0.2 * hash12(floor(tc / size));
    s.albedo = mix(tile, vec3(0.16, 0.15, 0.14), grout);
    s.rough = mix(floorTile ? 0.35 : 0.12, 0.85, grout);
    s.f0 = 0.05;
    s.N = bumpNormal(P, N, -grout, 0.002);
    s.ao = 1.0 - 0.3 * grout;
  } else if (mat == 95) {
    // Brushed stainless steel: the kitchen's top and sink.
    float brush = texture(uNoise, vec2(q.x * 0.4, q.z * 40.0)).b;
    s.albedo = vec3(0.6, 0.6, 0.59) * (0.9 + 0.15 * brush);
    gMetal = 0.65;   // (indoors there is little to mirror: a fully metallic top would read black)
    s.rough = 0.26 + 0.12 * brush;
    s.N = bumpNormal(P, N, brush, 0.0003);
    s.ao = 1.0;
  } else if (mat == 96 || mat == 97) {
    if (mat == 97 && variant < 0.0) {
      // The bathroom door's frosted panel: milky, smooth, a glow of the light behind it.
      s.albedo = vec3(0.62, 0.63, 0.62);
      s.rough = 0.25;
      s.N = N;
      emission = vec3(0.06, 0.065, 0.07);
      markTextured();
      return;
    }
    vec3 c = clothColour(variant);
    // A woven texture at thread scale; a rug's stripes, a duvet's check; lace is a sheer net (three pixels in four
    // let what is behind through).
    float weave = 0.5 + 0.5 * sin(tuv.x * 620.0) * sin(tuv.y * 620.0) * smoothstep(1.5, 0.4, fwidth(tuv.x) * 620.0);
    if (abs(variant - 5.0) < 0.5) c *= 0.75 + 0.35 * step(0.5, fract(tuv.x * 3.0)) + 0.2 * step(0.85, fract(tuv.x * 9.0));
    
    if (mat == 97 && abs(variant - 9.0) < 0.5) {
      s.translucency = 0.6;
    }
    s.albedo = c * (0.82 + 0.3 * weave) * (0.9 + 0.2 * n2.r);
    s.rough = 0.9;
    s.translucency = max(s.translucency, 0.2);
    s.N = bumpNormal(P, N, weave * 0.6 + n3.r * 0.4, 0.0012);
    s.ao = 0.85 + 0.15 * n2.g;
  } else if (mat == 98) {
    // A screen: a picture (a soft landscape, a desktop of windows on the monitors), lit from within; dark glass round it.
    vec2 c = fract(tuv * vec2(0.9, 1.6));
    vec3 pic = mix(vec3(0.2, 0.35, 0.6), vec3(0.85, 0.65, 0.4), smoothstep(0.35, 0.75, c.y));
    pic = mix(pic, vec3(0.1, 0.2, 0.12), step(c.y, 0.35 + 0.08 * sin(c.x * 9.0 + uEye.w * 0.1)));
    float win = step(0.15, c.x) * step(c.x, 0.6) * step(0.3, c.y) * step(c.y, 0.8);
    pic = mix(pic, vec3(0.85, 0.87, 0.9), win * cool);
    float lines = 0.92 + 0.08 * sin(gl_FragCoord.y * 1.5);
    s.albedo = vec3(0.01);
    s.rough = 0.08;
    s.f0 = 0.05;
    s.N = N;
    emission = pic * lines * (0.9 + 0.2 * sin(uEye.w * 0.7 + q.x));
    markEmissive();
    return;
  } else {
    // Card and paper: cardboard (kraft, a strip of tape), book spines in six colours, white paper with lines of print.
    vec3 c;
    if (variant < 0.5) {
      float tape = step(abs(fract(tuv.x * 0.5 + 0.25) - 0.5), 0.05);
      c = mix(vec3(0.40, 0.28, 0.15), vec3(0.55, 0.47, 0.32), tape) * (0.85 + 0.25 * n3.g);
      s.rough = 0.85;
    } else if (variant < 6.5) {
      vec3 spines[6] = vec3[6](vec3(0.45, 0.07, 0.05), vec3(0.06, 0.12, 0.3), vec3(0.55, 0.5, 0.42), vec3(0.08, 0.2, 0.12), vec3(0.06, 0.06, 0.06), vec3(0.5, 0.35, 0.08));
      c = spines[int(variant) - 1] * (0.85 + 0.25 * n3.r);
      c = mix(c, vec3(0.75, 0.7, 0.55), step(abs(fract(tuv.y * 3.0) - 0.5), 0.04) * 0.6);   // a band of gold print
      s.rough = 0.6;
    } else {
      float print = step(0.5, fract(tuv.y * 40.0)) * step(0.3, texture(uNoise, vec2(tuv.x * 8.0, floor(tuv.y * 40.0) * 0.13)).r);
      c = vec3(0.7, 0.69, 0.66) * (1.0 - 0.6 * print);
      s.rough = 0.8;
    }
    s.albedo = c;
    s.N = bumpNormal(P, N, n3.r, 0.0008);
    s.ao = 1.0;
  }
  markTextured();
}

void island2Material(int mat, vec3 P, vec3 N, vec3 V, vec2 uv, inout Surface s, inout vec3 emission) {
  island2MaterialBody(mat, P, N, V, uv, s, emission);
  // Inside the rooms: the day comes in through the windows (lights.ts `window`, common.glsl localLights(): a soft
  // light with a direction and shadows). What is added here is only what that light does next: it goes on bouncing
  // between the walls, the ceiling and the floor, and reaches everything a little, from everywhere.
  // (The farmhouse and the mill, 11 and 13, have no glass: their day is this glow alone, as much as it was.)
  int zone = aptZone(P);
  if (zone > 0) emission += s.albedo * (1.0 - 0.5 * gMetal) * s.ao * (uSunColor.rgb * 0.005 + uAmbient.rgb * 0.075) * (zone == 11 || zone == 13 ? 4.8 : 1.0);
}
