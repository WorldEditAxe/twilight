#version 460 core
// Materials by number (mesh.ts MAT): wood with grain along u, floor boards, plaster, shoji paper behind its lattice
// (glowing from inside at night), roof tiles in courses, vermilion and black lacquer, granite, bark with moss; and from
// 20 on the hamlet's and the room's: thatch, earthen walls, tatami, a paddy's standing water, tilled soil, bamboo,
// embers, lantern paper, straw, cloth, iron, a painted scroll, flagstones, dry-stone walling, leaves and fruit.
// Several of them take a variant from the hundreds of uv.y (cloth colours, the inside face of shoji paper...).
// PROPS_CLASS (renderer.ts): 0 every material; 1 only those below 40, 2 only 40..59, 3 only 60..99 (the same code,
// specialised: the renderer draws each class of triangles with its own program, which keeps fewer registers busy).
#ifndef PROPS_CLASS
#define PROPS_CLASS 0
#endif
#ifdef EARLY_Z
// The main view's colour pass after the depth pre-pass (renderer.ts): only the nearest surface of each pixel can pass
// the depth test, and with the test made before shading nothing hidden is shaded at all. (The few discards below
// cannot leave holes: what the pre-pass drew is drawn here at the same depth.)
layout(early_fragment_tests) in;
#endif
#include "common.glsl"
#include "materials-decor.glsl"
#include "materials-island2.glsl"
#include "materials-interiors.glsl"

in vec3 vWorld;
in vec3 vRest;     // the position in the mesh before whatever turns it (the mill's wheel and stones)
in vec3 vNormal;
in vec2 vUv;
in vec2 vMaterial;
out vec4 fragColor;

float lattice(vec2 uv, vec2 cell, float bar) {
  vec2 g = abs(fract(uv / cell + 0.5) - 0.5) * cell;
  return 1.0 - smoothstep(bar, bar + 0.006, min(g.x, g.y));
}

// A paddy's standing water, a hand deep over mud: at a steep angle one looks through it, at a shallow one it is a
// mirror of the sky (which here is black space, the dome's thin air near the horizon, the planet and the sun).
vec3 paddyWater(vec3 P, vec3 V, float shadow) {
  float t = uEye.w;
  vec4 n1 = texture(uNoise, P.xz * 0.19 + t * vec2(0.011, 0.006));
  vec4 n2 = texture(uNoise, P.xz * 0.71 - t * vec2(0.013, 0.017));
  vec2 rip = (n1.rg + n2.rg - 1.0) * 0.035 * (0.35 + uWind.z);
  vec3 N = normalize(vec3(rip.x, 1.0, rip.y));
  float F = 0.02 + 0.98 * pow(1.0 - saturate(dot(N, V)), 5.0);
  vec3 R = reflect(-V, N);
  R.y = abs(R.y);
  // The mirror image comes from the environment map every surface reflects (the planet and its rings are in it),
  // slightly blurred by the ripples; the sun's glint is the same GGX lobe as on the lake.
  float ripple = 0.10 + 0.10 * uWind.z;
  vec3 sky = envLookup(R, ripple * uIbl.x);
  vec3 Fs;
  vec3 glint = uSunColor.rgb * shadow * specularLight(N, V, uSunDir.xyz, ripple * ripple + SUN_SPREAD, vec3(0.02), Fs);
  // The bed: wet mud, darker where the water is deep in the furrows, lit through the water.
  Surface mud;
  mud.albedo = mix(vec3(0.050, 0.040, 0.026), vec3(0.115, 0.090, 0.058), n2.b) * (0.7 + 0.5 * n1.a);
  mud.N = normalize(vec3(rip.x * 2.0, 1.0, rip.y * 2.0));
  mud.rough = 0.9; mud.ao = 1.0; mud.translucency = 0.0; mud.f0 = 0.0;
  vec3 below = shade(mud, P, V, shadow) * vec3(0.80, 0.88, 0.78);
  return mix(below, sky, F) + glint;
}

void main() {
  vec3 P = vWorld;
  clipMirror(P);
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uEye.xyz - P);
  if (dot(N, V) < 0.0 && (vMaterial.x < 8.5 || vMaterial.x > 19.5)) N = -N;   // thin panels are seen from both sides
  float variant = floor(vUv.y / 100.0 + 0.001);   // (materials from 20 on)
  int mat = int(vMaterial.x + 0.5);
  vec2 uv = vUv;
  float night = uPlanetColor.w;

  Surface s;
  s.N = N;
  s.ao = vMaterial.y;
  s.translucency = 0.0;
  s.f0 = 0.04;
  s.rough = 0.7;
  vec3 emission = vec3(0.0);
#if PROPS_CLASS < 2
  vec4 grain = texture(uNoise, uv * vec2(0.11, 1.9));
  vec4 fine = texture(uNoise, uv * vec2(0.9, 7.0));

  if (mat == 0) {                 // aged cedar
    s.albedo = mix(vec3(0.105, 0.068, 0.043), vec3(0.24, 0.16, 0.10), grain.r) * (0.75 + 0.5 * fine.g);
    // Weathered wood: the soft early wood has worn into grooves (rough, shaded), the hard late wood stands as
    // ridges that hands and rain have burnished.
    s.N = bumpNormal(P, N, fine.g, 0.0015);
    s.rough = mix(0.88, 0.55, smoothstep(0.35, 0.7, fine.g));
    s.ao *= 0.8 + 0.2 * smoothstep(0.2, 0.5, fine.g);
  } else if (mat == 1) {          // floor boards
    float board = floor(uv.y / 0.16);
    float seam = smoothstep(0.012, 0.0, abs(fract(uv.y / 0.16) - 0.5) * 0.16 - 0.072);
    s.albedo = mix(vec3(0.36, 0.25, 0.14), vec3(0.50, 0.37, 0.22), texture(uNoise, vec2(uv.x * 0.07 + board * 0.37, board * 0.13)).r);
    s.albedo *= (0.85 + 0.3 * fine.r) * (1.0 - 0.5 * seam);
    // Polished by generations of feet: glossy where people walk (the middle of the boards, the worn patches), duller
    // along the edges; the grain shows as a faint relief, the seams are open gaps.
    float wear = texture(uNoise, uv * vec2(0.21, 0.33) + 0.4).g;
    s.rough = mix(0.16, 0.34, smoothstep(0.3, 0.75, wear)) + 0.10 * (fine.r - 0.5);
    s.rough = mix(s.rough, 0.9, seam);
    s.N = bumpNormal(P, N, fine.r * 0.4 - seam, 0.0012);
    s.ao *= 1.0 - 0.5 * seam;
    s.f0 = 0.05;   // oiled, waxed wood
  } else if (mat == 2 || mat == 12) {   // plaster; 12 has the round window
    vec4 lime = texture(uNoise, uv * 2.3);
    s.albedo = vec3(0.60, 0.575, 0.52) * (0.9 + 0.14 * texture(uNoise, uv * 0.35).r);
    // Lime plaster: matte, the trowel's passes left as a faint relief, hairline dirt in its pores.
    s.N = bumpNormal(P, N, lime.r, 0.002);
    s.rough = 0.82 + 0.14 * lime.g;
    s.ao *= 0.9 + 0.1 * lime.b;
    if (mat == 12) {
      vec2 c = uv - vec2(1.115, 0.95);
      float r = length(c);
      if (r < 0.62) {
        float bars = max(lattice(c, vec2(0.21, 0.21), 0.012), smoothstep(0.58, 0.6, r));
        vec3 glow = vec3(1.0, 0.62, 0.26) * (0.03 + 4.0 * night);
        // (From the room, marked by its baked occlusion, the paper shows the day outside instead of the lamp inside.)
        if (vMaterial.y < 0.9) glow = vec3(0.60, 0.58, 0.51) * (dot(uAmbient.rgb, vec3(0.5)) * vec3(1.0, 0.97, 0.9) + uSunColor.rgb * 0.035 * uSunColor.w + uPlanetColor.rgb * 0.25);
        s.albedo = mix(vec3(0.86, 0.82, 0.72), vec3(0.10, 0.065, 0.04), bars);
        emission = glow * (1.0 - bars) * (0.75 + 0.25 * texture(uNoise, uv * 0.3).g);
      } else if (vMaterial.y < 0.9) s.albedo = vec3(0.47, 0.41, 0.31) * (0.92 + 0.12 * texture(uNoise, uv * 0.35).r);
    }
  } else if (mat == 3) {          // shoji: paper, a frame, kumiko bars
    float frame = 1.0 - smoothstep(0.035, 0.045, min(min(uv.x, uv.y), 5.0));
    frame = max(frame, lattice(uv + vec2(0.0, 0.02), vec2(0.283, 0.24), 0.008));
    frame = max(frame, step(uv.y, 0.34));   // the wooden skirt at the bottom
    vec3 paper = vec3(0.66, 0.635, 0.56) * (0.92 + 0.1 * fine.r);
    s.albedo = mix(paper, vec3(0.16, 0.105, 0.065), frame);
    s.rough = mix(0.95, 0.6, frame);
    s.translucency = 0.5 * (1.0 - frame);
    // A lamp inside: brightest low and in the middle of the room, flickering a little.
    float lamp = 0.65 + 0.35 * smoothstep(1.9, 0.3, uv.y);
    lamp *= 0.93 + 0.07 * sin(uEye.w * 9.0 + sin(uEye.w * 23.0));
    emission = vec3(1.0, 0.60, 0.25) * (0.02 + 4.0 * night) * lamp * (1.0 - frame);
  } else if (mat == 4) {          // roof tiles: the rolls and the stepped courses are in the mesh; here their colour
    float pitch = 0.3, course = 0.34;
    float x = fract(uv.x / pitch) - 0.5;
    float row = fract(uv.y / course);
    float ridge = cos(x * TAU);
    vec4 tn = texture(uNoise, P.xz * 0.83 + P.y * 0.6);
    float tone = texture(uNoise, vec2(floor(uv.x / pitch) * 0.17, floor(uv.y / course) * 0.29)).r;
    // Smoked grey clay with a dull silver sheen; every tile fired a little differently.
    s.albedo = mix(vec3(0.075, 0.085, 0.10), vec3(0.16, 0.175, 0.20), tone) * (0.8 + 0.35 * tn.r);
    s.albedo *= 0.62 + 0.38 * smoothstep(-0.9, 0.3, ridge);          // the valleys hold dirt and shade
    s.albedo *= 1.0 - 0.45 * smoothstep(0.88, 1.0, row);             // under the lip of the course above
    // Lichen on the rolls, moss in the valleys of the old roof.
    s.albedo = mix(s.albedo, vec3(0.24, 0.25, 0.20), smoothstep(0.68, 0.9, tn.g) * smoothstep(0.2, 0.9, ridge) * 0.45);
    float mossy = smoothstep(0.52, 0.78, texture(uNoise, P.xz * 0.083 + 0.31).g + tn.b * 0.18);
    s.albedo = mix(s.albedo, vec3(0.07, 0.115, 0.035) * (0.7 + 0.6 * tn.g), mossy * smoothstep(0.35, -0.8, ridge) * 0.75);
    s.N = normalize(N + (tn.rgb - 0.5) * 0.12);
    s.ao *= 0.72 + 0.28 * smoothstep(-1.0, 0.2, ridge);
    // Smoked tiles are burnished before firing: a ceramic, silvery sheen on the rolls, each tile a little different,
    // dulled by dust in the valleys and gone under lichen and moss.
    float growth = max(smoothstep(0.68, 0.9, tn.g) * smoothstep(0.2, 0.9, ridge) * 0.6, mossy * smoothstep(0.35, -0.8, ridge));
    s.rough = mix(0.44 + 0.16 * tone, 0.7, smoothstep(0.3, -0.9, ridge));
    s.rough = mix(s.rough + 0.12 * (tn.b - 0.5), 0.95, growth);
    s.f0 = 0.055;
    gSpecOcc = 0.7 + 0.3 * smoothstep(-1.0, 0.2, ridge);
  } else if (mat == 5) {          // vermilion lacquer, weathered
    s.albedo = mix(vec3(0.30, 0.028, 0.016), vec3(0.37, 0.042, 0.02), grain.r) * (0.92 + 0.16 * fine.g);
    s.albedo *= 0.8 + 0.2 * smoothstep(0.3, 0.6, texture(uNoise, vec2(uv.x * 2.0, uv.y * 0.07)).r);   // rain streaks
    s.albedo = mix(s.albedo, vec3(0.30, 0.09, 0.06), smoothstep(0.72, 0.92, texture(uNoise, uv * vec2(0.3, 0.6)).g) * 0.4);
    // Urushi lacquer: a hard clear film over the pigment, as glossy as glass where it is sound. It mirrors the sky
    // and the planet; rain streaks and the chalked, sun-worn patches scatter more.
    float chalk = smoothstep(0.72, 0.92, texture(uNoise, uv * vec2(0.3, 0.6)).g);
    float streak = smoothstep(0.6, 0.3, texture(uNoise, vec2(uv.x * 2.0, uv.y * 0.07)).r);
    s.rough = 0.10 + 0.12 * streak + 0.35 * chalk + 0.05 * fine.b;
    s.f0 = 0.055;
    s.N = bumpNormal(P, N, fine.g + grain.r, 0.0006);   // the brush's strokes, barely
    // Algae where the pillars stand in the lake.
    float algae = smoothstep(0.5, -0.1, P.y);
    s.albedo = mix(s.albedo, vec3(0.07, 0.10, 0.05), algae * 0.8);
    s.rough = mix(s.rough, 0.55, algae);
  } else if (mat == 6) {          // black lacquer
    s.albedo = vec3(0.022, 0.022, 0.026) * (0.8 + 0.5 * fine.r);
    // Black lacquer: almost nothing but its reflection; dust and fine scratches break the mirror up a little.
    s.rough = 0.09 + 0.14 * smoothstep(0.4, 0.8, grain.g) + 0.05 * fine.b;
    s.f0 = 0.055;
    float algae = smoothstep(0.35, -0.1, P.y);
    s.albedo = mix(s.albedo, vec3(0.05, 0.08, 0.04), algae * 0.8);
    s.rough = mix(s.rough, 0.55, algae);
  } else if (mat == 7) {          // granite, weathered: lichen, rain streaks, dirt and moss where water stands
    // Stone has no uv of its own (carved and turned things alike): everything is painted by position, the fine
    // grain from three sides so that it does not smear down a vertical face.
    // (By the place it was carved in, not the place it is at: a millstone turns, and its grain with it.)
    vec3 Q = vRest;
    float outdoors = aptZone(P) == 13 ? 0.0 : 1.0;   // (in the mill no rain, no lichen, no moss)
    vec3 w = abs(N) * abs(N);
    w /= w.x + w.y + w.z;
    vec4 g = texture(uNoise, Q.xz * 1.7 + Q.y * 0.9);
    vec4 fineG = texture(uNoise, Q.zy * 6.1 + 0.3) * w.x + texture(uNoise, Q.xz * 6.1) * w.y + texture(uNoise, Q.xy * 6.1 + 0.7) * w.z;
    vec4 pit = texture(uNoise, Q.zy * 23.0) * w.x + texture(uNoise, Q.xz * 23.0 + 0.5) * w.y + texture(uNoise, Q.xy * 23.0 + 0.2) * w.z;
    float cavity = 1.0 - vMaterial.y;                                   // baked: the hollows of a carving, the foot of a post
    // The rock itself: grey granite, its feldspar a little warm, darker mica flecks, each block its own tone.
    s.albedo = mix(vec3(0.14, 0.14, 0.135), vec3(0.33, 0.32, 0.30), g.r * 0.55 + fineG.g * 0.45) * (0.82 + 0.36 * g.b);
    s.albedo = mix(s.albedo, vec3(0.07, 0.07, 0.075), smoothstep(0.74, 0.86, pit.r) * 0.35);
    // (Indoors, under the mill's flour, the stone is the quarry's even grey: speckled, not banded by weather.)
    if (outdoors < 0.5) s.albedo = mix(vec3(0.225, 0.225, 0.215) * (0.78 + 0.3 * pit.g + 0.2 * fineG.g), s.albedo, 0.3);
    // Rain has run down the upright faces for years: dark streaks under every ledge, pale ones where it washes.
    float streak = texture(uNoise, vec2(Q.x * 2.3 + Q.z * 1.9, Q.y * 0.13)).g;
    float upright = 1.0 - smoothstep(0.3, 0.8, abs(N.y));
    s.albedo *= 1.0 - 0.38 * upright * smoothstep(0.45, 0.8, streak) * outdoors;
    // Dirt gathers in the hollows; lichen (pale grey-green crusts, a few ochre ones) on what faces the sky and the light.
    s.albedo = mix(s.albedo, vec3(0.045, 0.038, 0.03), smoothstep(0.12, 0.7, cavity) * 0.75);
    float crust = smoothstep(0.62, 0.7, fineG.a * 0.6 + g.g * 0.4 + N.y * 0.08) * (1.0 - smoothstep(0.2, 0.5, cavity)) * outdoors;
    vec3 lichen = mix(vec3(0.27, 0.30, 0.24), vec3(0.36, 0.27, 0.09), step(0.8, fineG.b));
    s.albedo = mix(s.albedo, lichen * (0.8 + 0.4 * pit.g), crust * 0.7);
    // Moss: thick on top where it stays damp, creeping into every crevice, thin on dry upright stone.
    float mossField = texture(uNoise, Q.xz * 0.6 + Q.y * 0.3).g;
    float moss = smoothstep(0.6, 0.84, mossField + N.y * 0.2 + cavity * 0.3 + (fineG.r - 0.5) * 0.2) * outdoors;
    vec3 mossColor = mix(vec3(0.022, 0.05, 0.012), vec3(0.075, 0.115, 0.03), fineG.b) * (0.7 + 0.6 * pit.b);
    s.albedo = mix(s.albedo, mossColor, moss * 0.9);
    // Relief: the coarse tooling and the pitted skin; moss is a soft cushion over both.
    float height = fineG.r * 0.7 + pit.g * 0.3;
    s.N = bumpNormal(P, normalize(N + (g.rgb - 0.5) * 0.12), mix(height, fineG.b * 1.5, moss), 0.0022);
    // Quartz and feldspar grains glint, the weathered skin between them does not; moss and lichen are matte. Near
    // the lake and in the spray the stone is wet: darker, and shining.
    s.rough = mix(0.88, 0.52, smoothstep(0.6, 0.85, pit.b)) + 0.08 * (fineG.g - 0.5);
    float wet = smoothstep(0.45 + 0.3 * g.r, 0.05, P.y) * (1.0 - moss * 0.7) * outdoors;
    s.albedo *= 1.0 - 0.45 * wet;
    s.rough = mix(mix(mix(s.rough, 0.94, crust), 0.97, moss), 0.18, wet);
    s.ao *= (0.78 + 0.22 * smoothstep(0.15, 0.5, pit.a)) * (1.0 - 0.3 * moss * (1.0 - fineG.b));
    gSpecOcc = 1.0 - 0.7 * smoothstep(0.1, 0.6, cavity);
  } else if (mat == 8) {          // paper lanterns and the stone lanterns' flame
    s.albedo = vec3(0.42, 0.36, 0.27);
    float flicker = 0.9 + 0.1 * sin(uEye.w * 11.0 + P.x * 3.0 + sin(uEye.w * 29.0 + P.z));
    emission = vec3(1.0, 0.55, 0.20) * (0.03 + 7.0 * night) * flicker;
    s.translucency = 0.15;
  } else if (mat == 9 || mat == 10) {   // bark; 10: roots
    // Cherry bark: smooth, dark reddish grey, with a satin sheen; ringed by pale lenticel bands (short raised dashes
    // across the trunk); here and there a strip peels and curls, a knot swirls the grain; old wood near the ground
    // cracks into plates, and moss settles in the cracks. Nothing here repeats with a fixed period.
    vec2 bu = vec2(uv.x * 1.3, uv.y);                              // about metres both ways
    vec4 w0 = texture(uNoise, bu * 0.31);
    bu += (w0.rg - 0.5) * 0.25;                                    // the bark's own slow warp
    vec4 tone = texture(uNoise, bu * vec2(0.9, 0.6) + 0.2);
    vec3 bark = mix(vec3(0.11, 0.072, 0.062), vec3(0.25, 0.16, 0.13), tone.r);
    bark = mix(bark, vec3(0.17, 0.155, 0.15), smoothstep(0.5, 0.85, tone.g) * 0.7);          // grey bloom
    float fineGrain = texture(uNoise, bu * vec2(2.0, 23.0)).b;
    bark *= 0.85 + 0.3 * fineGrain;
    // Lenticels: dashes far longer across than tall, gathered into uneven bands.
    float bandGate = smoothstep(0.42, 0.62, texture(uNoise, vec2(bu.x * 0.13, bu.y * 2.9)).r);
    float dash = smoothstep(0.60, 0.72, texture(uNoise, vec2(bu.x * 1.9, bu.y * 31.0) + w0.gb).g);
    float lenticel = dash * bandGate * (1.0 - smoothstep(0.008, 0.04, fwidth(bu.y) * 31.0));   // (dashes thinner than a pixel would only glitter)
    bark = mix(bark, vec3(0.33, 0.235, 0.17) * (0.8 + 0.4 * fineGrain), lenticel * 0.85);
    // Peeling strips: a papery lip, lighter, and the darker fresh bark under it.
    float peelField = texture(uNoise, vec2(bu.x * 0.37, bu.y * 2.1) + 0.6).g;
    float lip = smoothstep(0.035, 0.0, abs(peelField - 0.71));
    float under = smoothstep(0.71, 0.76, peelField);
    bark = mix(bark, vec3(0.20, 0.085, 0.060), under * 0.75);
    bark = mix(bark, vec3(0.40, 0.31, 0.25), lip * 0.8);
    // Knots: rings of grain around a few spots.
    float knotField = texture(uNoise, bu * vec2(0.23, 0.19) + 0.83).r;
    float knot = smoothstep(0.78, 0.9, knotField);
    bark = mix(bark, bark * (0.45 + 0.55 * (0.5 + 0.5 * sin(knotField * 95.0))), knot);
    // Old wood, low on the trunk and on thick limbs: the smooth skin has long since split into ridges with furrows
    // between them that run up the trunk, wander, fork and close again (the level lines of a slow noise, stretched
    // upwards), broken across here and there into plates. Ridges weather grey and dry; furrows stay dark and damp.
    float old = mat == 9 ? smoothstep(9.5, 5.0, P.y) : 0.6;
    vec2 fu = vec2(bu.x * 1.15, bu.y * 0.16) + (w0.rg - 0.5) * 0.2;
    // (Read from a blurred level of the noise: the level lines of the sharp one crowd together like a fingerprint.)
    float f1 = abs(2.0 * textureLod(uNoise, fu, 2.5).r - 1.0), f2 = abs(2.0 * textureLod(uNoise, fu * 2.9 + 0.37, 2.0).g - 1.0);
    float cross1 = abs(2.0 * textureLod(uNoise, vec2(bu.x * 0.45, bu.y * 1.9) + 0.61, 2.5).r - 1.0);
    float furrow = max(max(1.0 - smoothstep(0.0, 0.12, f1), (1.0 - smoothstep(0.0, 0.09, f2)) * 0.6), (1.0 - smoothstep(0.0, 0.045, cross1)) * 0.5) * old;
    float plate = (smoothstep(0.0, 0.3, f1) * 0.7 + smoothstep(0.0, 0.25, f2) * 0.3) * old;      // 0 in a furrow .. 1 on a ridge's crown
    bark = mix(bark, vec3(0.19, 0.175, 0.16) * (0.75 + 0.5 * fineGrain), plate * 0.55 * smoothstep(0.3, 0.7, tone.g + 0.2));
    bark = mix(bark, vec3(0.06, 0.036, 0.028), furrow * 0.7);
    // The trunk's own furrows are in the mesh, and their depth comes with the vertex (vMaterial.y): dark, damp wood
    // down in them, weathered grey on the ridges' crowns. This is what reads when only the sky's dim light is left.
    float deep = 1.0 - smoothstep(0.35, 0.8, vMaterial.y);
    bark *= mix(1.0, 0.42, deep);
    bark = mix(bark, vec3(0.20, 0.185, 0.17) * (0.8 + 0.4 * fineGrain), (1.0 - deep) * smoothstep(0.85, 1.0, vMaterial.y) * 0.3);
    float crack = max(furrow, deep * 0.7);
    if (mat == 10) bark = mix(bark, vec3(0.20, 0.145, 0.10), 0.55);
    float mossAt = smoothstep(0.55, 0.85, texture(uNoise, bu * vec2(0.5, 0.21) + 0.4).g + N.y * 0.3 + crack * 0.3 + (mat == 9 ? smoothstep(10.0, 6.0, P.y) * 0.12 : 0.0));
    bark = mix(bark, vec3(0.030, 0.062, 0.015) * (0.7 + 0.6 * fineGrain), mossAt * 0.85);
    // Lichen: pale grey-green rosettes on the ridges of the old wood.
    float lichenAt = smoothstep(0.6, 0.72, texture(uNoise, bu * 0.43 + 0.15).r * 0.6 + tone.g * 0.4) * plate * (1.0 - mossAt);
    bark = mix(bark, vec3(0.22, 0.25, 0.20) * (0.8 + 0.4 * fineGrain), lichenAt * 0.45);
    s.albedo = bark;
    s.rough = mix(0.66, 0.95, max(max(max(crack, mossAt), lenticel), plate * 0.8));
    s.f0 = 0.045;
    // Relief: lenticels and lips stand out, furrows cut deep, the fibres of the ridges run upwards.
    // (The fibres are finer than a pixel from a few metres off: they fade out there instead of sparkling.)
    float near = 1.0 - smoothstep(0.004, 0.02, fwidth(bu.y) * 23.0 / 6.0);
    float relief = lenticel * 0.25 + lip * 0.4 - under * 0.15 - furrow * 1.6 + plate * 0.5 + (fineGrain - 0.5) * (0.2 + 0.3 * plate) * near + mossAt * 0.3;
    s.N = bumpNormal(P, N, relief, 0.008 * (1.0 - 0.75 * smoothstep(0.004, 0.03, fwidth(bu.y))));
    s.ao *= (1.0 - 0.5 * crack) * (1.0 - 0.3 * under);
    gSpecOcc = 1.0 - 0.8 * crack;
    // Under the crown little direct light arrives even where the shadow map says otherwise.
  } else if (mat == 11) {         // the chime's glass
    // Blown glass: nothing of its own but a faint sea-green tint. What is seen in it is the world behind, bent on
    // the way through (the environment map along the refracted ray), and on its surface the sky's mirror image
    // (shade(), with F0 0.04 and no diffuse part at all).
    s.albedo = vec3(0.0);
    s.rough = 0.06;
    s.f0 = 0.04;
    vec3 through = refract(-V, N, 1.0 / 1.5);
    float fresnel = 0.04 + 0.96 * pow(1.0 - saturate(dot(N, V)), 5.0);
    emission = envLookup(through, 0.12 * uIbl.x) * vec3(0.72, 0.90, 0.86) * (1.0 - fresnel);
  } else if (mat == 14) {         // paper strip
    s.albedo = vec3(0.85, 0.80, 0.70);
    s.translucency = 0.5;
  } else if (mat == 20) {         // thatch: weathered reed, laid in courses, its strands running down the slope (v)
    vec4 st = texture(uNoise, vec2(uv.x * 7.0, uv.y * 0.33));
    vec4 st2 = texture(uNoise, vec2(uv.x * 23.0, uv.y * 1.1) + 0.37);
    vec4 big = texture(uNoise, P.xz * 0.23 + P.y * vec2(0.17, 0.11));
    float layer = fract(uv.y / 0.42 + (st.g - 0.5) * 0.25);
    vec3 reed = mix(vec3(0.115, 0.095, 0.065), vec3(0.30, 0.255, 0.165), st.r * 0.6 + st2.g * 0.4);
    reed = mix(reed, vec3(0.21, 0.20, 0.18), smoothstep(0.35, 0.8, big.r) * 0.55);          // sun-bleached grey
    reed *= 0.72 + 0.28 * smoothstep(0.0, 0.25, layer);                                       // the shadow line of each course
    reed = mix(reed, vec3(0.045, 0.08, 0.025), smoothstep(0.66, 0.9, big.g + N.y * 0.12) * 0.3);   // moss on the old roof
    s.albedo = reed * (0.75 + 0.5 * st2.b);
    vec3 T = normalize(cross(N, vec3(0.0, 1.0, 0.0)) + vec3(1e-4, 0.0, 0.0));
    s.N = normalize(N + T * (st2.r - 0.5) * 0.7);
    s.ao *= 0.6 + 0.4 * st2.r;
    s.rough = 0.95;
    s.f0 = 0.03;
  } else if (mat == 21) {         // an earthen wall: sand and clay with chopped straw, trowelled smooth
    vec4 e = texture(uNoise, uv * 0.23 + 0.11);
    vec4 e2 = texture(uNoise, uv * 3.1);
    // (The house's walls: fine clay plaster, an even warm colour; only the trowel's long soft strokes show.)
    float trowel = texture(uNoise, uv * vec2(0.9, 0.16) + 0.3).r;
    s.albedo = vec3(0.44, 0.385, 0.285) * (0.97 + 0.06 * trowel) * (0.985 + 0.03 * e.r);
    if (variant > 0.5) s.albedo = mix(vec3(0.21, 0.155, 0.10), vec3(0.30, 0.235, 0.155), e.r) * (0.8 + 0.4 * e2.g) * (0.8 + 0.2 * smoothstep(0.3, 0.6, e.g));   // a farm's raw clay
    if (variant > 0.5) {
      s.albedo = mix(s.albedo, vec3(0.52, 0.46, 0.32), smoothstep(0.78, 0.86, e2.b) * 0.4);   // straw in the clay
      s.N = normalize(N + (e2.rgb - 0.5) * 0.08);
    } else s.N = bumpNormal(P, N, trowel, 0.0015);
    s.rough = 0.95;
  } else if (mat == 22) {         // tatami: rush woven across the mat (u is its length), aged from green to straw
    float du = fwidth(uv.x);
    float weave = sin(uv.x * 2200.0) * (1.0 - smoothstep(0.0004, 0.0016, du));
    float warp = smoothstep(0.004, 0.0, abs(fract(uv.y / 0.034) - 0.5) * 0.034 - 0.0135) * (1.0 - smoothstep(0.002, 0.008, fwidth(uv.y)));
    vec4 tn = texture(uNoise, uv * vec2(0.9, 3.3));
    vec3 rush = mix(vec3(0.335, 0.33, 0.185), vec3(0.435, 0.40, 0.235), texture(uNoise, uv * 0.17).r);
    s.albedo = rush * (0.9 + 0.12 * weave + 0.14 * (tn.b - 0.5)) * (1.0 - 0.22 * warp);
    s.N = normalize(N + (tn.rgb - 0.5) * 0.05);
    // Rush stems are smooth, waxy tubes: a soft sheen that the weave breaks up, dull where the binding threads dip.
    s.rough = 0.56 + 0.12 * weave + 0.2 * warp + 0.12 * (tn.g - 0.5);
    s.ao *= 1.0 - 0.25 * warp;
    s.f0 = 0.045;
  } else if (mat == 24) {         // tilled soil; from uv.y 100 on an old bank, grown over with grass and moss
    vec4 c0 = texture(uNoise, P.xz * 0.9 + P.y * 0.5);
    vec4 c1 = texture(uNoise, P.xz * 4.3 + P.y * 2.0);
    s.albedo = mix(vec3(0.060, 0.043, 0.030), vec3(0.150, 0.110, 0.075), c0.r) * (0.7 + 0.6 * c1.g);
    s.albedo *= 0.65 + 0.35 * smoothstep(0.1, 0.45, c1.a);                   // clods
    if (variant > 0.5) {
      float grown = smoothstep(0.25, 0.6, c0.g * 0.6 + N.y * 0.55 + c1.r * 0.15);
      vec3 turf = mix(vec3(0.025, 0.055, 0.012), vec3(0.070, 0.105, 0.026), c0.b) * (0.7 + 0.6 * c1.r);
      s.albedo = mix(s.albedo * 1.25, turf, grown * 0.85);
    }
    s.N = normalize(N + (c1.rgb - 0.5) * 0.45);
    s.ao *= 0.7 + 0.3 * c1.a;
    s.rough = 0.95;
  } else if (mat == 25) {         // bamboo, cut last winter: straw yellow going grey, a dark ring at every node
    float cane = texture(uNoise, vec2(uv.x * 0.05, uv.y * 3.0)).r;
    float node = smoothstep(0.010, 0.002, abs(fract(uv.x / 0.31 + 0.3) - 0.5) * 0.31);
    s.albedo = mix(vec3(0.27, 0.24, 0.115), vec3(0.40, 0.35, 0.185), cane) * (0.85 + 0.25 * fine.b);
    s.albedo = mix(s.albedo, vec3(0.24, 0.235, 0.20), smoothstep(0.55, 0.85, grain.g) * 0.5);
    s.albedo *= 1.0 - 0.55 * node;
    // A cane's skin is silica-hard and glossy; it dulls where it has greyed, and at the nodes' scars.
    s.rough = mix(0.24, 0.62, smoothstep(0.55, 0.85, grain.g)) + 0.3 * node + 0.06 * (fine.b - 0.5);
    s.ao *= 1.0 - 0.35 * node;
    s.f0 = 0.05;
  } else if (mat == 26) {         // embers: charcoal glowing through its ash, breathing
    vec4 h = texture(uNoise, P.xz * 2.7 + P.y * 1.9 + uEye.w * vec2(0.013, -0.009));
    float heat = smoothstep(0.25, 0.8, h.r * 0.7 + h.b * 0.5) * (0.8 + 0.2 * sin(uEye.w * 2.3 + h.g * 12.0));
    s.albedo = mix(vec3(0.02), vec3(0.20, 0.19, 0.18), smoothstep(0.5, 0.2, heat));
    emission = mix(vec3(0.22, 0.015, 0.0), vec3(1.7, 0.36, 0.035), heat * heat);
    s.rough = 1.0;
  } else if (mat == 27) {         // the paper of a lit floor lantern: it glows by day and by night
    s.albedo = vec3(0.50, 0.46, 0.37) * (0.92 + 0.1 * fine.r);
    float flicker = 0.92 + 0.08 * sin(uEye.w * 9.0 + P.x * 5.0 + sin(uEye.w * 23.0 + P.z * 3.0));
    float low = 0.55 + 0.45 * smoothstep(0.45, 0.0, abs(fract(uv.y) - 0.35));
    emission = vec3(1.0, 0.60, 0.26) * mix(1.5, 1.0, night) * flicker * low;
    s.translucency = 0.3;
    s.rough = 0.9;
  } else if (mat == 28) {         // rice straw: sheaves on the drying racks, rope, a broom
    vec4 st = texture(uNoise, vec2(uv.x * 0.6, uv.y * 19.0));
    s.albedo = mix(vec3(0.24, 0.185, 0.085), vec3(0.42, 0.345, 0.165), st.r) * (0.7 + 0.5 * st.b);
    s.N = normalize(N + cross(N, vec3(0.0, 1.0, 0.0)) * (st.g - 0.5) * 0.6);
    s.translucency = 0.2;
    s.rough = 0.8;
  } else if (mat == 29) {         // cloth: 0 indigo, 1 madder, 2 the black-brown border of a tatami, 3 moss green, 4 undyed hemp
    vec2 cu = vec2(uv.x, uv.y - variant * 100.0);
    vec3 dye = variant < 0.5 ? vec3(0.030, 0.045, 0.105) : variant < 1.5 ? vec3(0.23, 0.055, 0.035) : variant < 2.5 ? vec3(0.040, 0.034, 0.030)
             : variant < 3.5 ? vec3(0.085, 0.11, 0.045) : vec3(0.48, 0.44, 0.35);
    float thread = sin(cu.x * 1900.0) * sin(cu.y * 1900.0) * (1.0 - smoothstep(0.0005, 0.002, fwidth(cu.x) + fwidth(cu.y)));
    s.albedo = dye * (0.85 + 0.25 * texture(uNoise, cu * 0.8).r + 0.12 * thread);
    s.rough = 0.92;
    s.f0 = 0.03;
  } else if (mat == 30) {         // cast iron: the kettle, the hook, hinges and blades
    vec4 pit = texture(uNoise, uv * 9.0);
    s.albedo = vec3(0.17, 0.165, 0.16) * (0.7 + 0.6 * pit.r);   // a metal: this is its reflectance
    s.albedo = mix(s.albedo, vec3(0.20, 0.10, 0.055), smoothstep(0.62, 0.85, texture(uNoise, uv * 1.3).g) * 0.5);   // rust
    s.N = normalize(N + (pit.rgb - 0.5) * 0.25);
    // Seasoned cast iron: a metal under a skin of black oxide (hence the dark reflectance), satin where it is handled
    // and pitted from the sand mould elsewhere. Rust is not a metal any more: matte, and diffuse.
    float rust = smoothstep(0.62, 0.85, texture(uNoise, uv * 1.3).g);
    s.rough = mix(mix(0.34, 0.62, pit.g), 0.92, rust * 0.8);
    s.ao *= 0.85 + 0.15 * smoothstep(0.2, 0.5, pit.b);
    s.f0 = 0.04;
    gMetal = 1.0 - 0.8 * rust;
  } else if (mat == 31) {         // the hanging scroll (uv 0..1 over the whole scroll): silk mounting, paper, an ink landscape
    vec2 q = (uv - vec2(0.15, 0.13)) / vec2(0.70, 0.70);
    vec3 silk = mix(vec3(0.17, 0.145, 0.085), vec3(0.24, 0.205, 0.12), fine.r);
    silk = mix(silk, vec3(0.10, 0.12, 0.10), step(0.87, uv.y) + step(uv.y, 0.09));          // the bands above and below
    if (q.x > 0.0 && q.x < 1.0 && q.y > 0.0 && q.y < 1.0) {
      vec3 paper = vec3(0.56, 0.52, 0.42) * (0.94 + 0.08 * texture(uNoise, uv * 2.0).r);
      // Three ranges of hills in thinning ink, mist between them; a pine's trunk; a red seal.
      float far = 0.50 + 0.22 * texture(uNoise, vec2(q.x * 0.21 + 0.1, 0.3)).r + 0.05 * texture(uNoise, vec2(q.x * 1.3, 0.7)).g;
      float mid = 0.30 + 0.26 * texture(uNoise, vec2(q.x * 0.33 + 0.5, 0.6)).g + 0.04 * texture(uNoise, vec2(q.x * 2.1, 0.2)).r;
      float near = 0.10 + 0.22 * texture(uNoise, vec2(q.x * 0.45 + 0.8, 0.9)).r;
      float ink = 0.0;
      ink = max(ink, smoothstep(far + 0.004, far - 0.004, q.y) * 0.22 * smoothstep(far - 0.30, far, q.y));
      ink = max(ink, smoothstep(mid + 0.004, mid - 0.004, q.y) * 0.5 * smoothstep(mid - 0.22, mid, q.y));
      ink = max(ink, smoothstep(near + 0.004, near - 0.004, q.y) * 0.85 * smoothstep(near - 0.2, near + 0.02, q.y));
      ink *= 0.75 + 0.5 * texture(uNoise, q * vec2(3.0, 5.0)).b;
      float moon = smoothstep(0.062, 0.056, length((q - vec2(0.68, 0.84)) * vec2(1.0, 1.9)));
      paper = mix(paper, vec3(0.045, 0.045, 0.05), ink);
      paper = mix(paper, vec3(0.50, 0.16, 0.10), moon * 0.55 * (1.0 - ink));
      vec2 seal = abs(q - vec2(0.86, 0.07)) * vec2(1.0, 1.9);
      paper = mix(paper, vec3(0.42, 0.045, 0.03), step(max(seal.x, seal.y), 0.035) * (0.5 + 0.5 * step(0.4, texture(uNoise, q * 9.0).r)));
      s.albedo = paper;
    } else s.albedo = silk;
    s.rough = 0.85;
  } else if (mat == 32) {         // flagstones: worn granite, each stone its own grey (u carries the stone's number)
    vec4 g = texture(uNoise, P.xz * 2.3);
    vec4 g2 = texture(uNoise, P.xz * 0.37 + 0.2);
    float tone = hash11(floor(uv.x) + 0.5);
    s.albedo = mix(vec3(0.085, 0.082, 0.078), vec3(0.20, 0.19, 0.175), tone * 0.6 + g.r * 0.4) * (0.8 + 0.35 * g.b);
    s.albedo = mix(s.albedo, vec3(0.25, 0.20, 0.14), smoothstep(0.55, 0.9, g2.r) * 0.35);               // earth trodden in
    s.albedo = mix(s.albedo, vec3(0.045, 0.075, 0.022), smoothstep(0.7, 0.9, g2.g + (1.0 - vMaterial.y) * 0.5) * 0.6);   // moss at the joints
    s.N = normalize(N + (g.rgb - 0.5) * 0.22);
    // Worn smooth on top where feet pass, rough towards the joints; moss and trodden earth are matte.
    float mossed = smoothstep(0.7, 0.9, g2.g + (1.0 - vMaterial.y) * 0.5);
    s.rough = mix(mix(0.5, 0.82, smoothstep(0.3, 0.7, g.g)), 0.95, max(mossed, smoothstep(0.55, 0.9, g2.r) * 0.7));
    s.ao *= 0.85 + 0.15 * smoothstep(0.15, 0.45, g.a);
  } else if (mat == 33) {         // dry-stone walling (u along the wall, v up it): field stones fitted by hand, earth and moss in the joints
    // The stones are the cells of the noise's fourth channel, laid in rough courses (every course shifted, some
    // stones tall, some long). Each has a height: full across its face, falling away round its edge into the joint.
    vec2 q = uv * vec2(0.62, 0.9) + vec2(floor(uv.y / 0.26) * 0.13, 0.0);
    q += (texture(uNoise, uv * 0.11).rg - 0.5) * 0.05;
    vec4 cell = texture(uNoise, q);
    vec4 g = texture(uNoise, uv * 2.9), fineS = texture(uNoise, uv * 11.0 + 0.3);
    float face = smoothstep(0.02, 0.22, cell.a);                       // 0 in the joint .. 1 on the stone's face
    float joint = 1.0 - smoothstep(0.0, 0.05, cell.a);
    // Every stone its own rock: grey granite, a browner one, a dark basalt; weathered paler on its crown.
    float which = texture(uNoise, q * 0.5 + 0.3).r, other = texture(uNoise, q * 0.37 + 0.71).g;
    vec3 stone = mix(vec3(0.085, 0.085, 0.083), vec3(0.21, 0.20, 0.185), smoothstep(0.25, 0.75, which));
    stone = mix(stone, vec3(0.19, 0.145, 0.10), smoothstep(0.55, 0.7, other) * 0.7);
    stone *= (0.75 + 0.5 * g.b) * (0.86 + 0.28 * fineS.g);
    stone = mix(stone, vec3(0.24, 0.26, 0.21), smoothstep(0.66, 0.74, fineS.a * 0.5 + g.g * 0.5) * face * 0.55);   // lichen crusts
    s.albedo = mix(vec3(0.035, 0.028, 0.02), stone, smoothstep(0.0, 0.5, face));
    float mossy = smoothstep(0.5, 0.78, texture(uNoise, P.xz * 0.5 + P.y * 0.4).g + N.y * 0.3 + joint * 0.35 + (1.0 - vMaterial.y) * 0.4);
    s.albedo = mix(s.albedo, mix(vec3(0.025, 0.055, 0.014), vec3(0.07, 0.11, 0.03), fineS.b), mossy * 0.85);
    // (A stone's face is not flat: it domes from the joint to its middle, and every stone leans its own way.)
    float dome = smoothstep(0.0, 0.5, cell.a);
    float height = dome * (0.75 + 0.5 * which) + g.r * 0.2 + fineS.r * 0.1 + mossy * 0.15;
    s.N = bumpNormal(P, N, height, 0.03);
    s.ao *= (0.3 + 0.7 * smoothstep(0.0, 0.6, face)) * (0.85 + 0.15 * fineS.g);
    s.rough = mix(mix(0.62, 0.9, g.g), 1.0, max(joint, mossy));
    gSpecOcc = face;
  } else if (mat == 34) {         // leaves as meshes: 0 a cabbage's pale outer leaves, 1 dark waxy green, 2 fresh bamboo green
    vec2 cu = vec2(uv.x, uv.y - variant * 100.0);
    vec3 leaf = variant < 0.5 ? mix(vec3(0.13, 0.21, 0.075), vec3(0.25, 0.33, 0.15), smoothstep(-0.2, 0.9, N.y))
              : variant < 1.5 ? vec3(0.035, 0.085, 0.022) : vec3(0.10, 0.19, 0.045);
    float vein = smoothstep(0.42, 0.5, texture(uNoise, cu * vec2(5.0, 9.0)).a);
    s.albedo = leaf * (0.75 + 0.35 * fine.r) * (0.85 + 0.15 * vein);
    s.translucency = 0.3;
    // The cuticle: waxy and bright on a camellia-dark leaf, soft on a cabbage's; veins stand a little proud.
    s.rough = (variant < 0.5 ? 0.55 : variant < 1.5 ? 0.24 : 0.38) + 0.14 * (fine.r - 0.5);
    s.N = bumpNormal(P, N, vein, 0.0015);
    s.f0 = 0.05;
  } else if (mat == 35) {         // fruit and flowers as meshes: 0 persimmon, 1 camellia red, 2 white blossom, 3 yuzu
    vec3 skin = variant < 0.5 ? vec3(0.52, 0.17, 0.025) : variant < 1.5 ? vec3(0.40, 0.022, 0.03) : variant < 2.5 ? vec3(0.56, 0.53, 0.47) : vec3(0.52, 0.40, 0.05);
    s.albedo = skin * (0.85 + 0.25 * fine.g);
    s.translucency = variant > 0.5 && variant < 2.5 ? 0.35 : 0.0;
    // Waxy fruit skin (a yuzu's is dimpled with oil glands), satin petals.
    float dimple = texture(uNoise, uv * 14.0).a;
    s.rough = variant < 0.5 ? 0.26 + 0.1 * fine.r : variant > 2.5 ? 0.34 + 0.2 * dimple : 0.5;
    if (variant > 2.5) s.N = bumpNormal(P, N, dimple, 0.003);
    s.f0 = 0.05;
  } else if (mat == 36) {         // shoji paper between its kumiko bars (uv 0..1 over the sheet); from uv.y 100 on the face that looks into the room
    vec2 q = vec2(uv.x, uv.y - variant * 100.0);
    vec3 paper = vec3(0.60, 0.58, 0.51) * (0.92 + 0.1 * fine.r) * (0.95 + 0.07 * texture(uNoise, q * 0.6).g);
    // The bars are real (architecture.ts), but 7 mm of wood is less than a pixel from across the garden: the same
    // lattice is drawn here by coverage, so that it neither breaks up nor shimmers at a distance.
    vec2 cell = abs(fract(q * vec2(4.0, 8.0) + 0.5) - 0.5) / vec2(4.0, 8.0) * vec2(1.1, 1.55);   // metres to the nearest bar
    vec2 fw = fwidth(q) * vec2(1.1, 1.55) + 1e-5;
    vec2 cov = clamp((max(vec2(0.005), fw * 0.8) - cell) / fw + 0.5, 0.0, 1.0);   // never thinner than a pixel and a half
    float bars = max(cov.x, cov.y);
    s.albedo = mix(paper, vec3(0.15, 0.10, 0.065), bars);
    s.rough = 0.95;
    s.translucency = 0.55 * (1.0 - bars);
    if (variant < 0.5) {
      // From outside, at night: the hearth and the lanterns behind it.
      float lamp = 0.6 + 0.4 * smoothstep(1.0, 0.0, q.y);
      lamp *= 0.93 + 0.07 * sin(uEye.w * 9.0 + sin(uEye.w * 23.0));
      emission = vec3(1.0, 0.58, 0.24) * (0.015 + 1.5 * night) * lamp * (1.0 - bars);
    } else {
      // From inside: the day outside comes through as a soft white, the planet's blue at night.
      emission = paper * (dot(uAmbient.rgb, vec3(0.5)) * vec3(1.0, 0.97, 0.9) + uSunColor.rgb * 0.035 * uSunColor.w + uPlanetColor.rgb * 0.25) * (1.0 - bars);
    }
  } else if (mat == 37) {         // the hearth's ash
    vec4 a = texture(uNoise, P.xz * 2.1);
    s.albedo = mix(vec3(0.15, 0.145, 0.14), vec3(0.26, 0.25, 0.24), a.r) * (0.85 + 0.3 * a.b);
    s.N = normalize(N + (a.rgb - 0.5) * 0.3);
    s.rough = 1.0;
    emission = vec3(1.0, 0.32, 0.06) * 0.05 * smoothstep(0.5, 0.1, length(fract(uv) - 0.5));
  } else {                        // the dark of a room
    s.albedo = vec3(0.012, 0.010, 0.009);
    s.rough = 1.0;
    emission = vec3(1.0, 0.55, 0.22) * 0.05 * night;
  }
#else
  // (A program for materials 40 and up only: what the chain above does for them, its last branch.)
  s.albedo = vec3(0.012, 0.010, 0.009);
  s.rough = 1.0;
#endif

  // The audit's finishing pass. Every material above has its albedo painted; this gives the ones that were still
  // missing a map what belongs to them: a height field of their own (fibres, weave, nodes, crust, orange peel), from
  // which come the normal detail, a roughness that follows it, and the occlusion of their hollows.
#if PROPS_CLASS < 2
  if (mat < 40) {
    vec4 d1 = texture(uNoise, uv * vec2(3.1, 3.7) + 0.13), d2 = texture(uNoise, uv * vec2(17.0, 23.0) + 0.41);
    float h = 0.0, k = 0.0;
    if (mat == 3 || mat == 8 || mat == 14 || mat == 27 || mat == 31 || mat == 36) {
      // Papers (shoji, lantern, scroll, the chime's strip): long fibres, thicker and thinner places.
      float fibres = texture(uNoise, uv * vec2(4.0, 31.0)).b * 0.6 + d2.r * 0.4;
      h = fibres;
      k = 0.0015;
      s.albedo *= 0.9 + 0.2 * fibres;
      s.rough = clamp(s.rough + (fibres - 0.5) * 0.25, 0.3, 1.0);
      s.ao *= 0.85 + 0.15 * fibres;
    } else if (mat == 5 || mat == 6 || mat == 11) {
      // Lacquer and glass: the faint orange peel of a brushed coat, dust and the marks of hands dulling the gloss.
      float smudge = smoothstep(0.45, 0.8, d1.r);
      h = d2.g;
      k = 0.0006;
      s.rough = clamp(s.rough + smudge * 0.12, 0.04, 1.0);
      s.ao *= 0.9 + 0.1 * d1.g;
    } else if (mat == 20 || mat == 28) {
      // Thatch and straw: stalks lie one way; between them it is dark, on them a dry sheen.
      float stalks = texture(uNoise, uv * vec2(2.0, 40.0)).r;
      s.rough = clamp(0.72 + 0.26 * (1.0 - stalks), 0.0, 1.0);
      s.ao *= 0.7 + 0.3 * stalks;
    } else if (mat == 21 || mat == 24 || mat == 37) {
      // Earth walls, tilled soil, ash: damp patches are darker and smoother, the crumbs shade each other.
      float damp = smoothstep(0.45, 0.75, d1.g);
      bool fine = mat == 21 && variant < 0.5;   // the house's smooth plaster: no crumbs, no damp
      s.rough = fine ? 0.9 + 0.06 * d1.r : mix(0.96, mat == 37 ? 0.9 : 0.72, damp);
      if (!fine) s.ao *= 0.75 + 0.25 * d2.r;
    } else if (mat == 25) {
      // Bamboo: a raised ring at every node, a groove just above it.
      float node = fract(uv.y / 0.32) - 0.5;
      h = smoothstep(0.035, 0.0, abs(node) ) - 0.5 * smoothstep(0.03, 0.0, abs(node - 0.06)) + d2.r * 0.08;
      k = 0.004;
    } else if (mat == 26) {
      // Embers: a crust of ash cracked over the glow.
      float crust = smoothstep(0.1, 0.32, texture(uNoise, P.xz * 9.0 + P.y * 5.0).a);
      h = crust;
      k = 0.006;
      s.rough = mix(0.5, 0.95, crust);
      s.ao *= 0.6 + 0.4 * crust;
    } else if (mat == 29) {
      // Cloth: the weave, and the dye taking unevenly.
      float weave = 0.5 + 0.5 * sin(uv.x * 900.0) * sin(uv.y * 900.0) * smoothstep(1.2, 0.3, fwidth(uv.x) * 900.0);   // (too fine to draw from afar)
      h = weave + d1.r;
      k = 0.0012;
      s.rough = clamp(0.84 + 0.14 * d1.g, 0.0, 1.0);
      s.ao *= 0.8 + 0.2 * d1.r;
    } else if (mat == 34 || mat == 35) {
      s.ao *= 0.75 + 0.25 * d1.r;      // leaves and fruit in the mass shade each other
    } else if (mat == 13) {
      // The dark of a roof space: sooted boards.
      s.albedo *= 0.6 + 0.8 * d1.r;
      s.rough = 0.9 + 0.1 * d2.g;
      h = d1.r + d2.g * 0.3;
      k = 0.003;
      s.ao *= 0.7 + 0.3 * d1.g;
    }
    if (k > 0.0) s.N = bumpNormal(P, s.N, h, k);
    markTextured();
  }
#endif

  // Materials 40..59 belong to the garden's set dressing (decor.ts), 60..99 to the second island (island2.ts).
  // (The first chain's last branch, "the dark of a room", also caught these: what it gave off must not carry over.)
  if (mat >= 40) emission = vec3(0.0);
#if PROPS_CLASS == 0 || PROPS_CLASS == 2
  if (mat >= 40 && mat < 60) decorMaterial(mat, P, N, V, uv, s, emission);
#endif
#if PROPS_CLASS == 0 || PROPS_CLASS == 3
  if (mat >= 60 && mat < 140) island2Material(mat, P, N, V, uv, s, emission);   // (100..139: the rooms' own, materials-interiors.glsl)
#endif

  // Inside the house's room the sky is not what a surface reflects: the paper walls and the dim ceiling are. The
  // reflections there keep a share of the environment (standing for the daylit paper) and lose the rest.
  vec3 inRoom = P - vec3(30.5, 2.2, -7.0);
  bool indoors = abs(inRoom.x) < 3.19 && abs(inRoom.z) < 4.79 && inRoom.y > 0.0 && inRoom.y < 3.2;
  if (indoors) gSpecOcc *= 0.3;
  // The farmhouse's room (hamlet-interior.ts; common.glsl aptZone 11): little of the sky gets in.
  int zoneHere = aptZone(P);
  bool farm = zoneHere == 11, mill = zoneHere == 13;
  if (farm) { gSky = 0.14; gSpecOcc *= 0.3; }
  if (mill) {
    // The mill (mill.ts): the air is full of flour while the stones turn, and it settles on whatever faces up,
    // thick near the stones and in the corners, trodden thin on the floor's middle; the meal itself is nothing else.
    gSky = 0.025; gSpecOcc *= 0.2;
    vec4 drift = texture(uNoise, vec2(P.x + P.z * 0.6, P.z - P.x * 0.6 + P.y * 1.3) * 0.9), speck = texture(uNoise, vec2(P.x + P.y * 0.7, P.z + P.y * 0.6) * 13.0);
    vec2 ml = vec2(0.87652 * (P.x - 32.008) + 0.48136 * (P.z - 21.7411), -0.48136 * (P.x - 32.008) + 0.87652 * (P.z - 21.7411));
    float near = exp(-0.5 * dot(ml - vec2(0.3, 2.2), ml - vec2(0.3, 2.2)));
    float trodden = mat == 1 && P.y < 1.5 ? smoothstep(0.25, 1.0, abs(ml.x + 0.2)) * 0.6 + 0.4 * smoothstep(3.3, 2.9, ml.y) + 0.25 : 1.0;
    float dust = smoothstep(0.15, 0.85, N.y) * (0.25 + 0.75 * near) * smoothstep(0.2, 0.75, drift.r + 0.35 * near) * min(trodden, 1.0);
    dust = max(dust, (mat == 7 ? 0.05 : 0.1) + 0.08 * drift.g);                      // (a film even on what stands upright)
    dust += (1.0 - s.ao) * 0.35 * smoothstep(-0.2, 0.5, N.y);    // (it gathers in the corners)
    if (mat == 2) dust = 1.0;
    if (mat == 27 || mat == 26) dust = 0.0;
    dust = saturate(dust);
    vec3 flour = vec3(0.56, 0.535, 0.48) * (0.86 + 0.24 * speck.g) * (mat == 2 ? 0.9 + 0.2 * drift.b : 1.0);
    s.albedo = mix(s.albedo, flour, dust);
    s.rough = mix(s.rough, 0.96, dust);
    s.f0 = mix(s.f0, 0.03, dust);
    gMetal *= 1.0 - dust;
    if (mat == 2) s.N = bumpNormal(P, N, speck.r * 0.6 + drift.a * 0.4, 0.004);
  }
  gGeomN = N;
  float shadow = sunShadow(P, N);
  vec3 color = shade(s, P, V, shadow) + emission;
  if (mat == 23) color = paddyWater(P, V, shadow);
  // (... and the day comes in by the door and the barred window in its front, lighting what faces them.)
  if (farm) color += s.albedo * s.ao * (uSunColor.rgb * 0.03 + uAmbient.rgb * 0.4) * (0.45 + 0.55 * saturate(dot(N, vec3(0.8253, 0.25, 0.5646)) * 0.5 + 0.5));
  // (The mill has its door in one end and a barred window in the other: what faces either is lit by the day.)
  if (mill) color += s.albedo * s.ao * (uSunColor.rgb * 0.012 + dot(uAmbient.rgb, vec3(0.33)) * vec3(0.19, 0.16, 0.125)) * (0.35 + 0.65 * abs(dot(N, vec3(0.8765, 0.0, 0.4814)))) * (0.6 + 0.4 * smoothstep(1.2, 2.4, P.y));
  // Indoors, in the house's room (around 30.5, -7; 6.4 m by 9.6 m): the daylight that came in through the paper and the
  // open shoji and bounced about, and the hearth's glow, which a closed room keeps better than the open air does.
  vec3 room = inRoom;
  if (indoors) {
    float door = 0.55 + 0.45 * smoothstep(3.2, -3.2, room.x);
    vec3 fill = (uSunColor.rgb * vec3(0.044, 0.041, 0.035) + uAmbient.rgb * 0.3) * door * (0.75 - 0.25 * N.x);
    vec3 d = uLights[3].xyz - P;
    vec3 hearth = uLightCol[3].rgb * 0.13 / (1.0 + 0.1 * dot(d, d)) * saturate(dot(N, normalize(d)) * 0.6 + 0.4);
    color += s.albedo * (fill * (0.3 + 0.7 * s.ao) + hearth * s.ao);
  }
  color = waterColumn(color, P, V);
  fragColor = vec4(color, 1.0);
}
