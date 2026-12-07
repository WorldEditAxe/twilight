#version 460 core
// The ground: grass and moss, the footpath, sand and pebbles at the shore, the lake's bed under its caustics,
// and the stratified rock of the cliffs and the underside, all from one tiling noise texture.
#include "common.glsl"

in vec3 vWorld;
in vec3 vNormal;
in vec2 vKind;
out vec4 fragColor;

const vec3 TREE = vec3(-27.0, 6.6, -21.0);

vec4 triplanar(vec3 p, vec3 n, float scale) {
  vec3 w = pow(abs(n), vec3(4.0));
  w /= w.x + w.y + w.z;
  return texture(uNoise, p.zy * scale) * w.x + texture(uNoise, p.xz * scale) * w.y + texture(uNoise, p.xy * scale) * w.z;
}

void main() {
  markTextured();   // every branch below has its albedo, roughness, normal detail and occlusion (coverage view)
  vec3 P = vWorld;
  clipMirror(P);
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uEye.xyz - P);
  float dist = length(uEye.xyz - P);
  float h = P.y;
  // (The second island's rock hangs half as deep as the first's: its soil, moss and strata are laid out by depth below
  // its own rim on the first island's scale, or all of it would be the soil-and-moss zone.)
  if (vKind.x > 0.5 && P.x > 88.0) h = (P.y - 2.0) * 2.3;

  vec4 n1 = texture(uNoise, P.xz * 0.013);
  vec4 n2 = texture(uNoise, P.xz * 0.09);
  vec4 n3 = texture(uNoise, P.xz * 0.61);
  float fine = 1.0 - smoothstep(25.0, 90.0, dist);

  // Rock: layers that wander with the stone's own warp, iron stains, pits; four scales of noise that do not line up.
  // (Twelve lookups: made only where rock can show. On top that is where the ground is steep (below: `steep`, 0 on
  // level ground, where the rock's share of everything is exactly nothing). The test is widened to the 2x2 block of
  // pixels the GPU shades together, so that the lookups' mip level, which comes from those neighbours, stays right.)
  float steep = smoothstep(0.80, 0.62, N.y + (n2.b - 0.5) * 0.12);
  float anySteep = steep + abs(dFdxFine(steep));
  anySteep += abs(dFdyFine(anySteep));
  float anyBelow = vKind.x + abs(dFdxFine(vKind.x));
  anyBelow += abs(dFdyFine(anyBelow));
  vec3 rock = vec3(0.0), rockBump = vec3(0.0);
  float rockRough = 0.0, pits = 0.0;
  vec4 r0 = vec4(0.0), r1 = vec4(0.0), r2 = vec4(0.0);
  if (anyBelow > 0.5 || anySteep > 0.0) {
    r0 = triplanar(P, N, 0.0087);
    r1 = triplanar(P + (r0.rgb - 0.5) * 9.0, N, 0.041);
    r2 = triplanar(P.yzx + r1.gbr * 0.8, N.yzx, 0.19);
    vec4 r3 = triplanar(P, N, 0.83);
    float grain = 1.0 - smoothstep(20.0, 70.0, dist);
    float strata = texture(uNoise, vec2(0.37 + r0.b * 0.2, (P.y + (r0.r - 0.5) * 16.0 + (r1.g - 0.5) * 3.0) * 0.027)).g;
    rock = mix(vec3(0.085, 0.080, 0.078), vec3(0.27, 0.235, 0.20), smoothstep(0.2, 0.8, strata));
    rock = mix(rock, vec3(0.24, 0.15, 0.09), smoothstep(0.55, 0.85, r0.g) * 0.55);       // iron
    rock = mix(rock, vec3(0.33, 0.32, 0.30), smoothstep(0.62, 0.9, r1.b) * 0.4);          // pale veins
    rock *= 0.7 + 0.6 * r1.r;
    rock *= mix(1.0, 0.6 + 0.8 * r2.r, 0.7) * mix(1.0, 0.75 + 0.5 * r3.g, grain);
    pits = smoothstep(0.42, 0.2, r2.g) * 0.28 + smoothstep(0.4, 0.15, r1.g) * 0.3;   // hollows hold shadow
    rock *= 1.0 - pits;
    rockBump = (r1.rgb - 0.5) * 0.7 + (r2.rgb - 0.5) * 0.8 + (r3.rgb - 0.5) * 0.5 * grain;
    // Roughness by what the stone is: the dark layers are dense and fine-grained, the pale veins are quartz (smooth
    // where a face has split along them), iron stains are powdery rust, pits are raw.
    rockRough = mix(0.93, 0.74, smoothstep(0.2, 0.8, strata));
    rockRough = mix(rockRough, 0.5, smoothstep(0.62, 0.9, r1.b) * 0.6);
    rockRough = mix(rockRough, 0.97, max(smoothstep(0.55, 0.85, r0.g) * 0.7, pits * 1.5));
  }

  Surface s;
  s.translucency = 0.0;
  s.f0 = 0.04;
  s.ao = 1.0;
  if (vKind.x > 0.5) {
    // The underside and the cliffs. Earth and hanging moss near the top.
    float top = smoothstep(-8.0, -0.5, h - r1.b * 5.0);
    vec3 soil = mix(vec3(0.075, 0.05, 0.032), vec3(0.14, 0.10, 0.06), r2.g);
    vec3 moss = mix(vec3(0.022, 0.05, 0.010), vec3(0.07, 0.11, 0.025), r2.r);
    s.albedo = mix(rock, soil, top * 0.8);
    float mossy = smoothstep(-22.0, -1.0, h) * smoothstep(0.5, 0.75, r1.r * 0.7 + r0.b * 0.5 + N.y * 0.25) * 0.9;
    s.albedo = mix(s.albedo, moss, mossy);
    s.rough = mix(rockRough, 0.96, max(top * 0.8, mossy));
    // Seeps: water runs down some of the cliff's joints and leaves them dark and glossy.
    float seep = smoothstep(0.62, 0.8, texture(uNoise, vec2(atan(P.z, P.x) * 1.3, P.y * 0.004 + r1.g * 0.05)).r) * smoothstep(-2.0, -9.0, h) * (1.0 - mossy);
    s.albedo *= 1.0 - 0.45 * seep;
    s.rough = mix(s.rough, 0.3, seep * 0.8);
    s.N = normalize(N + rockBump);
    s.ao = (1.0 - pits) * (0.6 + 0.4 * r1.g);
    // What faces down out here looks into space, not at a lawn (which is what the environment map holds below
    // the horizon, for the garden's sake): most of that light is taken away again.
    // (The second island's rock hangs shallow, so its faces look further down than the first island's deep cone does
    // (debug view 16 under each, the same framing: green 116 against 142), into the dim part of the map, and it
    // gathered about half the first's sky and bounce. Its faces are leant outwards to the first's slope and its
    // floor is raised, so that from below it is lit as the first island is.)
    if (P.x > 88.0) {
      vec3 outward = normalize(vec3(P.x - 126.0, 0.0, P.z + 34.0));
      s.N = normalize(s.N + outward * 0.45);
    }
    float below = mix(P.x > 88.0 ? 0.45 : 0.3, 1.0, smoothstep(-0.5, 0.25, N.y + smoothstep(-6.0, 0.0, h) * 0.6));
    s.ao *= below;
    // Under the rock no sky is overhead and little of the lawn's bounce arrives: an even dimness, in which the
    // stone's own occlusion is only a soft modelling, not a pattern.
    s.ao = mix(0.7, s.ao, 0.45);
    gSky = 0.85;
    gSpecOcc = below;
  } else {
    // The top.
    float slope = N.y;
    vec3 grass = mix(vec3(0.022, 0.052, 0.010), vec3(0.060, 0.105, 0.022), n1.r);
    grass = mix(grass, vec3(0.095, 0.105, 0.035), smoothstep(0.5, 0.8, n1.g) * 0.6);
    vec4 tract = texture(uNoise, P.xz * 0.017 + 0.4);   // the same patches the blades take their colour from
    grass = mix(grass, vec3(0.085, 0.078, 0.03), smoothstep(0.6, 0.85, tract.g) * 0.6);
    grass = mix(grass, vec3(0.018, 0.048, 0.02), smoothstep(0.6, 0.9, tract.r) * 0.5);
    grass *= 0.7 + 0.6 * n2.r;
    grass *= mix(1.0, 0.75 + 0.5 * n3.r, fine);
    // Up close: the thatch between the blades, dark and mottled.
    float close = 1.0 - smoothstep(4.0, 22.0, dist);
    vec4 n4 = texture(uNoise, P.xz * 3.7 + n3.rg * 0.2);
    grass *= mix(1.0, 0.45 + 1.0 * n4.r * n4.g * 2.0, close);
    float canopy = exp(-dot(P.xz - TREE.xz, P.xz - TREE.xz) / 330.0);
    grass = mix(grass, vec3(0.020, 0.050, 0.012) * (0.7 + 0.6 * n2.g), canopy * 0.7);
    // Petals in the grass under the tree, flowers as specks far away.
    grass = mix(grass, vec3(0.62, 0.42, 0.47), canopy * smoothstep(0.80, 0.9, n3.b) * 0.35 * fine);
    vec3 dirt = mix(vec3(0.13, 0.095, 0.06), vec3(0.24, 0.19, 0.13), n2.g) * (0.8 + 0.4 * n3.r);
    vec3 sand = mix(vec3(0.27, 0.23, 0.16), vec3(0.40, 0.36, 0.27), n2.r) * (0.85 + 0.3 * n3.g);
    float pebble = smoothstep(0.55, 0.75, n3.g * 0.6 + texture(uNoise, P.xz * 1.9 + 0.3).r * 0.5) * fine;
    sand = mix(sand, vec3(0.17, 0.165, 0.155) * (0.6 + n3.r), pebble * 0.8);

    float path = smoothstep(0.3, 0.75, vKind.y + (n2.r - 0.5) * 0.3);
    float shore = smoothstep(0.52, 0.08, h + (n2.g - 0.5) * 0.3);
    s.albedo = mix(grass, dirt, path);
    s.albedo = mix(s.albedo, sand, shore);
    // Thatch and soil are matte; trodden earth is packed smoother, with damp patches; sand glints where grains
    // are quartz, pebbles are worn smooth.
    float damp = smoothstep(0.55, 0.8, n1.b * 0.6 + n2.b * 0.5);
    s.rough = mix(0.95 - 0.07 * n3.r, mix(0.86, 0.6, damp), path);
    s.albedo *= 1.0 - 0.3 * damp * path;
    s.rough = mix(s.rough, mix(0.82 - 0.2 * smoothstep(0.6, 0.9, n3.b) * fine, 0.45, pebble), shore);
    // Wet at the waterline, silt and algae deeper.
    float wet = smoothstep(0.16, 0.0, h);
    s.albedo *= mix(1.0, 0.55, wet);
    s.rough = mix(s.rough, 0.3, wet * smoothstep(-0.1, 0.02, h));
    vec3 bed = mix(vec3(0.26, 0.23, 0.15), vec3(0.06, 0.085, 0.045), smoothstep(-0.5, -2.6, h + n2.r));
    bed = mix(bed, vec3(0.22, 0.22, 0.2) * (0.5 + n3.r), pebble * 0.7);
    s.albedo = mix(s.albedo, bed, smoothstep(-0.05, -0.7, h));
    // Bare rock where it is steep, and on the rim.
    // (steep: as above, smoothstep(0.80, 0.62, slope + (n2.b - 0.5) * 0.12).)
    s.albedo = mix(s.albedo, rock, steep);
    s.rough = mix(s.rough, rockRough, steep);
    vec3 bump = vec3(n2.r - 0.5, 0.0, n2.g - 0.5) * 0.5 + vec3(n3.r - 0.5, 0.0, n3.g - 0.5) * 0.5 * fine;
    s.N = normalize(N + bump * mix(0.5, 1.2, max(steep, shore)) + rockBump * steep);
    // Occlusion: under the great tree's crown, in the hollows between tussocks, between the blades up close, in the rock's pits.
    s.ao = (1.0 - 0.45 * canopy) * (0.75 + 0.25 * smoothstep(0.2, 0.5, n2.a)) * mix(1.0, 0.6 + 0.4 * smoothstep(0.1, 0.5, n4.r * n4.g * 2.0), close * (1.0 - max(path, shore))) * (1.0 - pits * steep);
    gSpecOcc = 1.0 - 0.6 * canopy;
  }
  gGeomN = N;

  float shadow = sunShadow(P, N);
  vec3 color;
  if (h < 0.0 && vKind.x < 0.5) {
    // Under the lake: the sun arrives filtered and focused into caustics.
    Surface dry = s;
    dry.rough = 0.9;
    gSpecOcc = 0.35;
    color = shade(dry, P, V, shadow) * mix(vec3(1.0), underwaterSun(P), saturate(-h * 3.0));
  } else {
    color = shade(s, P, V, shadow);
  }
  if (vKind.x < 0.5) color = waterColumn(color, P, V);
  fragColor = vec4(color, 1.0);
}
