#version 460 core
// A card's sprite, cut out by alpha. Grey parts of the sprite take the instance's tint (petals, leaves); saturated
// parts keep their colour (flower hearts, stems). Petals and leaves let the sun through.
#ifdef EARLY_Z
// The main view's colour pass after the cards' own depth pass (renderer.ts: the same program up to its cut-out, with
// DEPTH_ONLY): only the card nearest in each pixel can pass, and the test is made before shading, so hidden layers of
// a crown cost nothing. (The discard below then never removes anything the depth pass kept.)
layout(early_fragment_tests) in;
#endif
#include "common.glsl"

layout(binding = 2) uniform sampler2D uAtlas;

in vec2 vUv;
in vec3 vWorld;
in vec3 vNormal;
in vec3 vTint;
in float vMode;
in vec4 vBend;
out vec4 fragColor;

// One layer of cherry flowers scattered over a cluster (q: -1..1 across it): in every cell of a grid at most one
// flower, each at its own place, size and turn: five notched petals, pale at the rim, pink towards a dark heart.
// Returns its colour (before the tint) and its coverage.
vec4 blossoms(vec2 q, float cells, float seed) {
  // (No lattice: the cluster is turned its own way, its rows are staggered, and the whole of it is warped.)
  q = rot(seed * 37.0) * q + (texture(uNoise, q * 0.21 + seed).rg - 0.5) * 0.3;
  vec2 g = q * cells + seed * vec2(7.3, 3.1);
  g.x += 0.5 * mod(floor(g.y), 2.0) + 0.3 * sin(g.y * 1.7 + seed * 9.0);
  vec2 ci = floor(g);
  vec3 rnd = hash33(vec3(ci, seed * 13.0));
  vec2 f = fract(g) - 0.5 - (rnd.xy - 0.5) * 0.36;
  float size = 0.26 + 0.22 * rnd.z;
  float r = length(f) / size;
  float a = atan(f.y, f.x) + rnd.z * 40.0;
  float k = abs(fract(a / TAU * 5.0) - 0.5) * 2.0;                  // 0 on a petal's axis, 1 between two petals
  float edge = mix(1.0, 0.3, pow(k, 1.7)) - 0.14 * smoothstep(0.13, 0.0, k);
  float cover = step(r, edge) * step(0.18, rnd.x);                  // (some cells are empty)
  float along = r / max(edge, 1e-3);
  vec3 petal = mix(vec3(0.80, 0.52, 0.62), vec3(1.0, 0.93, 0.95), smoothstep(0.1, 0.85, along)) * (0.84 + 0.16 * (1.0 - k));
  petal = mix(vec3(0.5, 0.12, 0.22), petal, smoothstep(0.1, 0.26, r));
  petal = mix(petal, vec3(0.86, 0.68, 0.2), smoothstep(0.06, 0.0, abs(r - 0.33)) * smoothstep(0.7, 0.97, cos(a * 9.0)));   // anthers
  return vec4(petal * (0.85 + 0.3 * rnd.y), cover);
}

void main() {
  clipMirror(vWorld);
  vec4 tex = texture(uAtlas, vUv);
  // Blossoms near the camera: the soft puff a cluster is from afar comes apart into its flowers: two layers of them,
  // the nearer over a further, smaller and shaded one, with gaps between that show the crown behind. (The puff's own
  // shape still bounds the cluster.)
  float petals = 0.0;
  if (vBend.w > 0.0) {
    vec2 q = vec2(dot(vBend.xyz, uCamRight.xyz), dot(vBend.xyz, uCamUp.xyz));
    float seed = hash12(vNormal.xz * 91.7 + vNormal.y * 13.1);
    vec4 front = blossoms(q, 7.0, seed), back = blossoms(q + 0.31, 10.0, seed + 0.37);
    vec4 flowers = front.a > 0.5 ? front : vec4(back.rgb * 0.62, back.a);
    float inside = smoothstep(0.2, 0.5, tex.a);
    petals = vBend.w;
    // Between the flowers: from a few steps away more blossom in shade (the cluster is many flowers deep); only
    // right up close does one see through it.
    float through = 1.0 - smoothstep(3.0, 8.0, length(uEye.xyz - vWorld));
    vec3 deep = mix(tex.rgb * 0.62, back.rgb * 0.45, 0.5);
    tex.rgb = mix(tex.rgb, mix(deep, flowers.rgb * 0.9, flowers.a), petals);
    tex.a = mix(tex.a, max(flowers.a, 1.0 - through) * inside, petals);
  }
  // Soft edges without blending: the cut-off wanders, so that an edge is a fine grain which FXAA smooths instead of one
  // hard threshold that speckles. The grain is fixed to the card, not to the screen (a screen pattern stays put while
  // the leaves move under it, and crawls over them as the camera moves): a hash of the card's own uv in cells about a
  // pixel wide, at the two nearest sizes that are powers of two, blended by how far between them the card is (Wyman
  // and McGuire's hashed alpha test), so the cells neither swim nor pop as the card comes nearer.
  float cell = max(length(dFdx(vUv)), length(dFdy(vUv)));
  float level = -log2(max(cell, 1e-6)), coarse = exp2(floor(level));
  float grain = mix(hash12(floor(vUv * coarse) + vTint.xy * 17.0), hash12(floor(vUv * coarse * 2.0) + vTint.xy * 17.0), fract(level));
  // (Close by the grain would show over a card that fills a hand's width: there the edge is cut clean.)
  if (tex.a < 0.3 + mix(0.42, 0.1, vBend.w) * grain) discard;
#ifdef DEPTH_ONLY
  fragColor = vec4(0.0);
  return;
#endif
  float hi = max(tex.r, max(tex.g, tex.b)), lo = min(tex.r, min(tex.g, tex.b));
  float grey = max(petals, 1.0 - smoothstep(0.10, 0.32, (hi - lo) / max(hi, 1e-3)));
  Surface s;
  s.albedo = tex.rgb * mix(vec3(1.0), vTint, grey);
  // The sprite's own light and dark are its relief: bright petals and leaf blades stand proud and are smooth and a
  // little waxy, the dark between them is deeper, rougher and sees less of the sky.
  float relief = dot(tex.rgb, vec3(0.3333));
  // A cluster of blossom or leaves is a ball, not a disc: across the card its normal turns from the side that faces
  // the crown's outside (vNormal) round towards each of its own edges, so that every cluster has a lit side and a
  // shaded one, and the crown is built of rounded masses. Its underside and its heart see less of the sky.
  float crownCard = vMode < 0.5 ? 1.0 : 0.0;
  float rim = dot(vBend.xyz, vBend.xyz);                               // 0 at the cluster's middle .. 1 and more at its edge
  vec3 N = normalize(vNormal + vBend.xyz * mix(0.25, 0.85, crownCard) * (1.0 - 0.4 * vBend.w));
  s.N = bumpNormal(vWorld, N, relief, 0.03);
  s.rough = mix(0.78, vMode < 0.5 ? 0.52 : 0.42, smoothstep(0.15, 0.7, relief));
  s.translucency = vMode < 0.5 ? 0.45 : 0.35;
  float cavity = 0.65 + 0.35 * smoothstep(0.1, 0.5, relief);
  float under = 0.62 + 0.38 * smoothstep(-0.75, 0.35, vBend.y);        // the cluster's own underside
  s.ao = (vMode < 0.5 ? (0.5 + 0.5 * saturate(N.y * 0.8 + 0.5)) * under : 1.0) * cavity;   // the underside of a crown sees little sky
  // Petals and young leaves pass light on: where a cluster's edge thins out against the sun it glows, a paler,
  // warmer rim round a deeper heart.
  s.albedo *= mix(1.0, mix(0.82, 1.12, smoothstep(0.1, 0.9, rim)), crownCard);
  s.f0 = 0.04;
  gSpecOcc = s.ao;
  gSsao = 0.0;
  gReflections = 0.0;
  vec3 V = normalize(uEye.xyz - vWorld);
  float shadow = sunShadow(vWorld, s.N * 2.0);
  // Inside a crown the cards shade each other more softly than the shadow map can say.
  if (vMode < 0.5) shadow = mix(shadow, 1.0, 0.22 * uSunColor.w);
  markTextured();
  vec3 color = shade(s, vWorld, V, shadow);
  fragColor = vec4(color, 1.0);
}
