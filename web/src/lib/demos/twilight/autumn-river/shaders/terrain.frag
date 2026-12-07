#version 320 es
// The ground: river gravel, damp soil at the water's edge, fallen leaves under the trees, moss, bare rock where it
// is steep. Far up the valley sides, where single trees can no longer be told apart, it is painted as forest canopy.
#include "frame.glsl"
#include "material.glsl"
#include "leaves.glsl"
#include "gbuffer.glsl"

in vec3 vWorld;
in vec3 vNormal;
in vec4 vExtra;     // distance from the water's edge, water level, meadow, distant forest
in float vRock;

void blend(inout Material m, inout float top, Material add, float weight) {
  // The higher of two materials shows: gravel pokes through soil, leaves lie on moss.
  float h = add.height + weight * 2.0 - 1.0;
  float t = clamp((h - top) / 0.25 + 0.5, 0.0, 1.0) * step(0.004, weight);
  m.albedo = mix(m.albedo, add.albedo, t);
  m.normal = mix(m.normal, add.normal, t);
  m.roughness = mix(m.roughness, add.roughness, t);
  m.occlusion = mix(m.occlusion, add.occlusion, t);
  top = mix(top, h, t);
}

void main() {
  vec3 n = normalize(vNormal);
  vec3 p = vWorld;
  float dist = distance(p, uCamera.xyz);
  float broad = vnoise(p.xz * 0.23 + 7.0), fine = vnoise(p.xz * 1.9);
  float edge = vExtra.x + (broad - 0.5) * 1.6 + (fine - 0.5) * 0.4;

  // Under the trees: leaves. That is the base; the rest is laid over it by weight.
  // (Beyond some distance the repetition-hiding double fetch is not worth its cost.)
  bool near = dist < 45.0;
  Material m = sampleGround(1.0, p.xz * 0.5, near);
  float top = m.height;
  float wMoss = smoothstep(0.6, 0.8, vnoise(p.xz * 0.11 + 31.0) + 0.25 * fine) * smoothstep(0.3, 2.5, edge) * 0.75;
  float wSoil = max(smoothstep(3.0, 1.3, edge), vExtra.z * 0.85);
  float wGravel = smoothstep(1.5, 0.5, edge);
  float wRock = max(smoothstep(0.8, 0.62, n.y + (fine - 0.5) * 0.12), smoothstep(0.25, 0.6, vRock + (broad - 0.5) * 0.3));
  if (wMoss > 0.004) blend(m, top, sampleGround(2.0, p.xz * 0.8, near), wMoss);
  if (wSoil > 0.004) blend(m, top, sampleGround(4.0, p.xz * 0.66, near), wSoil);
  if (wGravel > 0.004) blend(m, top, sampleGround(0.0, p.xz * 0.6, near), wGravel);
  vec3 normal = normalize(n + vec3(m.normal.x, 0.0, m.normal.y) * 1.1);
  if (wRock > 0.004) {
    Material r = sampleMaterialTriplanar(3.0, p * 0.4, n);
    float t = max(clamp((r.height + wRock * 2.0 - 1.0 - top) / 0.25 + 0.5, 0.0, 1.0), smoothstep(0.35, 0.65, vRock + (r.height - 0.5) * 0.3));
    m.albedo = mix(m.albedo, r.albedo, t);
    m.roughness = mix(m.roughness, r.roughness, t);
    m.occlusion = mix(m.occlusion, r.occlusion, t);
    normal = normalize(mix(normal, r.normal, t));
  }
  // Large patches of lighter and darker ground, so that no stretch looks like the next.
  m.albedo *= 0.75 + 0.5 * vnoise(p.xz * 0.045 + 3.0);

  vec4 river = riverAt(p.z);
  float wet = max(wetness(p, river), smoothstep(0.5, -0.3, vExtra.x) * step(p.z, RIVER_Z0 + RIVER_LENGTH) );
  // Silt and algae on the bed, more where the water is deep and slow.
  float depth = vExtra.y - p.y;
  m.albedo = mix(m.albedo, m.albedo * vec3(0.7, 0.66, 0.42), smoothstep(0.0, 0.7, depth) * 0.6 * step(vExtra.x, 0.0));
  applyWetness(m.albedo, m.roughness, wet);

  // The far forest: crowns as bumps of colour.
  float forest = vExtra.w;
  float kind = KIND_SOLID;
  if (forest > 0.001) {
    vec2 c = p.xz * 0.11;
    vec4 cells = vnoise4(c * 3.0);
    float crown = vnoise(c * 9.0) * 0.6 + vnoise(c * 23.0) * 0.4;
    vec3 leaves = autumnColor(0.18 + 0.62 * vnoise(p.xz * 0.027 + 11.0) + (cells.b - 0.5) * 0.5) * (0.12 + 1.2 * crown * crown);
    m.albedo = mix(m.albedo, leaves, forest);
    m.roughness = mix(m.roughness, 1.0, forest);
    m.occlusion = mix(m.occlusion, 0.15 + 0.85 * crown * crown, forest);
    normal = normalize(mix(normal, n + vec3(cells.r - 0.5, 0.0, cells.g - 0.5) * 1.6, forest));
    kind = forest > 0.5 ? KIND_GRASS : KIND_SOLID;
  }
  writeSurface(m.albedo, normal, m.roughness, m.occlusion, kind);
}
