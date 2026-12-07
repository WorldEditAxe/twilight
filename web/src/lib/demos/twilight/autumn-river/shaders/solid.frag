#version 320 es
// Stone and wood: boulders, cobbles, trunks, branches, fallen logs.
#include "frame.glsl"
#ifndef SHADOW_PASS
#include "material.glsl"
#include "gbuffer.glsl"
#endif

in vec3 vWorld;
in vec3 vNormal;
in vec2 vUv;
in vec4 vExtra;
in vec3 vLocal;
flat in vec4 vInstance;

// x: material layer; y: 0 the layer is projected along the axes (stones), 1 it follows the mesh's uv (bark);
// z: how readily moss grows on it; w: tiles per metre
uniform vec4 uSolid;

void main() {
#ifndef SHADOW_PASS
  vec3 n = normalize(vNormal);
  Material m;
  if (uSolid.y > 0.5) {
    m = sampleMaterial(uSolid.x, vUv);
    // The bark's relief, in the frame of the trunk: u runs around it, v along it.
    vec3 t = normalize(cross(vec3(0.0, 1.0, 0.0), n) + vec3(1e-4, 0.0, 0.0));
    vec3 b = cross(n, t);
    m.normal = normalize(n + (t * m.normal.x + b * m.normal.y) * 0.9);
  } else {
    // Each stone has its own piece of the pattern, and its own cast of colour.
    m = sampleMaterialTriplanar(uSolid.x, (vLocal + vInstance.x * 37.0) * uSolid.w, n);
    vec3 tint = mix(vec3(0.82, 0.8, 0.78), vec3(1.15, 1.02, 0.86), vInstance.y);
    tint = mix(tint, vec3(0.62, 0.64, 0.7), smoothstep(0.7, 0.95, vInstance.x));
    m.albedo *= tint;
  }
  vec4 river = riverAt(vWorld.z);
  float wet = wetness(vWorld, river);
  // Moss: on what faces the sky, in patches, never where the river washes it.
  float patches = vnoise(vWorld.xz * 2.3 + vWorld.y * 1.1) * 0.6 + vnoise(vWorld.xz * 9.0) * 0.25 + m.height * 0.3;
  float moss = smoothstep(0.45, 0.75, n.y * 0.6 + patches + vExtra.z * 0.5 - 0.55 + uSolid.z * 0.55) * step(0.01, uSolid.z + vExtra.z) * (1.0 - wet);
  moss *= smoothstep(0.02, 0.3, vWorld.y - river.y + step(river.z + 0.4, abs(vWorld.x - river.x)));
  if (moss > 0.01) {
    Material g = sampleMaterial(2.0, vWorld.xz * 0.9 + vWorld.y * 0.5);
    m.albedo = mix(m.albedo, g.albedo * 1.1, moss);
    m.roughness = mix(m.roughness, 0.95, moss);
    m.normal = normalize(mix(m.normal, n + vec3(g.normal.x, 0.0, g.normal.y) * 0.6, moss));
    m.occlusion = mix(m.occlusion, g.occlusion, moss);
  }
  // Under water, stones carry a film of brown-green algae.
  float under = smoothstep(0.0, -0.25, vWorld.y - river.y) * smoothstep(1.0, 0.0, abs(vWorld.x - river.x) - river.z);
  m.albedo = mix(m.albedo, m.albedo * vec3(0.75, 0.72, 0.5), under * 0.6);
  applyWetness(m.albedo, m.roughness, wet);
  writeSurface(m.albedo, m.normal, m.roughness, m.occlusion * mix(0.35, 1.0, vExtra.w), KIND_SOLID);
#endif
}
