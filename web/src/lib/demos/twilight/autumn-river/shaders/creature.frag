#version 320 es
#include "frame.glsl"
#include "gbuffer.glsl"

in vec3 vWorld;
in vec3 vNormal;
in vec3 vLocal;
in vec4 vExtra;
flat in vec4 vOwn;

uniform int uCreature;

void main() {
  vec3 n = normalize(gl_FrontFacing ? vNormal : -vNormal);
  vec3 albedo;
  float roughness = 0.5, kind = KIND_SKIN;
  if (uCreature == 0) {
    // A brown trout: olive back with dark spots, golden flanks with a few red ones, pale belly.
    float up = normalize(vLocal.yz + vec2(0.0, 1e-4)).x;            // +1 on the back, -1 on the belly
    vec2 skin = vec2(vLocal.x * 34.0, atan(vLocal.y, vLocal.z) * 5.0);
    float spots = smoothstep(0.62, 0.72, vnoise(skin + vOwn.x * 50.0)) * smoothstep(-0.3, 0.4, up);
    float red = smoothstep(0.78, 0.82, vnoise(skin * 0.7 + 30.0 + vOwn.y * 50.0)) * smoothstep(0.5, 0.0, abs(up));
    albedo = mix(vec3(0.5, 0.45, 0.33), vec3(0.16, 0.15, 0.07), smoothstep(-0.25, 0.55, up));
    albedo = mix(albedo, vec3(0.42, 0.3, 0.1), smoothstep(0.5, 0.0, abs(up)) * 0.6);
    albedo = mix(albedo, vec3(0.03, 0.025, 0.02), spots * 0.85);
    albedo = mix(albedo, vec3(0.5, 0.08, 0.04), red);
    roughness = 0.35;
  } else if (uCreature == 1) {
    albedo = vec3(0.05, 0.045, 0.04);
  } else if (vExtra.w > 0.5) {
    // Wings: clear, catching the light.
    albedo = vec3(0.55, 0.6, 0.62);
    kind = KIND_LEAF;
    roughness = 0.25;
  } else {
    albedo = mix(vec3(0.02, 0.2, 0.3), vec3(0.3, 0.07, 0.03), step(0.5, vOwn.w));
    roughness = 0.3;
  }
  writeSurface(albedo, n, roughness, 1.0, kind);
}
