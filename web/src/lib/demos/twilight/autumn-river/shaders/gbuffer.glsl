// The geometry pass writes what a surface is; lighting.frag reads it back and lights it.
//   target 0 (RGBA8):     albedo (square-root encoded), roughness
//   target 1 (RGB10_A2):  normal (octahedral, 10 bits each), ambient occlusion, kind of surface
layout(location = 0) out vec4 outAlbedo;
layout(location = 1) out vec4 outNormal;

const float KIND_SOLID = 0.0;
const float KIND_LEAF = 1.0 / 3.0;    // thin and translucent: lit from behind too
const float KIND_GRASS = 2.0 / 3.0;   // thin, less translucent
const float KIND_SKIN = 1.0;          // animals: no ambient occlusion from the screen

void writeSurface(vec3 albedo, vec3 normal, float roughness, float occlusion, float kind) {
  outAlbedo = vec4(sqrt(clamp(albedo, 0.0, 1.0)), roughness);
  outNormal = vec4(octEncode(normalize(normal)), occlusion, kind);
}
