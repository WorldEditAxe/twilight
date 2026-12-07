#version 320 es
// Leaves: the cards of the trees' crowns, ferns, grass, and single leaves on the ground, on the water and in the air.
#include "frame.glsl"
#include "leaves.glsl"
#ifndef SHADOW_PASS
#include "gbuffer.glsl"
#endif

layout(binding = 6) uniform sampler2D uAtlas;

in vec3 vWorld;
in vec3 vNormal;
in vec2 vUv;
in vec4 vExtra;
in vec3 vLocal;
flat in vec4 vInstance;

// x: where the species sits in the colours of autumn; y: how far single leaves stray from it;
// z: 0 leaves from the atlas, 1 grass (no texture); w: how far trees of the species differ from each other
uniform vec4 uFoliage;

void main() {
  float cover = 1.0;
  vec4 tex = vec4(0.85, 0.5, 0.0, 1.0);
  if (uFoliage.z < 0.5) {
    tex = texture(uAtlas, vUv);
    // Far away, where a card is a few pixels, keep a little more of it than the outline says.
    float cutoff = mix(0.5, 0.32, smoothstep(30.0, 140.0, distance(vWorld, uCamera.xyz)));
    if (tex.a < cutoff) discard;
  }
#ifndef SHADOW_PASS
  // Cross-fading with another level of detail: a dithered share of the pixels (the temporal filter blends them).
  if (vInstance.w < 0.999 && ditherNoise(gl_FragCoord.xy) >= vInstance.w) discard;
  vec3 n = normalize(gl_FrontFacing ? vNormal : -vNormal);
  vec3 albedo;
  float kind = KIND_LEAF;
  if (uFoliage.z < 0.5) {
    float hue = uFoliage.x + (vInstance.x - 0.5) * uFoliage.w + (vExtra.w - 0.5) * uFoliage.y * 0.6 + (tex.g - 0.5) * uFoliage.y;
    albedo = autumnColor(hue) * (0.35 + 0.9 * tex.r);
    albedo = mix(albedo, vec3(0.12, 0.085, 0.06), tex.b);
  } else {
    // A blade of grass: dark at the foot, lighter and yellower towards the tip; some clumps have dried to straw.
    float up = vUv.y;
    vec3 green = mix(vec3(0.055, 0.085, 0.02), vec3(0.22, 0.29, 0.06), up);
    vec3 straw = mix(vec3(0.18, 0.13, 0.055), vec3(0.52, 0.4, 0.16), up);
    albedo = mix(green, straw, smoothstep(0.35, 0.8, vInstance.x + (vExtra.w - 0.5) * 0.5));
    kind = KIND_GRASS;
  }
  writeSurface(albedo, n, 0.55, vExtra.z, kind);
#endif
}
