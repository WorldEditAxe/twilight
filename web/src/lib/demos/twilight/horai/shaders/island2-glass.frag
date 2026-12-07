#version 460 core
// Window glass on the second island, drawn after everything opaque with blending (premultiplied alpha): what is
// behind stays visible, lit rooms and all, and over it lies what the pane mirrors: the sky's environment map by
// Fresnel (strong at a glancing angle, a few per cent face on) and the star's glint.
#include "common.glsl"

in vec3 vWorld;
in vec3 vNormal;
out vec4 fragColor;

void main() {
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uEye.xyz - vWorld);
  if (dot(N, V) < 0.0) N = -N;
  float fresnel = 0.04 + 0.96 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
  vec3 mirror = envLookup(reflect(-V, N), 0.0);
  vec3 F;
  vec3 glint = specularLight(N, V, uSunDir.xyz, 0.003, vec3(0.04), F) * uSunColor.rgb * sunShadowHard(vWorld);
  // The pane's own body: a trace of green-grey, a film of dust that catches the light a little.
  float dust = 0.02 + 0.03 * texture(uNoise, vWorld.xy * 0.7 + vWorld.z * 0.5).r;
  vec3 body = vec3(0.012, 0.016, 0.015) + dust * (uAmbient.rgb + uSunColor.rgb * 0.05);
  float cover = clamp(fresnel + 0.07 + dust, 0.0, 1.0);
  // Condensation, where a pane has damp warmth or cold behind it: fine droplets that scatter the shop's light, so the
  // pane turns milky there (still glass: blended like the rest, never a screen-door pattern). In the konbini's
  // steamer of buns (island2.ts: the cabinet at STEAMER) it is densest under the lid and drifts slowly as the steam
  // rises; along the foot of the chiller's doors it is a band a hand high.
  vec3 p = vWorld - vec3(126.0, 2.0, -34.0);                       // the island's frame (world.ts ISLAND2)
  const vec3 STEAMER = vec3(16.7, 1.373, -5.88);
  float mist = 0.0;
  if (abs(p.x - STEAMER.x) < 0.2 && abs(p.z - STEAMER.z) < 0.2 && abs(p.y - STEAMER.y) < 0.24) {
    float up = (p.y - STEAMER.y) / 0.22 * 0.5 + 0.5;
    vec4 drift = texture(uNoise, vec2(p.x + p.z, p.y - uEye.w * 0.012) * 2.3);
    mist = smoothstep(0.05, 1.0, up) * (0.45 + 0.5 * drift.r) + 0.08;
  } else if (abs(p.z + 11.072) < 0.03 && p.y < 0.5) {
    mist = smoothstep(0.42, 0.28, p.y) * (0.5 + 0.4 * texture(uNoise, p.xy * 3.1).g);
  }
  vec3 droplets = vec3(0.55, 0.56, 0.57) * (uAmbient.rgb * 0.6 + uSunColor.rgb * 0.03 + vec3(0.32, 0.31, 0.29));   // lit by the shop's ceiling
  float fog = clamp(mist, 0.0, 1.0) * 0.72;
  vec3 colour = mirror * fresnel + glint + body * cover;
  fragColor = vec4(colour * (1.0 - fog) + droplets * fog, cover + (1.0 - cover) * fog);
}
