#version 460 core
// Stone. On the island: granite with lichen and moss on what faces up, dark and wet at the waterline. In the belt:
// dusty regolith with craters of noise, lit hard by the sun with only planetshine in the shadows.
#include "common.glsl"

in vec3 vWorld;
in vec3 vLocal;
in vec3 vNormal;
in vec3 vLocalNormal;
in vec2 vKindSeed;
out vec4 fragColor;

void main() {
  markTextured();   // every branch below has its albedo, roughness, normal detail and occlusion (coverage view)
  vec3 P = vWorld;
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uEye.xyz - P);
  bool asteroid = vKindSeed.x > 0.5;
  float scale = asteroid ? 0.02 : 0.45;
  vec3 w = pow(abs(normalize(vLocalNormal)), vec3(3.0));
  w /= w.x + w.y + w.z;
  vec4 n1 = texture(uNoise, vLocal.zy * scale) * w.x + texture(uNoise, vLocal.xz * scale) * w.y + texture(uNoise, vLocal.xy * scale) * w.z;
  vec4 n2 = texture(uNoise, vLocal.zy * scale * 5.0) * w.x + texture(uNoise, vLocal.xz * scale * 5.0) * w.y + texture(uNoise, vLocal.xy * scale * 5.0) * w.z;
  Surface s;
  s.translucency = 0.0;
  s.f0 = 0.04;
  s.N = normalize(N + (n2.rgb - 0.5) * 0.7);
  if (asteroid) {
    float tone = mix(0.6, 1.2, vKindSeed.y);
    s.albedo = mix(vec3(0.10, 0.09, 0.085), vec3(0.30, 0.27, 0.24), n1.r) * tone * (0.7 + 0.6 * n2.g);
    s.albedo *= 1.0 - 0.4 * smoothstep(0.35, 0.6, n1.b);
    s.rough = 0.86 + 0.12 * n2.r;
    s.ao = 0.7 + 0.3 * n1.g;
    // No air out there: the sun (when the planet does not hide it), planetshine, starlight.
    vec3 sun = vec3(1.0, 0.96, 0.9) * 5.0 * uSunDir.w;
    float ndl = saturate(dot(s.N, uSunDir.xyz));
    vec3 color = s.albedo * (sun * ndl * (0.6 + 0.4 * ndl) + uPlanetColor.rgb * 1.6 * saturate(dot(s.N, uPlanetDir.xyz) * 0.7 + 0.3) + vec3(0.012, 0.014, 0.02));
    fragColor = vec4(color, 1.0);
    return;
  }
  clipMirror(P);
  s.albedo = mix(vec3(0.09, 0.088, 0.085), vec3(0.27, 0.255, 0.235), n1.r) * (0.6 + 0.8 * n2.r);
  s.albedo = mix(s.albedo, vec3(0.24, 0.16, 0.10), smoothstep(0.6, 0.85, n1.b) * 0.4);
  // Roughness follows what the stone is made of: feldspar and quartz crystals (the pale grains) are smoother than
  // the weathered matrix, lichen is a dry crust, moss a matte cushion.
  float crystal = smoothstep(0.55, 0.8, n2.r);
  s.rough = mix(0.9, 0.62, crystal);
  float lichen = smoothstep(0.66, 0.82, n2.g);
  s.albedo = mix(s.albedo, vec3(0.30, 0.31, 0.25), lichen * 0.45);
  s.rough = mix(s.rough, 0.95, lichen * 0.8);
  float moss = smoothstep(0.4, 0.8, N.y * 0.7 + n1.g * 0.6 - 0.15);
  s.albedo = mix(s.albedo, mix(vec3(0.022, 0.05, 0.012), vec3(0.07, 0.11, 0.028), n2.r), moss * 0.9);
  s.rough = mix(s.rough, 0.96, moss);
  // Water: soaked dark and mirror-smooth at the lake's level, with a damp band above it that the stone's pores make
  // ragged; moss holds water without shining.
  float wet = smoothstep(0.14, 0.0, P.y);
  float damp = smoothstep(0.34 + 0.3 * n1.r, 0.05, P.y);
  s.albedo *= mix(1.0, 0.5, max(wet, damp * 0.7));
  s.rough = mix(s.rough, 0.5, damp * (1.0 - moss * 0.7));
  s.rough = mix(s.rough, 0.16, wet * (1.0 - moss * 0.6));
  s.f0 = mix(0.04, 0.03, wet);   // (a film of water: 0.02; stone under it shows through)
  // Pits and the joints between grains hold shadow; so does whatever faces down.
  float pits = smoothstep(0.42, 0.18, n2.b) * 0.35 + smoothstep(0.35, 0.1, n1.a) * 0.3;
  s.albedo *= 1.0 - 0.5 * pits;
  s.ao = (0.55 + 0.45 * smoothstep(-0.4, 0.5, N.y)) * (1.0 - pits);
  gGeomN = N;
  gSpecOcc = P.y < 0.0 ? 0.35 : 1.0;
  vec3 color = shade(s, P, V, sunShadow(P, N));
  if (P.y < 0.0) color *= mix(vec3(1.0), underwaterSun(P), saturate(-P.y * 3.0));
  color = waterColumn(color, P, V);
  fragColor = vec4(color, 1.0);
}
