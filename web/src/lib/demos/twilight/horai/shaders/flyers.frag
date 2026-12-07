#version 460 core
#include "common.glsl"
in vec3 vColor;
in vec3 vWorld;
in vec3 vNormal;
out vec4 fragColor;
void main() {
  clipMirror(vWorld);
  Surface s;
  s.albedo = vColor;
  // The face's normal from the surface's own derivatives; far away a wing is smaller than a pixel and has none
  // (normalizing nothing would give NaN, which bloom turns into a white star).
  vec3 face = cross(dFdx(vWorld), dFdy(vWorld));
  s.N = dot(face, face) > 1e-16 ? normalize(face) : normalize(vNormal);
  vec3 V = normalize(uEye.xyz - vWorld);
  if (dot(s.N, V) < 0.0) s.N = -s.N;
  // Feathers and wing scales: matte, with a faint sheen that follows the barbs (stripes along the wing).
  float barbs = texture(uNoise, vWorld.xz * 9.0 + vWorld.y * 5.0).b;
  s.rough = 0.55 + 0.3 * barbs;
  s.albedo *= 0.85 + 0.3 * barbs;
  s.N = bumpNormal(vWorld, s.N, barbs, 0.002);
  s.ao = 0.8 + 0.2 * barbs;
  markTextured();
  gSsao = 0.0;
  gReflections = 0.0;
  s.translucency = 0.5;
  s.f0 = 0.04;
  // (In the shade of a tree or a roof it is in the shade: one look at the sun's map.)
  fragColor = vec4(shade(s, vWorld, V, sunShadowHard(vWorld)), 1.0);
}
