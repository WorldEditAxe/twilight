#version 460 core
#include "common.glsl"
in vec3 vWorld;
in vec3 vNormal;
in vec4 vColor;
out vec4 fragColor;
void main() {
  clipMirror(vWorld);
  // The wings are a shimmer: half their pixels, different ones every frame.
  // (the pattern is on the wing, moving with it and changing as it beats: not a pattern on the screen)
  if (vColor.a < 0.99 && texture(uNoise, vWorld.xz * 61.0 + vWorld.y * 47.0 + fract(uEye.w) * 0.37).b > vColor.a) discard;
  Surface s;
  s.albedo = vColor.rgb;
  s.N = normalize(vNormal);
  vec3 V = normalize(uEye.xyz - vWorld);
  if (dot(s.N, V) < 0.0) s.N = -s.N;
  s.rough = vColor.a < 0.99 ? 0.25 : 0.4;
  // Wings: a net of veins; the body: segments.
  vec4 net = texture(uNoise, vWorld.xz * 60.0 + vWorld.y * 40.0);
  s.N = bumpNormal(vWorld, s.N, net.a, 0.0015);
  s.rough = clamp(s.rough + (net.r - 0.5) * 0.15, 0.1, 1.0);
  s.ao = 0.8 + 0.2 * net.a;
  markTextured();
  s.translucency = vColor.a < 0.99 ? 0.8 : 0.1;
  s.f0 = vColor.a < 0.99 ? 0.08 : 0.06;
  // (In the shade of a tree or a roof it is in the shade: one look at the sun's map.)
  fragColor = vec4(shade(s, vWorld, V, sunShadowHard(vWorld)), 1.0);
}
