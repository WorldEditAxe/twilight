#version 460 core
// A blade: shadowed as its root is (so tufts do not flicker), glowing when the sun is behind it.
#include "common.glsl"

in vec3 vWorld;
in vec3 vRoot;
in vec3 vNormal;
in vec3 vColor;
out vec4 fragColor;

void main() {
  Surface s;
  s.albedo = vColor;
  s.N = normalize(vNormal);
  // Along the blade: the root is dull, dusty and deep among its neighbours; the upper part is clean cuticle, a
  // little glossy, and open to the sky.
  float up = saturate((vWorld.y - vRoot.y) * 3.0);
  s.rough = mix(0.8, 0.44, up);
  s.ao = mix(0.4, 1.0, smoothstep(0.0, 0.7, up));
  gSpecOcc = s.ao * 0.6;   // (its neighbours hide most of the horizon, where a blade's grazing reflections would come from)
  gSsao = 0.0;
  gReflections = 0.0;
  s.translucency = 0.5;
  s.f0 = 0.04;
  vec3 V = normalize(uEye.xyz - vWorld);
  // A blade is folded along its midrib and ribbed lengthways: too fine to see singly, it breaks up the highlight.
  float ribs = 0.5 + 0.5 * sin(dot(vWorld.xz, vec2(830.0, 610.0)));
  s.N = bumpNormal(vWorld, s.N, ribs, 0.0006);
  s.rough = clamp(s.rough + (ribs - 0.5) * 0.12, 0.2, 1.0);
  markTextured();
  vec3 color = shade(s, vWorld, V, sunShadowHard(vRoot + vec3(0.0, 0.25, 0.0)));
  color = waterColumn(color, vWorld, V);
  fragColor = vec4(color, 1.0);
}
