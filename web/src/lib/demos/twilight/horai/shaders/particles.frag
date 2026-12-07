#version 460 core
// See particles.vert. Petals are cut out and lit like the blossom cards; the rest are soft discs.
#include "common.glsl"

uniform int uKind;
in vec2 vCorner;
in vec4 vColor;
in vec3 vWorld;
in vec3 vNormal;
out vec4 fragColor;

void main() {
  float r = length(vCorner);
  if (uKind == 0) {
    clipMirror(vWorld);
    // A cherry petal: an oval with a notch at its tip.
    vec2 q = vCorner;
    float oval = length(q * vec2(1.35, 1.0));
    float notch = length((q - vec2(0.0, 1.0)) * vec2(2.2, 3.0));
    if (oval > 1.0 || notch < 0.55) discard;
    Surface s;
    s.albedo = vColor.rgb * (0.85 + 0.15 * q.y);
    vec3 V = normalize(uEye.xyz - vWorld);
    s.N = dot(vNormal, V) < 0.0 ? -vNormal : vNormal;
    s.rough = 0.5 + 0.2 * abs(q.x);   // satin along the middle, duller at the curled edges
    // The veins of a petal run from its foot to its edge.
    float veins = 0.5 + 0.5 * sin(q.x * 40.0 / (0.3 + abs(q.y)));
    s.N = bumpNormal(vWorld, s.N, veins, 0.0008);
    s.ao = 0.85 + 0.15 * veins;
    markTextured();
    gSsao = 0.0;
    gReflections = 0.0;
    s.translucency = 0.6;
    s.f0 = 0.04;
    fragColor = vec4(shade(s, vWorld, V, sunShadowHard(vWorld)), 1.0);
    return;
  }
  if (r > 1.0) discard;
  float soft = uKind == 1 ? exp(-r * r * 5.0) : uKind == 3 ? smoothstep(1.0, 0.3, r) : (1.0 - r * r) * (1.0 - r * r);
  fragColor = vColor * soft;
}
