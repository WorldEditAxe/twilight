#version 460 core
// A cherry flower, drawn in its quad: five notched petals, pale at the rim and pink towards the heart, a dark
// centre, stamens with yellow anthers. Petals are thin: the sun shows through them.
#include "common.glsl"

in vec2 vCorner;
in vec3 vWorld;
in vec3 vNormal;
in vec4 vTint;
in float vSeed;
out vec4 fragColor;

void main() {
  Surface s;
  s.rough = 0.55;
  s.ao = 0.8;
  s.f0 = 0.04;
  vec3 V = normalize(uEye.xyz - vWorld);
  vec3 N = normalize(vNormal);
  if (dot(N, V) < 0.0) N = -N;
  if (vTint.a < 0.5) {
    // A twig: fine ringed bark.
    float bark = texture(uNoise, vWorld.xz * 23.0 + vWorld.y * 61.0).g;
    s.albedo = vTint.rgb * (0.7 + 0.6 * bark);
    s.translucency = 0.0;
    s.N = bumpNormal(vWorld, N, bark, 0.002);
    s.rough = 0.7 + 0.25 * bark;
    s.ao = 0.7 + 0.3 * bark;
  } else {
    float r = length(vCorner);
    float a = atan(vCorner.y, vCorner.x) + vSeed;
    float k = abs(fract(a / TAU * 5.0) - 0.5) * 2.0;          // 0 on a petal's axis, 1 between two petals
    float edge = mix(1.0, 0.26, pow(k, 1.7)) - 0.15 * smoothstep(0.13, 0.0, k);   // outline, with the tip's notch
    if (r > edge) discard;
    float along = r / edge;
    vec3 petal = mix(vTint.rgb * vec3(0.92, 0.72, 0.80), vTint.rgb, smoothstep(0.15, 0.8, along));
    petal *= 0.86 + 0.14 * (1.0 - k) + 0.05 * sin(a * 25.0) * along;   // each petal cups; faint veins
    petal = mix(vec3(0.50, 0.11, 0.22), petal, smoothstep(0.10, 0.24, r));
    // Stamens: fine threads from the heart, an anther at the end of each.
    float thread = smoothstep(0.75, 0.97, cos(a * 11.0)) * step(r, 0.40);
    petal = mix(petal, vec3(0.80, 0.55, 0.62), thread * 0.6);
    float anther = smoothstep(0.80, 0.97, cos(a * 11.0)) * smoothstep(0.08, 0.0, abs(r - 0.40));
    petal = mix(petal, vec3(0.85, 0.66, 0.16), anther);
    s.albedo = petal;
    s.translucency = 0.7;
    // Each petal is a shallow cup, deepest at the heart: the relief, the shade in the heart and a satin sheen on the lobes.
    float cup = (1.0 - k) * along;
    s.N = bumpNormal(vWorld, N, cup, 0.004);
    s.rough = mix(0.7, 0.45, cup);
    s.ao = mix(0.5, 1.0, smoothstep(0.08, 0.5, r));
  }
  gSsao = 0.0;
  gReflections = 0.0;
  markTextured();
  vec3 color = shade(s, vWorld, V, mix(sunShadow(vWorld, N * 1.5), 1.0, 0.2 * uSunColor.w));
  fragColor = vec4(color, 1.0);
}
