#version 460 core
// Koi: white, orange-red and black in patches unique to each fish; the small fish are silver-olive. Lit through the
// water (absorbed, with caustics on their backs) and seen through it.
#include "common.glsl"

in vec3 vWorld;
in vec3 vNormal;
in vec3 vBody;
in vec2 vParams;
out vec4 fragColor;

void main() {
  vec3 P = vWorld;
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uEye.xyz - P);
  if (dot(N, V) < 0.0) N = -N;
  float seed = vParams.x;
  Surface s;
  s.translucency = 0.0;
  s.ao = 1.0;
  s.f0 = 0.05;
  s.rough = 0.35;
  s.N = N;
  if (vParams.y < 0.5) {
    vec2 skin = vec2(vBody.x * 0.5, vBody.y * 0.08) + seed * vec2(7.3, 3.1);
    vec4 n = texture(uNoise, skin * 0.55);
    vec4 m = texture(uNoise, skin * 0.9 + 0.5);
    float type = fract(seed * 5.0);
    vec3 white = vec3(0.72, 0.70, 0.64);
    vec3 red = type < 0.75 ? vec3(0.80, 0.14, 0.02) : vec3(0.85, 0.45, 0.04);
    vec3 col = type < 0.12 ? red : white;
    col = mix(col, red, smoothstep(0.44, 0.5, n.r + (type < 0.45 ? 0.1 : 0.0)));
    if (type > 0.3) col = mix(col, vec3(0.03, 0.03, 0.035), smoothstep(0.60, 0.65, m.g) * step(0.3, type) * step(type, 0.8));
    // The belly is pale; scales catch the light in rows.
    float back = cos(vBody.y);
    col = mix(vec3(0.80, 0.76, 0.68), col, smoothstep(-0.55, 0.1, back));
    float scales = sin(vBody.x * 95.0) * sin(vBody.y * 9.0 + vBody.x * 47.0);
    col *= 0.92 + 0.08 * scales;
    s.albedo = col;
    // Scales: each one a small smooth shield, slimy and glossy in its middle, with a matte seam around it.
    s.N = bumpNormal(P, N, scales, 0.004);
    s.rough = mix(0.5, 0.22, smoothstep(-0.3, 0.6, scales));
    s.ao = 0.85 + 0.15 * smoothstep(-0.8, 0.0, scales);
    if (vBody.z > 0.5) {
      // Fins: thin membrane between rays.
      s.albedo = mix(col, vec3(0.85, 0.8, 0.7), 0.5);
      s.rough = 0.45;
      s.translucency = 0.4;
    }
  } else {
    float back = cos(vBody.y);
    s.albedo = mix(vec3(0.55, 0.58, 0.55), vec3(0.10, 0.14, 0.09), smoothstep(-0.1, 0.6, back));
    // Silver flanks: stacks of guanine crystals in the skin reflect like metal; the back is plain dark skin.
    float silver = 1.0 - smoothstep(-0.1, 0.5, back);
    gMetal = 0.75 * silver;
    s.rough = mix(0.4, 0.22, silver);
    // Their scales are tiny: a fine net across the flanks.
    float fine = sin(vBody.x * 260.0) * sin(vBody.y * 26.0 + vBody.x * 130.0);
    s.N = bumpNormal(P, N, fine, 0.0015);
    s.rough = clamp(s.rough + fine * 0.06, 0.1, 1.0);
    s.ao = 0.85 + 0.15 * smoothstep(-0.8, 0.0, fine);
  }
  markTextured();
  // Under water the sky is only seen through Snell's window, dimmed by the water above.
  gSpecOcc = P.y < 0.0 ? 0.35 : 1.0;
  gSsao = 0.0;
  vec3 color = shade(s, P, V, sunShadowHard(P)) * underwaterSun(P);
  color = waterColumn(color, P, V);
  fragColor = vec4(color, 1.0);
}
