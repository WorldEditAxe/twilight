#version 460 core
// Water. Above: small waves from scrolling noise and from the rings fish and swimmers leave; the mirror pass's image
// by Fresnel; the scene behind (already tinted by the water's depth where it was drawn) refracted; the sun's glitter;
// foam lapping at the shore and streaks where the stream runs. From below: Snell's window onto the sky, and the lake's
// own depths mirrored outside it.
#include "common.glsl"

layout(binding = 3) uniform sampler2D uReflection;
layout(binding = 4) uniform sampler2D uScene;
uniform vec4 uStream;   // xy: the stream's direction, zw: where it leaves the island

in vec3 vWorld;
in float vDepth;
out vec4 fragColor;

void main() {
  if (vDepth < -0.02) discard;
  float t = uEye.w;
  vec3 P = vWorld;
  vec3 toEye = uEye.xyz - P;
  float dist = length(toEye);
  vec3 V = toEye / dist;
  vec2 w = uWind.xy;
  float gust = uWind.z;

  // How much this water runs: nothing in the lake, fast in the stream.
  float running = smoothstep(16.5, 21.0, length(P.xz));
  vec2 s1 = texture(uNoise, P.xz * 0.045 + w * t * 0.011).rg - 0.5;
  vec2 s2 = texture(uNoise, P.xz * 0.117 - w.yx * t * 0.017 + 0.3).rg - 0.5;
  vec2 s3 = texture(uNoise, P.xz * 0.33 + vec2(t * 0.031, -t * 0.023)).rg - 0.5;
  vec2 slope = (s1 * 1.3 + s2 * 0.8) * (0.07 + 0.2 * gust) + s3 * (0.05 + 0.1 * gust);
  vec2 flow = P.xz * 0.4 - uStream.xy * t * 0.5;
  vec2 s4 = texture(uNoise, flow).rg + texture(uNoise, flow * 2.3 + 0.5).rg - 1.0;
  slope += s4 * 0.4 * running;
  for (int i = 0; i < 8; i++) {
    vec4 rp = uRipples[i];
    float age = t - rp.z;
    if (rp.w <= 0.0 || age < 0.0 || age > 7.0) continue;
    vec2 d = P.xz - rp.xy;
    float r = length(d) + 1e-3;
    float front = age * 0.75 + 0.15;
    float env = rp.w * exp(-age * 0.55) * exp(-pow((r - front) / (0.35 + age * 0.12), 2.0)) / (1.0 + r * 0.6);
    slope += d / r * cos((r - front) * 11.0) * env * 0.9;
  }
  vec3 N = normalize(vec3(-slope.x, 1.0, -slope.y));
  vec2 screen = gl_FragCoord.xy * uRes.zw;
  float shadow = sunShadowHard(P + vec3(0.0, 0.05, 0.0));
  vec3 color;

  if (uPass.y < 0.5) {
    float NdotV = max(dot(N, V), 0.0);
    float fresnel = 0.02 + 0.98 * pow(1.0 - NdotV, 5.0);
    float calm = 1.0 / (1.0 + dist * 0.04);
    // The mirror pass's image; where the ripples push the lookup off its edge, and far away where a pixel holds many
    // ripples, the prefiltered sky stands in for it (the same map every other surface reflects).
    vec2 mirrorUv = screen + N.xz * 0.06 * calm;
    vec2 off = max(-mirrorUv, mirrorUv - 1.0);
    float missing = max(smoothstep(-0.02, 0.01, max(off.x, off.y)), smoothstep(90.0, 220.0, dist));
    vec3 reflection = texture(uReflection, clamp(mirrorUv, vec2(0.002), vec2(0.998))).rgb;
    float ripple = 0.10 + 0.12 * gust + 0.25 * running;   // the surface's roughness, from how choppy it is
    if (missing > 0.0) reflection = mix(reflection, envLookup(reflect(-V, N), ripple * uIbl.x), missing);
    // The scene through the surface: bent more where the water is deeper.
    vec2 bend = N.xz * 0.035 * calm * saturate(vDepth * 1.2);
    vec3 below = texture(uScene, clamp(screen + bend, vec2(0.002), vec2(0.998))).rgb;
    color = mix(below, reflection, fresnel);
    // Glitter: the sun on facets steeper than the smooth surface.
    vec3 Ng = normalize(vec3(-slope.x * 1.6 - s3.x * 0.35, 1.0, -slope.y * 1.6 - s3.y * 0.35));
    // The same microfacet lobe as everything else (water: F0 0.02), on the facet's normal. (The planet's glitter
    // is in the mirror image already.)
    vec3 F;
    color += uSunColor.rgb * shadow * specularLight(Ng, V, uSunDir.xyz, ripple * ripple + SUN_SPREAD, vec3(0.02), F);

    // Foam: a lapping line at the shore, streaks and froth in the stream.
    vec3 light = uSunColor.rgb * (0.25 + 0.6 * shadow) + uAmbient.rgb * 2.0 + uPlanetColor.rgb;
    float lap = vDepth - 0.035 - 0.03 * sin(t * 0.9 + s1.x * 9.0 + P.x * 0.5);
    float foam = smoothstep(0.05, 0.0, lap) * smoothstep(0.35, 0.6, texture(uNoise, P.xz * 0.9 + t * 0.02).r) * 0.55;
    float froth = running * smoothstep(0.52, 0.8, texture(uNoise, flow * 0.8).r + texture(uNoise, flow * 2.9).g * 0.4 - 0.1);
    froth *= 0.35 + 0.65 * smoothstep(10.0, 0.0, length(P.xz - uStream.zw));
    foam = max(foam, froth * 0.8);
    color = mix(color, light * 0.55, foam);
  } else {
    // From below.
    vec3 Nd = -N;
    vec3 refr = refract(-V, Nd, 1.333);
    float fogDepth = max(-uEye.y, 0.0);
    vec3 deep = WATER_TINT * 2.5 * (uSunColor.rgb * 0.5 + uAmbient.rgb * 2.0 + uPlanetColor.rgb) * exp(-WATER_ABSORB * fogDepth);
    if (dot(refr, refr) < 0.01) {
      color = deep * 0.8;
    } else {
      float cosT = abs(refr.y);
      float fresnel = 0.02 + 0.98 * pow(1.0 - cosT, 5.0);
      vec3 above = texture(uScene, clamp(screen + N.xz * 0.12, vec2(0.002), vec2(0.998))).rgb;
      // Where the scene behind is the lake's own bed or a fish (nearer than the surface) there is no sky to see.
      color = mix(above, deep, fresnel);
      color += uSunColor.rgb * pow(max(dot(refr, uSunDir.xyz), 0.0), 180.0) * 10.0 * shadow;
    }
  }
  fragColor = vec4(color, 1.0);
}
