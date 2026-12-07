#version 460 core
// The medium between the camera and what it sees, as one pass over the finished scene and its depth.
//   In air: the island keeps a bubble of atmosphere. Along the part of each ray that is inside the bubble the air
//   scatters sunlight (blue to the sides, a warm glare towards the sun), in shafts where the tree and the roofs leave
//   gaps; the bubble's skin shows as a faint rim from outside.
//   Under water: absorption by distance, the lake's own glow, and god rays slanting down from the surface.
#include "common.glsl"

layout(binding = 4) uniform sampler2D uScene;
layout(binding = 5) uniform sampler2D uDepth;

in vec2 vUv;
out vec4 fragColor;

void main() {
  vec3 color = texture(uScene, vUv).rgb;
  float depth = texture(uDepth, vUv).r;
  vec2 ndc = vUv * 2.0 - 1.0;
  vec3 ray = uCamFwd.xyz + uCamRight.xyz * ndc.x * uCamRight.w + uCamUp.xyz * ndc.y * uCamUp.w;
  float len = length(ray);
  vec3 d = ray / len;
  float dist = depth > 0.0 ? uCamFwd.w / depth * len : 1e7;
  vec3 eye = uEye.xyz;
  vec3 L = uSunDir.xyz;
  float mu = dot(d, L);
  float jitter = hash12(gl_FragCoord.xy + fract(uEye.w) * 61.0);

  if (uPass.y > 0.5) {
    float w = min(dist, d.y > 0.0 ? -eye.y / d.y : 1e7);
    float eyeDepth = max(-eye.y, 0.0);
    vec3 through = exp(-(WATER_ABSORB + 0.035) * w);
    vec3 ambient = uSunColor.rgb * 0.5 * saturate(L.y + 0.25) + uAmbient.rgb * 2.2 + uPlanetColor.rgb * 0.8;
    // Looking up it is brighter (the surface is near), looking down it is dark.
    vec3 glow = WATER_TINT * 4.0 * ambient * exp(-WATER_ABSORB * eyeDepth * 0.7) * (0.75 + 0.5 * d.y);
    color = color * through + glow * (1.0 - exp(-w * 0.16));
    // God rays: the sun reaches a sample if nothing shadows it, more where a caustic focuses it.
    float reach = min(w, 16.0);
    vec3 rays = vec3(0.0);
    const int STEPS = 14;
    for (int i = 0; i < STEPS; i++) {
      float t = reach * (float(i) + jitter) / float(STEPS);
      vec3 p = eye + d * t;
      float under = max(-p.y, 0.0);
      vec2 top = p.xz + L.xz / max(L.y, 0.2) * under;   // where this sunbeam entered the lake
      float beam = texture(uNoise, top * 0.11 + uEye.w * vec2(0.013, -0.009)).a;
      beam = pow(1.0 - beam, 5.0) * 2.5 + 0.25;
      rays += exp(-WATER_ABSORB * (under * 1.2 + t)) * beam * sunShadowHard(vec3(top.x, 0.3, top.y) );
    }
    color += rays / float(STEPS) * reach * uSunColor.rgb * WATER_TINT * 0.22 * (0.4 + 0.6 * pow(saturate(mu), 2.0)) * saturate(L.y * 2.0);
    fragColor = vec4(color, 1.0);
    return;
  }

  // The bubbles of air, the first island's and the second's: where this ray is inside each.
  for (int dome = 0; dome < 2; dome++) {
  vec3 oc = eye - (dome == 0 ? DOME_CENTRE : uDome2.xyz);
  float domeRadius = dome == 0 ? DOME_RADIUS : uDome2.w;
  float b = dot(oc, d);
  float c = dot(oc, oc) - domeRadius * domeRadius;
  float disc = b * b - c;
  if (disc > 0.0) {
    float sq = sqrt(disc);
    float t0 = max(-b - sq, 0.0), t1 = min(-b + sq, dist);
    float path = max(t1 - t0, 0.0);
    if (path > 0.0) {
      // Shafts: the share of the path the sun reaches (the first 60 m matter most).
      float lit = 1.0;
      if (uPass.z > 0.5) {
        lit = 0.0;
        const int STEPS = 10;
        float reach = min(path, 70.0);
        for (int i = 0; i < STEPS; i++) {
          vec3 p = eye + d * (t0 + reach * (float(i) + jitter) / float(STEPS));
          lit += sunShadowHard(p);
        }
        lit = mix(lit / float(STEPS), 1.0, saturate((path - reach) / max(path, 1.0)) * 0.6);
      }
      float haze = 1.0 - exp(-path * 0.0011);
      float rayleigh = 0.75 * (1.0 + mu * mu);
      float mie = pow(saturate(mu), 9.0) * 2.2 + pow(saturate(mu), 90.0) * 6.0;
      vec3 air = uSunColor.rgb * (vec3(0.16, 0.36, 0.85) * rayleigh * 0.13 + vec3(1.0, 0.82, 0.60) * mie * 0.10) * (0.2 + 0.8 * lit);
      air += uPlanetColor.rgb * vec3(0.5, 0.7, 1.0) * 0.25 + uAmbient.rgb * 0.3;
      color = color * (1.0 - haze * 0.3) + air * haze;
    }
    // The skin: seen edge-on it gathers into a rim, with a slow shimmer.
    float tSkin = -b - sq > 0.0 ? -b - sq : -b + sq;
    if (tSkin > 0.0 && tSkin < dist) {
      vec3 n = normalize(oc + d * tSkin);
      float grazing = pow(1.0 - abs(dot(n, d)), 5.0);
      float shimmer = 0.6 + 0.4 * texture(uNoise, n.xz * 1.5 + n.y + uEye.w * 0.004).r;
      vec3 tint = mix(vec3(0.35, 0.65, 1.0), vec3(0.75, 0.55, 1.0), n.y * 0.5 + 0.5);
      float sunSide = 0.25 + 0.75 * saturate(dot(n, L) * 0.5 + 0.5);
      color += tint * grazing * shimmer * (uSunColor.rgb * 0.16 * sunSide + uPlanetColor.rgb * 0.3 + 0.006);
    }
  }
  }
  fragColor = vec4(color, 1.0);
}
