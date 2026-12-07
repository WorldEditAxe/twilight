#version 320 es
// Light in the air, at half resolution: marches each pixel's ray through the haze and the river mist, asking the
// shadow map at every step whether the sun reaches that point. Where trees stand in the light, that leaves shafts.
// Output: rgb the light scattered towards the eye, a how much of what is behind still comes through; and the
// distance the pixel was computed for (the full-size pass picks samples of its own depth).
#include "frame.glsl"
#include "lighting.glsl"
#include "fog.glsl"

layout(binding = 0) uniform sampler2D uDistance;

in vec2 vUv;
layout(location = 0) out vec4 outFog;
layout(location = 1) out vec4 outDistance;

float lit(vec3 p, float dist) {
  int c = dist < uCascades.x ? 0 : dist < uCascades.y ? 1 : 2;
  vec4 s = uShadow[c] * vec4(p, 1.0);
  return texture(uShadowMap, vec4(s.xy, float(c), s.z));
}

void main() {
  float dist = textureLod(uDistance, vUv, 0.0).r;
  vec3 far = worldFromDepth(vUv, 1.0);
  vec3 dir = normalize(far - uCamera.xyz);
  float mu = dot(dir, uSun.xyz);
  float phase = hazePhase(mu);
  vec3 sun = uSunColor.rgb * phase;
  vec3 sky = ambientDiffuse(vec3(0.0, 1.0, 0.0)) * (1.0 / (4.0 * PI)) * 2.2;

  // March the near part; steps grow with distance.
  float reach = min(dist, 110.0);
  int steps = uWind.w > 0.5 ? 18 : 10;
  float dither = ditherNoise(gl_FragCoord.xy * 2.0);
  vec3 scattered = vec3(0.0);
  float through = 1.0;
  float t0 = 0.0;
  for (int i = 0; i < steps; i++) {
    float f1 = (float(i) + 1.0) / float(steps);
    float t1 = reach * f1 * f1;
    float t = mix(t0, t1, dither);
    vec3 p = uCamera.xyz + dir * t;
    float density = hazeDensity(p.y) + mistDensity(p);
    float seg = t1 - t0;
    float visible = lit(p, t);
    vec3 light = sun * visible + sky;
    float tr = exp(-density * seg);
    scattered += through * (1.0 - tr) * light;
    through *= tr;
    t0 = t1;
  }
  // Beyond that, the haze alone, taken as two thirds sunlit (far slopes, the air above the trees).
  if (dist > reach) {
    float len = min(dist, 6000.0) - reach;
    float tr = exp(-hazeDepth(uCamera.xyz + dir * reach, dir, len));
    scattered += through * (1.0 - tr) * (sun * 0.5 + sky);
    through *= tr;
  }
  outFog = vec4(scattered, through);
  outDistance = vec4(dist);
}
