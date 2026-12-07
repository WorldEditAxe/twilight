#version 320 es
// Lights the G-buffer: sun with shadows, sky light, light through leaves, caustics on the river bed; draws the sky
// where there is no surface. Also writes the distance of every pixel (the water and the mist need it).
#include "frame.glsl"
#include "brdf.glsl"
#include "sky.glsl"
#include "lighting.glsl"
#include "water.glsl"

layout(binding = 0) uniform sampler2D uAlbedo;
layout(binding = 1) uniform sampler2D uNormal;
layout(binding = 2) uniform sampler2D uDepthTex;
layout(binding = 3) uniform sampler2D uOcclusion;

uniform int uDebug;
in vec2 vUv;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outDistance;

void main() {
  float depth = texture(uDepthTex, vUv).r;
  vec3 world = worldFromDepth(vUv, depth);
  vec3 toEye = uCamera.xyz - world;
  float dist = length(toEye);
  vec3 v = toEye / dist;
  outDistance = vec4(depth >= 1.0 ? 1e5 : dist);
  if (depth >= 1.0) {
    vec3 d = -v;
    vec3 sky = skyColor(d);
    // The sun's disc, dimmed and reddened by the long path through the air.
    float mu = dot(d, uSun.xyz);
    sky += uSunColor.rgb * 22.0 * smoothstep(0.99985, 0.99995, mu);
    outColor = vec4(sky, 1.0);
    return;
  }
  vec4 a = texture(uAlbedo, vUv);
  vec4 g = texture(uNormal, vUv);
  vec3 albedo = a.rgb * a.rgb;
  float roughness = a.a;
  vec3 n = octDecode(g.xy);
  float kind = g.a;
  bool thin = kind > 0.16 && kind < 0.84;
  float dither = ditherNoise(gl_FragCoord.xy);
  float screenAo = texture(uOcclusion, vUv).r;
  float ao = g.z * mix(screenAo, 1.0, kind > 0.84 ? 1.0 : 0.0);

  vec3 l = uSun.xyz;
  float shadow = sunShadow(world, thin ? l : n, dither);
  vec3 sun = uSunColor.rgb * shadow;

  // The river: below its surface the sun arrives refracted, dimmed and gathered into moving lines of light.
  vec4 river = riverAt(world.z);
  float below = river.y - world.y;
  bool wet = below > 0.0 && abs(world.x - river.x) < river.z + 0.3;
  if (wet) {
    sun *= exp(-below * vec3(0.5, 0.28, 0.4)) * (0.35 + 1.5 * caustics(world, below));
    roughness = 1.0;                            // no glints under water: the surface above reflects, not the bed
  }

  vec3 f0 = vec3(0.04);
  vec3 color = shadeDirect(n, v, l, albedo, roughness, f0, sun);
  if (thin) {
    // A leaf lit from behind glows in its own colour, strongest when we look towards the sun through it.
    float through = max(-dot(n, l), 0.0);
    float glow = pow(max(dot(-v, l), 0.0), 3.0);
    vec3 tint = pow(albedo, vec3(0.75)) * vec3(1.15, 1.0, 0.55);
    float amount = kind < 0.5 ? 0.85 : 0.5;
    // Deep in a crown a leaf is still reached by light the leaves around it have passed on.
    vec3 passed = uSunColor.rgb * max(shadow, 0.22 * g.z * smoothstep(0.0, 0.25, l.y));
    color += tint * passed * (through * (0.5 + 0.9 * glow) + 0.12 * glow) * amount / PI * 1.6;
  }
  // Sky and surroundings. A thin leaf takes light on both faces.
  vec3 irradiance = ambientDiffuse(n);
  if (thin) irradiance = mix(irradiance, ambientDiffuse(-n), 0.4);
  if (kind > 0.5 && kind < 0.84) {
    // Grass: thin blades among thin blades. Sky light reaches down between them and through them, so a tuft is lit by
    // the whole sky above it, not by the little each blade's own face sees.
    irradiance = mix(irradiance, ambientDiffuse(vec3(0.0, 1.0, 0.0)), 0.75) * 1.5;
    ao = mix(ao, 1.0, 0.55);
  }
  vec3 kd = 1.0 - fresnelRough(max(dot(n, v), 0.0), f0, roughness);
  color += (kd * albedo * irradiance + ambientSpecular(n, v, roughness, f0) * (wet ? 0.0 : 1.0)) * ao;
  outColor = vec4(color, 1.0);
  if (uDebug == 1) outColor.rgb = albedo;
  if (uDebug == 2) outColor.rgb = n * 0.5 + 0.5;
  if (uDebug == 3) outColor.rgb = vec3(shadow);
  if (uDebug == 4) outColor.rgb = vec3(ao);
  if (uDebug == 5) outColor.rgb = irradiance * 0.3;
}
