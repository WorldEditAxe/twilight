// Light on a surface: the sun through the cascaded shadow maps, and the sky and surroundings from the cube maps.

layout(binding = 9) uniform sampler2DArrayShadow uShadowMap;
layout(binding = 10) uniform samplerCube uIrradiance;
layout(binding = 11) uniform samplerCube uEnvironment;
layout(binding = 12) uniform sampler2D uBrdf;
const float ENVIRONMENT_LEVELS = 6.0;

const vec2 DISC[8] = vec2[8](
  vec2(-0.326, -0.406), vec2(-0.840, -0.074), vec2(-0.696, 0.457), vec2(-0.203, 0.621),
  vec2(0.962, -0.195), vec2(0.473, -0.480), vec2(0.519, 0.767), vec2(0.185, -0.893));

float shadowCascade(int cascade, vec3 world, vec3 normal, float spread, float turn) {
  // Step off the surface (more in the coarser cascades) so it does not shade itself.
  float texel = cascade == 0 ? 0.02 : cascade == 1 ? 0.07 : 0.3;
  vec3 p = world + normal * texel * 1.6 + uSun.xyz * texel * 1.2;
  vec4 s = uShadow[cascade] * vec4(p, 1.0);
  float c = cos(turn), sn = sin(turn);
  mat2 rot = mat2(c, sn, -sn, c);
  float sum = 0.0;
  int taps = uWind.w > 0.5 ? 8 : 4;
  for (int i = 0; i < taps; i++) {
    vec2 o = rot * DISC[i] * spread * uCascades.w;
    sum += texture(uShadowMap, vec4(s.xy + o, float(cascade), s.z));
  }
  return sum / float(taps);
}

/** 1 in sunlight .. 0 in shadow. `dither` (0..1) turns the sampling pattern and hides the seams between cascades. */
float sunShadow(vec3 world, vec3 normal, float dither) {
  float dist = distance(world, uCamera.xyz);
  float turn = dither * 6.2832;
  // Leave each cascade a little early, at a dithered distance.
  float d = dist * (1.0 + 0.12 * dither);
  if (d < uCascades.x) return shadowCascade(0, world, normal, 2.2, turn);
  if (d < uCascades.y) return shadowCascade(1, world, normal, 1.7, turn);
  if (d < uCascades.z) return mix(shadowCascade(2, world, normal, 1.3, turn), 1.0, smoothstep(0.85, 1.0, dist / uCascades.z));
  return 1.0;
}

vec3 ambientDiffuse(vec3 n) {
  return texture(uIrradiance, n).rgb;
}

vec3 ambientSpecular(vec3 n, vec3 v, float roughness, vec3 f0) {
  float nv = max(dot(n, v), 1e-3);
  vec3 r = reflect(-v, n);
  vec3 env = textureLod(uEnvironment, r, roughness * (ENVIRONMENT_LEVELS - 1.0)).rgb;
  vec2 ab = texture(uBrdf, vec2(nv, roughness)).rg;
  return env * (f0 * ab.x + ab.y);
}
