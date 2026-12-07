#version 460 core
// The environment map, second layer. sky.frag has just drawn space, the planet and the rings into this cube face
// (without the sun: it is a light of its own in shade()). This adds what else lights the garden from all around,
// blended over it (GL_ONE, GL_SRC_ALPHA: this colour plus alpha times the sky):
//   above the horizon  the glow of the dome's air, strongest low down where a ray crosses most of it
//   below              the island itself: grass and earth as the sun and the sky light them. Without it the lower
//                      half would be the black of space, and nothing would pick up green from the lawn.
#include "common.glsl"

in vec2 vUv;
out vec4 fragColor;

void main() {
  vec2 ndc = vUv * 2.0 - 1.0;
  vec3 d = normalize(uCamFwd.xyz + uCamRight.xyz * ndc.x * uCamRight.w + uCamUp.xyz * ndc.y * uCamUp.w);
  float sky = smoothstep(-0.10, 0.05, d.y);

  // The air. (uAmbient is the dome's light on a surface facing up; the shape below averages to 1 over such a surface.)
  float low = 1.0 - saturate(d.y);
  vec3 air = uAmbient.rgb * (0.85 + 0.9 * low * low);
  float mu = dot(d, uSunDir.xyz);
  air += uSunColor.rgb * vec3(1.0, 0.82, 0.60) * pow(saturate(mu), 9.0) * 0.022;

  // The ground: lawn with patches of earth, seen from about the island's middle, lit by the sun (three quarters of it:
  // the rest is in the trees' shade), the dome and the planet.
  vec2 at = d.xz / max(-d.y, 0.12);
  vec4 n = texture(uNoise, at * 0.035 + 0.2);
  vec3 albedo = mix(vec3(0.055, 0.085, 0.030), vec3(0.085, 0.10, 0.045), n.g);
  albedo = mix(albedo, vec3(0.16, 0.13, 0.085), smoothstep(0.5, 0.8, n.r) * 0.7);
  vec3 light = uSunColor.rgb * saturate(uSunDir.y) * 0.75 + uAmbient.rgb + uPlanetColor.rgb * saturate(uPlanetDir.y * 0.6 + 0.4);
  vec3 ground = albedo * light;

  fragColor = vec4(mix(ground, air, sky), sky);
}
