#version 460 core
// Wood smoke from a roof: soft puffs made from gl_InstanceID alone. Each rises from the vent, slows, widens, leans
// with the wind and thins out; a fire that is being kept (the hearth, the farmhouse's stove) never stops.
#include "common.glsl"

uniform vec4 uOrigin;   // xyz: the vent, w: how much smoke (0..1)

out vec2 vCorner;
out float vFade;
out vec3 vWorld;

void main() {
  vec2 c = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)) * 2.0 - 1.0;
  float id = float(gl_InstanceID);
  float seed = hash11(id * 1.37 + uOrigin.x);
  float age = fract(uEye.w * 0.055 + id / 36.0 + seed * 0.03);
  float rise = 7.5 * (1.0 - exp(-age * 2.2));
  vec2 wind = uWind.xy * (0.4 + uWind.z) * 5.0 * age * age;
  vec2 curl = vec2(sin(age * 9.0 + seed * 40.0 + uEye.w * 0.4), cos(age * 7.0 + seed * 23.0 + uEye.w * 0.3)) * (0.08 + 0.5 * age);
  vec3 centre = uOrigin.xyz + vec3(wind.x + curl.x, rise, wind.y + curl.y);
  float size = 0.22 + 1.9 * sqrt(age);
  vec3 p = centre + (uCamRight.xyz * c.x + uCamUp.xyz * c.y) * size * 0.5;
  vCorner = c;
  vFade = smoothstep(0.0, 0.06, age) * pow(1.0 - age, 1.6) * uOrigin.w;
  vWorld = p;
  gl_Position = uViewProj * vec4(p, 1.0);
}
