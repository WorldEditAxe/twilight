#version 460 core
// Particles without state: every one is a quad whose place is a function of its number and the time.
//   uKind 0  petals falling from the great tree (opaque, lit, tumbling)
//         1  fireflies over the meadow at night
//         2  the waterfall's spray, dissolving below the island      3  its drops, glinting
//         4  motes drifting in the lake (only seen from under water)  5  pollen in the sunlight
#include "common.glsl"

uniform int uKind;
uniform vec4 uOrigin;   // petals: the crown (xyz) and its radius; spray: the waterfall's lip (xyz), width
uniform vec4 uDir;      // spray: xy the direction the stream leaves in

out vec2 vCorner;
out vec4 vColor;       // premultiplied; a = 0 adds light
out vec3 vWorld;
out vec3 vNormal;

void main() {
  float id = float(gl_InstanceID);
  vec4 r = vec4(hash11(id * 1.37 + 0.3), hash11(id * 2.11 + 7.1), hash11(id * 3.71 + 1.9), hash11(id * 5.03 + 4.4));
  vec2 c = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)) * 2.0 - 1.0;
  float time = uEye.w;
  vec3 p;
  vec3 ax = uCamRight.xyz, ay = uCamUp.xyz;
  float size = 0.05;
  vColor = vec4(0.0);
  vNormal = vec3(0.0, 1.0, 0.0);

  if (uKind == 0) {
    float T = 15.0 + 9.0 * r.x;
    float t = fract(time / T + r.y);
    float cycle = floor(time / T + r.y);
    vec3 h = hash33(vec3(id, cycle, 5.0));
    float R = uOrigin.w;
    vec3 start = uOrigin.xyz + (h - 0.5) * vec3(R * 1.9, R * 0.6, R * 1.9);
    float fall = 1.0 + 0.7 * r.z;
    vec2 w = uWind.xy * (1.2 + 2.2 * uWind.z);
    float age = t * T;
    p = start + vec3(w.x * age * 0.55, -fall * age, w.y * age * 0.55);
    p.xz += vec2(sin(age * 1.7 + r.w * 20.0), cos(age * 1.3 + r.x * 20.0)) * 0.45;
    float ground = groundApprox(p.xz) + 0.03;
    size = 0.022 * (0.7 + 0.6 * r.w) * smoothstep(0.0, 0.04, t) * step(ground, p.y);
    // Tumbling: the petal's plane turns around two axes.
    float a = age * (2.0 + 3.0 * r.z) + r.w * 9.0, b = age * (1.3 + 2.0 * r.x);
    ax = vec3(cos(a), sin(a) * sin(b), sin(a) * cos(b));
    ay = normalize(cross(ax, vec3(sin(b * 0.7), cos(b * 0.7), 0.3)));
    vNormal = normalize(cross(ax, ay));
    vColor = vec4(0.92, 0.66 + 0.12 * r.x, 0.74 + 0.08 * r.z, 1.0);
  } else if (uKind == 1) {
    float a = r.x * TAU, rad = 19.0 + 30.0 * r.y;
    vec3 base = vec3(cos(a) * rad, 0.0, sin(a) * rad);
    base.y = groundApprox(base.xz) + 0.4 + 1.6 * r.z;
    p = base + vec3(sin(time * 0.31 + r.w * 30.0) * 1.6 + sin(time * 0.83 + r.x * 9.0) * 0.5,
                    sin(time * 0.47 + r.y * 20.0) * 0.5,
                    cos(time * 0.27 + r.z * 30.0) * 1.6 + cos(time * 0.71 + r.w * 9.0) * 0.5);
    float blink = pow(max(0.0, sin(time * (0.9 + r.z) + r.w * 40.0)), 3.0);
    size = 0.035;
    vColor = vec4(vec3(0.55, 1.0, 0.22) * 14.0 * blink * uPlanetColor.w, 0.0);
  } else if (uKind == 2 || uKind == 3) {
    bool drop = uKind == 3;
    float T = drop ? 5.5 : 7.0 + 3.0 * r.x;
    float t = fract(time / T + r.y);
    float age = t * T;
    vec3 out2 = vec3(uDir.x, 0.0, uDir.y);
    vec3 side = vec3(-uDir.y, 0.0, uDir.x);
    float speed = 1.6 + 1.6 * r.z;
    float down = drop ? 0.5 * 3.2 * age * age : 4.5 * (age + 1.4 * exp(-age / 1.4) - 1.4);   // mist reaches a terminal speed
    p = uOrigin.xyz + side * (r.w - 0.5) * uOrigin.w + out2 * (speed * age * (drop ? 1.0 : 0.6) + 0.3) - vec3(0.0, down + 0.2, 0.0);
    p += (hash33(vec3(id, 1.0, 2.0)) - 0.5) * (drop ? 0.5 : 1.0 + age * 0.9);
    p.xz += uWind.xy * age * age * (drop ? 0.02 : 0.12);
    float fade = smoothstep(0.0, 0.06, t) * (1.0 - smoothstep(0.45, 1.0, t));
    vec3 light = uSunColor.rgb * 0.55 + uAmbient.rgb * 1.6 + uPlanetColor.rgb;
    if (drop) {
      size = 0.012 + 0.02 * r.x;
      float glint = pow(hash11(id + floor(time * 9.0)), 6.0);
      vColor = vec4(light * (0.3 + 3.0 * glint), 1.0) * 0.7 * fade;
    } else {
      size = 0.5 + 2.6 * t + 0.6 * r.w;
      vColor = vec4(light * 0.5, 1.0) * 0.03 * fade;
    }
  } else if (uKind == 4) {
    vec3 cell = hash33(vec3(id, 3.0, 9.0));
    vec3 drift = vec3(sin(time * 0.1 + r.x * 9.0), time * 0.02, cos(time * 0.13 + r.y * 9.0)) * 0.3;
    p = uEye.xyz + (fract(cell + drift * 0.1 - uEye.xyz / 9.0) - 0.5) * 9.0;
    size = (0.008 + 0.014 * r.z) * step(p.y, -0.06) * uPass.y;
    vColor = vec4(vec3(0.7, 0.9, 0.85) * (uSunColor.rgb * 0.3 + uAmbient.rgb), 1.0) * 0.35;
  } else {
    vec3 cell = hash33(vec3(id, 6.0, 2.0));
    vec3 drift = vec3(uWind.x, -0.15, uWind.y) * time * 0.02 + vec3(sin(time * 0.2 + r.x * 9.0), sin(time * 0.17 + r.z * 5.0), cos(time * 0.23 + r.y * 9.0)) * 0.02;
    p = uEye.xyz + (fract(cell + drift - uEye.xyz / 14.0) - 0.5) * 14.0;
    float inside = step(length(p - DOME_CENTRE), DOME_RADIUS) * step(0.05, p.y) * (1.0 - uPass.y);
    vec3 V = normalize(p - uEye.xyz);
    float forward = 0.15 + pow(saturate(dot(V, uSunDir.xyz)), 4.0) * 1.6;
    size = (0.006 + 0.008 * r.z) * inside;
    vColor = vec4(uSunColor.rgb * forward * 0.5 * (0.5 + 0.5 * sin(time * (1.0 + r.w * 2.0) + r.x * 30.0)), 0.0);
  }
  vec3 world = p + (ax * c.x + ay * c.y) * size;
  vCorner = c;
  vWorld = world;
  gl_Position = uViewProj * vec4(world, 1.0);
}
