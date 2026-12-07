#version 320 es
// The river's surface, displaced: slow swells that the current carries, and chop where it runs over stones. The
// normal comes from the same heights, so the light follows the shape (water.frag adds the fine ripples on top).
#include "frame.glsl"

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;    // x: 0 away from the falls, 0..1 down a fall, negative: churn below one; yz: the surface's normal
layout(location = 2) in vec2 aUv;        // the direction the water runs (x, z)
layout(location = 3) in vec4 aExtra;     // speed, riffle 0..1, depth, distance from the bank

out vec3 vWorld;
out vec3 vNormal;
out vec2 vFlow;
out vec4 vExtra;
out float vFall;

// Height of the waves at p (across the river, along it), in units of their amplitude.
float waves(vec2 p, float speed, float chop) {
  float t = uTime;
  // Swell that travels downstream slower than the water; standing waves over the stones of a riffle, which stay put.
  float swell = vnoiseLod(p * vec2(0.7, 0.45) + vec2(0.0, -t * speed * 0.35)) - 0.5;
  float standing = vnoiseLod(p * vec2(1.9, 1.3) + 7.0 + 0.15 * sin(t * 1.7 + p.x)) - 0.5;
  float small = vnoiseLod(p * 3.7 + vec2(t * 0.3, -t * speed * 0.8)) - 0.5;
  return swell * 0.035 + chop * (standing * 0.13 + small * 0.05) + small * 0.012;
}

void main() {
  vec2 flow = normalize(aUv), across = vec2(flow.y, -flow.x);
  vec3 world = aPosition;
  vec2 p = vec2(dot(world.xz, across), dot(world.xz, flow));
  float speed = aExtra.x, chop = aExtra.y + 0.6 * max(-aNormal.x, 0.0);
  // Calm at the very edge (the waterline must not wander up the bank), on the falls themselves, and far away.
  float amount = smoothstep(0.0, 0.8, aExtra.w) * (1.0 - smoothstep(0.02, 0.2, aNormal.x)) * (1.0 - smoothstep(50.0, 110.0, distance(world, uCamera.xyz)));
  const float e = 0.12;
  float h = waves(p, speed, chop), hx = waves(p + vec2(e, 0.0), speed, chop), hy = waves(p + vec2(0.0, e), speed, chop);
  world.y += h * amount;
  vec2 slope = vec2(hx - h, hy - h) / e * amount;
  vec2 s = across * slope.x + flow * slope.y;
  vWorld = world;
  vNormal = normalize(vec3(0.0, aNormal.yz) + vec3(-s.x, 0.0, -s.y));
  vFall = aNormal.x;
  vFlow = aUv;
  vExtra = aExtra;
  gl_Position = uViewProj * vec4(world, 1.0);
}
