#version 320 es
// Trout, birds, dragonflies: each instance is a home and a few random numbers; where the animal is now, which way it
// faces and how its body or wings move all follow from the time.
#include "frame.glsl"

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;
layout(location = 3) in vec4 aExtra;      // how much the body bends here; wing side (+1 / -1); how far out the wing; glassy
layout(location = 4) in vec4 iHome;       // home position, size
layout(location = 5) in vec4 iOwn;        // random numbers

uniform int uCreature;                    // 0 trout, 1 bird, 2 dragonfly

out vec3 vWorld;
out vec3 vNormal;
out vec3 vLocal;
out vec4 vExtra;
flat out vec4 vOwn;

void main() {
  float t = uTime;
  vec3 p = aPosition, n = aNormal;
  vec3 at;
  vec2 heading;           // unit vector (x, z) the head points along
  float climb = 0.0;
  if (uCreature == 0) {
    // Holding in the current, nose upstream, drifting about its place; the body waves, the tail most.
    float w = 0.25 + 0.3 * iOwn.x;
    vec2 wander = vec2(sin(t * w + iOwn.y * 6.3) + 0.5 * sin(t * w * 2.3 + iOwn.z * 6.3), cos(t * w * 0.8 + iOwn.w * 6.3)) * vec2(0.5, 0.8);
    at = iHome.xyz + vec3(wander.x, 0.03 * sin(t * 0.7 + iOwn.x * 6.3), wander.y);
    float yaw = 0.35 * cos(t * w + iOwn.y * 6.3);
    heading = normalize(vec2(sin(yaw), -1.0));
    float wave = sin(t * (5.0 + 3.0 * iOwn.z) + p.x * 7.0 + iOwn.w * 6.3);
    p.z += wave * aExtra.x * 0.16;
  } else if (uCreature == 1) {
    // The flock circles wide over the valley; each bird keeps its place in it, loosely.
    float a = t * 0.085 + 1.0;
    vec2 centre = vec2(cos(a) * 110.0, sin(a) * 180.0 - 20.0);
    vec2 along = normalize(vec2(-sin(a) * 110.0, cos(a) * 180.0));
    vec2 side = vec2(-along.y, along.x);
    vec3 slot = iHome.xyz + vec3(sin(t * 0.5 + iOwn.x * 6.3), sin(t * 0.37 + iOwn.y * 6.3), cos(t * 0.43 + iOwn.z * 6.3)) * 0.8;
    at = vec3(centre.x + along.x * slot.x + side.x * slot.z, 46.0 + slot.y + 6.0 * sin(a * 2.0), centre.y + along.y * slot.x + side.y * slot.z);
    heading = along;
    // Wings: a few beats, then a glide.
    float beat = sin(t * (7.5 + 2.0 * iOwn.w) + iOwn.x * 6.3) * smoothstep(-0.3, 0.3, sin(t * 0.9 + iOwn.y * 6.3));
    float lift = beat * 0.75 + 0.15;
    float d = abs(p.z);
    if (aExtra.y != 0.0) { p.y += sin(lift) * d * (0.6 + 0.6 * aExtra.z); p.z = sign(p.z) * d * cos(lift * 0.7); }
  } else {
    // Hovering, then darting to another spot of its beat.
    float w = 0.35 + 0.3 * iOwn.x;
    vec3 dart = vec3(sin(t * w + iOwn.y * 6.3) + 0.6 * sin(t * w * 2.7 + iOwn.z * 6.3), 0.25 * sin(t * w * 1.9 + iOwn.w * 6.3), cos(t * w * 1.3 + iOwn.x * 6.3) + 0.5 * sin(t * w * 3.1));
    // Movement in bursts: ease the path so that it lingers and then jumps.
    at = iHome.xyz + dart * vec3(1.6, 0.5, 2.4);
    vec3 next = iHome.xyz + vec3(sin((t + 0.2) * w + iOwn.y * 6.3) + 0.6 * sin((t + 0.2) * w * 2.7 + iOwn.z * 6.3), 0.0, cos((t + 0.2) * w * 1.3 + iOwn.x * 6.3) + 0.5 * sin((t + 0.2) * w * 3.1)) * vec3(1.6, 0.5, 2.4);
    heading = normalize(next.xz - at.xz + 1e-4);
    // Wings too fast to see: a blur between two positions.
    float beat = sin(t * 190.0 + iOwn.z * 6.3 + (aExtra.y > 1.1 || aExtra.y < -1.1 ? 1.6 : 0.0));
    if (aExtra.y != 0.0) p.y += beat * abs(p.z) * 0.45;
  }
  // From the animal's frame (head along +X) to the world.
  vec3 fwd = vec3(heading.x, climb, heading.y), right = vec3(-heading.y, 0.0, heading.x);
  mat3 frame = mat3(fwd, vec3(0.0, 1.0, 0.0), right);
  vec3 world = at + frame * (p * iHome.w);
  vWorld = world;
  vNormal = frame * n;
  vLocal = aPosition;
  vExtra = aExtra;
  vOwn = iOwn;
  gl_Position = uViewProj * vec4(world, 1.0);
}
