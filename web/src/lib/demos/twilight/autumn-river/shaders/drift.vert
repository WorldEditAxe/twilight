#version 320 es
// Single leaves on the move. uDrift 0: falling, in a box of air that follows the camera (a leaf that leaves the box on
// one side comes back in on the other, so there are always leaves about); they sink through the ground and start again
// from the crowns. uDrift 1: floating, carried down the river at the water's own level.
// The varyings are those of object.vert, so foliage.frag shades them like any other leaf.
#include "frame.glsl"
#include "wind.glsl"

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;
layout(location = 3) in vec4 aExtra;
layout(location = 4) in vec4 iA;      // random numbers, 0..1
layout(location = 5) in vec4 iB;

uniform int uDrift;

out vec3 vWorld;
out vec3 vNormal;
out vec2 vUv;
out vec4 vExtra;
out vec3 vLocal;
flat out vec4 vInstance;

mat3 turn(vec3 axis, float angle) {
  float c = cos(angle), s = sin(angle), k = 1.0 - c;
  return mat3(c + axis.x * axis.x * k, axis.y * axis.x * k + axis.z * s, axis.z * axis.x * k - axis.y * s,
              axis.x * axis.y * k - axis.z * s, c + axis.y * axis.y * k, axis.z * axis.y * k + axis.x * s,
              axis.x * axis.z * k + axis.y * s, axis.y * axis.z * k - axis.x * s, c + axis.z * axis.z * k);
}

void main() {
  float t = uTime;
  vec3 centre;
  mat3 spin;
  float size = 0.075 + 0.07 * iB.x;
  if (uDrift == 0) {
    const float BOX = 44.0, HEIGHT = 17.0;
    vec2 xz = uCamera.xz + mod(iA.xy * BOX - uCamera.xz + BOX * 0.5, BOX) - BOX * 0.5;
    float level = riverAt(xz.y).y;
    // Down at a walking pace, each at its own; sideways with the wind and in its own slow spirals.
    float fall = mod(iA.z * HEIGHT + t * (0.55 + 0.5 * iA.w), HEIGHT);
    float g = gust(xz, t);
    xz += uWind.xy * (fall * (0.25 + 0.5 * g)) + vec2(sin(t * (0.9 + iB.y) + iB.z * 40.0), cos(t * (0.7 + iB.z) + iB.w * 40.0)) * (0.35 + 0.3 * iB.x);
    centre = vec3(xz.x, level + 15.0 - fall, xz.y);
    // Tumbling: about an axis of its own, rocking as it goes.
    vec3 axis = normalize(vec3(iB.y - 0.5, iB.z - 0.5, iB.w - 0.5) + 1e-3);
    spin = turn(axis, t * (1.6 + 2.5 * iA.w) + iB.x * 6.3) * turn(vec3(1.0, 0.0, 0.0), 0.9 * sin(t * 3.1 + iB.y * 9.0));
    // Thin out at the edge of the box, so leaves do not pop in and out.
    vec2 edge = abs(xz - uCamera.xz) / (BOX * 0.5);
    size *= smoothstep(1.0, 0.8, max(edge.x, edge.y)) * smoothstep(0.0, 1.5, fall);
  } else {
    // A stretch of river 320 m long, travelled over and over.
    float z = -160.0 + mod(iA.x * 320.0 + t * (0.38 + 0.25 * iA.y), 320.0);
    vec4 river = riverAt(z);
    // Leaves gather in lanes; they slide sideways a little as they go, and stay off the very edge.
    float lane = (iA.z * 2.0 - 1.0) * 0.86 + 0.08 * sin(z * 0.21 + iA.w * 20.0);
    float bob = 0.004 * sin(t * 2.3 + iA.w * 30.0);
    centre = vec3(river.x + lane * (river.z - 0.5), river.y + 0.012 + bob, z);
    spin = turn(vec3(0.0, 1.0, 0.0), iB.x * 6.3 + t * (iB.y - 0.5) * 0.5) * turn(vec3(1.0, 0.0, 0.0), 0.05 * sin(t * 1.9 + iB.z * 9.0));
    size *= 1.15 * smoothstep(0.0, 6.0, z + 160.0) * smoothstep(320.0, 314.0, z + 160.0);
  }
  // The species: one of the four single leaves in the atlas's first row.
  float species = floor(iB.w * 3.999);
  vec3 world = centre + spin * (aPosition * size);
  vWorld = world;
  vNormal = spin * aNormal;
  vUv = vec2(aUv.x * 2.0 + species * 0.25, aUv.y);
  vExtra = aExtra;
  vLocal = aPosition;
  vInstance = vec4(iA.w, iB.x, size, 1.0);
  gl_Position = uViewProj * vec4(world, 1.0);
}
