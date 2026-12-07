#version 460 core
// The blossoms one can walk up to. Around every blossom card of the great tree that is near the camera, forty small
// quads: three twigs, and on them cherry flowers in clusters of three to five on short stalks, each quad turned its
// own way. The cards' instance buffer is reused with a divisor of 40, so gl_InstanceID % 40 numbers the pieces of one
// card. Far cards collapse to nothing here and stay the soft puffs of cards.frag.
#include "common.glsl"

layout(location = 0) in vec4 aPosSize;       // the card: xyz centre, w size
layout(location = 1) in vec4 aNormalSprite;  // w: sprite (blossoms are 0..3)
layout(location = 2) in vec4 aTintMode;

out vec2 vCorner;
out vec3 vWorld;
out vec3 vNormal;
out vec4 vTint;     // rgb, a: 1 flower, 0 twig
out float vSeed;

const int PIECES = 40;

void main() {
  int piece = gl_InstanceID % PIECES;
  vec2 c = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)) * 2.0 - 1.0;
  vec3 centre = aPosSize.xyz;
  float card = hash12(centre.xz * 7.31 + centre.y);
  // The card sways (cards.vert): so must what hangs on it.
  vec2 w = windAt(centre);
  float flutter = sin(uEye.w * (2.0 + card * 3.0) + card * 40.0);
  centre.xz += w * (0.16 + 0.10 * flutter) * smoothstep(0.5, 6.0, centre.y);
  centre.y += 0.05 * flutter * (0.3 + uWind.z);

  float dist = length(uEye.xyz - centre);
  float near = (1.0 - smoothstep(19.0, 31.0, dist)) * step(aNormalSprite.w, 3.5) * step(aTintMode.w, 0.5);
  vec3 toEye = normalize(uEye.xyz - centre);
  float reach = aPosSize.w * 0.46;

  // Three twigs leave the card's middle, towards the viewer's side of it (the card's plane hides what is behind).
  int twig = piece < 3 ? piece : (piece - 3) % 3;
  vec3 dir = normalize(hash33(vec3(card * 91.0, float(twig) * 7.0, 3.0)) - 0.5);
  dir = normalize(dir + toEye * (0.35 - min(dot(dir, toEye), 0.0) * 1.6));
  vec3 p;
  vec3 ax, ay;
  if (piece < 3) {
    // The twig: a ribbon facing the camera.
    vec3 side = normalize(cross(dir, toEye));
    float t = c.y * 0.5 + 0.5;
    // (Only from close by, and behind its flowers: from further off a twig is thinner than a pixel, and drawn anyway
    // it shows as a dark splinter across the crown.)
    near *= 1.0 - smoothstep(3.0, 6.0, dist);
    p = centre + dir * reach * (0.15 + 0.6 * t) + side * c.x * mix(0.007, 0.002, t) - toEye * 0.03;
    vNormal = toEye;
    vTint = vec4(0.12, 0.08, 0.065, 0.0);
  } else {
    // A flower: its cluster sits somewhere along the twig, its stalk leans away from it.
    float n = float(piece);
    int cluster = (piece - 3) / 4;
    vec3 hc = hash33(vec3(card * 57.0, float(cluster) * 3.1, float(twig)));
    vec3 hf = hash33(vec3(card * 13.0, n * 1.7, 5.0));
    vec3 at = centre + dir * reach * (0.2 + 0.8 * hc.x) + toEye * 0.03;
    vec3 stalk = normalize(hf - 0.5 + vec3(0.0, -0.25, 0.0) + toEye * 0.5);
    p = at + stalk * (0.06 + 0.05 * hf.z);
    // The flower faces along its stalk, roughly: most open towards the viewer, some edge-on.
    vec3 face = normalize(stalk + toEye * 0.6);
    ax = normalize(cross(face, vec3(0.3, 1.0, 0.2)));
    ay = cross(face, ax);
    float size = (0.042 + 0.018 * hf.y) * (0.92 + 0.08 * flutter);
    p += (ax * c.x + ay * c.y) * size;
    vNormal = face;
    float pale = hash11(n * 3.3 + card * 17.0);
    vTint = vec4(mix(vec3(0.90, 0.70, 0.76), vec3(0.95, 0.90, 0.91), pale) * (0.75 + 0.25 * aTintMode.g / max(aTintMode.r, 0.05)), 1.0);
  }
  // Too far: nothing (a point at the camera's back).
  if (near <= 0.0) p = uEye.xyz - uCamFwd.xyz;
  else p = mix(centre, p, 0.55 + 0.45 * near);
  vCorner = c * (near > 0.0 ? 1.0 : 0.0);
  vWorld = p;
  vSeed = card * 37.0 + float(piece);
  gl_Position = uViewProj * vec4(p, 1.0);
}
